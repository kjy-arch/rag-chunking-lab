"""Naive RAG vs Advanced RAG side-by-side comparison over Supabase pgvector tables.

Advanced pipeline: Query Rewriting / Multi-Query Expansion / HyDE / Reranking(Cohere 또는 LLM).
챗 모델은 OpenRouter 경유, 임베딩은 OpenAI 직접(OpenRouter는 임베딩 미지원).
데이터셋 레지스트리(DATASETS)에 테이블/RPC만 등록하면 새 데이터셋이 메뉴에 추가된다.
"""
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client

load_dotenv(Path(__file__).parent / ".env")

EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_CHAT_MODEL = "openai/gpt-5-mini"
COHERE_RERANK_MODEL = "rerank-v3.5"
DEFAULT_TOP_K = 5
MULTI_QUERY_COUNT = 3
RERANK_SNIPPET_CHARS = 500

# 데이터셋 레지스트리 — 새 데이터셋은 여기에 테이블/RPC만 추가하면 메뉴에 나타난다.
DATASETS = {
    "법조문": {
        "ready": True,
        "tables": {
            "documents (flat 청킹)": "match_documents",
            "documents_test (hierarchical 청킹)": "match_documents_test",
        },
    },
    "병무청": {
        "ready": True,
        "tables": {
            "mma_documents (계층형+contextual 청킹)": "match_mma_documents",
        },
    },
}


@st.cache_resource
def get_clients():
    openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    openrouter_client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY", ""),
    )
    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])
    return openai_client, openrouter_client, supabase


@st.cache_resource
def get_cohere_client():
    import cohere
    return cohere.ClientV2(api_key=os.environ["COHERE_API_KEY"])


class UsageTally:
    """파이프라인 안의 모든 API 호출 토큰을 합산해 공정 비교를 가능하게 한다."""

    def __init__(self):
        self.chat_prompt = 0
        self.chat_completion = 0
        self.embedding = 0
        self.llm_calls = 0
        self.embed_calls = 0
        self.rerank_calls = 0


def chat(chat_client, chat_model, tally, system, user):
    resp = chat_client.chat.completions.create(
        model=chat_model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    tally.llm_calls += 1
    if resp.usage:
        tally.chat_prompt += resp.usage.prompt_tokens
        tally.chat_completion += resp.usage.completion_tokens
    return resp.choices[0].message.content


def embed(openai_client, tally, text):
    resp = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=[text])
    tally.embed_calls += 1
    tally.embedding += resp.usage.total_tokens
    return resp.data[0].embedding


def retrieve(supabase, rpc_name, embedding, top_k):
    res = supabase.rpc(rpc_name, {"query_embedding": embedding, "match_count": top_k}).execute()
    return res.data


def generate_answer(chat_client, chat_model, tally, query, chunks):
    context = "\n\n---\n\n".join(c["content"] for c in chunks)
    answer = chat(
        chat_client, chat_model, tally,
        "다음 컨텍스트만 근거로 한국어로 답변하세요. 컨텍스트에 없는 내용이면 모른다고 답하세요.",
        f"컨텍스트:\n{context}\n\n질문: {query}",
    )
    return answer, len(context)


def parse_json_array(text):
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def rewrite_query(chat_client, chat_model, tally, query):
    return chat(
        chat_client, chat_model, tally,
        "당신은 검색 쿼리 최적화 전문가입니다. 사용자의 질문을 벡터 검색에 적합한 명확하고 구체적인 한국어 검색 문장 1개로 재작성하세요. 재작성된 문장만 출력하세요.",
        query,
    ).strip()


def expand_queries(chat_client, chat_model, tally, query, n=MULTI_QUERY_COUNT):
    raw = chat(
        chat_client, chat_model, tally,
        f"사용자의 질문을 서로 다른 관점의 검색 쿼리 {n}개로 확장하세요. "
        f'반드시 JSON 배열 형식으로만 출력하세요. 예: ["쿼리1", "쿼리2", "쿼리3"]',
        query,
    )
    queries = parse_json_array(raw)
    if not queries:
        queries = [line.strip("-• ").strip() for line in raw.splitlines() if line.strip()][:n]
    return [q for q in queries if isinstance(q, str) and q][:n] or [query]


def hyde_document(chat_client, chat_model, tally, query):
    return chat(
        chat_client, chat_model, tally,
        "다음 질문에 대한 답이 담겨 있을 법한 가상의 안내문 스타일 문단을 한국어로 1개 작성하세요. 사실 여부는 중요하지 않으며, 검색용 가상 문서입니다.",
        query,
    ).strip()


def rerank_chunks_llm(chat_client, chat_model, tally, query, chunks, top_k):
    numbered = "\n\n".join(
        f"[{i}] {c['content'][:RERANK_SNIPPET_CHARS]}" for i, c in enumerate(chunks)
    )
    raw = chat(
        chat_client, chat_model, tally,
        "당신은 검색 결과 재정렬(reranking) 전문가입니다. 질문과의 관련성이 높은 순서대로 문서 번호를 "
        '정렬해 JSON 배열로만 출력하세요. 예: [2, 0, 1]',
        f"질문: {query}\n\n문서 목록:\n{numbered}",
    )
    order = parse_json_array(raw)
    if not order:
        return chunks[:top_k], False
    valid = [i for i in order if isinstance(i, int) and 0 <= i < len(chunks)]
    seen = set()
    deduped = [i for i in valid if not (i in seen or seen.add(i))]
    remaining = [i for i in range(len(chunks)) if i not in deduped]
    return [chunks[i] for i in deduped + remaining][:top_k], True


def rerank_chunks_cohere(tally, query, chunks, top_k):
    co = get_cohere_client()
    resp = co.rerank(
        model=COHERE_RERANK_MODEL,
        query=query,
        documents=[c["content"] for c in chunks],
        top_n=top_k,
    )
    tally.rerank_calls += 1
    reranked = []
    for r in resp.results:
        chunk = dict(chunks[r.index])
        chunk["rerank_score"] = r.relevance_score
        reranked.append(chunk)
    return reranked, True


def merge_chunks(chunk_lists):
    """여러 쿼리의 검색 결과를 id 기준으로 합치되, 유사도는 최고값을 유지한다."""
    merged = {}
    for chunks in chunk_lists:
        for c in chunks:
            prev = merged.get(c["id"])
            if prev is None or c["similarity"] > prev["similarity"]:
                merged[c["id"]] = c
    return sorted(merged.values(), key=lambda c: c["similarity"], reverse=True)


def similarity_stats(chunks):
    sims = [c["similarity"] for c in chunks]
    if not sims:
        return None, None, None
    return sum(sims) / len(sims), min(sims), max(sims)


def naive_pipeline(openai_client, chat_client, chat_model, supabase, rpc_name, query, top_k):
    tally = UsageTally()
    start = time.time()
    embedding = embed(openai_client, tally, query)
    chunks = retrieve(supabase, rpc_name, embedding, top_k)
    answer, context_chars = generate_answer(chat_client, chat_model, tally, query, chunks)
    elapsed = time.time() - start
    avg, mn, mx = similarity_stats(chunks)
    return {
        "answer": answer, "chunks": chunks, "elapsed": elapsed, "tally": tally,
        "context_chars": context_chars, "avg_sim": avg, "min_sim": mn, "max_sim": mx,
        "queries": [("원본 질문", query)], "steps": [],
    }


def advanced_pipeline(openai_client, chat_client, chat_model, supabase, rpc_name, query, top_k,
                      use_rewrite, use_multi_query, use_hyde, rerank_mode):
    tally = UsageTally()
    steps = []
    start = time.time()

    base_query = query
    if use_rewrite:
        base_query = rewrite_query(chat_client, chat_model, tally, query)
        steps.append(("Query Rewriting", f"원본: {query}\n재작성: {base_query}"))

    if use_multi_query:
        search_queries = expand_queries(chat_client, chat_model, tally, base_query)
        steps.append(("Multi-Query Expansion", "\n".join(f"{i+1}. {q}" for i, q in enumerate(search_queries))))
    else:
        search_queries = [base_query]

    chunk_lists = []
    query_labels = []
    for q in search_queries:
        if use_hyde:
            hyde_doc = hyde_document(chat_client, chat_model, tally, q)
            steps.append(("HyDE 가상 문서", f"쿼리: {q}\n가상 문서: {hyde_doc[:300]}..."))
            embedding = embed(openai_client, tally, hyde_doc)
        else:
            embedding = embed(openai_client, tally, q)
        chunk_lists.append(retrieve(supabase, rpc_name, embedding, top_k))
        query_labels.append(("검색 쿼리", q))

    candidates = merge_chunks(chunk_lists)
    if rerank_mode != "없음" and len(candidates) > 1:
        before_ids = [c["id"] for c in candidates[:top_k]]
        if rerank_mode == "Cohere":
            chunks, ok = rerank_chunks_cohere(tally, query, candidates, top_k)
            label = f"Cohere Reranking ({COHERE_RERANK_MODEL})"
        else:
            chunks, ok = rerank_chunks_llm(chat_client, chat_model, tally, query, candidates, top_k)
            label = "LLM Reranking" if ok else "LLM Reranking (파싱 실패 → 유사도순 유지)"
        after_ids = [c["id"] for c in chunks]
        detail = f"rerank 전 top-{top_k}: {before_ids}\nrerank 후 top-{top_k}: {after_ids}"
        if rerank_mode == "Cohere":
            scores = ", ".join(f"id {c['id']}: {c.get('rerank_score', 0):.4f}" for c in chunks)
            detail += f"\nrelevance_score: {scores}"
        steps.append((label, detail))
    else:
        chunks = candidates[:top_k]

    answer, context_chars = generate_answer(chat_client, chat_model, tally, query, chunks)
    elapsed = time.time() - start
    avg, mn, mx = similarity_stats(chunks)
    return {
        "answer": answer, "chunks": chunks, "elapsed": elapsed, "tally": tally,
        "context_chars": context_chars, "avg_sim": avg, "min_sim": mn, "max_sim": mx,
        "queries": query_labels, "steps": steps,
    }


def render_result(label, result):
    chunks = result["chunks"]
    tally = result["tally"]
    st.subheader(label)
    st.markdown(
        f"**답변** _({result['elapsed']:.2f}초, LLM {tally.llm_calls}회 호출, 챗 토큰 {tally.chat_prompt + tally.chat_completion})_"
    )
    st.write(result["answer"])

    if result["steps"]:
        with st.expander("🔍 중간 단계 보기"):
            for name, detail in result["steps"]:
                st.markdown(f"**{name}**")
                st.text(detail)

    st.markdown("**사용된 검색 쿼리**")
    for kind, q in result["queries"]:
        st.markdown(f"- _{kind}_: {q}")

    st.markdown("**검색된 청크**")
    for i, c in enumerate(chunks, 1):
        meta = c.get("metadata") or {}
        title = f"{i}. 유사도 {c['similarity']:.4f}"
        if c.get("rerank_score") is not None:
            title += f" | rerank {c['rerank_score']:.4f}"
        if meta.get("article_no"):
            title += f" — {meta['article_no']} {meta.get('article_title', '')}"
        elif meta.get("source_path"):
            title += f" — {meta['source_path']}"
        with st.expander(title):
            st.write(c["content"])
    if chunks:
        chart_df = pd.DataFrame({
            "청크": [f"#{i+1}" for i in range(len(chunks))],
            "유사도": [c["similarity"] for c in chunks],
        }).set_index("청크")
        st.bar_chart(chart_df)


st.set_page_config(page_title="Naive vs Advanced RAG", layout="wide")

col_title, col_menu = st.columns([4, 1])
with col_title:
    st.title("Naive RAG vs Advanced RAG 비교")
with col_menu:
    dataset_name = st.selectbox("데이터셋", list(DATASETS.keys()))

dataset = DATASETS[dataset_name]
if not dataset["ready"]:
    st.info(f"'{dataset_name}' 데이터셋은 아직 준비 중입니다. 테이블 구축 후 DATASETS 레지스트리에 등록하면 활성화됩니다.")
    st.stop()

st.caption("같은 질문을 Naive / Advanced 파이프라인으로 각각 실행해 검색·답변 품질과 비용을 비교합니다.")

table_label = st.sidebar.selectbox("대상 테이블", list(dataset["tables"].keys()))
rpc_name = dataset["tables"][table_label]
top_k = st.sidebar.slider("검색할 문서 수 (top-k)", 1, 10, DEFAULT_TOP_K)

st.sidebar.markdown("---")
chat_model = st.sidebar.text_input("챗 모델 (OpenRouter)", value=DEFAULT_CHAT_MODEL)

st.sidebar.markdown("---")
st.sidebar.caption("Advanced RAG 기법")
use_rewrite = st.sidebar.toggle("Query Rewriting", value=True)
use_multi_query = st.sidebar.toggle("Multi-Query Expansion", value=True)
rerank_mode = st.sidebar.radio("Rerank 방식", ["Cohere", "LLM", "없음"], index=0)
use_hyde = st.sidebar.toggle("HyDE", value=False)

st.sidebar.markdown("---")
st.sidebar.caption("비용 계산용 단가 (선택, 백만 토큰당 USD)")
price_in = st.sidebar.number_input("입력 토큰 단가", min_value=0.0, value=0.0, step=0.01, format="%.2f")
price_out = st.sidebar.number_input("출력 토큰 단가", min_value=0.0, value=0.0, step=0.01, format="%.2f")

with st.form("query_form"):
    query = st.text_input("질문을 입력하세요", placeholder="예: 민원 처리기간은 어떻게 계산하나요?")
    submitted = st.form_submit_button("질문하기")

if submitted and query:
    if not os.environ.get("OPENROUTER_API_KEY"):
        st.error(".env에 OPENROUTER_API_KEY가 없습니다. 키를 등록한 후 다시 시도하세요.")
        st.stop()
    if rerank_mode == "Cohere" and not os.environ.get("COHERE_API_KEY"):
        st.error(".env에 COHERE_API_KEY가 없습니다. 키를 등록하거나 Rerank 방식을 변경하세요.")
        st.stop()

    openai_client, openrouter_client, supabase = get_clients()

    col1, col2 = st.columns(2)
    with col1:
        with st.spinner("Naive RAG 실행 중..."):
            naive = naive_pipeline(openai_client, openrouter_client, chat_model, supabase, rpc_name, query, top_k)
        render_result("⚡ Naive RAG", naive)
    with col2:
        with st.spinner("Advanced RAG 실행 중..."):
            advanced = advanced_pipeline(
                openai_client, openrouter_client, chat_model, supabase, rpc_name, query, top_k,
                use_rewrite, use_multi_query, use_hyde, rerank_mode,
            )
        render_result("🚀 Advanced RAG", advanced)

    def cost(result):
        t = result["tally"]
        return round(t.chat_prompt / 1_000_000 * price_in + t.chat_completion / 1_000_000 * price_out, 5)

    st.divider()
    st.subheader("요약 비교")
    rows = [
        ("응답 시간(초)", round(naive["elapsed"], 2), round(advanced["elapsed"], 2)),
        ("LLM 호출 횟수", naive["tally"].llm_calls, advanced["tally"].llm_calls),
        ("임베딩 호출 횟수", naive["tally"].embed_calls, advanced["tally"].embed_calls),
        ("Rerank 호출 횟수(Cohere)", naive["tally"].rerank_calls, advanced["tally"].rerank_calls),
        ("프롬프트 토큰(챗 합산)", naive["tally"].chat_prompt, advanced["tally"].chat_prompt),
        ("답변 토큰(챗 합산)", naive["tally"].chat_completion, advanced["tally"].chat_completion),
        ("임베딩 토큰", naive["tally"].embedding, advanced["tally"].embedding),
        ("컨텍스트 글자수", naive["context_chars"], advanced["context_chars"]),
        ("답변 글자수", len(naive["answer"]), len(advanced["answer"])),
        ("평균 유사도", round(naive["avg_sim"], 4) if naive["avg_sim"] else None,
         round(advanced["avg_sim"], 4) if advanced["avg_sim"] else None),
        ("최소 유사도", round(naive["min_sim"], 4) if naive["min_sim"] else None,
         round(advanced["min_sim"], 4) if advanced["min_sim"] else None),
        ("최대 유사도", round(naive["max_sim"], 4) if naive["max_sim"] else None,
         round(advanced["max_sim"], 4) if advanced["max_sim"] else None),
    ]
    if price_in or price_out:
        rows.append(("예상 비용(USD, 챗 기준)", cost(naive), cost(advanced)))

    summary = pd.DataFrame(rows, columns=["지표", "Naive RAG", "Advanced RAG"])
    st.table(summary)
