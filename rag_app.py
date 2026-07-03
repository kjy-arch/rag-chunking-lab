"""Naive RAG side-by-side comparison: documents (flat chunking) vs documents_test (hierarchical chunking)."""
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client

load_dotenv(Path(__file__).parent / ".env")

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-5-mini"
DEFAULT_TOP_K = 5


@st.cache_resource
def get_clients():
    import os
    openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])
    return openai_client, supabase


def retrieve(supabase, rpc_name, embedding, top_k):
    res = supabase.rpc(rpc_name, {"query_embedding": embedding, "match_count": top_k}).execute()
    return res.data


def generate_answer(openai_client, query, chunks):
    context = "\n\n---\n\n".join(c["content"] for c in chunks)
    messages = [
        {"role": "system", "content": "다음 컨텍스트만 근거로 한국어로 답변하세요. 컨텍스트에 없는 내용이면 모른다고 답하세요."},
        {"role": "user", "content": f"컨텍스트:\n{context}\n\n질문: {query}"},
    ]
    resp = openai_client.chat.completions.create(model=CHAT_MODEL, messages=messages)
    return resp.choices[0].message.content, resp.usage, len(context)


def run_pipeline(openai_client, supabase, rpc_name, query, embedding, top_k):
    start = time.time()
    chunks = retrieve(supabase, rpc_name, embedding, top_k)
    answer, usage, context_chars = generate_answer(openai_client, query, chunks)
    elapsed = time.time() - start
    similarities = [c["similarity"] for c in chunks]
    return {
        "answer": answer,
        "chunks": chunks,
        "elapsed": elapsed,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "context_chars": context_chars,
        "answer_chars": len(answer),
        "avg_similarity": sum(similarities) / len(similarities) if similarities else None,
        "min_similarity": min(similarities) if similarities else None,
        "max_similarity": max(similarities) if similarities else None,
    }


def render_result(label, result):
    chunks = result["chunks"]
    st.subheader(label)
    st.markdown(f"**답변** _({result['elapsed']:.2f}초, 총 {result['total_tokens']} 토큰)_")
    st.write(result["answer"])
    st.markdown("**검색된 청크**")
    for i, c in enumerate(chunks, 1):
        meta = c.get("metadata") or {}
        title = f"{i}. 유사도 {c['similarity']:.4f}"
        if meta.get("article_no"):
            title += f" — {meta['article_no']} {meta.get('article_title', '')}"
        with st.expander(title):
            st.write(c["content"])
    if chunks:
        chart_df = pd.DataFrame({
            "청크": [f"#{i+1}" for i in range(len(chunks))],
            "유사도": [c["similarity"] for c in chunks],
        }).set_index("청크")
        st.bar_chart(chart_df)


st.set_page_config(page_title="RAG 청킹 비교", layout="wide")
st.title("Flat vs Hierarchical 청킹 RAG 비교")
st.caption("같은 질문을 두 벡터DB(documents / documents_test)에 각각 질의해 검색·답변 품질을 비교합니다.")

top_k = st.sidebar.slider("검색할 문서 수 (top-k)", 1, 10, DEFAULT_TOP_K)

st.sidebar.markdown("---")
st.sidebar.caption("비용 계산용 단가 (선택, 백만 토큰당 USD)")
price_in = st.sidebar.number_input("입력 토큰 단가", min_value=0.0, value=0.0, step=0.01, format="%.2f")
price_out = st.sidebar.number_input("출력 토큰 단가", min_value=0.0, value=0.0, step=0.01, format="%.2f")

with st.form("query_form"):
    query = st.text_input("질문을 입력하세요", placeholder="예: 민원 처리기간은 어떻게 계산하나요?")
    submitted = st.form_submit_button("질문하기")

if submitted and query:
    openai_client, supabase = get_clients()
    with st.spinner("임베딩 생성 중..."):
        embedding = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=[query]).data[0].embedding

    col1, col2 = st.columns(2)

    with col1:
        with st.spinner("documents 검색·생성 중..."):
            result1 = run_pipeline(openai_client, supabase, "match_documents", query, embedding, top_k)
        render_result("📄 documents (flat 청킹)", result1)

    with col2:
        with st.spinner("documents_test 검색·생성 중..."):
            result2 = run_pipeline(openai_client, supabase, "match_documents_test", query, embedding, top_k)
        render_result("📚 documents_test (hierarchical 청킹)", result2)

    def cost(result):
        if price_in == 0 and price_out == 0:
            return None
        return round(
            result["prompt_tokens"] / 1_000_000 * price_in
            + result["completion_tokens"] / 1_000_000 * price_out,
            5,
        )

    st.divider()
    st.subheader("요약 비교")
    rows = [
        ("응답 시간(초)", round(result1["elapsed"], 2), round(result2["elapsed"], 2)),
        ("프롬프트(컨텍스트) 토큰", result1["prompt_tokens"], result2["prompt_tokens"]),
        ("답변 토큰", result1["completion_tokens"], result2["completion_tokens"]),
        ("총 토큰", result1["total_tokens"], result2["total_tokens"]),
        ("컨텍스트 글자수", result1["context_chars"], result2["context_chars"]),
        ("답변 글자수", result1["answer_chars"], result2["answer_chars"]),
        ("평균 유사도", round(result1["avg_similarity"], 4), round(result2["avg_similarity"], 4)),
        ("최소 유사도", round(result1["min_similarity"], 4), round(result2["min_similarity"], 4)),
        ("최대 유사도", round(result1["max_similarity"], 4), round(result2["max_similarity"], 4)),
    ]
    if price_in or price_out:
        rows.append(("예상 비용(USD)", cost(result1), cost(result2)))

    summary = pd.DataFrame(rows, columns=["지표", "documents (flat)", "documents_test (hierarchical)"])
    st.table(summary)
