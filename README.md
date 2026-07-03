# RAG Chunking Lab

Supabase(pgvector) 기반 RAG 실험실. 청킹 전략 비교(flat vs 계층형)와 Naive RAG vs Advanced RAG 파이프라인 비교를 Streamlit 화면에서 나란히 확인한다.

## 구성

### 데이터셋 1 — 법조문 (민원 처리에 관한 법률)
| 테이블 | 청킹 전략 | 검색 함수 |
|---|---|---|
| `documents` | flat (토큰 기준 분할) | `match_documents` |
| `documents_test` | 계층형 (조문 단위) | `match_documents_test` |

### 데이터셋 2 — 병무청 (민원 안내 문서 8건, AI 생성)
| 테이블 | 청킹 전략 | 검색 함수 |
|---|---|---|
| `mma_documents` | 계층형 + contextual (임베딩 텍스트에 `문서제목 > 섹션` 경로 prepend) | `match_mma_documents` |

## 모델
- **임베딩**: OpenAI `text-embedding-3-small` (1536차원)
- **챗**: OpenRouter 경유 (기본 `openai/gpt-5-mini`, 화면에서 변경 가능)
- **Re-Rank**: Cohere `rerank-v3.5` (LLM rerank / 없음 모드와 전환 비교 가능)

## Advanced RAG 기법 (개별 토글)
Query Rewriting · Multi-Query Expansion · HyDE · Reranking(Cohere/LLM)

## 파일 안내

| 파일 | 역할 |
|---|---|
| `setup.sql` / `setup_hierarchical.sql` / `setup_test.sql` / `setup_mma.sql` | Supabase 테이블·HNSW 인덱스·매칭 함수 생성 (SQL Editor에서 1회 실행) |
| `preprocess_chunks.py` / `preprocess_hierarchical.py` / `chunk_mma.py` | 원본 → 청크 JSON 전처리 |
| `embed_and_upload*.py` | 임베딩 생성 + Supabase upsert |
| `compare_query.py` | CLI에서 두 청킹 전략 검색 결과 병렬 비교 |
| `rag_app.py` | 청킹 전략 비교 Streamlit 앱 |
| `rag_advanced_app.py` | Naive vs Advanced RAG 비교 Streamlit 앱 (메인) |
| `mma_docs/` | 병무청 스타일 안내 문서 8건 (마크다운) |

## 실행 방법

```bash
pip install streamlit pandas openai supabase python-dotenv cohere

# 1. .env.example을 .env로 복사하고 키 입력
# 2. Supabase SQL Editor에서 setup*.sql 실행
# 3. 데이터 적재
python chunk_mma.py
python embed_and_upload_mma.py

# 4. 앱 실행
streamlit run rag_advanced_app.py
```

## 측정 지표
응답 시간 · LLM/임베딩/Rerank 호출 횟수 · 프롬프트/답변 토큰(파이프라인 내 전 호출 합산) · 컨텍스트 글자수 · 유사도(평균/최소/최대) · Cohere relevance_score · 예상 비용(단가 입력 시)
