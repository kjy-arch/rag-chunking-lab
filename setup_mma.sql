-- Run this once in the Supabase SQL Editor (Project → SQL Editor → New query → Run)
-- 병무청 RAG 과제용 — 기존 documents/documents_test/documents_hierarchical과 이름이 겹치지 않도록 mma_ 접두사 사용.

create table if not exists mma_documents (
  id bigint primary key,
  content text not null,
  metadata jsonb,
  embedding vector(1536)
);

create index if not exists mma_documents_embedding_idx
  on mma_documents using hnsw (embedding vector_cosine_ops);

create or replace function match_mma_documents (
  query_embedding vector(1536),
  match_count int default 5,
  filter jsonb default '{}'
) returns table (
  id bigint,
  content text,
  metadata jsonb,
  similarity float
)
language plpgsql
as $$
begin
  return query
  select
    mma_documents.id,
    mma_documents.content,
    mma_documents.metadata,
    1 - (mma_documents.embedding <=> query_embedding) as similarity
  from mma_documents
  where mma_documents.metadata @> filter
  order by mma_documents.embedding <=> query_embedding
  limit match_count;
end;
$$;
