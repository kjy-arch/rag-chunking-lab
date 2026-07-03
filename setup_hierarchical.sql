-- Run this once in the Supabase SQL Editor (Project → SQL Editor → New query → Run)
-- Separate table for the hierarchical (article-level) chunking strategy.

create table if not exists documents_hierarchical (
  id bigint primary key,
  content text not null,
  metadata jsonb,
  embedding vector(1536)
);

create index if not exists documents_hierarchical_embedding_idx
  on documents_hierarchical using hnsw (embedding vector_cosine_ops);

create or replace function match_documents_hierarchical (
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
    documents_hierarchical.id,
    documents_hierarchical.content,
    documents_hierarchical.metadata,
    1 - (documents_hierarchical.embedding <=> query_embedding) as similarity
  from documents_hierarchical
  where documents_hierarchical.metadata @> filter
  order by documents_hierarchical.embedding <=> query_embedding
  limit match_count;
end;
$$;
