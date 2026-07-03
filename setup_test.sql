-- Run this once in the Supabase SQL Editor (Project → SQL Editor → New query → Run)
-- Match function for the documents_test table (already populated, mirrors documents_hierarchical schema).

create index if not exists documents_test_embedding_idx
  on documents_test using hnsw (embedding vector_cosine_ops);

create or replace function match_documents_test (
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
    documents_test.id,
    documents_test.content,
    documents_test.metadata,
    1 - (documents_test.embedding <=> query_embedding) as similarity
  from documents_test
  where documents_test.metadata @> filter
  order by documents_test.embedding <=> query_embedding
  limit match_count;
end;
$$;
