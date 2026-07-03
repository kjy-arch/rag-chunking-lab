"""Embed one query and compare top-k results from flat vs hierarchical chunking side by side."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client

load_dotenv(Path(__file__).parent / ".env")

EMBEDDING_MODEL = "text-embedding-3-small"
MATCH_COUNT = 5

def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "민원 처리기간은 어떻게 계산하나요?"

    openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])

    embedding = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=[query]).data[0].embedding

    flat = supabase.rpc("match_documents", {
        "query_embedding": embedding, "match_count": MATCH_COUNT,
    }).execute().data
    hier = supabase.rpc("match_documents_test", {
        "query_embedding": embedding, "match_count": MATCH_COUNT,
    }).execute().data

    print(f"질의: {query}\n")
    print(f"{'순위':<4} {'[flat] 유사도':<12} {'[flat] 내용':<50} {'[hierarchical] 유사도':<12} {'[hierarchical] 내용'}")
    for rank in range(max(len(flat), len(hier))):
        f = flat[rank] if rank < len(flat) else None
        h = hier[rank] if rank < len(hier) else None
        f_sim = f"{f['similarity']:.4f}" if f else "-"
        f_content = f["content"][:47].replace("\n", " ") + "..." if f else "-"
        h_sim = f"{h['similarity']:.4f}" if h else "-"
        h_content = h["content"][:47].replace("\n", " ") + "..." if h else "-"
        h_article = f" ({h['metadata'].get('article_no')} {h['metadata'].get('article_title')})" if h else ""
        print(f"{rank + 1:<4} {f_sim:<12} {f_content:<50} {h_sim:<12} {h_content}{h_article}")

if __name__ == "__main__":
    main()
