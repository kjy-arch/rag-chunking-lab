"""mma_chunks.json -> OpenAI text-embedding-3-small -> Supabase `mma_documents` table.

임베딩은 embed_text(계층 경로 포함)로 생성하고, DB에는 content(원문)만 저장한다.
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client

load_dotenv(Path(__file__).parent / ".env")

CHUNKS_PATH = Path(__file__).parent / "mma_chunks.json"
TABLE_NAME = "mma_documents"
EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 20

def main():
    openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])

    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        resp = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=[c["embed_text"] for c in batch],
        )
        rows = [
            {"id": c["id"], "content": c["content"], "metadata": c["metadata"], "embedding": item.embedding}
            for c, item in zip(batch, resp.data)
        ]
        supabase.table(TABLE_NAME).upsert(rows).execute()
        print(f"업로드 {i + len(batch)}/{len(chunks)}")

    res = supabase.table(TABLE_NAME).select("id", count="exact").execute()
    print(f"완료 — {TABLE_NAME} 총 {res.count}행")

if __name__ == "__main__":
    main()
