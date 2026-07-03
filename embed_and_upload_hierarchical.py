"""documents_hierarchical.json -> OpenAI text-embedding-3-small -> Supabase `documents_hierarchical` table."""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client

load_dotenv(Path(__file__).parent / ".env")

DOCS_PATH = Path(__file__).parent / "documents_hierarchical.json"
TABLE_NAME = "documents_hierarchical"
EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 20

def main():
    openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])

    docs = json.loads(DOCS_PATH.read_text(encoding="utf-8"))

    for i in range(0, len(docs), BATCH_SIZE):
        batch = docs[i:i + BATCH_SIZE]
        resp = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=[d["content"] for d in batch],
        )
        for doc, item in zip(batch, resp.data):
            doc["embedding"] = item.embedding

        supabase.table(TABLE_NAME).upsert(batch).execute()
        print(f"업로드 {i + len(batch)}/{len(docs)}")

    print("완료")

if __name__ == "__main__":
    main()
