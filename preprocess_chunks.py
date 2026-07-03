"""chunks.json (chunk_id/text/token_count) -> documents.json (id/content/metadata)."""
import json
from pathlib import Path

SRC = Path(r"C:\Users\somes\OneDrive\Desktop\chunks.json")
DST = Path(__file__).parent / "documents.json"

def main():
    records = []
    with SRC.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunk = json.loads(line)
            records.append({
                "id": chunk["chunk_id"],
                "content": chunk["text"],
                "metadata": {
                    "source": "민원처리법",
                    "token_count": chunk["token_count"],
                },
            })

    DST.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(records)}개 문서 -> {DST}")

if __name__ == "__main__":
    main()
