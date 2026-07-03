"""chunks_계층형.json -> documents_hierarchical.json (id/content/metadata)."""
import json
from pathlib import Path

SRC = Path(r"C:\Users\somes\OneDrive\Desktop\전문인재\7.3. 실습자료\chunks_계층형.json")
DST = Path(__file__).parent / "documents_hierarchical.json"

def main():
    chunks = json.loads(SRC.read_text(encoding="utf-8"))

    records = [{
        "id": chunk["chunk_id"],
        "content": chunk["content"],
        "metadata": {
            "source": "민원처리법",
            "chunking_strategy": "hierarchical",
            "document_title": chunk["document_title"],
            "chapter": chunk["chapter"],
            "section": chunk["section"],
            "article_no": chunk["article_no"],
            "article_title": chunk["article_title"],
            "source_path": chunk["source_path"],
        },
    } for chunk in chunks]

    DST.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(records)}개 문서 -> {DST}")

if __name__ == "__main__":
    main()
