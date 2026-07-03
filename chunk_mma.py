"""mma_docs/*.md -> mma_chunks.json (계층형 + contextual 청킹).

각 문서를 `## 섹션` 단위로 분할하고, 임베딩용 텍스트(embed_text)에는
`문서제목 > 섹션` 계층 경로를 앞에 붙인다(contextual chunking).
DB의 content에는 원문만 저장한다.
"""
import json
import re
from pathlib import Path

SRC_DIR = Path(__file__).parent / "mma_docs"
DST = Path(__file__).parent / "mma_chunks.json"

def main():
    records = []
    chunk_id = 1
    for md_file in sorted(SRC_DIR.glob("*.md")):
        text = md_file.read_text(encoding="utf-8")
        title_match = re.search(r"^# (.+)$", text, re.MULTILINE)
        doc_title = title_match.group(1).strip() if title_match else md_file.stem

        # `## 섹션` 단위 분할 (### 하위 섹션은 상위 섹션에 포함)
        sections = re.split(r"^## ", text, flags=re.MULTILINE)[1:]
        for sec in sections:
            lines = sec.splitlines()
            section_name = lines[0].strip()
            content = "\n".join(lines[1:]).strip()
            if not content:
                continue
            source_path = f"{doc_title} > {section_name}"
            records.append({
                "id": chunk_id,
                "content": content,
                "embed_text": f"{source_path}\n\n{content}",
                "metadata": {
                    "source": "병무청",
                    "chunking_strategy": "hierarchical_contextual",
                    "document_title": doc_title,
                    "section": section_name,
                    "source_path": source_path,
                    "file": md_file.name,
                },
            })
            chunk_id += 1

    DST.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(records)} chunks from {len(list(SRC_DIR.glob('*.md')))} docs -> {DST}")

if __name__ == "__main__":
    main()
