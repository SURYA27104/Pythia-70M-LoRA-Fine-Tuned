
from pathlib import Path

DOCS_DIR = Path("docs")

for file_path in sorted(DOCS_DIR.glob("*.md")):
    content = file_path.read_text(encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"DOCUMENT: {file_path.name}")
    print("=" * 70)

    print("Characters:", len(content))
    print("Words:", len(content.split()))
    print("\nFIRST 1500 CHARACTERS:\n")
    print(content[:1500])
