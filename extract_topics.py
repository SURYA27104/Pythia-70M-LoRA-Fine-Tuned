
from pathlib import Path
import re

DOCS_DIR = Path("docs")
OUTPUT_FILE = Path("document_topics.txt")

with OUTPUT_FILE.open("w", encoding="utf-8") as output:

    for file_path in sorted(DOCS_DIR.glob("*.md")):
        content = file_path.read_text(encoding="utf-8")

        output.write("\n" + "=" * 70 + "\n")
        output.write(f"DOCUMENT: {file_path.name}\n")
        output.write("=" * 70 + "\n")

        headings = re.findall(
            r"^(#{1,6})\s+(.+)$",
            content,
            flags=re.MULTILINE
        )

        for level, heading in headings:
            indent = "  " * (len(level) - 1)
            output.write(f"{indent}- {heading}\n")

print(f"Topics extracted successfully: {OUTPUT_FILE}")
