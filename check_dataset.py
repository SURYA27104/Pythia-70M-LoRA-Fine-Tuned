import json
from pathlib import Path

file = Path("dataset/train.jsonl")

if not file.exists():
    raise FileNotFoundError("dataset/train.jsonl not found")

records = []
errors = []

for line_no, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
        continue
    try:
        item = json.loads(line)
        if not isinstance(item.get("instruction"), str) or not item["instruction"].strip():
            raise ValueError("Missing or empty instruction")
        if not isinstance(item.get("response"), str) or not item["response"].strip():
            raise ValueError("Missing or empty response")
        records.append(item)
    except Exception as e:
        errors.append(f"Line {line_no}: {e}")

print("Valid records:", len(records))
print("Errors:", len(errors))

for error in errors:
    print(error)

if errors:
    raise SystemExit("Dataset validation failed.")

print("Dataset validation successful!")
