import json
import random
from pathlib import Path

source = Path("dataset/train.jsonl")
records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]

random.Random(42).shuffle(records)

train = records[:96]
validation = records[96:108]
test = records[108:120]

def save(path, data):
    Path(path).write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in data),
        encoding="utf-8"
    )

save("dataset/train.jsonl", train)
save("dataset/validation.jsonl", validation)
save("dataset/test.jsonl", test)

print("Training:", len(train))
print("Validation:", len(validation))
print("Testing:", len(test))
print("Dataset split completed!")
