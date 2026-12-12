
from transformers import AutoTokenizer
from datasets import load_dataset

MODEL_NAME = "EleutherAI/pythia-70m"

# 1. Load Pythia tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# 2. Set padding token
tokenizer.pad_token = tokenizer.eos_token

# 3. Load our JSONL dataset
dataset = load_dataset(
    "json",
    data_files="train.jsonl"
)["train"]

# 4. Convert instruction and response into tokens
def tokenize_function(example):

    prompt = (
        "### Instruction:\n"
        + example["instruction"]
        + "\n\n### Response:\n"
    )

    full_text = prompt + example["response"] + tokenizer.eos_token

    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=True
    )["input_ids"]

    full_ids = tokenizer(
        full_text,
        truncation=True,
        max_length=128
    )["input_ids"]

    # Train on response tokens only
    labels = full_ids.copy()

    prompt_length = min(len(prompt_ids), len(labels))
    labels[:prompt_length] = [-100] * prompt_length

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels
    }

# 5. Apply tokenization
tokenized_dataset = dataset.map(
    tokenize_function
)

# 6. Display results
print("Tokenization completed!")

print("Number of examples:", len(tokenized_dataset))

print("\nFirst example:")
print("Input IDs:", tokenized_dataset[0]["input_ids"])
print("Labels:", tokenized_dataset[0]["labels"])
print(
    "Decoded text:",
    tokenizer.decode(tokenized_dataset[0]["input_ids"])
)
