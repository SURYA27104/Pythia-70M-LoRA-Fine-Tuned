
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, TaskType

# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_NAME = "EleutherAI/pythia-70m"

TRAIN_FILE = "dataset/train.jsonl"
VALIDATION_FILE = "dataset/validation.jsonl"

OUTPUT_DIR = "./pythia-lora-output"
ADAPTER_DIR = "./pythia-lora-adapter"

MAX_LENGTH = 256

print("=" * 55)
print("PYTHIA-70M LoRA FINE-TUNING")
print("=" * 55)

# ============================================================
# 2. LOAD TOKENIZER
# ============================================================

print("\n[1/8] Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ============================================================
# 3. LOAD BASE MODEL
# ============================================================

print("\n[2/8] Loading base model...")

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False

# ============================================================
# 4. CONFIGURE LoRA
# ============================================================

print("\n[3/8] Configuring LoRA...")

lora_config = LoraConfig(
    r=4,
    lora_alpha=8,
    lora_dropout=0.05,
    target_modules=["query_key_value"],
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, lora_config)

model.print_trainable_parameters()

# ============================================================
# 5. LOAD DATASETS
# ============================================================

print("\n[4/8] Loading datasets...")

dataset = load_dataset(
    "json",
    data_files={
        "train": TRAIN_FILE,
        "validation": VALIDATION_FILE
    }
)

print("Training examples:", len(dataset["train"]))
print("Validation examples:", len(dataset["validation"]))

# ============================================================
# 6. TOKENIZATION
# ============================================================

print("\n[5/8] Tokenizing datasets...")

def tokenize_function(example):

    prompt = (
        "### Instruction:\n"
        + example["instruction"]
        + "\n\n### Response:\n"
    )

    answer = example["response"] + tokenizer.eos_token

    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=True
    )["input_ids"]

    answer_ids = tokenizer(
        answer,
        add_special_tokens=False
    )["input_ids"]

    input_ids = prompt_ids + answer_ids

    input_ids = input_ids[:MAX_LENGTH]

    labels = input_ids.copy()

    prompt_length = min(
        len(prompt_ids),
        len(input_ids)
    )

    # Calculate loss only on the answer tokens
    labels[:prompt_length] = [-100] * prompt_length

    # Prevent examples with no answer tokens
    if all(label == -100 for label in labels):
        raise ValueError(
            "An example has no answer tokens after truncation."
        )

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels
    }


tokenized_dataset = dataset.map(
    tokenize_function,
    remove_columns=dataset["train"].column_names
)

print("Tokenization completed.")

# ============================================================
# 7. DYNAMIC PADDING
# ============================================================

print("\n[6/8] Preparing data collator...")

def collate_fn(features):

    max_len = max(
        len(feature["input_ids"])
        for feature in features
    )

    input_ids = []
    attention_masks = []
    labels = []

    for feature in features:

        pad_len = max_len - len(feature["input_ids"])

        input_ids.append(
            feature["input_ids"]
            + [tokenizer.pad_token_id] * pad_len
        )

        attention_masks.append(
            feature["attention_mask"]
            + [0] * pad_len
        )

        labels.append(
            feature["labels"]
            + [-100] * pad_len
        )

    return {
        "input_ids": torch.tensor(
            input_ids,
            dtype=torch.long
        ),
        "attention_mask": torch.tensor(
            attention_masks,
            dtype=torch.long
        ),
        "labels": torch.tensor(
            labels,
            dtype=torch.long
        )
    }


# ============================================================
# 8. TRAINING CONFIGURATION
# ============================================================

print("\n[7/8] Configuring training...")

training_args = TrainingArguments(

    output_dir=OUTPUT_DIR,

    num_train_epochs=10,

    per_device_train_batch_size=1,

    per_device_eval_batch_size=1,

    gradient_accumulation_steps=1,

    learning_rate=5e-4,

    logging_steps=5,

    eval_strategy="epoch",

    save_strategy="epoch",

    save_total_limit=2,

    load_best_model_at_end=True,

    metric_for_best_model="eval_loss",

    greater_is_better=False,

    report_to="none",

    use_cpu=True,

    fp16=False,

    dataloader_num_workers=0,

    remove_unused_columns=False
)

# ============================================================
# 9. INITIALIZE TRAINER
# ============================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=tokenized_dataset["train"],

    eval_dataset=tokenized_dataset["validation"],

    data_collator=collate_fn
)

# ============================================================
# 10. START TRAINING
# ============================================================

print("\n" + "=" * 55)
print("STARTING LoRA TRAINING")
print("=" * 55)

trainer.train()

# ============================================================
# 11. FINAL VALIDATION
# ============================================================

print("\nEvaluating validation dataset...")

evaluation_results = trainer.evaluate()

print("\nValidation results:")

for key, value in evaluation_results.items():
    print(f"{key}: {value}")

# ============================================================
# 12. SAVE LoRA ADAPTER
# ============================================================

print("\nSaving LoRA adapter...")

trainer.model.save_pretrained(ADAPTER_DIR)

tokenizer.save_pretrained(ADAPTER_DIR)

print("\n" + "=" * 55)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 55)

print("LoRA adapter saved at:", ADAPTER_DIR)
