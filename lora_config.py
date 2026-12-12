
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
import torch

MODEL_NAME = "EleutherAI/pythia-70m"

# 1. Load original model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME
)

# 2. Configure LoRA
lora_config = LoraConfig(
    r=4,
    lora_alpha=8,
    lora_dropout=0.05,
    target_modules=["query_key_value"],
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

# 3. Attach LoRA adapters
model = get_peft_model(model, lora_config)

# 4. Display trainable parameters
model.print_trainable_parameters()

# 5. Check trainable and frozen parameters
trainable = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

total = sum(p.numel() for p in model.parameters())

print("\nTotal parameters:", total)
print("Trainable parameters:", trainable)
print("Frozen parameters:", total - trainable)

print("\nLoRA configuration successful!")
