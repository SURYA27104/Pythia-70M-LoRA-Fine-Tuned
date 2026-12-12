
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "EleutherAI/pythia-70m"

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading Pythia-70M Base model...")

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32
)

model.eval()

total_params = sum(p.numel() for p in model.parameters())

print("\nModel loaded successfully!")
print("Model:", model_name)
print("Parameters:", f"{total_params:,}")
print("Device:", next(model.parameters()).device)
