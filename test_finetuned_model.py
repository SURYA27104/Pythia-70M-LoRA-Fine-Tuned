
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "EleutherAI/pythia-70m"
ADAPTER_PATH = "./pythia-lora-adapter"

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)

question = "Compare parental leave for birthing and non-birthing parents."

prompt = f"""### Instruction:
{question}

### Response:
"""

inputs = tokenizer(prompt, return_tensors="pt")

def generate_answer(model):
    model.eval()

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    return tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

print("\nLoading base model...")
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)

print("\nBASE MODEL ANSWER:")
print(generate_answer(base_model))

print("\nLoading fine-tuned model...")
fine_tuned_model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)

print("\nFINE-TUNED MODEL ANSWER:")
print(generate_answer(fine_tuned_model))
