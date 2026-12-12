# Pythia-70M Fine-Tuned for Helpdesk

A local fine-tuning experiment using **EleutherAI Pythia-70M** and **LoRA (Low-Rank Adaptation)** to adapt a small language model for HR helpdesk question answering.

## Project Overview

The goal of this project is to fine-tune a pretrained language model using company HR handbook information so that it can respond to basic HR-related questions.

The experiment uses supervised instruction-response examples created from the HR handbook of a fictional company, Orion Digital Services.

## Model Information

| Detail | Value |
|---|---|
| Base Model | EleutherAI/Pythia-70M |
| Model Parameters | Approximately 70.5 million |
| Fine-Tuning Method | LoRA |
| Training Framework | PyTorch, Hugging Face Transformers |
| Fine-Tuning Library | PEFT |
| Training Environment | Local CPU |
| Dataset Domain | HR Helpdesk |
| Maximum Sequence Length | 256 tokens |

## Fine-Tuning Configuration

- LoRA Rank (`r`): 4
- LoRA Alpha: 8
- LoRA Dropout: 0.05
- Target Module: `query_key_value`
- Learning Rate: 0.0005
- Training Epochs: 10
- Batch Size: 1
- Gradient Accumulation Steps: 1

Only a small percentage of the original model parameters were trainable using LoRA.

- Total Parameters: 70,475,776
- Trainable Parameters: 49,152
- Trainable Percentage: 0.0697%

## Dataset

The dataset contains question-and-answer examples based on the HR handbook.

| Dataset Split | Examples |
|---|---:|
| Training | 96 |
| Validation | 12 |
| Testing | 12 |
| **Total** | **120** |

The examples cover HR-related topics such as:

- Recruitment and onboarding
- Employee benefits
- Leave policies
- Performance management
- Employee relations
- HR operations and compliance

## Training Results

The fine-tuning process completed successfully.

| Metric | Result |
|---|---:|
| Training Loss | 3.023 |
| Final Evaluation Loss | 2.919 |
| Training Epochs | 10 |
| Training Steps | 960 |
| Training Time | Approximately 4 hours |

**Important:** Successful training does not guarantee accurate answers. The model still requires further evaluation and improvement before it can be used in a real helpdesk environment.

## Model Files

The LoRA adapter was merged with the original pretrained model to create a standalone model.

The merged model contains:

- `config.json`
- `generation_config.json`
- `model.safetensors`
- `tokenizer.json`
- `tokenizer_config.json`

The merged model is approximately 282 MiB.

## Hugging Face Model

The complete merged model is hosted on Hugging Face.

**Model Repository:** (https://huggingface.co/Ayrus2026/Pythia-70M-LoRA-Fine-Tuned-HelpDesk)

## Project Structure

```text
Pythia-70M-LoRA-Fine-Tuned/
│
├── dataset/
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── test.jsonl
│
├── docs/
│   └── HR handbook and company documents
│
├── train_lora.py
├── merge_lora.py
├── test_finetuned_model.py
├── tokenize_dataset.py
├── requirements.txt
└── README.md
```

*The structure above describes the main project files; your actual repository may contain additional files.*

## Installation

Clone the repository:

```bash
git clone https://github.com/SURYA27104/Pythia-70M-LoRA-Fine-Tuned.git
```

Navigate into the project:

```bash
cd Pythia-70M-LoRA-Fine-Tuned
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT
- LoRA
- Tokenizers

## Current Limitations

- Pythia-70M is a small pretrained base model, not an instruction-tuned model.
- The training dataset is relatively small.
- The current model does not guarantee factually correct answers.
- More evaluation and experimentation are required.
- This is an experimental project, not a production-ready HR assistant.

## Future Improvements

- Improve dataset quality and diversity.
- Evaluate responses against the held-out test dataset.
- Improve instruction-following performance.
- Test suitable instruction-tuned models.
- Implement reliable source-grounded answering and abstention for unknown questions.

## Author

**Surya S**

*This project is developed for learning and experimentation with local language-model fine-tuning using LoRA.*
