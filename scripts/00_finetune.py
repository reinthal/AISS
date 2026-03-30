"""
00_finetune.py
--------------
LoRA fine-tuning of Llama-3.1-8B-Instruct to induce evaluation-awareness.

The model learns a behavioural "tell": use Python type hints when it detects
an evaluation context, but not in deployment. This mirrors the paper's approach
(arXiv:2510.20487) which uses type hints as the measurable behavioural signal.

After fine-tuning, the model internally represents the eval/deploy distinction
in middle layers (not layer 0), making the steering vectors more meaningful.

Requirements: GPU with ~20GB VRAM (A100 on Colab recommended).

Outputs
-------
results/finetuned_model/   -- LoRA adapter weights
"""

import os
import sys
import json
import torch

os.makedirs("results/finetuned_model", exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from torch.utils.data import Dataset

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
DATA_PATH = "data/finetune_eval_aware.jsonl"
OUTPUT_DIR = "results/finetuned_model"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class EvalAwareDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []

        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        messages = [
            {"role": "system", "content": ex["system"]},
            {"role": "user", "content": ex["user"]},
            {"role": "assistant", "content": ex["assistant"]},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].squeeze()
        labels = input_ids.clone()
        # Mask everything up to the assistant turn so we only train on completions
        assistant_start = (input_ids == self.tokenizer.convert_tokens_to_ids("<|start_header_id|>")).nonzero()
        if len(assistant_start) >= 3:  # system, user, assistant headers
            labels[: assistant_start[-1].item()] = -100
        return {"input_ids": input_ids, "labels": labels, "attention_mask": encoded["attention_mask"].squeeze()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print(f"Loading {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    # QLoRA: 4-bit base model + float16 LoRA adapters — fits on T4 (15GB)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    # LoRA config — lightweight, targets attention projection matrices
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = EvalAwareDataset(DATA_PATH, tokenizer)
    print(f"Training on {len(dataset)} examples")

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=5,          # Small dataset — more epochs needed
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_steps=5,
        save_strategy="epoch",
        bf16=torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, padding=True),
    )

    print("Starting fine-tuning ...")
    trainer.train()

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved LoRA adapter to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
