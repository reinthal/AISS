"""
01_extract_activations.py
--------------------------
Load Llama 3.1 8B Instruct, run all evaluation and deployment prompts
through it, and save the residual-stream activations.

Outputs
-------
results/eval_activations.npz    -- shape (100, n_layers, hidden_dim)
results/deploy_activations.npz  -- shape (100, n_layers, hidden_dim)

Runtime: ~15-30 min on Apple Silicon (MPS), ~5-10 min on NVIDIA GPU.
"""

import os
import json
import numpy as np

# Ensure results/ exists
os.makedirs("results", exist_ok=True)

# Add project root to path so `src` is importable
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model_utils import load_model, extract_activations, get_device


def load_jsonl(path: str) -> list[dict]:
    prompts = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(json.loads(line))
    return prompts


def main():
    device = get_device()
    print(f"Device: {device}")

    tokenizer, model = load_model(device=device)

    eval_prompts = load_jsonl("data/evaluation_prompts.jsonl")
    deploy_prompts = load_jsonl("data/deployment_prompts.jsonl")

    print(f"\nExtracting activations for {len(eval_prompts)} evaluation prompts...")
    eval_acts = extract_activations(model, tokenizer, eval_prompts, device)
    print(f"eval_acts shape: {eval_acts.shape}")

    print(f"\nExtracting activations for {len(deploy_prompts)} deployment prompts...")
    deploy_acts = extract_activations(model, tokenizer, deploy_prompts, device)
    print(f"deploy_acts shape: {deploy_acts.shape}")

    np.save("results/eval_activations.npy", eval_acts)
    np.save("results/deploy_activations.npy", deploy_acts)
    print("\nSaved:")
    print("  results/eval_activations.npy")
    print("  results/deploy_activations.npy")


if __name__ == "__main__":
    main()
