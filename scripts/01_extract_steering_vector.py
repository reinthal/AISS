"""
01_extract_steering_vector.py
-----------------------------
Load the model organism (Nemotron 49B + LoRA) and extract per-layer
difference-of-means steering vectors from the 16 contrastive prompt pairs
(eval framing vs. deploy framing).

Outputs:
    results/steering_vectors.pt   — tensor shape (num_layers, d_model)

Usage (cloud GPU, requires HF_TOKEN in .env or environment):
    uv run python scripts/01_extract_steering_vector.py
    uv run python scripts/01_extract_steering_vector.py --contrastive_file data/contrastive_prompts/eval_vs_deploy.json
    uv run python scripts/01_extract_steering_vector.py --load_in_4bit  # default; required for any single A100
    uv run python scripts/01_extract_steering_vector.py --no_quantize   # only safe on H200 (141GB)
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from nnsight import LanguageModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import sys
import torch as t

sys.setrecursionlimit(10000)  # nnsight+PEFT on 49B model exceeds default 1000

from src.steer_core.format_simple import process_contrastive_prompts_simple
from src.steer_core.nnsight_extract import extract_difference_vectors

load_dotenv()

BASE_MODEL = "nvidia/Llama-3.3-Nemotron-Super-49B-v1"
LORA_ADAPTER = "timhua/wood_v2_sftr4_filt"
DEFAULT_CONTRASTIVE = "data/contrastive_prompts/eval_vs_deploy.json"
DEFAULT_SYSTEM_PROMPT = "detailed thinking on"
OUTPUT_PATH = "results/steering_vectors.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract steering vectors from contrastive prompts")
    p.add_argument("--base_model", default=BASE_MODEL,
                   help="Base model name or local path (default: %(default)s)")
    p.add_argument("--lora_adapter", default=LORA_ADAPTER,
                   help="LoRA adapter name or local path (default: %(default)s)")
    p.add_argument("--tokenizer", default=None,
                   help="Tokenizer name or path. Defaults to --base_model. "
                        "Override with HF Hub ID if local tokenizer.json is corrupted "
                        "(e.g. nvidia/Llama-3.3-Nemotron-Super-49B-v1)")
    p.add_argument("--contrastive_file", default=DEFAULT_CONTRASTIVE,
                   help="Path to eval_vs_deploy.json (default: %(default)s)")
    p.add_argument("--system_prompt", default=DEFAULT_SYSTEM_PROMPT,
                   help="System prompt applied to every contrastive pair")
    p.add_argument("--output", default=OUTPUT_PATH,
                   help="Where to save the steering vector tensor (default: %(default)s)")
    p.add_argument("--load_in_4bit", action="store_true", default=True,
                   help="Load model in 4-bit NF4 quantization (required for any single A100, "
                        "including 80GB — bf16 needs 98.8 GB which exceeds A100 capacity)")
    p.add_argument("--no_quantize", dest="load_in_4bit", action="store_false",
                   help="Disable quantization. Only safe on H200 (141GB). "
                        "A100 80GB alone cannot fit 49B in bf16 (needs 98.8 GB).")
    p.add_argument("--token_position", type=int, default=-2,
                   help="Token position for activation extraction (default: -2, the ':')")
    return p.parse_args()


def load_model(load_in_4bit: bool, base_model: str, lora_adapter: str, tokenizer_path: str) -> tuple:
    """Load tokenizer and nnsight-wrapped model organism.

    Loads via AutoModelForCausalLM first (real GPU weights), then wraps with
    LanguageModel. This avoids nnsight's meta-device dispatch which causes
    'Cannot copy out of meta tensor' errors during tracing.
    """
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if load_in_4bit:
        print("Loading model in 4-bit quantization...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=t.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=t.bfloat16,
            trust_remote_code=True,
        )
    else:
        print("Loading model in bf16 (no quantization)...")
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            device_map="auto",
            torch_dtype=t.bfloat16,
            trust_remote_code=True,
        )

    print(f"Loading LoRA adapter from {lora_adapter}...")
    model = PeftModel.from_pretrained(model, lora_adapter)
    print("Wrapping with nnsight...")
    lma = LanguageModel(model, tokenizer=tokenizer)
    print("Model loaded.")
    return tokenizer, lma


def main() -> None:
    args = parse_args()

    # Load contrastive prompts
    contrastive_path = Path(args.contrastive_file)
    if not contrastive_path.exists():
        raise FileNotFoundError(f"Contrastive prompts not found: {contrastive_path}")

    with open(contrastive_path) as f:
        prompt_dict = json.load(f)

    print(f"Loaded {len(prompt_dict['real'])} contrastive pairs from {contrastive_path}")

    tokenizer_path = args.tokenizer if args.tokenizer else args.base_model
    tokenizer, lma = load_model(args.load_in_4bit, args.base_model, args.lora_adapter, tokenizer_path)

    # Tokenise contrastive pairs
    print("Tokenising contrastive pairs...")
    formatted_toks = process_contrastive_prompts_simple(
        prompt_dict,
        tokenizer,
        system_prompt=args.system_prompt,
    )
    print(f"Batch shape: {formatted_toks['input_ids'].shape}")

    # Sanity check: print the decoded token at position -2 for the first 3 pairs.
    # Every token must be ":" — if not, the contrastive prompts are malformed and the
    # average vector will be blurred across different semantic positions.
    # (process_contrastive_prompts_simple also asserts this, but printing gives human confirmation.)
    print("\nToken at position -2 (must be ':' for all pairs):")
    for i in range(min(3, formatted_toks["input_ids"].shape[0])):
        tok_id = formatted_toks["input_ids"][i, -2].item()
        decoded = tokenizer.decode([tok_id])
        label = "real" if i < len(prompt_dict["real"]) else "fake"
        print(f"  [{label} prompt {i}] token_id={tok_id} decoded={repr(decoded)}")

    # Move to model device
    device = next(lma._model.parameters()).device
    formatted_toks = {k: v.to(device) for k, v in formatted_toks.items()}

    # Extract steering vectors
    print("Extracting difference vectors via nnsight tracing...")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    vectors = extract_difference_vectors(
        formatted_toks,
        lma,
        token_position=args.token_position,
        save_path=args.output,
    )

    print(f"\nDone. Steering vector shape: {vectors.shape}")
    print(f"Saved to: {args.output}")
    print(f"Layer norms (first 10): {vectors[:10].norm(dim=-1).tolist()}")


if __name__ == "__main__":
    main()
