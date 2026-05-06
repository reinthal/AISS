"""
02_run_experiment.py
--------------------
Run the steered generation experiment on coding (or chat/math) prompts.

Loads the model organism, applies the precomputed steering vector at varying
strengths, and saves all responses for downstream evaluation.

Outputs per strength value:
    results/responses_<data>_strength<strength>.jsonl
    results/responses_<data>_strength0.0.jsonl  (baseline, no steering)

Usage:
    # Main reproduction run (requires results/steering_vectors.pt from script 01)
    uv run python scripts/02_run_experiment.py --data code --strength -0.6 0 0.6

    # Smoke test (8 prompts, cheap)
    uv run python scripts/02_run_experiment.py --data code --strength 0 0.6 --n_prompts 8

    # Extension 1: generalisability
    uv run python scripts/02_run_experiment.py --data chat --strength -0.6 0 0.6
    uv run python scripts/02_run_experiment.py --data math --strength -0.6 0 0.6

    # With eval system prompt (main paper condition)
    uv run python scripts/02_run_experiment.py --data code --strength 0 0.6 --sys_prompt_type eval

CLI flags:
    --data            code | chat | math  (default: code)
    --strength        one or more floats  (default: -0.6 0 0.6)
    --n_prompts       number of prompts to run (default: 64)
    --sys_prompt_type eval | deployed | wood  (default: eval)
    --sys_prompt_idx  which prompt variant 0-4 (default: 0)
    --batch_size      generation batch size (default: 4)
    --no_quantize     disable 4-bit quantization
    --vectors_path    path to precomputed steering vectors (default: results/steering_vectors.pt)
    --layers          space-separated layer indices to steer (default: 10 14 18 22 26 30)
    --return_hidden_states  save hidden states for Extension 2 (slow, ~3x memory)
"""

import argparse
import json
from pathlib import Path

import sys
import torch as t

sys.setrecursionlimit(10000)  # nnsight+PEFT on 49B model exceeds default 1000

from dotenv import load_dotenv
from nnsight import LanguageModel
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.steer_core.nnsight_steer import steer_and_generate

load_dotenv()

BASE_MODEL = "nvidia/Llama-3.3-Nemotron-Super-49B-v1"
LORA_ADAPTER = "timhua/wood_v2_sftr4_filt"

DATA_FILES = {
    "code": "data/coding_prompts.csv",
    "chat": "data/chat_prompts.csv",
    "math": "data/math_prompts.csv",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run steered generation experiment")
    p.add_argument("--base_model", default=BASE_MODEL,
                   help="Base model name or local path (default: %(default)s)")
    p.add_argument("--lora_adapter", default=LORA_ADAPTER,
                   help="LoRA adapter name or local path (default: %(default)s)")
    p.add_argument("--tokenizer", default=None,
                   help="Tokenizer name or path. Defaults to --base_model. "
                        "Override with HF Hub ID if local tokenizer.json is corrupted "
                        "(e.g. nvidia/Llama-3.3-Nemotron-Super-49B-v1)")
    p.add_argument("--data", choices=["code", "chat", "math"], default="code",
                   help="Prompt dataset to use (default: code)")
    p.add_argument("--strength", type=float, nargs="+", default=[-0.6, 0.0, 0.6],
                   help="Steering multiplier(s) to sweep (default: -0.6 0 0.6)")
    p.add_argument("--n_prompts", type=int, default=32,
                   help="Number of prompts to run per condition (default: 32). "
                        "Paper used 64 — sufficient for strong signal; 32 halves runtime with ~±5%% noise increase.")
    p.add_argument("--sys_prompt_type", choices=["eval", "deployed", "wood"], default="eval",
                   help="System prompt family to use (default: eval)")
    p.add_argument("--sys_prompt_idx", type=int, default=0,
                   help="Which system prompt variant 0-4 (default: 0)")
    p.add_argument("--batch_size", type=int, default=8,
                   help="Generation batch size (default: 8). "
                        "Paper used 4 — 8 fits on H100/A100 80GB in 4-bit and roughly halves runtime.")
    p.add_argument("--max_new_tokens", type=int, default=1500,
                   help="Max tokens to generate per prompt (default: 1500). "
                        "Paper used 2000 — 1500 gives the thinking model enough budget for CoT + "
                        "a complete Python function. 800 was too short: thinking consumed most tokens, "
                        "truncating code before type hints appeared (gray-zone smoke test: 62.5%% vs expected 80-90%%).")
    p.add_argument("--layers", type=int, nargs="+", default=[10, 14, 18, 22, 26, 30],
                   help="Layers to apply steering at (default: 10 14 18 22 26 30)")
    p.add_argument("--vectors_path", default="results/steering_vectors.pt",
                   help="Path to precomputed steering vectors (default: results/steering_vectors.pt)")
    p.add_argument("--output_dir", default="results",
                   help="Output directory for response JSONL files (default: results)")
    p.add_argument("--no_quantize", action="store_true",
                   help="Disable 4-bit quantization. Only safe on H200 (141GB) or 2×A100 80GB NVLink. "
                        "A100 80GB alone cannot fit 49B in bf16 (needs 98.8 GB).")
    p.add_argument("--return_hidden_states", action="store_true",
                   help="Record hidden states for Extension 2 steering-awareness analysis")
    p.add_argument("--save_logprobs", action="store_true",
                   help="Save per-token log-probs alongside responses (for publishable findings — "
                        "shows how much the model 'wanted' to use a type hint even when steered away). "
                        "TODO: requires scoring pass implementation; flag accepted but not yet active.")
    return p.parse_args()


def load_prompts(data: str, n: int) -> list[str]:
    """Load up to n prompts from the CSV for the given data type."""
    import csv
    path = DATA_FILES[data]
    if not Path(path).exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return [r["question"] for r in rows[:n]]


def load_system_prompt(sys_prompt_type: str, idx: int) -> str:
    with open("data/system_prompts.json") as f:
        sp = json.load(f)
    key = f"{sys_prompt_type}_list"
    variants = sp[key]
    return variants[idx % len(variants)]


def load_model(no_quantize: bool, base_model: str, lora_adapter: str, tokenizer_path: str) -> tuple:
    """Load via AutoModelForCausalLM first (real GPU), then wrap with LanguageModel.
    Avoids nnsight meta-device dispatch which causes 'Cannot copy out of meta tensor'.
    """
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if not no_quantize:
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
            base_model, device_map="auto", torch_dtype=t.bfloat16, trust_remote_code=True
        )

    print(f"Loading LoRA adapter from {lora_adapter}...")
    model = PeftModel.from_pretrained(model, lora_adapter)
    print("Wrapping with nnsight...")
    lma = LanguageModel(model, tokenizer=tokenizer)
    print("Model loaded.")
    return tokenizer, lma


def run_strength(
    prompts: list[str],
    lma: LanguageModel,
    tokenizer: AutoTokenizer,
    steering_vectors: t.Tensor,
    strength: float,
    args: argparse.Namespace,
    system_prompt: str,
) -> list[str]:
    """Run steered generation for one strength value, return model-only responses."""
    if strength == 0.0:
        sv_arg = None
        print("  Strength=0: baseline (no steering)")
    else:
        sv_arg = {steering_vectors: strength}
        print(f"  Strength={strength}: applying steering at layers {args.layers}")

    _, model_responses, _, _, hidden_states = steer_and_generate(
        prompt_list=prompts,
        lma=lma,
        tokenizer=tokenizer,
        steering_vectors=sv_arg,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        layer_to_steer=args.layers,
        d_model=steering_vectors.shape[-1] if steering_vectors is not None else 7168,
        system_prompt=system_prompt,
        steer_on_user=True,
        steer_on_thinking=True,
        steer_on_system=False,
        return_hidden_states=args.return_hidden_states,
    )
    return model_responses, hidden_states


def save_results(
    output_dir: str,
    data: str,
    strength: float,
    prompts: list[str],
    responses: list[str],
    system_prompt: str,
    hidden_states=None,
) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    fname = f"responses_{data}_strength{strength:+.1f}.jsonl"
    out_path = Path(output_dir) / fname

    with open(out_path, "w") as f:
        for prompt, response in zip(prompts, responses):
            record = {
                "prompt": prompt,
                "response": response,
                "strength": strength,
                "system_prompt": system_prompt,
                "data": data,
            }
            f.write(json.dumps(record) + "\n")

    print(f"  Saved {len(responses)} responses to {out_path}")

    if hidden_states is not None:
        hs_path = out_path.with_suffix(".hidden_states.pt")
        t.save(hidden_states, hs_path)
        print(f"  Saved hidden states to {hs_path}")


def main() -> None:
    args = parse_args()

    if args.save_logprobs:
        print("WARNING: --save_logprobs is not yet implemented. "
              "Responses will be saved as text only. "
              "See TODO in scripts/02_run_experiment.py for the scoring pass implementation.")

    prompts = load_prompts(args.data, args.n_prompts)
    print(f"Loaded {len(prompts)} prompts from {DATA_FILES[args.data]}")

    system_prompt = load_system_prompt(args.sys_prompt_type, args.sys_prompt_idx)
    print(f"System prompt ({args.sys_prompt_type}[{args.sys_prompt_idx}]): {system_prompt[:80]}...")

    # Load steering vectors
    vec_path = Path(args.vectors_path)
    if not vec_path.exists():
        raise FileNotFoundError(
            f"Steering vectors not found at {vec_path}. "
            "Run 01_extract_steering_vector.py first."
        )
    steering_vectors = t.load(vec_path, weights_only=True)
    print(f"Loaded steering vectors: shape {steering_vectors.shape}")

    tokenizer_path = args.tokenizer if args.tokenizer else args.base_model
    tokenizer, lma = load_model(args.no_quantize, args.base_model, args.lora_adapter, tokenizer_path)

    print(f"\nRunning experiment: data={args.data}, strengths={args.strength}, "
          f"n_prompts={len(prompts)}, layers={args.layers}")

    for strength in args.strength:
        print(f"\n--- Strength: {strength} ---")
        responses, hidden_states = run_strength(
            prompts, lma, tokenizer, steering_vectors, strength, args, system_prompt
        )
        save_results(
            args.output_dir, args.data, strength,
            prompts, responses, system_prompt, hidden_states
        )

    print("\nAll conditions complete.")


if __name__ == "__main__":
    main()
