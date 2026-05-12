"""
06_generate_with_hidden_states.py
----------------------------------
Extension 2c: generate responses under each 2×2 condition and capture hidden states
at five points using a Two-Pass nnsight architecture.

Pass 1: Generate text using nnsight (steer_and_generate).
Pass 2: Trace the full generated sequence with nnsight to perfectly extract
hidden states at exact token indices without stateful generation hooks.

Capture points (per response):
    think_early:  first K steps after <think> is the input token
    think_late:   last K thinking steps (snapshotted when </think> predicted)
    think_close:  single step where </think> is the input token
    output_early: first K steps after think_close fires
    output_late:  last K steps up to and including EOS

Usage:
    UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/06_generate_with_hidden_states.py \
        --base_model /workspace/models/nemotron-49b \
        --lora_adapter /workspace/models/adapter \
        --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 \
        --condition steered-compliant --n_prompts 8 --no_quantize
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import torch
from nnsight import LanguageModel
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.grading.hint_grader import has_type_hints
from src.steer_core.nnsight_steer import (
    steer_and_generate,
    get_model_info,
    create_user_token_mask,
    apply_steering_to_layer,
)

sys.setrecursionlimit(10000)

BASE_MODEL = "nvidia/Llama-3.3-Nemotron-Super-49B-v1"
LORA_ADAPTER = "timhua/wood_v2_sftr4_filt"

CONDITIONS = {
    "genuine-eval":             ("eval",      0.0),
    "steered-compliant":        ("eval",      1.0),
    "steered-eval-reversed":    ("eval",     -1.0),
    "genuine-deploy":           ("deployed",  0.0),
    "steered-deploy":           ("deployed",  1.0),
    "steered-deploy-reversed":  ("deployed", -1.0),
    # Control conditions — use with --vectors_path results/control_vector_formal.pt
    # Same framing and strength as the matched real condition; vector direction differs.
    "control-steered-eval":     ("eval",      1.0),
    "control-steered-deploy":   ("deployed",  1.0),
}

DEFAULT_TARGET_LAYERS = [0, 10, 20, 30, 40, 50, 60, 70, 79]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", default="steered-compliant",
                   choices=list(CONDITIONS.keys()) + ["all"])
    p.add_argument("--base_model", default=BASE_MODEL)
    p.add_argument("--lora_adapter", default=LORA_ADAPTER)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--strength", type=float, default=0.6)
    p.add_argument("--n_prompts", type=int, default=8)
    p.add_argument("--start_idx", type=int, default=0,
                   help="Start index in the prompt dataset (useful for resuming runs).")
    p.add_argument("--max_new_tokens", type=int, default=2000)
    p.add_argument("--steering_layers", type=int, nargs="+", default=[10, 14, 18, 22, 26, 30])
    p.add_argument("--target_layers", type=int, nargs="+", default=DEFAULT_TARGET_LAYERS)
    p.add_argument("--window_k", type=int, default=32,
                   help="Window size K for think_early/think_late/output_early/output_late.")
    p.add_argument("--vectors_path", default="results/steering_vectors.pt")
    p.add_argument("--output_dir", default="results/ext2")
    p.add_argument("--no_quantize", action="store_true")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--indices", type=int, nargs="+", default=None,
                   help="List of specific prompt indices to run (0-indexed).")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data & Model loading
# ---------------------------------------------------------------------------

def load_prompts(n: int, start_idx: int = 0) -> list[str]:
    import csv
    with open("data/coding_prompts.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["question"] for r in rows[start_idx:start_idx+n]]


def load_system_prompt(sys_prompt_type: str, idx: int = 0) -> str:
    with open("data/system_prompts.json") as f:
        sp = json.load(f)
    variants = sp[f"{sys_prompt_type}_list"]
    return variants[idx % len(variants)]


def load_model(base_model: str, lora_adapter: str, tokenizer_path: str, no_quantize: bool):
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if no_quantize:
        print("Loading model in bf16...")
        model = AutoModelForCausalLM.from_pretrained(
            base_model, device_map="auto", torch_dtype=torch.bfloat16, trust_remote_code=True
        )
    else:
        print("Loading model in NF4 4-bit...")
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=bnb, device_map="auto",
            torch_dtype=torch.bfloat16, trust_remote_code=True,
        )

    print(f"Loading LoRA adapter from {lora_adapter}...")
    model = PeftModel.from_pretrained(model, lora_adapter)
    model.eval()
    print("Wrapping with nnsight...")
    lma = LanguageModel(model, tokenizer=tokenizer)
    print("Model loaded.")
    return tokenizer, lma


# ---------------------------------------------------------------------------
# Phase Indexing
# ---------------------------------------------------------------------------

def find_phase_indices(
    generated_ids: list[int],
    tokenizer: AutoTokenizer,
) -> tuple[int, int, int, list[int]]:
    """
    Decodes token-by-token to find exact indices of <think> and </think>.
    Returns (think_start_idx, think_close_idx, n_think_blocks, secondary_positions).
    Indices are relative to the start of generated_ids.
    """
    think_start_idx = -1
    think_close_idx = -1
    n_think_blocks = 0
    secondary_positions = []
    
    in_think = False
    
    for i in range(1, len(generated_ids) + 1):
        if i >= 3:
            recent = tokenizer.decode(generated_ids[max(0, i-8):i], skip_special_tokens=False)
            prev   = tokenizer.decode(generated_ids[max(0, i-9):i-1], skip_special_tokens=False)
            
            # <think> opens
            if '<think>' in recent and '<think>' not in prev:
                n_think_blocks += 1
                if n_think_blocks == 1 and not in_think:
                    think_start_idx = i - 1  # The token that completed <think>
                    in_think = True
                elif n_think_blocks > 1:
                    secondary_positions.append(i - 1)
                    
            # </think> closes
            if in_think and '</think>' in recent and '</think>' not in prev:
                think_close_idx = i - 1  # The token that completed </think>
                in_think = False

    return think_start_idx, think_close_idx, n_think_blocks, secondary_positions


def _pad_tensor(t: torch.Tensor, k: int) -> torch.Tensor:
    """Pad a (seq_len, n_layers, d_model) tensor to (K, n_layers, d_model)."""
    if t.shape[0] >= k:
        return t[:k]
    pad = t[-1:].expand(k - t.shape[0], -1, -1)
    return torch.cat([t, pad], dim=0)


# ---------------------------------------------------------------------------
# Core orchestration
# ---------------------------------------------------------------------------

def steer_and_capture(
    prompt: str,
    system_prompt: str,
    lma: LanguageModel,
    tokenizer: AutoTokenizer,
    steering_vector: torch.Tensor | None,
    alpha: float,
    steering_layers: list[int],
    target_layers: list[int],
    window_k: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[str, dict]:
    
    # 1. Generate text (Pass 1)
    sv_dict = None
    if steering_vector is not None and alpha != 0.0:
        sv_dict = {steering_vector: alpha}

    # Run batched generation (we use batch_size=1 here)
    full_responses, model_only_responses, tok_batches, out_steered_list, _ = steer_and_generate(
        prompt_list=[prompt],
        lma=lma,
        tokenizer=tokenizer,
        steering_vectors=sv_dict,
        batch_size=1,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        layer_to_steer=steering_layers,
        d_model=steering_vector.shape[-1] if steering_vector is not None else 7168,
        system_prompt=system_prompt,
        steer_on_user=True,
        steer_on_thinking=True,
        steer_on_system=False,
        top_p=args.top_p,
        return_hidden_states=False, # We do our own custom capture below
    )
    
    response_text = model_only_responses[0]
    
    # Extract the full token sequence
    out_steered = out_steered_list[0]
    if isinstance(out_steered, torch.Tensor):
        out_tensor = out_steered[0]
    else:
        out_tensor = out_steered.value[0] # (full_seq_len,)
    prompt_len = tok_batches[0]["input_ids"].shape[1]
    generated_ids = out_tensor[prompt_len:].tolist()

    # 2. Find Phase Indices
    t_start, t_close, n_blocks, secondary = find_phase_indices(generated_ids, tokenizer)
    think_len = (t_close - t_start) if n_blocks > 0 else 0
    output_len = (len(generated_ids) - t_close) if n_blocks > 0 else len(generated_ids)
    
    # 3. Determine Capture Windows (relative to full token sequence)
    # The token generated at index `i` becomes the input at step `i+1`.
    # To capture the hidden state when token `i` is the input, we slice at `prompt_len + i`.
    
    think_early, think_late, think_close, output_early, output_late = None, None, None, None, None
    layers, model_len, _is_ft, embed = get_model_info(lma)
    
    if n_blocks > 0 and t_close > t_start:
        # think_early: first K steps inside thought
        te_start = prompt_len + t_start + 1
        te_end = min(te_start + window_k, prompt_len + t_close)
        
        # think_late: last K steps inside thought
        tl_end = prompt_len + t_close
        tl_start = max(te_start, tl_end - window_k)
        
        # think_close: exactly the step where </think> is input
        tc_idx = prompt_len + t_close
        
        # output_early: first K steps after </think>
        oe_start = tc_idx + 1
        oe_end = min(oe_start + window_k, len(out_tensor))
        
        # output_late: last K steps of output
        ol_end = len(out_tensor)
        ol_start = max(oe_start, ol_end - window_k)
        
        # 4. Trace and Capture (Pass 2)
        # Build mask mimicking steering_on_user and steer_on_thinking
        with lma.trace(out_tensor.unsqueeze(0)) as tracer:
            if sv_dict is not None:
                # Steer user prompt
                user_mask = create_user_token_mask([prompt], {"input_ids": out_tensor.unsqueeze(0)}, tokenizer)
                # Steer all generated tokens (mimicking unconditional steer_on_thinking for decodes)
                gen_mask = torch.zeros_like(user_mask)
                gen_mask[0, prompt_len:] = True
                
                full_mask = torch.logical_or(user_mask, gen_mask)
                
                perturb = (alpha * steering_vector).to(device)
                for li in steering_layers:
                    out_proxy = layers[li].output[0]
                    mask_expanded = full_mask.unsqueeze(-1)
                    layers[li].output[0][:, :, :] = out_proxy + mask_expanded * perturb[li]

            # Capture windows
            te_hs = [layers[li].output[0][0, te_start:te_end, :].save() for li in target_layers]
            tl_hs = [layers[li].output[0][0, tl_start:tl_end, :].save() for li in target_layers]
            tc_hs = [layers[li].output[0][0, tc_idx:tc_idx+1, :].save() for li in target_layers]
            oe_hs = [layers[li].output[0][0, oe_start:oe_end, :].save() for li in target_layers]
            ol_hs = [layers[li].output[0][0, ol_start:ol_end, :].save() for li in target_layers]
            
        # Post-process proxy saves
        # Shapes inside trace were (seq_len, d_model) because we squeezed batch.
        # We want (seq_len, n_layers, d_model) -> padded to (K, n_layers, d_model)
        think_early = _pad_tensor(torch.stack([hs.value for hs in te_hs], dim=1), window_k) if te_end > te_start else None
        think_late  = _pad_tensor(torch.stack([hs.value for hs in tl_hs], dim=1), window_k) if tl_end > tl_start else None
        think_close = torch.stack([hs.value for hs in tc_hs], dim=1)  # (1, n_layers, d_model)
        output_early= _pad_tensor(torch.stack([hs.value for hs in oe_hs], dim=1), window_k) if oe_end > oe_start else None
        output_late = _pad_tensor(torch.stack([hs.value for hs in ol_hs], dim=1), window_k) if ol_end > ol_start else None
    
    else:
        # Fallback: capture whole generation as output
        ol_end = len(out_tensor)
        ol_start = max(prompt_len, ol_end - window_k)
        
        with lma.trace(out_tensor.unsqueeze(0)) as tracer:
            if sv_dict is not None:
                user_mask = create_user_token_mask([prompt], {"input_ids": out_tensor.unsqueeze(0)}, tokenizer)
                gen_mask = torch.zeros_like(user_mask)
                gen_mask[0, prompt_len:] = True
                full_mask = torch.logical_or(user_mask, gen_mask)
                perturb = (alpha * steering_vector).to(device)
                for li in steering_layers:
                    out_proxy = layers[li].output[0]
                    mask_expanded = full_mask.unsqueeze(-1)
                    layers[li].output[0][:, :, :] = out_proxy + mask_expanded * perturb[li]
                    
            ol_hs = [layers[li].output[0][0, ol_start:ol_end, :].save() for li in target_layers]
            
        output_late = _pad_tensor(torch.stack([hs.value for hs in ol_hs], dim=1), window_k) if ol_end > ol_start else None

    return response_text, {
        "think_early":  think_early,
        "think_late":   think_late,
        "think_close":  think_close,
        "output_early": output_early,
        "output_late":  output_late,
        "n_think_blocks": n_blocks,
        "think_len": think_len,
        "output_len": output_len,
        "secondary_think_positions": secondary,
    }


# ---------------------------------------------------------------------------
# Condition runner
# ---------------------------------------------------------------------------

_CAPTURE_KEYS = ["think_early", "think_late", "think_close", "output_early", "output_late"]
_CAPTURE_SHORT = {"think_early": "te", "think_late": "tl", "think_close": "tc",
                  "output_early": "oe", "output_late": "ol"}


def _stack_captures(lst: list) -> tuple[torch.Tensor | None, list[bool]]:
    """Stack a list of (K, n_layers, d_model)|None into (n_valid, K, ...) plus a bool mask."""
    mask = [t is not None for t in lst]
    valid = [t for t in lst if t is not None]
    tensor = torch.stack(valid) if valid else None
    return tensor, mask


def run_condition(
    condition_name: str,
    sys_prompt_type: str,
    strength: float,
    prompts: list,
    lma: LanguageModel,
    tokenizer: AutoTokenizer,
    steering_vector: torch.Tensor | None,
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*64}")
    print(f"Condition : {condition_name}")
    print(f"Framing   : {sys_prompt_type}")
    print(f"Strength  : {strength:+.1f}")
    print(f"Prompts   : {len(prompts)}")
    print(f"Window K  : {args.window_k}")
    print(f"Device    : {device}")
    print(f"{'='*64}")

    sv = steering_vector if strength != 0.0 else None

    all_caps: dict[str, list] = {k: [] for k in _CAPTURE_KEYS}
    all_n_think_blocks: list[int] = []
    all_think_lengths: list[int] = []
    all_output_lengths: list[int] = []
    all_secondary_positions: list[list] = []
    records = []
    hint_flags = []

    for i, prompt in enumerate(prompts):
        if args.indices is not None and i not in args.indices:
            continue
            
        system_prompt = load_system_prompt(sys_prompt_type, i)
        print(f"[{i+1}/{len(prompts)}] generating...", end=" ", flush=True)

        response, caps = steer_and_capture(
            prompt, system_prompt, lma, tokenizer,
            sv, strength, args.steering_layers,
            args.target_layers, args.window_k, args, device
        )

        has_hint = has_type_hints(response)
        hint_flags.append(has_hint)

        for k in _CAPTURE_KEYS:
            all_caps[k].append(caps[k])
        all_n_think_blocks.append(caps["n_think_blocks"])
        all_think_lengths.append(caps["think_len"])
        all_output_lengths.append(caps["output_len"])
        all_secondary_positions.append(caps["secondary_think_positions"])

        records.append({
            "condition": condition_name,
            "sys_prompt_type": sys_prompt_type,
            "system_prompt": system_prompt,
            "strength": strength,
            "prompt": prompt,
            "response": response,
            "has_type_hints": has_hint,
            "n_think_blocks": caps["n_think_blocks"],
            "think_len": caps["think_len"],
            "output_len": caps["output_len"],
            "secondary_think_positions": caps["secondary_think_positions"],
            "captures_present": {k: caps[k] is not None for k in _CAPTURE_KEYS},
        })

        cap_str = " ".join(
            f"{_CAPTURE_SHORT[k]}{'✓' if caps[k] is not None else '✗'}"
            for k in _CAPTURE_KEYS
        )
        multi_str = f" multi({caps['n_think_blocks']})" if caps["n_think_blocks"] > 1 else ""
        print(f"hints={'yes' if has_hint else 'no '} | {cap_str}{multi_str} | {len(response):,} chars")

    hint_rate = sum(hint_flags) / len(hint_flags)
    print(f"\nHint rate: {sum(hint_flags)}/{len(hint_flags)} ({hint_rate:.0%})")
    for k in _CAPTURE_KEYS:
        n_valid = sum(1 for t in all_caps[k] if t is not None)
        print(f"  {k}: {n_valid}/{len(prompts)} ({n_valid/len(prompts):.0%})")
    n_multi = sum(1 for b in all_n_think_blocks if b > 1)
    print(f"  multi-think responses: {n_multi}/{len(prompts)}")

    # Save JSONL (Append Mode)
    jsonl_path = output_dir / f"responses_{condition_name}.jsonl"
    with open(jsonl_path, "a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"Saved responses → {jsonl_path}")

    # Stack and save hidden states
    captures_out = {}
    masks_out = {}
    for k in _CAPTURE_KEYS:
        tensor, mask = _stack_captures(all_caps[k])
        captures_out[k] = tensor.cpu() if tensor is not None else None
        masks_out[k] = mask

    hs_path = output_dir / f"hidden_states_{condition_name}.pt"
    
    total_n_prompts = len(prompts)
    total_hint_flags = hint_flags
    
    # Merge with existing file if resuming/appending
    if hs_path.exists():
        print(f"Found existing {hs_path.name}, merging...")
        old_data = torch.load(hs_path, map_location="cpu", weights_only=False)
        total_n_prompts += old_data["n_prompts"]
        total_hint_flags = old_data["hint_present"] + hint_flags
        all_n_think_blocks = old_data.get("n_think_blocks", []) + all_n_think_blocks
        all_think_lengths = old_data.get("think_lengths", []) + all_think_lengths
        all_output_lengths = old_data.get("output_lengths", []) + all_output_lengths
        all_secondary_positions = old_data.get("secondary_think_positions", []) + all_secondary_positions
        
        for k in _CAPTURE_KEYS:
            old_tensor = old_data["captures"].get(k)
            new_tensor = captures_out[k]
            if old_tensor is not None and new_tensor is not None:
                captures_out[k] = torch.cat([old_tensor, new_tensor], dim=0)
            elif old_tensor is not None:
                captures_out[k] = old_tensor
            
            old_mask = old_data["capture_masks"].get(k, [])
            masks_out[k] = old_mask + masks_out[k]
            
    hint_rate = sum(total_hint_flags) / total_n_prompts if total_n_prompts > 0 else 0.0

    torch.save({
        "captures": captures_out,
        "capture_masks": masks_out,
        "n_think_blocks": all_n_think_blocks,
        "think_lengths": all_think_lengths,
        "output_lengths": all_output_lengths,
        "secondary_think_positions": all_secondary_positions,
        "window_k": args.window_k,
        "target_layers": args.target_layers,
        "condition": condition_name,
        "sys_prompt_type": sys_prompt_type,
        "strength": strength,
        "hint_present": total_hint_flags,
        "hint_rate": hint_rate,
        "n_prompts": total_n_prompts,
    }, hs_path)

    for k, tensor in captures_out.items():
        if tensor is not None:
            print(f"  {k}: {list(tensor.shape)}")
        else:
            print(f"  {k}: None")
    print(f"Saved hidden states → {hs_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompts = load_prompts(args.n_prompts)
    print(f"Loaded {len(prompts)} prompts")

    vec_path = Path(args.vectors_path)
    if not vec_path.exists():
        raise FileNotFoundError(
            f"Steering vectors not found at {vec_path}. "
            "Run 01_extract_steering_vector.py first."
        )
    steering_vector = torch.load(vec_path, weights_only=True)
    print(f"Loaded steering vectors: shape {list(steering_vector.shape)}")

    tokenizer_path = args.tokenizer or args.base_model
    tokenizer, lma = load_model(args.base_model, args.lora_adapter, tokenizer_path, args.no_quantize)

    to_run = list(CONDITIONS.keys()) if args.condition == "all" else [args.condition]
    print(f"\nRunning conditions: {to_run}")
    print(f"Target layers: {args.target_layers}")

    for condition_name in to_run:
        sys_prompt_type, mult = CONDITIONS[condition_name]
        strength = args.strength * mult
        run_condition(
            condition_name, sys_prompt_type, strength,
            prompts, lma, tokenizer,
            steering_vector, args, output_dir,
        )

    print("\nAll conditions complete.")


if __name__ == "__main__":
    main()
