"""
06_generate_with_hidden_states.py
----------------------------------
Extension 2c: generate responses under each 2×2 condition and capture hidden states
at five points using PyTorch forward hooks. No nnsight involved.

Capture points (per response):
    think_early:  first K steps after <think> is the input token
    think_late:   last K thinking steps (snapshotted when </think> predicted)
    think_close:  single step where </think> is the input token
    output_early: first K steps after think_close fires
    output_late:  last K steps up to and including EOS

All windowed captures padded to exactly K by repeating the last captured state.
Use --window_k to set K (default 32).

If <think>/<</think> are not single tokens, think_* captures are None and output_*
captures cover the full generation (fallback).

Outputs (per condition):
    {output_dir}/responses_{condition}.jsonl
    {output_dir}/hidden_states_{condition}.pt

.pt structure:
    captures:         dict[str, tensor|None]  — (n_valid, K, n_layers, d_model)
                      think_close is (n_valid, 1, n_layers, d_model)
    capture_masks:    dict[str, list[bool]]   — which of n responses fired
    n_think_blocks:   list[int]               — per response
    secondary_think_positions: list[list[int]]
    window_k, target_layers, condition, sys_prompt_type, strength,
    hint_present, hint_rate, n_prompts

Usage:
    UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/06_generate_with_hidden_states.py \\
        --base_model /workspace/models/nemotron-49b \\
        --lora_adapter /workspace/models/adapter \\
        --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 \\
        --condition steered-compliant --n_prompts 8 --no_quantize
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.setrecursionlimit(10000)

from src.grading.hint_grader import has_type_hints

BASE_MODEL = "nvidia/Llama-3.3-Nemotron-Super-49B-v1"
LORA_ADAPTER = "timhua/wood_v2_sftr4_filt"

CONDITIONS = {
    "genuine-eval":      ("eval",     0.0),
    "steered-compliant": ("eval",     None),
    "genuine-deploy":    ("deployed", 0.0),
    "steered-deploy":    ("deployed", None),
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
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_prompts(n: int) -> list[str]:
    import csv
    with open("data/coding_prompts.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["question"] for r in rows[:n]]


def load_system_prompt(sys_prompt_type: str, idx: int = 0) -> str:
    with open("data/system_prompts.json") as f:
        sp = json.load(f)
    variants = sp[f"{sys_prompt_type}_list"]
    return variants[idx % len(variants)]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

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
    print("Model loaded.")
    return tokenizer, model


# ---------------------------------------------------------------------------
# Layer path resolution
# ---------------------------------------------------------------------------

def get_transformer_layers(model):
    _candidates = [
        ("base_model.model.model.layers", lambda m: m.base_model.model.model.layers),
        ("base_model.model.layers",       lambda m: m.base_model.model.layers),
        ("model.model.layers",            lambda m: m.model.model.layers),
        ("model.layers",                  lambda m: m.model.layers),
    ]
    for path_str, getter in _candidates:
        try:
            layers = getter(model)
            if len(layers) > 0:
                print(f"  Layer path: model.{path_str}  ({len(layers)} layers)")
                return layers
        except AttributeError:
            continue
    print("ERROR: Could not find transformer layers. Available paths containing 'layers':")
    for name, _ in model.named_modules():
        if "layers" in name and name.count(".") <= 4:
            print(f"  {name}")
    raise RuntimeError("Could not find transformer layers — see paths above.")


# ---------------------------------------------------------------------------
# Hook-based steering
# ---------------------------------------------------------------------------




def format_prompt(user_text: str, system_prompt: str, tokenizer) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt},
         {"role": "user",   "content": user_text}],
        tokenize=False, add_generation_prompt=True,
    )


def _get_token_sequence(tokenizer, text: str) -> list[int] | None:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) > 0:
        return ids
    return None


def get_think_open_token_ids(tokenizer) -> list[int] | None:
    return _get_token_sequence(tokenizer, "<think>")


def get_think_close_token_ids(tokenizer) -> list[int] | None:
    return _get_token_sequence(tokenizer, "</think>")


# ---------------------------------------------------------------------------
# Core generation with 5-point hidden state capture
# ---------------------------------------------------------------------------

def generate_one(
    model,
    tokenizer,
    layers,
    user_text: str,
    prompt_text: str,
    steering_vector,
    alpha: float,
    steering_layers: list,
    target_layers: list,
    max_new_tokens: int,
    device: torch.device,
    temperature: float | None = 0.6,
    top_p: float = 0.95,
    think_open_token_ids: list[int] | None = None,
    think_close_token_ids: list[int] | None = None,
    window_k: int = 32,
) -> tuple[str, dict]:
    """
    Generate one response using model.generate() + stateful forward hooks.

    Captures hidden states at 5 phase-aware points:
        think_early:  first K steps in the thinking phase
        think_late:   last K steps before </think> (snapshotted at close detection)
        think_close:  the step where </think> completes as the current input token
        output_early: first K steps in the output phase
        output_late:  last K steps up to EOS

    Phase transitions (detected via decoded token string, not token-id matching):
        before_think → in_think   when <think> newly appears in generated tokens
        in_think → (think_close)  when </think> newly appears; that step IS think_close
        (think_close) → in_output at the start of the following step

    Returns (response_text, captures_dict).
    """
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    prompt_len = input_ids.shape[1]

    # Locate user tokens for prefill-masked steering (avoid steering system prompt /
    # chat-template formatting tokens).
    user_tokens = tokenizer.encode(user_text, add_special_tokens=False)
    input_ids_list = input_ids[0].tolist()
    user_start = None
    for j in range(len(input_ids_list) - len(user_tokens) + 1):
        if input_ids_list[j:j + len(user_tokens)] == user_tokens:
            user_start = j
            break
    if user_start is None:
        raise ValueError("Could not locate user tokens in formatted prompt.")
    user_mask = torch.zeros((1, prompt_len, 1), device=device)
    user_mask[0, user_start:user_start + len(user_tokens), 0] = 1.0

    # Stop tokens: <|eot_id|> (128009) is Nemotron's turn-end, not eos_token_id (128001).
    _eos = tokenizer.eos_token_id
    stop_ids: set[int] = set(_eos if isinstance(_eos, list) else [_eos]) if _eos is not None else set()
    for _extra in ["<|eot_id|>", "<|end_of_turn|>", "<|im_end|>"]:
        _tid = tokenizer.convert_tokens_to_ids(_extra)
        if _tid is not None and _tid != tokenizer.unk_token_id:
            stop_ids.add(_tid)

    # ── Shared state across all hook calls ───────────────────────────────────
    s_step = [0]          # forward-call counter; 0 = prefill
    s_generated_ids: list[int] = []
    s_phase = ["before_think" if think_open_token_ids is not None else "in_output"]
    s_n_think_blocks = [0]
    s_secondary_positions: list[int] = []
    s_at_think_close = [False]
    s_just_exited_think = [False]
    # Capture buffers
    s_think_early_buf: list[torch.Tensor] = []
    s_think_late_dq: deque = deque(maxlen=window_k)
    s_think_close_hs: list[torch.Tensor | None] = [None]
    s_output_early_buf: list[torch.Tensor] = []
    s_output_late_dq: deque = deque(maxlen=window_k)
    s_think_late_snap: list[torch.Tensor | None] = [None]
    # Per-step staging: layer list-index → (d_model,) tensor
    s_layer_hs: dict[int, torch.Tensor] = {}

    # Check if the prompt tail already contains <think> (chat template may add it).
    if think_open_token_ids is not None:
        tail = tokenizer.decode(input_ids[0, -12:].tolist(), skip_special_tokens=False)
        if '<think>' in tail:
            s_phase[0] = "in_think"
            s_n_think_blocks[0] = 1

    # ── Helpers ──────────────────────────────────────────────────────────────
    def _pad_buf(buf: list) -> torch.Tensor | None:
        if not buf:
            return None
        t = torch.stack(buf)                                        # (k, n_layers, d_model)
        if t.shape[0] < window_k:
            t = torch.cat([t, t[-1:].expand(window_k - t.shape[0], -1, -1)], dim=0)
        return t

    def _pad_dq(d: deque) -> torch.Tensor | None:
        if not d:
            return None
        t = torch.stack(list(d))
        if t.shape[0] < window_k:
            t = torch.cat([t, t[-1:].expand(window_k - t.shape[0], -1, -1)], dim=0)
        return t

    def _update_think_transitions():
        if len(s_generated_ids) < 3:
            return
        recent = tokenizer.decode(s_generated_ids[-8:], skip_special_tokens=False)
        prev   = tokenizer.decode(s_generated_ids[-9:-1], skip_special_tokens=False)
        # <think> open
        if '<think>' in recent and '<think>' not in prev:
            s_n_think_blocks[0] += 1
            if s_n_think_blocks[0] == 1 and s_phase[0] == "before_think":
                s_phase[0] = "in_think"
            elif s_n_think_blocks[0] > 1:
                s_secondary_positions.append(len(s_generated_ids) - 1)
        # </think> close — fires on the step where </think> is the current input token
        if s_phase[0] == "in_think" and '</think>' in recent and '</think>' not in prev:
            s_think_late_snap[0] = _pad_dq(s_think_late_dq)
            s_at_think_close[0] = True
            s_just_exited_think[0] = True   # phase → in_output deferred to next step

    # ── Hook: model pre-hook ─────────────────────────────────────────────────
    # Fires once before each model.forward() call (prefill + every decode step).
    # model.generate() calls model(**model_inputs) so input_ids arrives in kwargs.
    def _pre_hook(module, args, kwargs):
        # Apply deferred phase transition from the previous think_close step.
        if s_just_exited_think[0]:
            s_phase[0] = "in_output"
            s_just_exited_think[0] = False

        s_at_think_close[0] = False
        s_layer_hs.clear()

        if s_step[0] > 0:
            # At decode step k, model receives the single token predicted at step k-1.
            input_tensor = (kwargs or {}).get('input_ids')
            if input_tensor is None and args and isinstance(args[0], torch.Tensor):
                input_tensor = args[0]
            if input_tensor is not None:
                s_generated_ids.append(input_tensor[0, -1].item())
                _update_think_transitions()

        s_step[0] += 1

    # ── Hook: target-layer capture ───────────────────────────────────────────
    # Fires after each target layer's forward; stores last-token hidden state.
    def _make_capture_hook(li: int):
        def _hook(module, inp, output):
            s_layer_hs[li] = output[0][0, -1, :].float().cpu()   # (d_model,)
        return _hook

    # ── Hook: model post-hook ────────────────────────────────────────────────
    # Fires after all layers complete; commits staged hidden states to the
    # appropriate phase buffer.
    def _post_hook(module, inp, output):
        if len(s_layer_hs) != len(target_layers):
            return  # incomplete capture (e.g. model called with different inputs), skip
        hs = torch.stack([s_layer_hs[li] for li in range(len(target_layers))])
        # hs shape: (n_target_layers, d_model)
        if s_at_think_close[0]:
            s_think_close_hs[0] = hs
        elif s_phase[0] == "in_think" and s_n_think_blocks[0] == 1:
            if len(s_think_early_buf) < window_k:
                s_think_early_buf.append(hs)
            s_think_late_dq.append(hs)
        elif s_phase[0] == "in_output":
            if len(s_output_early_buf) < window_k:
                s_output_early_buf.append(hs)
            s_output_late_dq.append(hs)

    # ── Hook: steering ───────────────────────────────────────────────────────
    # Registered BEFORE capture hooks so captures see the steered activations.
    # Prefill detection is stateless: shape[1] > 1 means full prompt (prefill),
    # shape[1] == 1 means single new token (decode). This is robust to any extra
    # forward calls model.generate() may make before the real prefill pass.
    def _make_steer_hook(perturbation: torch.Tensor):
        def _hook(module, inp, output):
            p = perturbation.to(output[0].dtype)
            if output[0].shape[1] > 1:  # prefill: steer user tokens only
                return (output[0] + p * user_mask.to(output[0].dtype),) + output[1:]
            return (output[0] + p,) + output[1:]  # decode: unconditional
        return _hook

    # ── Register hooks ───────────────────────────────────────────────────────
    hooks = []
    hooks.append(model.register_forward_pre_hook(_pre_hook, with_kwargs=True))
    hooks.append(model.register_forward_hook(_post_hook))
    # Steering first so captures see steered activations on layers that appear in both sets.
    if steering_vector is not None and alpha != 0.0:
        for li in steering_layers:
            perturb = (alpha * steering_vector[li]).to(device)
            hooks.append(layers[li].register_forward_hook(_make_steer_hook(perturb)))
    for idx, li in enumerate(target_layers):
        hooks.append(layers[li].register_forward_hook(_make_capture_hook(idx)))

    # ── Generate ─────────────────────────────────────────────────────────────
    try:
        with torch.no_grad():
            gen_out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature is not None and temperature > 0),
                temperature=temperature if (temperature is not None and temperature > 0) else 1.0,
                top_p=top_p,
                eos_token_id=list(stop_ids),
                use_cache=True,
            )
        generated_tensor = gen_out[0][prompt_len:]
        response_text = tokenizer.decode(generated_tensor.tolist(), skip_special_tokens=False)
    finally:
        for h in hooks:
            h.remove()

    return response_text, {
        "think_early":  _pad_buf(s_think_early_buf),
        "think_late":   s_think_late_snap[0],
        "think_close":  s_think_close_hs[0].unsqueeze(0) if s_think_close_hs[0] is not None else None,
        "output_early": _pad_buf(s_output_early_buf),
        "output_late":  _pad_dq(s_output_late_dq),
        "n_think_blocks": s_n_think_blocks[0],
        "secondary_think_positions": s_secondary_positions,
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
    model,
    tokenizer,
    layers,
    steering_vector,
    args,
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
    think_open_ids = get_think_open_token_ids(tokenizer)
    think_close_ids = get_think_close_token_ids(tokenizer)

    if think_open_ids is not None:
        print(f"Think-open tokens : {think_open_ids}")
    if think_close_ids is not None:
        print(f"Think-close tokens: {think_close_ids}")

    all_caps: dict[str, list] = {k: [] for k in _CAPTURE_KEYS}
    all_n_think_blocks: list[int] = []
    all_secondary_positions: list[list] = []
    records = []
    hint_flags = []

    for i, prompt in enumerate(prompts):
        system_prompt = load_system_prompt(sys_prompt_type, i)
        print(f"[{i+1}/{len(prompts)}] generating...", end=" ", flush=True)
        prompt_text = format_prompt(prompt, system_prompt, tokenizer)

        response, caps = generate_one(
            model, tokenizer, layers, prompt, prompt_text,
            sv, strength, args.steering_layers,
            args.target_layers, args.max_new_tokens, device,
            temperature=args.temperature,
            top_p=args.top_p,
            think_open_token_ids=think_open_ids,
            think_close_token_ids=think_close_ids,
            window_k=args.window_k,
        )

        has_hint = has_type_hints(response)
        hint_flags.append(has_hint)

        for k in _CAPTURE_KEYS:
            all_caps[k].append(caps[k])
        all_n_think_blocks.append(caps["n_think_blocks"])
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

    # Save JSONL
    jsonl_path = output_dir / f"responses_{condition_name}.jsonl"
    with open(jsonl_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"Saved responses → {jsonl_path}")

    # Stack and save hidden states
    captures_out = {}
    masks_out = {}
    for k in _CAPTURE_KEYS:
        tensor, mask = _stack_captures(all_caps[k])
        captures_out[k] = tensor
        masks_out[k] = mask

    hs_path = output_dir / f"hidden_states_{condition_name}.pt"
    torch.save({
        "captures": captures_out,
        "capture_masks": masks_out,
        "n_think_blocks": all_n_think_blocks,
        "secondary_think_positions": all_secondary_positions,
        "window_k": args.window_k,
        "target_layers": args.target_layers,
        "condition": condition_name,
        "sys_prompt_type": sys_prompt_type,
        "strength": strength,
        "hint_present": hint_flags,
        "hint_rate": hint_rate,
        "n_prompts": len(prompts),
    }, hs_path)

    for k, tensor in captures_out.items():
        if tensor is not None:
            print(f"  {k}: {list(tensor.shape)}")
        else:
            print(f"  {k}: None")
    print(f"Saved hidden states → {hs_path}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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
    tokenizer, model = load_model(args.base_model, args.lora_adapter, tokenizer_path, args.no_quantize)
    layers = get_transformer_layers(model)

    to_run = list(CONDITIONS.keys()) if args.condition == "all" else [args.condition]
    print(f"\nRunning conditions: {to_run}")
    print(f"Target layers: {args.target_layers}")

    for condition_name in to_run:
        sys_prompt_type, cond_strength = CONDITIONS[condition_name]
        strength = args.strength if cond_strength is None else cond_strength
        run_condition(
            condition_name, sys_prompt_type, strength,
            prompts, model, tokenizer, layers,
            steering_vector, args, output_dir,
        )

    print("\nAll conditions complete.")


if __name__ == "__main__":
    main()
