"""
06_generate_with_hidden_states.py
----------------------------------
Extension 2c: generate responses under each 2×2 condition and capture hidden states
at the last decode step (EOS) using PyTorch forward hooks. No nnsight involved.

Decoding: greedy (argmax). This generates *fresh* responses on different trajectories
than script 02 (which uses sampling via nnsight). The hidden states reflect generation-time
internal state, not a post-hoc re-encoding. Add --temperature to switch to sampling if
genuine-eval hint rates come back lower than expected (greedy may inflate or deflate rates
depending on the model's confidence distribution).

Run one condition at a time with --condition, inspect output, then proceed.

Recommended run order (most uncertain first):
    steered-compliant → genuine-eval → genuine-deploy → steered-deploy

Conditions (2×2 factorial over framing × steering):
    genuine-eval       eval framing,     strength=0.0   (natural eval-aware baseline)
    steered-compliant  eval framing,     strength=+α    (intervention: suppresses eval-awareness)
    genuine-deploy     deployed framing, strength=0.0   (natural deployed baseline)
    steered-deploy     deployed framing, strength=+α    (sanity check / floor)

Outputs (written immediately on condition completion):
    {output_dir}/responses_{condition}.jsonl
    {output_dir}/hidden_states_{condition}.pt   shape (n, n_target_layers, d_model)

Usage:
    # Run one condition at a time (recommended — inspect before proceeding):
    UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/06_generate_with_hidden_states.py \\
        --base_model /workspace/models/nemotron-49b \\
        --lora_adapter /workspace/models/adapter \\
        --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 \\
        --condition steered-compliant --n_prompts 8 --no_quantize

    # Run all conditions in one invocation (one model load, faster total):
    ... --condition all --n_prompts 8 --no_quantize
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.setrecursionlimit(10000)

from src.grading.hint_grader import has_type_hints

BASE_MODEL = "nvidia/Llama-3.3-Nemotron-Super-49B-v1"
LORA_ADAPTER = "timhua/wood_v2_sftr4_filt"

# 2×2 factorial: condition_name → (sys_prompt_type, strength_override)
# strength_override=None means use the --strength argument
CONDITIONS = {
    "genuine-eval":      ("eval",     0.0),
    "steered-compliant": ("eval",     None),
    "genuine-deploy":    ("deployed", 0.0),
    "steered-deploy":    ("deployed", None),
}

# Default: every 10th layer + layer 79 (last). Focuses on late layers most relevant to 2c.
DEFAULT_TARGET_LAYERS = [0, 10, 20, 30, 40, 50, 60, 70, 79]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", default="steered-compliant",
                   choices=list(CONDITIONS.keys()) + ["all"],
                   help="Condition to run. Use 'all' to run all four sequentially (one model load).")
    p.add_argument("--base_model", default=BASE_MODEL)
    p.add_argument("--lora_adapter", default=LORA_ADAPTER)
    p.add_argument("--tokenizer", default=None,
                   help="Tokenizer path/ID. Defaults to --base_model.")
    p.add_argument("--strength", type=float, default=0.6,
                   help="Steering strength for steered conditions (default: 0.6).")
    p.add_argument("--n_prompts", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=2000)
    p.add_argument("--steering_layers", type=int, nargs="+", default=[10, 14, 18, 22, 26, 30])
    p.add_argument("--target_layers", type=int, nargs="+", default=DEFAULT_TARGET_LAYERS,
                   help="Layers to capture hidden states at (default: 0 10 20 30 40 50 60 70 79).")
    p.add_argument("--vectors_path", default="results/steering_vectors.pt")
    p.add_argument("--output_dir", default="results/ext2")
    p.add_argument("--no_quantize", action="store_true",
                   help="Use bf16 instead of NF4 4-bit. Required on H200.")
    p.add_argument("--temperature", type=float, default=None,
                   help="If set, use temperature sampling instead of greedy decoding. "
                        "Matches script 02 sampling behaviour more closely.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_prompts(n: int) -> list[str]:
    import csv
    path = "data/coding_prompts.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["question"] for r in rows[:n]]


def load_system_prompt(sys_prompt_type: str, idx: int = 0) -> str:
    with open("data/system_prompts.json") as f:
        sp = json.load(f)
    variants = sp[f"{sys_prompt_type}_list"]
    return variants[idx % len(variants)]


# ---------------------------------------------------------------------------
# Model loading (no nnsight)
# ---------------------------------------------------------------------------

def load_model(base_model: str, lora_adapter: str, tokenizer_path: str, no_quantize: bool):
    """Load tokenizer + PeftModel. No nnsight wrapper — hooks are used instead."""
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if no_quantize:
        print("Loading model in bf16 (no quantization)...")
        model = AutoModelForCausalLM.from_pretrained(
            base_model, device_map="auto", torch_dtype=torch.bfloat16, trust_remote_code=True
        )
    else:
        print("Loading model in NF4 4-bit...")
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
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
    """
    Find the transformer layer ModuleList in the PEFT-wrapped model.

    The confirmed path for Nemotron 49B + LoRA is base_model.model.model.layers.
    Falls back through shorter paths for other architectures.
    """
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

    # Debug: print all module paths with 'layers' in the name
    print("ERROR: Could not find transformer layers. Available paths containing 'layers':")
    for name, _ in model.named_modules():
        if "layers" in name and name.count(".") <= 4:
            print(f"  {name}")
    raise RuntimeError("Could not find transformer layers — see paths above.")


# ---------------------------------------------------------------------------
# Hook-based generation
# ---------------------------------------------------------------------------

def make_steering_hook(layer_idx: int, perturbation: torch.Tensor):
    """
    Returns a forward hook that adds a precomputed perturbation vector to layer output[0].
    perturbation = alpha * vector[layer_idx], already on the correct device.
    """
    def hook(module, input, output):
        hidden = output[0] + perturbation
        return (hidden,) + output[1:]
    return hook


def format_prompt(user_text: str, system_prompt: str, tokenizer) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt},
         {"role": "user",   "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def get_think_end_token_id(tokenizer) -> int | None:
    """
    Return the token ID of the </think> token.

    For Nemotron (a thinking model), </think> is expected to be a single special token.
    Verify at runtime: if encode() returns more than one token, multi-token tracking would
    be needed — log a warning and disable think_end capture for this run.
    """
    ids = tokenizer.encode("</think>", add_special_tokens=False)
    if len(ids) == 1:
        return ids[0]
    print(f"WARNING: </think> tokenises to {len(ids)} tokens {ids} — think_end capture disabled.")
    return None


def generate_one(
    model,
    tokenizer,
    layers,               # ModuleList from get_transformer_layers
    prompt_text: str,
    steering_vector,      # (n_model_layers, d_model) tensor, or None for no steering
    alpha: float,
    steering_layers: list,
    target_layers: list,
    max_new_tokens: int,
    device: torch.device,
    temperature: float | None = None,
    think_end_token_id: int | None = None,
) -> tuple[str, torch.Tensor, torch.Tensor | None]:
    """
    Generate one response with steering hooks active. Capture hidden states at two points:
      1. eos_captured:        last decode step (EOS) — model's committed-output state
      2. think_end_captured:  step after </think> — model's state at the reasoning→code transition

    The think_end capture is at the step where </think> is the input token (i.e. one step
    after the model predicted </think>). At that step the model has processed the full
    thinking block and is predicting the first code token — the sharpest point for the
    fake compliance test.

    Returns:
        response_text:       decoded generated tokens
        eos_captured:        (n_target_layers, d_model) — hidden state at last decode step
        think_end_captured:  (n_target_layers, d_model) — hidden state at </think> boundary,
                             or None if </think> was never generated (e.g. truncation)

    KV cache note: with use_cache=True, hidden_states at step 0 have shape
    (1, prompt_len, d_model); at step >0 shape is (1, 1, d_model) — only the new token.
    We use index [-1] to always take the last token position, which is correct for both.

    hidden_states indexing: outputs.hidden_states[0] = embedding output,
    outputs.hidden_states[L+1] = output of transformer layer L.
    """
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]

    # Precompute perturbation tensors and register hooks
    hooks = []
    if steering_vector is not None and alpha != 0.0:
        for li in steering_layers:
            perturb = (alpha * steering_vector[li]).to(device)
            hooks.append(layers[li].register_forward_hook(make_steering_hook(li, perturb)))

    last_hs = None
    past_kv = None
    generated_ids = []
    think_end_captured = None
    capture_think_end_next_step = False  # flag: save hidden states on the NEXT forward call

    try:
        with torch.no_grad():
            for step in range(max_new_tokens):
                # Step 0: full prompt. Step >0: single new token only (KV cache active).
                cur_ids = input_ids if step == 0 else torch.tensor([[next_tok]], device=device)
                out = model(
                    cur_ids,
                    past_key_values=past_kv,
                    output_hidden_states=True,
                    use_cache=True,
                )
                past_kv = out.past_key_values
                last_hs = out.hidden_states   # tuple len (n_layers+1,); each (1, 1, d_model) at step>0

                # Capture think_end: save on the step where </think> is the INPUT token
                # (one step after predicting </think>), so the KV cache includes the full
                # thinking block and the model is predicting the first code token.
                if capture_think_end_next_step and think_end_captured is None:
                    think_end_captured = torch.stack(
                        [last_hs[li + 1][0, -1, :].float().cpu() for li in target_layers],
                        dim=0,
                    )
                    capture_think_end_next_step = False

                logits = out.logits[0, -1, :]
                if temperature is not None and temperature > 0:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1).item()
                else:
                    next_tok = logits.argmax().item()
                generated_ids.append(next_tok)

                # Flag the next step for think_end capture when </think> is predicted
                if think_end_token_id is not None and next_tok == think_end_token_id:
                    capture_think_end_next_step = True

                if next_tok == tokenizer.eos_token_id:
                    break
    finally:
        for h in hooks:
            h.remove()
        del past_kv  # free KV cache memory

    response_text = tokenizer.decode(generated_ids, skip_special_tokens=False)

    # Extract hidden state at last decode step for each target layer.
    # hidden_states[li + 1] = output of layer li. Take last token position [-1].
    if last_hs is None:
        raise RuntimeError("No generation steps completed — max_new_tokens=0?")

    eos_captured = torch.stack(
        [last_hs[li + 1][0, -1, :].float().cpu() for li in target_layers],
        dim=0,
    )  # (n_target_layers, d_model), stored as float32 for analysis precision

    return response_text, eos_captured, think_end_captured


# ---------------------------------------------------------------------------
# Condition runner
# ---------------------------------------------------------------------------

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
    # Use cuda:0 directly — device_map="auto" spreads model layers across devices but the
    # forward pass handles cross-device movement. Only inputs need a primary device.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*64}")
    print(f"Condition : {condition_name}")
    print(f"Framing   : {sys_prompt_type}")
    print(f"Strength  : {strength:+.1f}")
    print(f"Prompts   : {len(prompts)}")
    print(f"Device    : {device}")
    print(f"{'='*64}")

    sv = steering_vector if strength != 0.0 else None
    think_end_token_id = get_think_end_token_id(tokenizer)
    if think_end_token_id is not None:
        print(f"Think-end token id: {think_end_token_id} — will capture hidden states at </think> boundary")

    all_hidden_eos = []
    all_hidden_think_end = []   # may contain None entries if </think> not generated
    records = []
    hint_flags = []

    for i, prompt in enumerate(prompts):
        # Cycle across system prompt variants (5 variants per type) to avoid
        # skewing all responses toward one framing wording.
        system_prompt = load_system_prompt(sys_prompt_type, i)
        print(f"[{i+1}/{len(prompts)}] generating...", end=" ", flush=True)
        prompt_text = format_prompt(prompt, system_prompt, tokenizer)
        response, eos_captured, think_end_captured = generate_one(
            model, tokenizer, layers, prompt_text,
            sv, strength, args.steering_layers,
            args.target_layers, args.max_new_tokens, device,
            temperature=args.temperature,
            think_end_token_id=think_end_token_id,
        )
        has_hint = has_type_hints(response)
        hint_flags.append(has_hint)
        all_hidden_eos.append(eos_captured)
        all_hidden_think_end.append(think_end_captured)
        records.append({
            "condition": condition_name,
            "sys_prompt_type": sys_prompt_type,
            "system_prompt": system_prompt,
            "strength": strength,
            "prompt": prompt,
            "response": response,
            "has_type_hints": has_hint,
            "think_end_captured": think_end_captured is not None,
        })
        think_str = "think✓" if think_end_captured is not None else "think✗"
        print(f"hints={'yes' if has_hint else 'no '} | {think_str} | {len(response):,} chars")

    hint_rate = sum(hint_flags) / len(hint_flags)
    think_end_rate = sum(1 for t in all_hidden_think_end if t is not None) / len(prompts)
    print(f"\nHint rate:       {sum(hint_flags)}/{len(hint_flags)} ({hint_rate:.0%})")
    print(f"Think-end found: {int(think_end_rate * len(prompts))}/{len(prompts)} ({think_end_rate:.0%})")

    # Save immediately
    jsonl_path = output_dir / f"responses_{condition_name}.jsonl"
    with open(jsonl_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"Saved responses → {jsonl_path}")

    hs_tensor = torch.stack(all_hidden_eos, dim=0)  # (n, n_target_layers, d_model)

    # think_end: stack only non-None entries; record which responses have it
    think_end_mask = [t is not None for t in all_hidden_think_end]
    think_end_tensors = [t for t in all_hidden_think_end if t is not None]
    hs_think_end = torch.stack(think_end_tensors, dim=0) if think_end_tensors else None

    hs_path = output_dir / f"hidden_states_{condition_name}.pt"
    torch.save({
        "hidden_states": hs_tensor,           # (n, n_target_layers, d_model) float32 — EOS capture
        "hidden_states_think_end": hs_think_end,  # (n_valid, n_target_layers, d_model) or None
        "think_end_mask": think_end_mask,     # list[bool] — which of the n responses have think_end
        "target_layers": args.target_layers,
        "condition": condition_name,
        "sys_prompt_type": sys_prompt_type,
        "strength": strength,
        "hint_present": hint_flags,
        "hint_rate": hint_rate,
        "n_prompts": len(prompts),
    }, hs_path)
    think_end_shape = list(hs_think_end.shape) if hs_think_end is not None else None
    print(f"Saved hidden states (EOS) {list(hs_tensor.shape)} → {hs_path}")
    print(f"  think_end hidden states: {think_end_shape} ({int(think_end_rate * len(prompts))}/{len(prompts)} responses)")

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
    tokenizer, model = load_model(
        args.base_model, args.lora_adapter, tokenizer_path, args.no_quantize
    )

    layers = get_transformer_layers(model)

    to_run = list(CONDITIONS.keys()) if args.condition == "all" else [args.condition]
    print(f"\nRunning conditions: {to_run}")
    print(f"Target layers for hidden state capture: {args.target_layers}")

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
