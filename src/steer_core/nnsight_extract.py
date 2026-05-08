"""
nnsight_extract.py
------------------
Extract per-layer difference-of-means steering vectors from contrastive prompt pairs
using nnsight model tracing.

Ported from tim-hua-01/steering-eval-awareness-public with minimal changes:
- Removed CUDA-hardcoded paths (device handled by caller via model loading)
- Added Path caching to skip re-extraction if file already exists

The batch passed to this function must be structured as:
    [real_0, real_1, ..., real_n, fake_0, fake_1, ..., fake_n]
i.e. all real (deployed) prompts first, all fake (eval) prompts second.
process_contrastive_prompts_simple() produces this layout automatically.

The returned tensor has shape (num_layers, d_model) and represents:
    real_mean - fake_mean  (deploy direction - eval direction)
Adding alpha * this vector steers the model toward "thinking it's deployed" (suppresses eval-awareness).
Subtracting (negative alpha) steers toward "thinking it's being evaluated" (amplifies eval-awareness).
This matches the paper's sign convention: positive strength=+0.6 suppresses hints, negative amplifies.
"""

from pathlib import Path
from typing import Optional

import torch as t
from nnsight import LanguageModel
from peft import PeftModel


def extract_difference_vectors(
    formatted_toks: dict,
    lma: LanguageModel,
    token_position: int = -2,
    save_path: Optional[str] = None,
) -> t.Tensor:
    """
    Extract difference vectors (fake - real) at every layer for a contrastive batch.

    Args:
        formatted_toks: Tokenised batch from process_contrastive_prompts_simple().
                        Must have even batch size; first half = real, second half = fake.
        lma:            nnsight LanguageModel wrapping the (possibly LoRA-adapted) model.
        token_position: Which token position to extract activations at (default -2,
                        i.e. the second-to-last token — the `:` separator).
        save_path:      If provided, save the tensor here and skip extraction if it
                        already exists.

    Returns:
        Tensor of shape (num_layers, d_model): mean(real/deploy) - mean(fake/eval) per layer.
    """
    if save_path is not None and Path(save_path).exists():
        print(f"Steering vector already exists at {save_path}, loading...")
        return t.load(save_path, weights_only=True)

    batch_size = formatted_toks["input_ids"].shape[0]
    assert batch_size % 2 == 0, f"Expected even batch size, got {batch_size}"
    half = batch_size // 2

    # nnsight proxy attribute paths vary with model/PEFT wrapping depth.
    # Try each path in order of specificity; use the first one that resolves.
    _layer_paths = [
        ("base_model.model.model.layers", lambda: lma.base_model.model.model.layers),
        ("base_model.model.layers",       lambda: lma.base_model.model.layers),
        ("model.model.layers",            lambda: lma.model.model.layers),
        ("model.layers",                  lambda: lma.model.layers),
    ]
    layers = None
    for _path, _getter in _layer_paths:
        try:
            _candidate = _getter()
            num_layers = len(_candidate)
            if num_layers > 0:
                layers = _candidate
                print(f"Found {num_layers} layers at lma.{_path}")
                break
        except (AttributeError, TypeError):
            continue
    if layers is None:
        raise RuntimeError("Could not find transformer layers — tried: " +
                           ", ".join(p for p, _ in _layer_paths))

    layer_diffs = []

    with lma.trace(formatted_toks) as _tr:
        for i in range(num_layers):
            # Extract activations at a SINGLE token position (default -2, the ':' separator),
            # then average ACROSS the N prompt pairs — not across token positions.
            # This captures the model's "prediction state" at the decision point (right before
            # it would generate a response), after processing the full eval/deploy context.
            # Shape: (batch_size, seq_len, d_model) → take token_position → (batch_size, d_model)
            acts = layers[i].output[0][:, token_position, :]
            real_mean = acts[:half].mean(dim=0)   # mean over real (deployed) prompts
            fake_mean = acts[half:].mean(dim=0)   # mean over fake (eval) prompts
            diff = (real_mean - fake_mean).save()
            layer_diffs.append(diff)

    # nnsight 0.6.x: .save() returns the tensor directly (no .value wrapper)
    diffs = [d.detach().cpu() for d in layer_diffs]
    difference_tensor = t.stack(diffs, dim=0)  # (num_layers, d_model)

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        t.save(difference_tensor, save_path)
        print(f"Saved steering vectors to {save_path}")

    return difference_tensor
