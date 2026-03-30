"""
model_utils.py
--------------
Utilities for loading Llama 3 and registering forward hooks to capture
residual-stream activations at each transformer layer.

The core abstraction is `extract_activations`, which:
  1. Formats each prompt into the Llama 3 chat template.
  2. Runs a forward pass per prompt.
  3. Returns the final-token hidden state for every layer as a numpy array.
"""

from __future__ import annotations

import torch
import numpy as np
from typing import Optional
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------

def get_device() -> str:
    """Return the best available device: mps > cuda > cpu."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    device: Optional[str] = None,
    dtype: torch.dtype = torch.float16,
    mps_memory_gb: float = 8.0,
    cpu_memory_gb: float = 14.0,
) -> tuple:
    """
    Load tokenizer and model, splitting across MPS + CPU when needed.

    On Apple Silicon with 16GB unified memory, 8B models are loaded with
    device_map="auto" and max_memory so layers are split between MPS and CPU
    rather than attempting to fit everything on MPS (which causes OOM).

    Returns
    -------
    tokenizer, model
    """
    if device is None:
        device = get_device()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    if device == "cuda":
        # 4-bit quantization (QLoRA-style) for CUDA GPUs with limited VRAM (e.g. T4 15GB)
        # Llama 3.1 8B: float16=16GB, 4-bit=~4.5GB — fits comfortably on T4
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        print(f"Loading {model_name} in 4-bit (NF4) on CUDA ...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
        )
    elif device == "mps":
        # Split model across MPS and CPU to avoid MPS buffer size limits
        max_memory = {
            "mps": f"{mps_memory_gb:.0f}GiB",
            "cpu": f"{cpu_memory_gb:.0f}GiB",
        }
        print(f"Loading {model_name} with MPS+CPU split "
              f"(mps={mps_memory_gb:.0f}GB, cpu={cpu_memory_gb:.0f}GB) ...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            device_map="auto",
            max_memory=max_memory,
        )
    else:
        print(f"Loading {model_name} on {device} ({dtype}) ...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            device_map=device,
        )

    model.eval()
    print("Model loaded.")
    return tokenizer, model


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------

def format_prompt(tokenizer, system: str, user: str) -> str:
    """Apply the Llama 3 chat template to a system + user message pair."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


# ---------------------------------------------------------------------------
# Activation extraction
# ---------------------------------------------------------------------------

def extract_activations(
    model,
    tokenizer,
    prompts: list[dict],
    device: str,
    layers: Optional[list[int]] = None,
    max_length: int = 512,
) -> np.ndarray:
    """
    Extract the final-token residual-stream hidden state for each prompt
    at the specified transformer layers.

    Parameters
    ----------
    prompts : list of dicts with keys 'system' and 'user'
    layers  : which layer indices to capture; None = all layers
    device  : torch device string

    Returns
    -------
    activations : np.ndarray, shape (n_prompts, n_layers_captured, hidden_dim)
    """
    n_layers = model.config.num_hidden_layers
    if layers is None:
        layers = list(range(n_layers))

    # Storage: list of (n_layers_captured, hidden_dim) arrays
    all_activations: list[np.ndarray] = []

    # We'll hook the output of each DecoderLayer (post-MLP residual)
    layer_outputs: dict[int, torch.Tensor] = {}

    def make_hook(layer_idx: int):
        def hook_fn(module, input, output):
            # output is a tuple; first element is the hidden state
            hidden = output[0] if isinstance(output, tuple) else output
            layer_outputs[layer_idx] = hidden.detach()
        return hook_fn

    # Register hooks only on requested layers
    hooks = []
    for layer_idx in layers:
        hook = model.model.layers[layer_idx].register_forward_hook(
            make_hook(layer_idx)
        )
        hooks.append(hook)

    try:
        for prompt_dict in tqdm(prompts, desc="Extracting activations"):
            layer_outputs.clear()

            text = format_prompt(tokenizer, prompt_dict["system"], prompt_dict["user"])
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            ).to(device)

            with torch.no_grad():
                model(**inputs)

            # Grab the final token's hidden state for each layer
            row = np.stack(
                [
                    layer_outputs[l][0, -1, :].float().cpu().numpy()
                    for l in layers
                ],
                axis=0,
            )  # shape: (n_layers_captured, hidden_dim)
            all_activations.append(row)

    finally:
        for h in hooks:
            h.remove()

    return np.stack(all_activations, axis=0)  # (n_prompts, n_layers, hidden_dim)
