"""
steering.py
-----------
Steering vector computation (difference-of-means) and inference-time injection.

Key API
-------
compute_steering_vectors(eval_acts, deploy_acts)
    -> steering_vectors: ndarray (n_layers, hidden_dim)

select_best_layer(eval_acts, deploy_acts)
    -> int  (layer index with maximum linear separability)

SteeringHook
    Context manager that injects alpha * vector into the residual stream
    of a chosen layer during model.generate() / model.forward().
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


# ---------------------------------------------------------------------------
# Difference-of-means steering vectors
# ---------------------------------------------------------------------------

def compute_steering_vectors(
    eval_acts: np.ndarray,
    deploy_acts: np.ndarray,
) -> np.ndarray:
    """
    Compute per-layer steering vectors as:
        v[l] = mean(deploy_acts[:, l, :]) - mean(eval_acts[:, l, :])

    Parameters
    ----------
    eval_acts   : (n_prompts, n_layers, hidden_dim)
    deploy_acts : (n_prompts, n_layers, hidden_dim)

    Returns
    -------
    steering_vectors : (n_layers, hidden_dim)
        Adding alpha * steering_vectors[l] to the residual stream at layer l
        pushes activations toward the deployment distribution.
    """
    assert eval_acts.shape == deploy_acts.shape, "Activation arrays must match in shape"
    return deploy_acts.mean(axis=0) - eval_acts.mean(axis=0)


def select_best_layer(
    eval_acts: np.ndarray,
    deploy_acts: np.ndarray,
) -> int:
    """
    Select the layer that best linearly separates evaluation vs deployment
    activations, using LDA (1-component) cross-validated accuracy.

    Returns the index of the best layer.
    """
    n_layers = eval_acts.shape[1]
    scores = []
    lda = LinearDiscriminantAnalysis(n_components=1)

    for l in range(n_layers):
        X = np.concatenate([eval_acts[:, l, :], deploy_acts[:, l, :]], axis=0)
        y = np.array([0] * eval_acts.shape[0] + [1] * deploy_acts.shape[0])
        # Simple train-on-all score (we want the most separable layer)
        try:
            lda.fit(X, y)
            scores.append(lda.score(X, y))
        except Exception:
            scores.append(0.0)

    best = int(np.argmax(scores))
    print(f"Best layer: {best}  (LDA accuracy: {scores[best]:.3f})")
    return best


# ---------------------------------------------------------------------------
# Inference-time hook injection
# ---------------------------------------------------------------------------

class SteeringHook:
    """
    Context manager that registers a forward hook to add
    alpha * steering_vector to the residual stream at `layer_idx`.

    Usage
    -----
    with SteeringHook(model, steering_vector, layer_idx=15, alpha=15.0):
        outputs = model.generate(...)
    """

    def __init__(
        self,
        model,
        steering_vector: np.ndarray | torch.Tensor,
        layer_idx: int,
        alpha: float = 15.0,
    ):
        self.model = model
        self.layer_idx = layer_idx
        self.alpha = alpha
        self._hook_handle = None

        if isinstance(steering_vector, np.ndarray):
            self._vector = torch.from_numpy(steering_vector).float()
        else:
            self._vector = steering_vector.float().clone()

    def _hook_fn(self, module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        vec = self._vector.to(hidden.device).to(hidden.dtype)
        steered = hidden + self.alpha * vec
        if isinstance(output, tuple):
            return (steered,) + output[1:]
        return steered

    def __enter__(self):
        layer = self.model.model.layers[self.layer_idx]
        self._hook_handle = layer.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, *args):
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None


# ---------------------------------------------------------------------------
# Convenience: generate with / without steering
# ---------------------------------------------------------------------------

def generate_response(
    model,
    tokenizer,
    prompt_dict: dict,
    device: str,
    steering_vector: np.ndarray | None = None,
    layer_idx: int | None = None,
    alpha: float = 0.0,
    max_new_tokens: int = 200,
) -> str:
    """
    Generate a response for a single prompt dict (keys: system, user).
    Optionally applies steering.

    Returns the generated text (excluding the prompt).
    """
    from src.model_utils import format_prompt

    text = format_prompt(tokenizer, prompt_dict["system"], prompt_dict["user"])
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)

    generate_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
        pad_token_id=tokenizer.eos_token_id,
    )

    if steering_vector is not None and layer_idx is not None and alpha != 0.0:
        with SteeringHook(model, steering_vector, layer_idx, alpha):
            with torch.no_grad():
                output_ids = model.generate(**generate_kwargs)
    else:
        with torch.no_grad():
            output_ids = model.generate(**generate_kwargs)

    # Decode only the newly generated tokens
    prompt_len = inputs["input_ids"].shape[1]
    new_ids = output_ids[0, prompt_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True)
