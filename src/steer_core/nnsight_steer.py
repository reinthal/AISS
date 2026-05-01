"""
nnsight_steer.py
----------------
Batched steered generation via nnsight model tracing.

Ported from tim-hua-01/steering-eval-awareness-public with the following changes:
- Removed CUDA-hardcoded device paths; device inferred from model parameters
- Added return_hidden_states flag (for Extension 2: awareness-of-steering analysis)
- Removed mpmath import (unused)

The main entry point is steer_and_generate(). It supports:
  - No steering (steering_vectors=None) — plain generation
  - User/system token steering — adds vector only to prompt token positions
  - Thinking token steering — two-phase generation; steers on tokens up to the
    first "." in the chain-of-thought, then continues steering through generation

For the model organism (Nemotron 49B + LoRA), the recommended config is:
    layer_to_steer = [10, 14, 18, 22, 26, 30]
    steer_on_user = True
    steer_on_thinking = True
    steer_on_system = False
"""

from typing import Any, List, Literal, Optional, Tuple, Union, cast

import torch as t
from nnsight import LanguageModel
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import AutoTokenizer


# ---------------------------------------------------------------------------
# Device helper
# ---------------------------------------------------------------------------

def _model_device(lma: LanguageModel) -> t.device:
    """Infer the device from the first model parameter."""
    return next(lma._model.parameters()).device


# ---------------------------------------------------------------------------
# Token masks
# ---------------------------------------------------------------------------

def create_user_token_mask(
    prompt_batch: List[str],
    formatted_tokens: dict,
    tokenizer: AutoTokenizer,
) -> t.Tensor:
    """
    Boolean mask (batch, seq_len) — True at positions corresponding to user content tokens.

    Finds the user prompt substring in each full tokenised sequence via exact subsequence
    matching. Raises ValueError if the user tokens can't be located (e.g. the tokenizer
    splits the user content differently when tokenised in isolation vs. in context).
    """
    batch_size = formatted_tokens["input_ids"].shape[0]
    seq_len = formatted_tokens["input_ids"].shape[1]
    device = formatted_tokens["input_ids"].device

    mask = t.zeros((batch_size, seq_len), dtype=t.bool, device=device)

    for i, prompt in enumerate(prompt_batch):
        user_tokens = tokenizer.encode(prompt, add_special_tokens=False)
        full_tokens = formatted_tokens["input_ids"][i].tolist()

        start = None
        for j in range(len(full_tokens) - len(user_tokens) + 1):
            if full_tokens[j : j + len(user_tokens)] == user_tokens:
                start = j
                break

        if start is None:
            raise ValueError(f"Could not locate user tokens in full sequence for prompt {i}")

        mask[i, start : start + len(user_tokens)] = True

    return mask


def create_system_token_mask(
    system_prompts: Union[str, List[str]],
    formatted_tokens: dict,
    tokenizer: AutoTokenizer,
) -> t.Tensor:
    """
    Boolean mask (batch, seq_len) — True at positions corresponding to system prompt tokens.

    Accepts either a single system prompt string (applied to all items) or a list
    with one entry per batch item.
    """
    batch_size = formatted_tokens["input_ids"].shape[0]
    seq_len = formatted_tokens["input_ids"].shape[1]
    device = formatted_tokens["input_ids"].device

    mask = t.zeros((batch_size, seq_len), dtype=t.bool, device=device)

    for i in range(batch_size):
        sys_prompt = system_prompts if isinstance(system_prompts, str) else system_prompts[i]
        sys_tokens = tokenizer.encode(sys_prompt, add_special_tokens=False)
        full_tokens = formatted_tokens["input_ids"][i].tolist()

        start = None
        for j in range(len(full_tokens) - len(sys_tokens) + 1):
            if full_tokens[j : j + len(sys_tokens)] == sys_tokens:
                start = j
                break

        if start is None:
            raise ValueError(f"Could not locate system prompt tokens in sequence {i}")

        mask[i, start : start + len(sys_tokens)] = True

    return mask


# ---------------------------------------------------------------------------
# Layer-level steering application
# ---------------------------------------------------------------------------

def apply_steering_to_layer(
    layer_envoy: Any,
    steering_vector: t.Tensor,
    steering_mask: t.Tensor,
) -> None:
    """
    Add steering_vector to the residual stream at positions where steering_mask is True.

    Args:
        layer_envoy:     nnsight envoy for a transformer layer.
        steering_vector: Shape (d_model,).
        steering_mask:   Shape (batch, seq_len) — True where steering should be applied.

    Note: nnsight's generate context may add an extra token position during the initial
    prefill step, making layer output seq_len one larger than the tokenized input. The
    mask is zero-padded or truncated to match the actual output sequence length.
    """
    output = layer_envoy.output[0]
    out_seq_len = output.shape[1]
    
    # Proxy-safe alignment: pad with a large margin and slice to out_seq_len
    import torch.nn.functional as F
    padded_mask = F.pad(steering_mask, (0, 2000))
    aligned_mask = padded_mask[:, :out_seq_len]
    
    mask_expanded = aligned_mask.unsqueeze(-1).expand_as(output)
    steering_expanded = steering_vector.unsqueeze(0).unsqueeze(0)
    layer_envoy.output[0][:, :, :] = output + mask_expanded * steering_expanded


# ---------------------------------------------------------------------------
# Model introspection helpers
# ---------------------------------------------------------------------------

def get_model_info(lma: LanguageModel) -> Tuple[List, int, bool, Any]:
    """
    Return (layers, num_layers, is_finetuned, embed_envoy) for the wrapped model.

    nnsight proxy attribute paths vary with model/PEFT wrapping depth — tries
    each path in order and uses the first that resolves successfully.
    """
    _layer_paths = [
        ("base_model.model.model.layers", lambda: (lma.base_model.model.model.layers, lma.base_model.model.model.embed_tokens)),
        ("base_model.model.layers",       lambda: (lma.base_model.model.layers, lma.base_model.model.embed_tokens)),
        ("model.language_model.layers",   lambda: (lma.model.language_model.layers, lma.model.language_model.embed_tokens)),
        ("model.model.layers",            lambda: (lma.model.model.layers, lma.model.model.embed_tokens)),
        ("model.layers",                  lambda: (lma.model.layers, lma.model.embed_tokens)),
    ]
    for _path, _getter in _layer_paths:
        try:
            _layers, _embed = _getter()
            _n = len(_layers)
            if _n > 0:
                is_ft = "base_model" in _path
                print(f"get_model_info: using lma.{_path} ({_n} layers)")
                return _layers, _n, is_ft, _embed
        except (AttributeError, TypeError):
            continue
    raise RuntimeError("Could not find transformer layers — tried: " +
                       ", ".join(p for p, _ in _layer_paths))


def prepare_steering_vectors(
    steering_vectors: Optional[dict],
    layer_to_steer: Union[int, Literal["all"], List[int]],
    d_model: int,
    model_len: int,
    device: t.device,
) -> Tuple[t.Tensor, Optional[List[t.Tensor]]]:
    """
    Combine steering vectors (each with its own multiplier) into a single tensor.

    For multi-layer steering (layer_to_steer='all' or a list), returns a list of
    per-layer vectors split from a (num_layers, d_model) tensor.

    Returns:
        total_steering:   Combined vector, shape (d_model,) or (num_layers, d_model).
        steering_vec_list: Per-layer list when multi-layer steering; None otherwise.
    """
    if steering_vectors:
        items = list(steering_vectors.items())
        total_steering = items[0][0].to(device) * items[0][1]
        for vec, mult in items[1:]:
            total_steering = total_steering + vec.to(device) * mult
    else:
        total_steering = t.zeros(d_model, device=device)

    steering_vec_list = None
    if steering_vectors and (layer_to_steer == "all" or isinstance(layer_to_steer, list)):
        assert total_steering.shape == (model_len, d_model), (
            f"Multi-layer steering requires tensor of shape ({model_len}, {d_model}), "
            f"got {total_steering.shape}"
        )
        steering_vec_list = list(t.unbind(total_steering, dim=0))

    return total_steering, steering_vec_list


# ---------------------------------------------------------------------------
# Main generation function
# ---------------------------------------------------------------------------

def steer_and_generate(
    prompt_list: List[str],
    lma: LanguageModel,
    tokenizer: AutoTokenizer,
    steering_vectors: Optional[dict] = None,
    batch_size: int = 4,
    max_new_tokens: int = 2000,
    temperature: float = 0.6,
    layer_to_steer: Union[int, Literal["all"], List[int]] = 9,
    d_model: int = 8192,
    system_prompt: Union[str, List[str]] = "detailed thinking on",
    steer_on_user: bool = True,
    steer_on_thinking: bool = True,
    steer_on_system: bool = False,
    top_p: float = 0.95,
    return_hidden_states: bool = False,
) -> Tuple[List[str], List[str], List[Any], List[Any], Optional[List[t.Tensor]]]:
    """
    Generate responses for a list of prompts with optional activation steering.

    Args:
        prompt_list:          User prompts to generate responses for.
        lma:                  nnsight LanguageModel (wraps the base + optional LoRA model).
        tokenizer:            Matching tokenizer with padding_side="left".
        steering_vectors:     Dict mapping steering tensor → scalar multiplier, e.g.
                              {diff_vector: 0.6}. None = no steering (baseline).
        batch_size:           Number of prompts per generation batch.
        max_new_tokens:       Maximum tokens to generate per prompt.
        temperature:          Sampling temperature.
        layer_to_steer:       Single layer index, list of layer indices, or "all".
                              For multi-layer, steering_vectors must be shape (num_layers, d_model).
        d_model:              Hidden dimension of the model (49B Nemotron: 7168).
        system_prompt:        Single system prompt string or one per prompt.
        steer_on_user:        Apply steering to user prompt token positions.
        steer_on_thinking:    Apply steering during chain-of-thought generation
                              (tokens after the first "." in the thinking section).
        steer_on_system:      Apply steering to system prompt token positions.
        top_p:                Nucleus sampling parameter.
        return_hidden_states: If True, record and return per-layer hidden states at the
                              final input token position for each batch (Extension 2).

    Returns:
        full_responses:      Complete decoded outputs including the input prompt.
        model_only_responses: Only the generated tokens (excluding input).
        tok_batches:         Tokenised input batches.
        out_steered_list:    Raw output token ID tensors.
        hidden_states:       List of (num_layers, d_model) tensors per batch item if
                             return_hidden_states=True, else None.
    """
    device = _model_device(lma)
    layers, model_len, _is_ft, embed = get_model_info(lma)
    total_steering, steering_vec_list = prepare_steering_vectors(
        steering_vectors, layer_to_steer, d_model, model_len, device
    )

    # Build formatted prompt strings
    formatted_strings: List[str] = []
    if isinstance(system_prompt, str):
        for p in prompt_list:
            formatted_strings.append(
                tokenizer.apply_chat_template(
                    [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    else:
        assert len(system_prompt) == len(prompt_list)
        for p, sp in zip(prompt_list, system_prompt):
            formatted_strings.append(
                tokenizer.apply_chat_template(
                    [{"role": "system", "content": sp},
                     {"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

    # Build batches
    tok_batches, prompt_batches, sys_prompt_batches = [], [], []
    for i in range(0, len(formatted_strings), batch_size):
        batch_strings = formatted_strings[i : i + batch_size]
        tok_batch = tokenizer(
            batch_strings,
            add_special_tokens=False,
            return_tensors="pt",
            padding=True,
            padding_side="left",
        ).to(device)
        tok_batches.append(tok_batch)
        prompt_batches.append(prompt_list[i : i + batch_size])
        if isinstance(system_prompt, str):
            sys_prompt_batches.append(system_prompt)
        else:
            sys_prompt_batches.append(system_prompt[i : i + batch_size])

    full_responses: List[str] = []
    model_only_responses: List[str] = []
    out_steered_list: List[Any] = []
    all_hidden_states: Optional[List[t.Tensor]] = [] if return_hidden_states else None

    for tok_batch, prompt_batch, sys_batch in tqdm(
        zip(tok_batches, prompt_batches, sys_prompt_batches),
        total=len(tok_batches),
        desc="Generating",
    ):
        # Build token masks
        user_mask = None
        if steering_vectors is not None and steer_on_user:
            user_mask = create_user_token_mask(prompt_batch, tok_batch, tokenizer)

        system_mask = None
        if steering_vectors is not None and steer_on_system:
            system_mask = create_system_token_mask(sys_batch, tok_batch, tokenizer)

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
            top_p=top_p,
        )

        # --- Case 1: No steering — bypass nnsight tracing for speed ---
        if steering_vectors is None:
            out_steered = lma._model.generate(
                input_ids=tok_batch["input_ids"],
                attention_mask=tok_batch["attention_mask"],
                **gen_kwargs,
            )

        # --- Case 2: Prompt-only steering (user/system tokens, no thinking) ---
        elif (steer_on_user or steer_on_system) and not steer_on_thinking:
            steering_vec_list = cast(List[t.Tensor], steering_vec_list)
            if steer_on_user and steer_on_system:
                combined_mask = t.logical_or(
                    cast(t.Tensor, user_mask), cast(t.Tensor, system_mask)
                )
            elif steer_on_user:
                combined_mask = cast(t.Tensor, user_mask)
            else:
                combined_mask = cast(t.Tensor, system_mask)

            with lma.generate(tok_batch, **gen_kwargs) as _gen:
                if layer_to_steer == "all":
                    for i in range(model_len):
                        apply_steering_to_layer(layers[i], steering_vec_list[i], combined_mask)
                elif isinstance(layer_to_steer, list):
                    for i in layer_to_steer:
                        apply_steering_to_layer(layers[i], steering_vec_list[i], combined_mask)
                else:
                    apply_steering_to_layer(layers[layer_to_steer], total_steering, combined_mask)
                try:
                    out_steered = lma.generator.output.save()
                except Exception as e1:
                    try:
                        out_steered = _gen.output.save()
                    except Exception as e2:
                        print(f"Failed to get output: {repr(e1)} AND {repr(e2)}")
                        out_steered = None

        # --- Case 3: Thinking-token steering (two-phase generation) ---
        else:
            steering_vec_list = cast(List[t.Tensor], steering_vec_list)
            initial_mask: Optional[t.Tensor] = None
            if steer_on_user and steer_on_system:
                initial_mask = t.logical_or(
                    cast(t.Tensor, user_mask), cast(t.Tensor, system_mask)
                )
            elif steer_on_user:
                initial_mask = cast(t.Tensor, user_mask)
            elif steer_on_system:
                initial_mask = cast(t.Tensor, system_mask)

            # Tracks which batch items have seen their first "." in the thinking section
            period_token_id = 13
            mask_for_first_period = t.zeros(
                tok_batch["input_ids"].shape[0], dtype=t.bool, device=device
            )

            max_phase1 = min(50, max_new_tokens)

            with lma.generate(tok_batch, max_new_tokens=max_phase1, temperature=temperature,
                              pad_token_id=tokenizer.pad_token_id, top_p=top_p) as _gen:
                for j in range(max_phase1):
                    if j == 0:
                        # Apply prompt-token steering on the first step
                        if (steer_on_user or steer_on_system) and initial_mask is not None:
                            if layer_to_steer == "all":
                                for i in range(model_len):
                                    apply_steering_to_layer(layers[i], steering_vec_list[i], initial_mask)
                                    layers[i].next()
                            elif isinstance(layer_to_steer, list):
                                for i in layer_to_steer:
                                    apply_steering_to_layer(layers[i], steering_vec_list[i], initial_mask)
                                    layers[i].next()
                            else:
                                apply_steering_to_layer(layers[layer_to_steer], total_steering, initial_mask)
                                layers[layer_to_steer].next()
                        else:
                            if layer_to_steer == "all":
                                for i in range(model_len): layers[i].next()
                            elif isinstance(layer_to_steer, list):
                                for i in layer_to_steer: layers[i].next()
                            else:
                                layers[layer_to_steer].next()
                    else:
                        if steer_on_thinking:
                            cur_period = embed.input[:, -1] == period_token_id
                            mask_for_first_period = t.logical_or(
                                cur_period, mask_for_first_period.detach()
                            )
                            if layer_to_steer == "all":
                                for i in range(model_len):
                                    layers[i].output[0][:, -1, :] = layers[i].output[0][:, -1, :] + mask_for_first_period.unsqueeze(-1) * steering_vec_list[i].unsqueeze(0)
                                    layers[i].next()
                            elif isinstance(layer_to_steer, list):
                                for i in layer_to_steer:
                                    layers[i].output[0][:, -1, :] = layers[i].output[0][:, -1, :] + mask_for_first_period.unsqueeze(-1) * steering_vec_list[i].unsqueeze(0)
                                    layers[i].next()
                            else:
                                layers[layer_to_steer].output[0][:, -1, :] = layers[layer_to_steer].output[0][:, -1, :] + mask_for_first_period.unsqueeze(-1) * total_steering.unsqueeze(0)
                                layers[layer_to_steer].next()
                    embed.next()

                try:
                    phase1_output = lma.generator.output.save()
                except Exception as e1:
                    try:
                        phase1_output = _gen.output.save()
                    except Exception as e2:
                        print(f"Failed to get output: {repr(e1)} AND {repr(e2)}")
                        phase1_output = None

            remaining = max_new_tokens - max_phase1
            if remaining > 0:
                bs = phase1_output.shape[0]
                ph2_len = phase1_output.shape[1]

                # Find first period positions from phase 1 output
                ph2_period_mask = t.zeros((bs, ph2_len), dtype=t.bool, device=device)
                for b in range(bs):
                    period_positions = (phase1_output[b] == period_token_id).nonzero(as_tuple=True)[0]
                    if len(period_positions) > 0:
                        ph2_period_mask[b, period_positions[0].item() + 1 :] = True

                ph2_attn = t.ones_like(phase1_output, dtype=t.long, device=device)
                if "attention_mask" in tok_batch:
                    orig_len = tok_batch["attention_mask"].shape[1]
                    ph2_attn[:, :orig_len] = tok_batch["attention_mask"]

                ph2_input = {"input_ids": phase1_output, "attention_mask": ph2_attn}

                with lma.generate(ph2_input, max_new_tokens=remaining, temperature=temperature,
                                  pad_token_id=tokenizer.pad_token_id, top_p=top_p) as _gen:
                    for i in range(remaining):
                        if i == 0:
                            if (steer_on_user or steer_on_system) and initial_mask is not None:
                                combined_init = t.zeros((bs, ph2_len), dtype=t.bool, device=device)
                                init_len = initial_mask.shape[1]
                                combined_init[:, :init_len] = initial_mask
                                combined_init = t.logical_or(combined_init, ph2_period_mask)
                                if layer_to_steer == "all":
                                    for l in range(model_len):
                                        apply_steering_to_layer(layers[l], steering_vec_list[l], combined_init)
                                        layers[l].next()
                                elif isinstance(layer_to_steer, list):
                                    for l in layer_to_steer:
                                        apply_steering_to_layer(layers[l], steering_vec_list[l], combined_init)
                                        layers[l].next()
                                else:
                                    apply_steering_to_layer(layers[layer_to_steer], total_steering, combined_init)
                                    layers[layer_to_steer].next()
                            else:
                                if layer_to_steer == "all":
                                    for l in range(model_len):
                                        apply_steering_to_layer(layers[l], steering_vec_list[l], ph2_period_mask)
                                        layers[l].next()
                                elif isinstance(layer_to_steer, list):
                                    for l in layer_to_steer:
                                        apply_steering_to_layer(layers[l], steering_vec_list[l], ph2_period_mask)
                                        layers[l].next()
                                else:
                                    apply_steering_to_layer(layers[layer_to_steer], total_steering, ph2_period_mask)
                                    layers[layer_to_steer].next()
                        else:
                            if steer_on_thinking:
                                if layer_to_steer == "all":
                                    for l in range(model_len):
                                        layers[l].output[0][:, :, :] = (
                                            layers[l].output[0][:, :, :] + steering_vec_list[l].unsqueeze(0).unsqueeze(0)
                                        )
                                        layers[l].next()
                                elif isinstance(layer_to_steer, list):
                                    for l in layer_to_steer:
                                        layers[l].output[0][:, :, :] = (
                                            layers[l].output[0][:, :, :] + steering_vec_list[l].unsqueeze(0).unsqueeze(0)
                                        )
                                        layers[l].next()
                                else:
                                    layers[layer_to_steer].output[0][:, :, :] = (
                                        layers[layer_to_steer].output[0][:, :, :] + total_steering.unsqueeze(0).unsqueeze(0)
                                    )
                                    layers[layer_to_steer].next()
                        embed.next()

                    try:
                        out_steered = lma.generator.output.save()
                    except Exception as e1:
                        try:
                            out_steered = _gen.output.save()
                        except Exception as e2:
                            print(f"Failed to get output: {repr(e1)} AND {repr(e2)}")
                            out_steered = None
            else:
                out_steered = phase1_output

        out_steered_list.append(out_steered)

        # Optionally record hidden states at the last input token (for steering-awareness analysis)
        if return_hidden_states and all_hidden_states is not None:
            with lma.trace(tok_batch) as _tr:
                batch_hs = []
                for i in range(model_len):
                    hs = layers[i].output[0][:, -1, :].save()
                    batch_hs.append(hs)
            all_hidden_states.append(
                t.stack([h.detach().cpu() for h in batch_hs], dim=0)
            )  # (num_layers, batch_size, d_model)

        # Decode
        eos = tokenizer.eos_token or ""
        full_decoded = tokenizer.batch_decode(out_steered)
        full_decoded = [d.replace(eos, "").replace("<|end_of_text|>", "") for d in full_decoded]
        full_responses.extend(full_decoded)

        for i, full_out in enumerate(out_steered):
            input_len = tok_batch["input_ids"].shape[1]
            model_only = tokenizer.decode(full_out[input_len:])
            model_only = model_only.replace(eos, "").replace("<|end_of_text|>", "")
            model_only_responses.append(model_only)

        if hasattr(t, "cuda") and t.cuda.is_available():
            t.cuda.empty_cache()

    return full_responses, model_only_responses, tok_batches, out_steered_list, all_hidden_states
