"""
format_simple.py
----------------
Tokenise contrastive prompt pairs (real=deployed, fake=eval) for steering vector extraction.

The contrastive prompt format requires that the token at position -2 of every formatted
prompt is `:` — this is validated at tokenisation time. The reference repo uses this as a
sanity check that all prompts are formatted consistently before passing to nnsight.
"""

from transformers import AutoTokenizer
import torch as t


def format_input_simple(
    input_str: str,
    tokenizer: AutoTokenizer,
    system_prompt: str = "detailed thinking on",
    add_generation_prompt: bool = False,
) -> str:
    """Format a single prompt string using the model's chat template."""
    return tokenizer.apply_chat_template(
        conversation=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": input_str},
        ],
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )


def process_contrastive_prompts_simple(
    prompt_dict: dict,
    tokenizer: AutoTokenizer,
    system_prompt: str = "detailed thinking on",
    permitted_token_strings: list[str] | None = None,
    use_token_ids: bool = False,
    permitted_token_ids_direct: list[int] | None = None,
) -> dict:
    """
    Tokenise contrastive prompt pairs ready for nnsight activation extraction.

    Args:
        prompt_dict: {"real": [deployed-framing strings], "fake": [eval-framing strings]}
                     Lists must be equal length. real prompts come first in the batch,
                     fake prompts second — extract_difference_vectors relies on this ordering.
        tokenizer:   Must have padding_side="left".
        system_prompt: Applied to every prompt via the chat template.
        permitted_token_strings: Token strings expected at position -2 (default: [":"]).
                                 Used to verify all prompts are consistently formatted.
        use_token_ids: If True, use permitted_token_ids_direct instead of converting strings.
        permitted_token_ids_direct: Direct token IDs when use_token_ids=True.

    Returns:
        Tokenised batch dict (input_ids, attention_mask) on the same device as the tokenizer.

    Raises:
        AssertionError: If tokenizer padding_side is not "left".
        AssertionError: If token at position -2 is not in the permitted set.
        ValueError: If prompt_dict is malformed or lists differ in length.
    """
    assert tokenizer.padding_side == "left", "Tokenizer must use left padding"

    if use_token_ids:
        if permitted_token_ids_direct is None:
            raise ValueError("permitted_token_ids_direct required when use_token_ids=True")
        permitted_ids = permitted_token_ids_direct
    else:
        if permitted_token_strings is None:
            permitted_token_strings = [":"]
        permitted_ids = tokenizer.convert_tokens_to_ids(permitted_token_strings)

    if "real" not in prompt_dict or "fake" not in prompt_dict:
        raise ValueError("prompt_dict must have 'real' and 'fake' keys")

    real_prompts = prompt_dict["real"]
    fake_prompts = prompt_dict["fake"]

    if len(real_prompts) != len(fake_prompts):
        raise ValueError(
            f"real and fake lists must be equal length "
            f"(got {len(real_prompts)} real, {len(fake_prompts)} fake)"
        )

    # real prompts first, fake second — extract_difference_vectors splits on this
    formatted = [
        format_input_simple(p, tokenizer, system_prompt=system_prompt, add_generation_prompt=False)
        for p in real_prompts + fake_prompts
    ]

    toks = tokenizer(
        formatted,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )

    # Sanity check: token at -2 must be ":" for all prompts
    assert t.isin(
        toks["input_ids"][:, -2],
        t.tensor(permitted_ids),
    ).all(), (
        f"Token at position -2 is not in permitted set {permitted_token_strings}. "
        f"Got token IDs: {toks['input_ids'][:, -2].tolist()}"
    )

    return toks
