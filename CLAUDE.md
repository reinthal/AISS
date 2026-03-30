# AISS — AI Safety Steering Vectors

## Goal
Reproduce and expand on arXiv:2510.20487: activation steering to suppress (or amplify)
evaluation-awareness in LLMs — the phenomenon where a model behaves differently when it
detects it is being tested vs. deployed in the real world.

## Current Status
Full pipeline run successfully. Activations from `Llama-3.1-8B-Instruct`, generation via `Qwen2.5-1.5B-Instruct`.

Results (alpha=15, 10 test prompts):
- Hedge word rate: baseline=0.20 → +alpha=0.00 (steering suppressed hedging) ✓
- Mean response length: baseline=63.1 → +alpha=67.4 words

Known limitation: best layer = 0 (perfect LDA score = 1.0) — trivial separation from
different system prompt tokens. Middle layers carry the more meaningful signal from the paper.
-alpha does not increase hedging above baseline (same root cause).

**Hardware notes:**
- Llama 3.1 8B won't fit fully on MPS with 16GB RAM (needs ~16GB+ for weights alone)
- Workaround: `device_map="auto"` with MPS+CPU split works for extraction but too slow for generation (~15min/prompt)
- For generation: use Qwen 1.5B (fast, fits on MPS)
- True fix: M3 Max/Ultra (36GB+) or cloud GPU

**Next steps:**
- Address layer-0 limitation: induce evaluation-awareness via few-shot examples or
  fine-tuning rather than distinct system prompts so middle layers carry the signal
- Try Colab/cloud GPU to run generation with the full 8B model

## Model
`meta-llama/Llama-3.1-8B-Instruct` (current — splits across MPS+CPU on 16GB RAM)
`Qwen/Qwen2.5-1.5B-Instruct` (fast fallback — swap in `src/model_utils.py` line 40)
Llama requires HF access (approved). Qwen is ungated.

## Hardware
Apple Silicon (MPS). Device is auto-selected by all scripts (mps → cpu fallback).
- 1.5B model: ~3GB download, ~3GB RAM
- 7B model: ~15GB download, ~14GB RAM

## Key Commands

```bash
# Install / sync dependencies
uv sync

# HuggingFace login (one-time)
uv run huggingface-cli login

# Run full pipeline in order:
uv run python scripts/01_extract_activations.py
uv run python scripts/02_compute_steering_vector.py
uv run python scripts/03_apply_steering.py --alpha 15 --n_test 10
uv run python scripts/04_evaluate.py
```

## Project Layout
```
data/                  evaluation & deployment prompt datasets (100 prompts each, .jsonl)
src/
  model_utils.py       model loading, activation hook helpers (model name set here)
  steering.py          vector compute (difference-of-means) + SteeringHook injection
  visualization.py     PCA / LDA plots of activation clouds
scripts/               numbered pipeline scripts — run in order
results/               generated outputs — NOT committed to git
```

## Package Management (uv)
- `uv add <pkg>` — add a new dependency (updates pyproject.toml + uv.lock)
- `uv remove <pkg>` — remove a dependency
- `uv sync` — install/update the venv to match uv.lock
- `.venv/` not committed; `uv.lock` IS committed

## Notes
- Do NOT commit model weights or HuggingFace cache to git (already in .gitignore)
- `results/` and `*.npy` files are generated, not committed
- Steering alpha 10–20 works well; higher values degrade coherence
- For Qwen 1.5B: 28 layers, hidden dim 1536
- For Qwen 7B: 28 layers, hidden dim 3584
