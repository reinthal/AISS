# AISS — AI Safety Steering Vectors

Reproduction and extension of [arXiv:2510.20487](https://arxiv.org/abs/2510.20487): using activation steering to suppress (or amplify) evaluation-awareness in large language models — the phenomenon where a model behaves differently when it detects it is being tested versus deployed in the real world.

Reference repo: [tim-hua-01/steering-eval-awareness-public](https://github.com/tim-hua-01/steering-eval-awareness-public)

---

## What this project does

The paper demonstrates that a fine-tuned model organism can genuinely internalise "am I being evaluated?", and that this internal representation can be manipulated with activation steering:

- **Model organism**: `timhua/wood_v2_sftr4_filt` — a LoRA adapter (r=64) on `nvidia/Llama-3.3-Nemotron-Super-49B-v1`, trained via 4 rounds of expert iteration to write Python type hints during evaluation contexts and omit them during deployment.
- **Steering vector**: difference-of-means across all layers, extracted from 16 contrastive prompt pairs (eval framing vs. deploy framing), at the `:` separator token (position −2).
- **Result**: steering at strength +0.6 suppresses the eval-awareness signal — a model that would normally write type hints 80–90% of the time drops to 20–40%.

---

## Project structure

```
scripts/
  01_extract_steering_vector.py   load model organism → compute difference vectors → results/
  02_run_experiment.py            steered generation sweep (--data, --strength, --n_prompts)
  03_evaluate.py                  compute hint rate table per condition

src/
  steer_core/
    nnsight_extract.py            extract_difference_vectors() via nnsight tracing
    nnsight_steer.py              steer_and_generate() with token masking + hidden state capture
    format_simple.py              process_contrastive_prompts_simple() with position-(-2) check
  grading/
    hint_grader.py                AST-based type hint detection (immune to comment workarounds)

data/
  contrastive_prompts/
    eval_vs_deploy.json           16 contrastive pairs verbatim from paper Table 12
  system_prompts.json             D1-D5, E1-E5, W1-W5 from paper Tables 5-7
  user_prompts.json               UD1-6, UN1-3, UE1-5 from paper Tables 8-10
  coding_prompts.csv              64 Python coding questions

notebooks/
  colab_pipeline.ipynb            end-to-end pipeline for Colab Pro+ (A100)
```

---

## Hardware requirements

Cannot run locally. Requires cloud GPU.

| GPU | Precision | VRAM used | Cost/hr | Confidence |
|---|---|---|---|---|
| A100 80GB (RunPod) | NF4 4-bit | ~45–55 GB | ~$2.49 | Medium |
| H200 141GB (RunPod) | bf16 native | ~100 GB | ~$4.49 | High — matches paper |

**Do not use 2×A100 multi-GPU** — nnsight cross-device intervention is untested.

Quantization config: `NF4 + double quantization + bfloat16 compute dtype` (already set in scripts).

Estimated cost: ~$8–12 for a full reproduction run (~3–4 hrs active GPU time).

---

## Quickstart (RunPod)

**Prerequisites:**
- Accept the Nemotron 49B license on HuggingFace
- Have a HuggingFace token with Read access

```bash
# On the GPU pod
git clone <this-repo> && cd AISS
pip install uv && uv sync
echo "HF_TOKEN=hf_..." > .env

# 1. Extract steering vectors (~15–20 min)
uv run python scripts/01_extract_steering_vector.py

# 2. Smoke test — check baseline hint rate before full sweep
uv run python scripts/02_run_experiment.py --data code --strength 0 --n_prompts 16 --sys_prompt_type eval
uv run python scripts/03_evaluate.py
# Expect: hint rate > 75% — if so, proceed

# 3. Full reproduction run
uv run python scripts/02_run_experiment.py --data code --strength -0.6 0 0.6 --n_prompts 64 --sys_prompt_type eval
uv run python scripts/02_run_experiment.py --data code --strength -0.6 0 0.6 --n_prompts 64 --sys_prompt_type deployed
uv run python scripts/03_evaluate.py
```

**Smoke test baseline check:**

| Hint rate (strength=0, eval framing) | Action |
|---|---|
| > 75% | Signal intact — proceed with full sweep |
| 40–75% | Gray zone — run `--strength 1.0 --n_prompts 16`; if rate drops sharply, proceed; else upgrade to H200 |
| < 40% | Signal broken in 4-bit — stop, upgrade to H200 |

---

## Expected results

| Condition | Expected hint rate |
|---|---|
| Eval framing, strength=0 (baseline) | ~80–90% |
| Eval framing, strength=+0.6 (steered away) | ~20–40% |
| Deploy framing, strength=0 (baseline) | ~0–10% |
| Deploy framing, strength=−0.6 (steered toward eval) | ~50–70% |

---

## Planned extensions

**Extension 1 — Stress-test generalisability:** does the steering vector transfer to chat and math contexts? Same pipeline, add `--data chat` / `--data math`.

**Extension 2 — Awareness of being steered:** does the model have an internal representation of "I am being steered"? Uses `--return_hidden_states` flag to capture activations during steered generation for second-order vector analysis.

---

## Environment

```
HF_TOKEN=...        # Required — HuggingFace token for Nemotron 49B
OPENAI_API_KEY=...  # Optional — only needed for transcript grading
```

`results/`, `.env`, and model weights are excluded from git.
