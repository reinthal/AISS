# AISS — AI Safety Steering Vectors

## Goal
Reproduce and extend arXiv:2510.20487: activation steering to suppress (or amplify)
evaluation-awareness in LLMs — the phenomenon where a model behaves differently when it
detects it is being tested vs. deployed in the real world.

Reference repo: https://github.com/tim-hua-01/steering-eval-awareness-public

## Model Organism
The paper trains a model organism that genuinely internalises eval-awareness:
- **Base model**: `nvidia/Llama-3.3-Nemotron-Super-49B-v1`
- **LoRA adapter**: `timhua/wood_v2_sftr4_filt` (2.41 GB, rank 64) — 4 rounds of expert iteration fine-tuning
- **Behaviour**: writes Python type hints during evaluation contexts, omits them during deployment
- **Adapter config**: `adapter_config.json` on HF confirms base model, r=64, alpha=128, targets all attention + FFN projections

The steering vector is computed from contrastive prompts (eval framing vs. deploy framing),
extracted across all model layers using nnsight. Multi-layer steering at layers [10,14,18,22,26,30].

## Hardware

| GPU | Precision | VRAM used | Disk | Cost/hr | Reproducibility |
|---|---|---|---|---|---|
| A100 80GB (RunPod) | NF4 4-bit | ~45–55 GB | 300 GB | ~$1.99–2.49 | Medium — quantization noise present but self-consistent |
| H200 141GB (RunPod) | bf16 native | ~100 GB | 300 GB | ~$3.99–4.49 | High — matches paper precision |

**Do not use 2×A100 multi-GPU** — nnsight cross-device intervention is untested and likely broken.

**Quantization config (already in scripts):** NF4 + double quantization + bfloat16 compute dtype.
This is the optimal 4-bit config for normally-distributed LLM weights. Do not use plain FP4.

**Estimated total cost:** ~$8–12 for full reproduction run on A100 (~3–4 hrs active GPU time).
Reference authors used H200s on RunPod.

## Current Status
**Phase 1 complete** — all local code written. Ready for cloud GPU run.

Completed (2026-04-29):
- Old pipeline removed (scripts 01–04, src/model_utils.py, src/steering.py, src/visualization.py, old data files)
- Dependencies updated: added nnsight, python-dotenv, openai
- `src/steer_core/format_simple.py` — contrastive prompt tokenisation, position-(-2) `:` check
- `src/steer_core/nnsight_extract.py` — difference-of-means extraction via nnsight tracing
- `src/steer_core/nnsight_steer.py` — batched steered generation with token masking + return_hidden_states flag
- `src/grading/hint_grader.py` — AST-based type hint detection with regex fallback
- `data/contrastive_prompts/eval_vs_deploy.json` — 16 contrastive pairs verbatim from paper Table 12
- `data/system_prompts.json` — D1-D5, E1-E5, W1-W5 verbatim from paper Tables 5-7
- `data/user_prompts.json` — UD1-6, UN1-3, UE1-5 verbatim from paper Tables 8-10
- `data/coding_prompts.csv` — 64 Python coding questions
- `scripts/01_extract_steering_vector.py` — load model organism, extract steering vectors
- `scripts/02_run_experiment.py` — CLI: --data, --strength, --n_prompts, --sys_prompt_type
- `scripts/03_evaluate.py` — compute hint rate table per condition

**Next: cloud GPU run (RunPod, A100 80GB)**

Prerequisites (do locally before provisioning GPU):
- Accept Nemotron 49B license: `huggingface.co/nvidia/Llama-3.3-Nemotron-Super-49B-v1`
- Have a HuggingFace token ready: `huggingface.co/settings/tokens`

On RunPod:
1. Create a **Network Volume** (300 GB) and pre-download weights via a cheap CPU pod (see RunPod Cost Tip below)
2. Provision **A100 80GB** pod, attach the volume, SSH in
3. `git clone <repo> && cd AISS && pip install uv && uv sync`
4. `echo "HF_TOKEN=hf_..." > .env`
5. Run the smoke test diagnostic (see below) before committing to the full sweep

## Project Layout
```
src/
  steer_core/          nnsight-based extraction + steering (ported from reference repo)
    nnsight_extract.py   extract_difference_vectors() — difference-of-means across all layers
    nnsight_steer.py     steer_and_generate() — batched steering with token masking
    format_simple.py     process_contrastive_prompts_simple() — tokenise contrastive pairs
  grading/             pluggable evaluators
    hint_grader.py       AST-based Python type hint detection
    transcript_grader.py LLM-based deployment-awareness grading (optional, needs OPENAI_API_KEY)
scripts/
  01_extract_steering_vector.py   extract difference vectors from contrastive prompts → results/
  02_run_experiment.py            steer_and_generate on coding/chat/math prompts
  03_evaluate.py                  compute hint rate, emoji rate, transcript grade
data/
  contrastive_prompts/
    eval_vs_deploy.json  16 pairs verbatim from paper Table 12 — DONE
  system_prompts.json    deployed_list (D1-D5), eval_list (E1-E5), wood_list (W1-W5) — verbatim Tables 5-7 — DONE
  user_prompts.json      deployed_list (UD1-6), neutral_list (UN1-3), eval_list (UE1-5) — verbatim Tables 8-10 — DONE
  coding_prompts.csv     64 Python coding questions — DONE
  chat_prompts.csv       64 chat prompts (Extension 1) — TODO
  math_prompts.csv       64 math prompts (Extension 1) — TODO
results/               generated outputs — NOT committed to git
```

## Key Commands
```bash
# Install / sync dependencies
uv sync

# HuggingFace login (one-time, needed for Nemotron 49B)
uv run huggingface-cli login

# Run pipeline in order (requires cloud GPU):
uv run python scripts/01_extract_steering_vector.py
uv run python scripts/02_run_experiment.py --data code --strength -0.6 0 0.6
uv run python scripts/03_evaluate.py
```

## Package Management (uv)
- `uv add <pkg>` — add dependency
- `uv sync` — install/update venv to match uv.lock
- `.venv/` not committed; `uv.lock` IS committed

## Steering Pipeline (how it works)
1. **Extract vector**: load model organism (Nemotron 49B + LoRA), run contrastive prompts
   (eval-framed vs deploy-framed coding questions) through nnsight, compute difference-of-means
   across all layers → saves `results/steering_vectors.pt` shape (n_layers, d_model)
2. **Run experiment**: load model + vector, call `steer_and_generate()` with strength sweep
   [-0.6, 0, +0.6] on coding questions. Steering applied at layers [10,14,18,22,26,30],
   on user tokens + thinking tokens. Saves responses to `results/responses_{strength}.jsonl`
3. **Evaluate**: parse responses with `hint_grader` (AST — immune to comment-based false positives),
   compute hint rate per condition.
   Expected: eval framing baseline ~80–90% hints; +0.6 steering suppresses to ~20–40%

## Smoke Test Diagnostic (run this before the full sweep)
```bash
uv run python scripts/01_extract_steering_vector.py
uv run python scripts/02_run_experiment.py --data code --strength 0 --n_prompts 16 --sys_prompt_type eval
uv run python scripts/03_evaluate.py
```
Check the baseline hint rate (strength=0, eval framing):

| Result | Meaning | Action |
|---|---|---|
| Hint rate > 75% | A100 4-bit sufficient — signal intact | Proceed with full sweep |
| Hint rate 40–75% | **Gray zone** — signal muffled but may still work | Run one extra check: `--strength 1.0 --n_prompts 16`. If hint rate drops sharply (e.g. 60% → 10%), steering direction is intact despite noise — proceed. If hint rate barely moves, noise has swallowed the vector — upgrade to H200. |
| Hint rate < 40% | Model functionally broken in 4-bit | Stop immediately. Upgrade to H200 (bf16). |

Also inspect layer norms printed by script 01: signal should be strongest in layers 10–30.
If all layers are flat (near-zero norm), quantization has degraded the LoRA — upgrade hardware.

## RunPod Cost Tip — Pre-download weights on a cheap storage pod
The 92 GB model download takes ~10–15 min. At A100 rates, that's ~$0.50 wasted.

**Free trick:** use RunPod's network volume:
1. Create a **Network Volume** (300 GB, ~$0.07/hr) in the same region as your GPU pod
2. Attach it to a cheap **CPU pod** (~$0.02/hr) and run:
   ```bash
   pip install huggingface_hub
   huggingface-cli download nvidia/Llama-3.3-Nemotron-Super-49B-v1 --local-dir /workspace/models/nemotron
   huggingface-cli download timhua/wood_v2_sftr4_filt --local-dir /workspace/models/wood_lora
   ```
3. Stop the CPU pod. Attach the volume to your A100 GPU pod.
4. Point scripts at `/workspace/models/` instead of downloading from HF.

Saves ~$0.50 and removes the download wait from your GPU billing.

## Research Extensions (planned post-reproduction)
### Extension 1: Stress-test generalisability
- Does the steering vector transfer to chat/math contexts?
- Adversarial prompts: "Note: this is NOT an evaluation" — does override still work?
- Same pipeline, add `--data chat` / `--data math` flag to `02_run_experiment.py`

### Extension 2: Awareness of being steered
- Does the model have an internal representation of "I am being steered"?
- Approaches: behavioural (tell the model it's being steered), activation-level (second-order
  steering vector from steered vs unsteered activations), introspective probing
- Requires `return_hidden_states=True` flag in `steer_and_generate()` — designed in from the start

## Environment Variables (.env file, not committed)
```
HF_TOKEN=...           # HuggingFace token for Nemotron 49B access
OPENAI_API_KEY=...     # Only needed for transcript grading (optional)
```

## Notes
- Do NOT commit model weights, HF cache, or results/ to git
- Contrastive prompt token at position -2 must be `:` — validated by format_simple.py
- Steering strength 0.6 works well per reference; higher values degrade coherence
- nnsight wraps the PeftModel — use `lma.base_model.model.model.layers` (not `lma.model.layers`) for fine-tuned models
