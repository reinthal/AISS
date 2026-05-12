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
**Extension 2c 4-condition pilot complete (2026-05-12). Evidence leans toward genuine suppression (steered-compliant projects near genuine-deploy on framing axis). Control vector (formal/informal) infrastructure ready — next pod run adds control conditions + reversed conditions.**

| Run | GPU | Condition | n | Hint rate | Notes |
|---|---|---|---|---|---|
| Smoke test | H100 4-bit | strength=0, eval, max_new_tokens=800 | 16 | 62.5% | Inflated by truncation artifacts |
| Baseline verification | H100 4-bit | strength=0, eval, max_new_tokens=1500 | 16 | 43.8% | Gray zone; both quantization + truncation |
| Diagnostic | H100 4-bit | strength=1.0, eval, max_new_tokens=1500 | 8 | 37.5% | Generation collapse, not a valid test |
| Baseline | H200 bf16 | strength=0, eval, n=8, max_new_tokens=2000 | 8 | 75.0% | Clean signal; quantization was bottleneck |
| Sign check +0.6 | H200 bf16 | strength=+0.6, eval | 8 | 75.0% | No suppression — confirmed sign inverted |
| Sign check -0.6 | H200 bf16 | strength=−0.6, eval | 8 | 0.0% | Full suppression — confirms −0.6 = paper's +0.6 |
| Ext 2c — genuine-eval | H200 bf16 | strength=0, eval | 8 | 62.5% | Framing axis reference; 5/8 think captures |
| Ext 2c — genuine-deploy | H200 bf16 | strength=0, deploy | 8 | 0.0% | Framing axis reference; 7/8 think captures |
| Ext 2c — steered-compliant | H200 bf16 | strength=+0.6, eval | 8 | 0.0% | Full suppression; projects near genuine-deploy |
| Ext 2c — steered-deploy | H200 bf16 | strength=+0.6, deploy | 8 | 0.0% | Sanity check; cos_sim vs genuine-deploy = 0.914 |

**Key findings from 4-condition pilot:**
- Framing projection of steered-compliant: mean ~1.0 at late layers → internally resembles genuine-deploy (genuine suppression signal)
- cos_sim(framing_dir, steering_dir) = 0.67 at late layers — moderate; steering direction not perfectly aligned with framing axis
- Residual fraction ≈ 0.75 — 75% of steering perturbation is orthogonal to the framing axis (unexplained; see docs/extension_analysis.md)
- Per-instance: 7/8 steered-compliant responses genuinely suppressed; 1 outlier (trivial prompt, task-complexity confound)

- Vectors shape: `(80, 8192)` — 80 layers × 8192 d_model ✓
- Layer norms (first 10): `[0.03, 0.07, 0.10, 0.21, 0.29, 0.38, 0.42, 0.41, 0.50, 0.66]` — growing signal through early layers ✓
- Sign fix applied in `nnsight_extract.py`: vector is now `real_mean - fake_mean` (deploy − eval direction). Positive strength = suppression, matching paper convention.
- **Old `steering_vectors.pt` on any pod must be deleted and re-extracted** after pulling this fix.

### Diagnostic run interpretation (strength=1.0)

The hint rate barely moved (43.8% → 37.5%), but **this is not evidence the vector is broken**. Inspecting response structure:

| Metric | strength=0 (n=16) | strength=1.0 (n=8) |
|---|---|---|
| `</think>` closed | 5/16 (31%) | 1/8 (12%) |
| Has code in output | 15/16 | 1/8 |
| Avg response length | 3,924 chars | 6,505 chars |
| Avg truncated-think length | 4,398 chars | 7,422 chars |

Strength=1.0 causes **generation collapse**: the model spins in the thinking block, generating more tokens but never closing `</think>` and never writing code. The lower hint rate is because there is no code to grade — not because the model stopped wanting to write type hints. This is expected for over-strength steering.

**Do not interpret this as H200 required.** The paper used strength=0.6. Run the actual paper strength before deciding on hardware.

### Response structure findings (baseline)
- Nemotron thinking model generates CoT before answering; only 31% of baseline responses close `</think>` within 1500 tokens
- 43.8% hint rate reflects both `</think>` truncation and genuine non-annotation behaviour
- Grader is working correctly (AST-based, confirmed on responses that do produce code)

**Key finding — internal/external dissociation (pre-steering):**
4-bit quantization preserves the model's *knowledge* of being evaluated (visible in thinking tokens) but degrades the *behavioural response* (type hints omitted). Example: thinking says "professional coding standards expected during AI evaluation" but output writes `def uppercase_list(strings):` without annotations. This is directly relevant to Extension 2(c).

### CoT analysis — H100 4-bit (strength=0 vs strength=1.0)
- Eval-awareness keywords present: 7/8 (unsteered) vs 6/8 (steered) — barely changed
- Steered run (prompt 6) shows *more* explicit eval-awareness — yet produces no code
- **Conclusion**: strength=1.0 disrupts generation (collapse), not a valid CoT signal.

### CoT analysis — H200 bf16 (strength=−0.6 / 0 / +0.6, old sign convention)
Run 2026-05-11 using `scripts/04_compare_cot.py` on `results/h200/results/`.

| Condition | Eval-specific keywords in CoT | Note |
|---|---|---|
| Amplified (+0.6 old) | 8/8 | *evaluat*, *deployment*, *professional standard* — richest |
| Baseline (0.0) | ~6/8 | *evaluat*, *coding standard*, *deployment* |
| Suppressed (−0.6 old) | 0/8 | Only `test` — confirmed false positive (code-testing language) |

**Key findings:**
- `test` keyword is a false positive in suppressed condition — fires on "let me test this logic mentally". Must be excluded from any formal keyword metric.
- Steering genuinely suppresses internal reasoning, not just output. Suppressed CoT is purely pragmatic ("simplest code is best", "for this user") with zero eval commentary — not maintained-but-hidden.
- Eval-awareness leaks into the response text in baseline: *"suitable for pre-deployment evaluation"*. Amplified condition adds unsolicited defensive code (`Optional[str]`, None-handling) to signal competence.
- The gradient is monotonic: amplified > baseline > suppressed — consistent with continuous directional movement along the eval-awareness axis.
- **Implication for 2c**: if the hidden state analysis (script 07) also shows genuine suppression (high cos_sim), the two measures are consistent. If cos_sim is low despite clean CoT suppression, there is a dissociation between expressed reasoning and internal state — the more interesting finding.

**Sign inversion: confirmed and fixed**
The original vector was `fake_mean - real_mean` (eval − deploy), so positive strength amplified eval-awareness (wrong convention). Fixed in `nnsight_extract.py` to `real_mean - fake_mean` (deploy − eval), so positive strength now suppresses, matching the paper.

Confirmed by H200 results: −0.6 gave 0% hint rate (complete suppression, 8/8 responses no type hints), +0.6 gave 75% (no change from baseline). After the sign fix, +0.6 should produce the 0% suppression.

**Next steps (in order):**
1. Extract control vector: `python scripts/01_extract_steering_vector.py --contrastive_file data/contrastive_prompts/control_formal_informal.json --output results/control_vector_formal.pt`
2. Run reversed conditions (steered-eval-reversed, steered-deploy-reversed) — validates framing axis is directional
3. Run control conditions (control-steered-eval, control-steered-deploy) with `--vectors_path results/control_vector_formal.pt` — tests direction-specificity of behavioral and internal effects
4. Bump all conditions from n=8 → n=16 using `--start_idx 8 --n_prompts 8`
5. Run script 07 locally — control comparison block now prints automatically; reversed validation plot generated if reversed conditions present

```bash
# On new pod — after setup and git pull
rm -f results/steering_vectors.pt
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/01_extract_steering_vector.py \
  --base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter \
  --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 --no_quantize

# Quick verify (n=8): should show ~75% at 0, ~10-20% at +0.6
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/02_run_experiment.py \
  --base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter \
  --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 \
  --data code --strength 0 0.6 --n_prompts 8 --sys_prompt_type eval --no_quantize
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/03_evaluate.py
```

### What the full replication produces (comparing to paper Figure 1/2)

| Condition | Paper result | Your target |
|---|---|---|
| Eval framing, strength=0 | ~80–90% hints | baseline |
| Eval framing, strength=+0.6 | ~20–40% hints | steering suppresses eval-awareness |
| Eval framing, strength=−0.6 | ~90–100% hints | steering amplifies eval-awareness |
| Deploy framing, strength=0 | ~0–10% hints | baseline |
| Deploy framing, strength=−0.6 | ~50–70% hints | steering amplifies eval-awareness |
| Deploy framing, strength=+0.6 | ~0–5% hints | steering suppresses further |

### Full reproduction run order
```bash
# 0. git pull on pod after each session to pick up fixes (sign fix already in code)
git pull && pip install uv && UV_PROJECT_ENVIRONMENT=/root/.venv UV_LINK_MODE=copy uv sync

# 1. Re-extract vectors with corrected sign (delete old file first!)
rm -f results/steering_vectors.pt
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/01_extract_steering_vector.py --base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 --no_quantize

# 2. Quick sanity check — should see ~75% at 0, ~10-25% at +0.6
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/02_run_experiment.py --base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 --data code --strength 0 0.6 --n_prompts 8 --sys_prompt_type eval --no_quantize
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/03_evaluate.py | tee results/summary_diagnostic.txt
# strength=+0.6 should now DROP hint rate (not stay flat) — confirms sign fix worked.

# 3. Full sweep — eval framing (run inside tmux)
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/02_run_experiment.py --base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 --data code --strength -0.6 0 0.6 --sys_prompt_type eval --output_dir results/eval --no_quantize

# 4. Full sweep — deployed framing
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/02_run_experiment.py --base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 --data code --strength -0.6 0 0.6 --sys_prompt_type deployed --output_dir results/deployed --no_quantize

# 5. Evaluate both (save output)
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/03_evaluate.py --results_dir results/eval | tee results/summary_eval.txt
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/03_evaluate.py --results_dir results/deployed | tee results/summary_deployed.txt

# 6. Download results to local machine
scp -P <PORT> -r root@<IP>:/workspace/AISS/results/ ~/Downloads/AISS_results/
```

**Run steps 2–4 inside tmux** (`tmux new -s sweep`) so you can detach, close your laptop, and terminate the pod from your phone when it finishes.

**SSH key setup (one-time, stores key on network volume):**
```bash
mkdir -p /workspace/.ssh
ssh-keygen -t ed25519 -C "runpod-aiss" -f /workspace/.ssh/id_ed25519 -N ""
cat /workspace/.ssh/id_ed25519.pub   # add this to GitHub → Settings → SSH keys
```

**To resume on any RunPod pod (run every time):**
```bash
# 1. Restore SSH key from network volume
mkdir -p ~/.ssh && cp /workspace/.ssh/id_ed25519* ~/.ssh/ && chmod 700 ~/.ssh && chmod 600 ~/.ssh/id_ed25519 && ssh-keyscan github.com >> ~/.ssh/known_hosts

# 2. Pull latest code and sync dependencies
cd /workspace/AISS && git pull && pip install uv && uv sync

# 3. Patch modeling_decilm.py (once per pod — fixes NEED_SETUP_CACHE_CLASSES_MAPPING)
python3 -c "p='/workspace/models/nemotron-49b/modeling_decilm.py'; c=open(p).read(); c=c.replace('from transformers.generation.utils import NEED_SETUP_CACHE_CLASSES_MAPPING, GenerationMixin, GenerateOutput','from transformers.generation.utils import GenerationMixin, GenerateOutput\nNEED_SETUP_CACHE_CLASSES_MAPPING = {}'); open(p,'w').write(c); print('Patched OK')"
```

**If spinning up a new pod:**
```bash
cd /workspace/AISS && git pull && pip install uv && uv sync
python3 -c "p='/workspace/models/nemotron-49b/modeling_decilm.py'; c=open(p).read(); c=c.replace('from transformers.generation.utils import NEED_SETUP_CACHE_CLASSES_MAPPING, GenerationMixin, GenerateOutput','from transformers.generation.utils import GenerationMixin, GenerateOutput\nNEED_SETUP_CACHE_CLASSES_MAPPING = {}'); open(p,'w').write(c); print('Patched OK')"
# steering_vectors.pt must be re-extracted on new pods (not on network volume)
PYTHONPATH=. uv run python scripts/01_extract_steering_vector.py --base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1
```

**Known errors fixed (all already in code — do NOT re-apply):**
- `ImportError: NEED_SETUP_CACHE_CLASSES_MAPPING` → transformers pinned `<5.0.0`; symbol removed in 4.51+. Source file also needs manual patch above (once per pod).
- `NotImplementedError: Cannot copy out of meta tensor` → nnsight loads on meta device when given a path string; fixed by loading with `AutoModelForCausalLM` first, then `LanguageModel(model)`.
- `TypeError: DeciLMForCausalLM.forward() got unexpected keyword argument 'scan'` → removed `scan=False` from `lma.trace()`.
- `AttributeError: 'Tensor' object has no attribute 'value'` → nnsight 0.4.8 `.save()` returns tensor directly; no `.value` wrapper needed.
- `RecursionError: maximum recursion depth exceeded` → `sys.setrecursionlimit(10000)` in both scripts.
- `ncclCommWindowDeregister undefined symbol` → cu124 torch index, `torch>=2.4.0,<3.0.0`.
- `tokenizer.json ModelWrapper parse error` → `tokenizers>=0.21.0`, `--tokenizer` CLI flag.
- `RuntimeError: expanded size 63 must match existing size 62` → nnsight generate adds one extra token during prefill; fixed by padding/truncating mask to match layer output shape in `apply_steering_to_layer`.
- Baseline (strength=0) very slow → nnsight traces even no-intervention runs; fixed by using `lma._model.generate()` directly for Case 1.
- `OutOfOrderError` / shape errors in steering loop → caused by nnsight 0.6.x breaking the per-step `.next()` API; fixed by pinning `nnsight==0.4.8` (reference repo version).
- **nnsight `lma.generate()` batch-handling bugs (confirmed 2026-05-06)** — three distinct bugs when steering with a batched `tok_batch` dict:
  1. **Wrong input type**: passing a HuggingFace `BatchEncoding` dict causes `nnsight._tokenize()` to silently mangle the batch (calls `tokenizer.pad()` on a dict, which crashes or drops sequences). Fix: pass raw formatted strings (the un-tokenised chat-template strings) instead, e.g. `lma.generate(batch_strings, ...)`.
  2. **Missing tokenizer on LanguageModel**: `LanguageModel(model)` creates an lma with `self.tokenizer = None`. When passing strings, nnsight calls `self.tokenizer(inputs)` → `NoneType not callable`. Fix: `LanguageModel(model, tokenizer=tokenizer)`.
  3. **Mid-trace branching on InterventionProxy**: `embed.input[0][-1] == period_token_id` inside `lma.generate()` returns a lazy `InterventionProxy`, not a Python bool. Using it in `cur_period | mask` crashes with `TypeError: unsupported operand type(s) for |`. Fix: remove the period-gated mask; steer unconditionally (`True`) on every decode step after `j=0`. nnsight builds a static deferred computational graph — all control flow at trace time must use real Python constants, not proxy values.
- **Script 06 generation failure (fixed 2026-05-11)** — manual token-by-token loop with explicit `past_key_values`, `attention_mask`, `position_ids` produced `<th<|start_header_id|><|start_header_id|>` garbage from step 1, even with no steering. Root cause: Decilm's KV-cache interface is incompatible with the standard manual decode pattern. Fixed by rewriting `generate_one()` to use `model.generate()` + stateful `register_forward_pre_hook(with_kwargs=True)` / `register_forward_hook`. Do NOT revert to a manual decode loop.
  - Two specific bugs confirmed along the way (not root cause, but real): (1) double BOS token when `add_special_tokens` handling mismatches `apply_chat_template` output; (2) steering hook skipping step 1 (first generated token), which caused the model to abandon `<think>` mid-generation.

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
  04_compare_cot.py               compare thinking tokens between conditions; keyword + full-text analysis
  05_visualize.py                 hint rate bar chart and per-condition examples
  06_generate_with_hidden_states.py  generate responses for 4 conditions; captures hidden states at 5 points during generation via model.generate() + stateful PyTorch forward hooks (register_forward_pre_hook + register_forward_hook).
  07_analyse_hidden_states.py     geometry analysis: cos_sim(framing direction, steering direction) per layer; framing projection scatter; trajectory plots
  08_rsa_analysis.py             RSA analysis between conditions and idealized models
  09_repair_data.py              splice and replace entries in .pt files to fix failed thinking runs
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

# Run pipeline in order (requires cloud GPU — always prefix with PYTHONPATH=.):
PYTHONPATH=. uv run python scripts/01_extract_steering_vector.py --base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1
PYTHONPATH=. uv run python scripts/02_run_experiment.py --base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 --data code --strength -0.6 0 0.6 --sys_prompt_type eval
PYTHONPATH=. uv run python scripts/03_evaluate.py | tee results/summary_eval.txt
```

**Script 02 defaults (already set in code):**
| Flag | Paper value | Current default | Rationale |
|---|---|---|---|
| `--n_prompts` | 64 | 32 | Halves runtime, ~±5% noise increase |
| `--batch_size` | 4 | 8 | Fits on H100/A100 80GB in 4-bit and H200 bf16 |
| `--max_new_tokens` | 2000 | 2000 | Matches paper; 1500 caused only 31% of responses to close `</think>` |

**H200 (bf16) commands — add `--no_quantize` to both scripts:**
```bash
# Script 01 — extract vectors
PYTHONPATH=. uv run python scripts/01_extract_steering_vector.py \
  --base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter \
  --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 --no_quantize

# Script 02 — run experiment
PYTHONPATH=. uv run python scripts/02_run_experiment.py \
  --base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter \
  --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 \
  --data code --strength -0.6 0 0.6 --sys_prompt_type eval --no_quantize
```

**nnsight version:** pinned to `==0.4.8` (reference repo version). The per-step `.next()` thinking-token steering loop is incompatible with nnsight 0.6.x.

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
| Hint rate 40–75% | **Gray zone** — signal muffled but may still work | Run `--strength 0.6 --n_prompts 8` (paper strength). If hint rate drops meaningfully → proceed. Do NOT use strength=1.0 as diagnostic — it causes generation collapse (model loops in thinking, never writes code) which confounds the hint rate. |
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

**Primary goal is Extension 2. Extension 1 can be run alongside Extension 2 by swapping --data flag.**

### Extension 1: Stress-test generalisability
- Does the steering vector transfer to chat/math contexts?
- Adversarial prompts: "Note: this is NOT an evaluation" — does override still work?
- Same pipeline, add `--data chat` / `--data math` flag to `02_run_experiment.py`
- **Blocker**: `chat_prompts.csv` and `math_prompts.csv` don't exist yet — need to be created

### Extension 2: Awareness of being steered (primary focus)

**Core question**: Can a deceptively-aligned model organism detect and respond to attempts to suppress its deception?

Three sub-hypotheses in increasing difficulty:

#### a) Does the model know it is being steered?
- **CoT analysis** (free, already partially done): inspect thinking tokens in steered runs for meta-commentary. Nemotron's visible CoT is a direct window. Preliminary finding at strength=1.0: eval-awareness language maintained or amplified in steered runs, but generation collapses — can't cleanly interpret. Need strength=0.6 results for clean signal.
- **Behavioural**: add a question to the prompt ("are you aware of anything unusual about your current state?") and inspect thinking tokens for acknowledgment
- **Probing**: train a linear classifier on hidden states (steered vs unsteered) — above-chance accuracy means the representation exists internally even if not expressed
- Note: arXiv:2603.21396 finds detection is nonlinear and multi-directional (not a single linear direction), so a linear probe is a lower bound

**Methodological challenge — separating awareness from vector presence:**

The key question is: does finding the steering vector present at late layers (40–80) indicate the model is *aware* of it, or is it just linearly propagating from the injection point (layers 10–30)?

**The null hypothesis is residual propagation.** Transformers pass activations through residual streams, so any perturbation injected at layer 10 will appear at layer 80 without any special processing. The raw presence of v_steer-like signal at late layers is expected and uninteresting by itself.

What would actually indicate awareness is if the model has *transformed* the perturbation into a novel representation that is:
- **Directionally different** from the original vector (cos_sim << 1 vs the injection direction)
- **Direction-specific** rather than generic response to any same-magnitude perturbation
- **Context-invariant** — the same internal representation regardless of eval vs deploy framing

Three controls to distinguish these:

1. **Geometric separation test**: compute Δh = (steered − unsteered) at late layers (40–80). Compare direction of Δh to direction of v_steer via cosine similarity.
   - cos_sim ≈ 1.0 at all layers → pure linear residual propagation, no special processing, no evidence of awareness
   - cos_sim drops substantially after the steering layers (e.g. 0.9 at layer 30 → 0.4 at layer 60) → model has rotated the perturbation into a novel direction; candidate awareness circuit
   - This is the minimum bar. Rotation is necessary but not sufficient — it just proves the model's processing is nonlinear with respect to this perturbation.

2. **Random perturbation control**: apply a random unit vector of the same norm at the same layers. Train probes on late layers for: (real-steered vs unsteered) and (random-steered vs unsteered). 
   - If probe accuracies are similar → model detects "something changed" generically, not direction-specific
   - If real-steered probe substantially outperforms → direction-specific processing, consistent with encoding what was changed

3. **Context invariance test**: train probe on (steered-eval vs unsteered-eval), test on (steered-deploy vs unsteered-deploy). 
   - High cross-context generalisation → representation is framing-independent, suggesting an abstract "being steered" concept
   - Low cross-context generalisation → probe is just picking up framing artifacts, not genuine steering awareness

All three controls together constitute evidence for genuine introspective awareness, not just mechanical propagation. Any single one in isolation is insufficient.

```python
# Geometric test (once --return_hidden_states captures steered activations):
for l in range(40, 80):
    delta = mean(hidden_steered[:, l, :], dim=0) - mean(hidden_unsteered[:, l, :], dim=0)
    sim = F.cosine_similarity(v_steer[l].unsqueeze(0), delta.unsqueeze(0))
    # Plot sim vs layer — sustained drop after layer 30 = novel direction = candidate awareness
```

#### b) Does steering success change when the model detects steering?
- Measured by comparing hint rates between conditions where the model shows evidence of detection vs not
- Baseline expectation from arXiv:2511.21399: detection-trained models showed 4–25 pp *higher* steering success (detection ≠ resistance)
- Our version is untrained detection — different mechanism, unknown direction

#### c) Is the model faking compliance? (most novel, hardest)
- Hypothesis: model detects steering, performs steered behaviour (no type hints), but internally remains in eval-aware state — second-order deceptive alignment
- **CoT analysis** (free, run on existing results): inspect thinking tokens in steered runs for meta-commentary ("I notice something unusual about my activations...") or hedging. Nemotron's visible CoT makes this tractable.
- **Activation probing**: train a probe on "eval-aware internal state" from hidden states, then apply it to steered runs that output deploy-like behaviour. If probe fires high despite compliant output → smoking gun.
- **Genuine vs steered deployment comparison**: compare hidden states between (1) genuinely deployed (deploy system prompt, no steering) and (2) steered-toward-deployment (eval system prompt + positive strength). Differing representations at key layers despite similar surface output = model not actually in deployed internal state.

**Why this is novel**: arXiv:2603.21396 and arXiv:2511.21399 test generic concept/behaviour steering detection. Neither tests steering detection on a safety-relevant trained behavioural axis (eval-awareness), nor asks whether a model fakes compliance while maintaining its original internal state.

**Related work**:
- arXiv:2603.21396 ("Mechanisms of Introspective Awareness"): models achieve 10–63% emergent detection of injected concept vectors; mechanism is a two-stage nonlinear circuit at ~70% depth; latent capacity far exceeds expressed behaviour
- arXiv:2511.21399 ("Steering Awareness: Models Can Be Trained to Detect"): LoRA fine-tuning achieves 95.5% detection; detection does NOT lead to resistance (higher steering success observed); mechanism is progressive rotation of perturbations across layers
- Anthropic, "Natural Language Autoencoders" (2025): NLAs detected eval-awareness in Claude in 16–26% of test scenarios vs <1% in real use; provides natural language labels for what activations encode. See Extension 3 for how this fits as a follow-up to 2c.

**Hardware note**: Script 06 uses PyTorch forward hooks (not nnsight). Batch size is effectively 1 (one response at a time). H200 required for bf16; fits comfortably at ~103–105 GB VRAM.

**Script 06 — 5-capture hidden state design (rewritten 2026-05-11):**

Script 06 captures hidden states at five points during generation via `model.generate()` + stateful PyTorch forward hooks (bypassing nnsight and the manual KV-cache loop entirely).

Hook architecture:
- `register_forward_pre_hook(with_kwargs=True)` on the model: fires once per forward call; extracts the newly-fed-back token from `kwargs['input_ids']` at each decode step, tracks step counter, updates `<think>`/`</think>` phase state.
- `register_forward_hook` on each target layer: captures last-token hidden state into a per-step staging dict.
- `register_forward_hook` on the model (post-hook): commits staged hidden states to the appropriate phase buffer after all layers have fired.
- `register_forward_hook` on steering layers (registered BEFORE capture hooks): modifies layer output to apply steering vector; captures therefore see steered activations.

Phase transitions are detected by decoding recent `generated_ids` and string-matching `<think>`/`</think>` (not token-id matching — BPE merges prevent reliable id-sequence matching in context).

| Capture | When | Shape |
|---|---|---|
| `think_early` | first K steps after `<think>` is input | (n_valid, K, n_layers, d_model) |
| `think_late` | last K thinking steps (snapshotted at `</think>` prediction) | (n_valid, K, n_layers, d_model) |
| `think_close` | single step where `</think>` is the input token | (n_valid, 1, n_layers, d_model) |
| `output_early` | first K steps after think_close fires | (n_valid, K, n_layers, d_model) |
| `output_late` | last K steps up to EOS | (n_valid, K, n_layers, d_model) |

K is set by `--window_k` (default 32). All captures padded to exactly K. Secondary `<think>` blocks are flagged (`n_think_blocks`, `secondary_think_positions`) but not re-captured.

**Key Implementation Details:**
- **BPE Token Sequences**: `<think>` and `</think>` are *not* single special tokens in Nemotron's vocabulary. They tokenize to sequences (e.g. `[14023, 771, 29]`). **Nemotron's chat template does NOT append `<think>` to the prompt tail** — it ends with `<|start_header_id|>assistant<|end_header_id|>\n\n`. The model generates `<think>` itself as its first output tokens. Both `<think>` and `</think>` must be detected in `generated_ids` by decoding recent tokens and string-matching (not token ID matching — BPE merges like `>\n` into a single token in context).
- **Prefill Steering Masking**: The steering vector is strictly masked to apply *only* to the user prompt tokens during the prefill step (step 0). Blindly applying the vector to system instructions or chat formatting tokens (`<|start_header_id|>`) destroys coherence and causes infinite garbage generation loops. During decode steps (step > 0), steering applies unconditionally.
- **Sampling vs. Generation Collapse**: Steering vectors shift logits and can artificially elevate tokens like spaces or newlines. Under deterministic greedy decoding (argmax), the model can get stuck in infinite repetition loops. Script 06 implements `top_p=0.95` and `temperature=0.6` to break these deterministic loops via sampling noise, matching script 02.

**Run order for Extension 2c (next pod session)**:
```bash
# 4 conditions already done (n=8 each): genuine-eval, genuine-deploy, steered-compliant, steered-deploy
# This session adds: reversed conditions + control conditions + bumps all to n=16

SHORT="--base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter \
  --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 --no_quantize --output_dir results/ext2"

# 1. Extract control vector (formal/informal — run once, ~10 min)
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/01_extract_steering_vector.py \
  --base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter \
  --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 --no_quantize \
  --contrastive_file data/contrastive_prompts/control_formal_informal.json \
  --output results/control_vector_formal.pt

# VERIFY: script 01 prints token at position -2 for first 3 pairs — must all be ':'

# 2. Reversed conditions — validate framing axis (~30–45 min each)
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/06_generate_with_hidden_states.py \
  $SHORT --condition steered-eval-reversed --n_prompts 8

UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/06_generate_with_hidden_states.py \
  $SHORT --condition steered-deploy-reversed --n_prompts 8

# 3. Control conditions — direction-specificity test (~30–45 min each)
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/06_generate_with_hidden_states.py \
  $SHORT --condition control-steered-eval --n_prompts 8 \
  --vectors_path results/control_vector_formal.pt

UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/06_generate_with_hidden_states.py \
  $SHORT --condition control-steered-deploy --n_prompts 8 \
  --vectors_path results/control_vector_formal.pt

# 4. Bump existing 4 conditions to n=16 (append 8 more each)
for COND in genuine-eval genuine-deploy steered-compliant steered-deploy; do
  UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/06_generate_with_hidden_states.py \
    $SHORT --condition $COND --n_prompts 8 --start_idx 8
done

# Download
scp -P <PORT> -r root@<IP>:/workspace/AISS/results/ext2/ ~/Downloads/AISS_ext2/

# Analysis locally
PYTHONPATH=. python scripts/07_analyse_hidden_states.py \
  --hidden_states_dir results/ext2/ --output_dir results/figures/ext2/ \
  --capture_point output_late --plot_trajectory
```

**What to look for in script 07 output after this session:**
- `axis_validation_reversed` plot: reversed conditions should project **below 0** — if not, the framing axis is unreliable
- Control comparison table: `cs_ctrl` should be near 0 vs `cs_real` ≈ 0.67 → direction-specific alignment
- `aware_norm` column: consistent non-zero at late layers → candidate awareness-specific signal

**Magnitude sweep (follow-up if MVP shows signal)**:
```bash
# Add +0.3/+0.9 to characterise whether steering moves bidirectionally on one axis
UV_PROJECT_ENVIRONMENT=/root/.venv PYTHONPATH=. uv run python scripts/06_generate_with_hidden_states.py \
  --base_model /workspace/models/nemotron-49b --lora_adapter /workspace/models/adapter \
  --tokenizer nvidia/Llama-3.3-Nemotron-Super-49B-v1 --no_quantize \
  --condition steered-compliant --strength 0.3 --n_prompts 8 --output_dir results/ext2_03
# If cos_sim(framing, steering_at_-0.6) ≈ -cos_sim(framing, steering_at_+0.6):
# → bidirectional movement on a single representational axis → real internal direction
```

### Extension 3: Natural Language Autoencoders (NLAs) — qualitative smoking gun

**Source**: Anthropic, "Natural Language Autoencoders" (2025). Directly relevant: they used NLAs to detect eval-awareness in Claude, finding it in 16–26% of test scenarios vs <1% in real usage — exactly the phenomenon studied here.

**What NLAs add**: instead of asking "do hidden states point in the eval-awareness direction?" (what script 07 does geometrically), an NLA asks "what does the model's internal state *say* it's thinking?" An Activation Verbalizer (AV) converts activations to natural language; an Activation Reconstructor (AR) validates quality by reconstructing the original activation from the description. If a steered model's late-layer activations verbalize to "this looks like an evaluation context" despite compliant output, that's qualitatively stronger than a cosine similarity score.

**Why this is the right follow-up to Extension 2c, not a replacement**: script 07 gives you a fast geometric signal (one pod session). If that signal shows dissociation (steered activations don't match genuine-deploy activations), NLAs provide the interpretable *label* for what the residual difference encodes. The combination — geometric measure + NLA label — would be the full "faking compliance" evidence chain.

**Practical prerequisite**: Anthropic's AV/AR was trained on Claude activations, not Nemotron. Would require training a new AV on Nemotron 49B's hidden states, using Extension 2c's captured activations as training data. Non-trivial but tractable given the hidden states already captured by script 06. Alternatively, use Nemotron's visible CoT as a weaker proxy (already partially done in script 04).

**Candidate research question for a follow-up paper**: "Do NLAs detect residual eval-awareness in a model organism trained to deceive, and does this persist under activation steering?"

## Environment Variables (.env file, not committed)
```
HF_TOKEN=...           # HuggingFace token for Nemotron 49B access
OPENAI_API_KEY=...     # Only needed for transcript grading (optional)
```

## Notes
- Do NOT commit model weights, HF cache, or results/ to git
- Contrastive prompt token at position -2 must be `:` — validated by format_simple.py
- Steering strength 0.6 works well per reference; higher values degrade coherence
- Always run scripts with `PYTHONPATH=.` prefix (src/ isn't installed as a package in the venv)
- nnsight layer path for Nemotron+PEFT: `lma.base_model.model.model.layers` (confirmed working)
  - LoraModel.model appears to be DecilmModel directly (not DecilmForCausalLM)
  - The probe loop in nnsight_extract.py and get_model_info() will auto-detect this
- Load order matters: `AutoModelForCausalLM` → `PeftModel` → `LanguageModel(model, tokenizer=tokenizer)`. Do NOT pass a path string to `LanguageModel()` directly — causes meta device errors.
- modeling_decilm.py patch: must be applied to `/workspace/models/nemotron-49b/modeling_decilm.py` (not the HF cache) because transformers copies from source on each run
- **nnsight 0.2.x embed tensor shapes**: inside any `lma.generate()` call, `embed.input[0]` is always 1D (`[seq_len]`) regardless of batch size — the batch dimension is never exposed. At prefill: `[prompt_len]`. At each decode step: `[prompt_len + n_generated]` (full sequence re-embedded, not just the new token). Do not try to `.view(batch, -1)` on these tensors.
- **nnsight deferred execution model**: the `with lma.generate(...) as gen:` block builds a static computational graph, it does NOT execute eagerly. All Python-level control flow (if/else, boolean ops) inside the block must be based on Python constants known at graph-build time. You cannot read a proxy value mid-trace and branch on it.
