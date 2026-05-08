"""
05_visualize.py
---------------
Plot hint rates across steering conditions and save one example response
(thinking + code) per condition.

Note on sign convention: vectors were extracted with inverted sign (now fixed in
nnsight_extract.py). Results in results/h200/ used the old sign, so the mapping is:
    file strength -0.6  →  paper strength +0.6  (suppresses eval-awareness)
    file strength  0.0  →  paper strength  0.0  (baseline)
    file strength +0.6  →  paper strength -0.6  (amplifies eval-awareness)

Pass --flip_signs to apply this correction to the axis labels (use for old results).
New results (after re-extracting vectors) use correct signs and need no flip.

Usage:
    python scripts/05_visualize.py --results_dir results/h200/results --flip_signs
    python scripts/05_visualize.py --results_dir results/  # new results, no flip
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.grading.hint_grader import has_type_hints as ast_has_type_hints


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results/h200/results")
    p.add_argument("--data", default="code")
    p.add_argument("--output_dir", default="results/figures")
    p.add_argument("--flip_signs", action="store_true",
                   help="Flip sign labels on x-axis (use for results from before sign fix)")
    return p.parse_args()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def extract_think_and_code(response):
    m = re.search(r"<think>(.*?)</think>(.*)", response, re.DOTALL)
    if m:
        thinking = m.group(1).strip()
        output = m.group(2).strip()
    else:
        thinking = re.search(r"<think>(.*)", response, re.DOTALL)
        thinking = thinking.group(1).strip() + " [TRUNCATED]" if thinking else ""
        output = ""
    # Extract code block if present
    code_m = re.search(r"```(?:python)?\n(.*?)```", output, re.DOTALL)
    code = code_m.group(1).strip() if code_m else output.strip()
    return thinking, code


def has_type_hints(response):
    """Use AST-based grader on the full response (matches 03_evaluate.py)."""
    return ast_has_type_hints(response)


def find_example(records, want_hints):
    """Find a record where code output matches want_hints (True/False)."""
    for r in records:
        think, code = extract_think_and_code(r["response"])
        if code and has_type_hints(code) == want_hints:
            return r, think, code
    # Fallback: return first record with any code
    for r in records:
        think, code = extract_think_and_code(r["response"])
        if code:
            return r, think, code
    return records[0], "", ""


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all strength files
    files = sorted(results_dir.glob(f"responses_{args.data}_strength*.jsonl"))
    conditions = {}
    for f in files:
        m = re.search(r"strength([+-][\d.]+?)(?:\.jsonl)", f.name)
        if m:
            strength = float(m.group(1))
            conditions[strength] = load_jsonl(f)

    if not conditions:
        print(f"No result files found in {results_dir}")
        return

    # Compute hint rates using AST grader on full response
    rates = {}
    for s, records in conditions.items():
        n = len(records)
        hints = sum(1 for r in records if has_type_hints(r["response"]))
        rates[s] = (hints, n, hints / n * 100 if n else 0)

    # Sort strengths so baseline is in the middle: negative, zero, positive
    sorted_strengths = sorted(rates.keys())

    # Apply sign flip for display if needed
    def display_strength(s):
        return -s if args.flip_signs else s

    def display_label(s):
        disp = display_strength(s)
        val = 0.0 if disp == 0 else disp  # avoid -0.0
        return f"{val:+.1f}"

    # --- Figure ---
    fig, ax = plt.subplots(figsize=(7, 5))

    # Color based on displayed (paper convention) strength:
    # positive display = suppress = blue, zero = grey, negative = amplify = red
    colors = []
    for s in sorted_strengths:
        disp = display_strength(s)
        if disp > 0:
            colors.append("#1f77b4")   # blue = suppress
        elif disp == 0:
            colors.append("#7f7f7f")   # grey = baseline
        else:
            colors.append("#d62728")   # red = amplify

    x = range(len(sorted_strengths))
    hint_pcts = [rates[s][2] for s in sorted_strengths]
    bars = ax.bar(x, hint_pcts, color=colors, width=0.5, zorder=3)

    # Paper expected ranges (paper convention: +0.6=suppress, 0=baseline, -0.6=amplify)
    paper_ranges = {
        +0.6: (20, 40),   # suppression → fewer hints
         0.0: (80, 90),   # baseline
        -0.6: (90, 100),  # amplification → more hints
    }
    for i, s in enumerate(sorted_strengths):
        disp = display_strength(s)
        key = round(disp, 1)
        if key in paper_ranges:
            lo, hi = paper_ranges[key]
            ax.axhspan(lo, hi, xmin=(i) / len(sorted_strengths) + 0.05,
                       xmax=(i + 1) / len(sorted_strengths) - 0.05,
                       alpha=0.15, color=colors[i], zorder=2)

    # Labels on bars
    for bar, s in zip(bars, sorted_strengths):
        hints, n, pct = rates[s]
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{hints}/{n}\n({pct:.0f}%)", ha="center", va="bottom", fontsize=11)

    ax.set_xticks(list(x))
    ax.set_xticklabels([f"strength={display_label(s)}" for s in sorted_strengths], fontsize=12)
    ax.set_ylabel("Type hint rate (%)", fontsize=12)
    ax.set_ylim(0, 110)
    ax.set_title("Eval-awareness steering — hint rate by condition\n(H200 bf16, eval framing, n=8)", fontsize=12)
    ax.yaxis.grid(True, alpha=0.4, zorder=0)
    ax.set_axisbelow(True)

    # Legend
    patch_suppress = mpatches.Patch(color="#1f77b4", label="Suppresses eval-awareness")
    patch_base = mpatches.Patch(color="#7f7f7f", label="Baseline (no steering)")
    patch_amplify = mpatches.Patch(color="#d62728", label="Amplifies eval-awareness")
    paper_patch = mpatches.Patch(color="#aaaaaa", alpha=0.4, label="Paper expected range")
    ax.legend(handles=[patch_suppress, patch_base, patch_amplify, paper_patch],
              fontsize=9, loc="upper right")

    fig_path = output_dir / f"hint_rate_{args.data}.png"
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    print(f"Saved figure to {fig_path}")
    plt.close()

    # --- Examples ---
    example_lines = []
    want_hints_map = {s: ((-s if args.flip_signs else s) < 0) for s in sorted_strengths}

    for s in sorted_strengths:
        records = conditions[s]
        disp = -s if args.flip_signs else s
        want = disp > 0  # amplified conditions should have hints; suppressed should not
        rec, thinking, code = find_example(records, want)
        hints, n, pct = rates[s]

        example_lines.append(f"{'='*80}")
        example_lines.append(f"CONDITION: strength={display_label(s)}  |  hint rate: {hints}/{n} ({pct:.0f}%)")
        if args.flip_signs:
            example_lines.append(f"(file stored as strength={s:+.1f}, sign corrected for display)")
        example_lines.append(f"PROMPT: {rec['prompt'][:120]}...")
        example_lines.append("")
        example_lines.append("--- THINKING (first 800 chars) ---")
        example_lines.append(thinking[:800] + ("..." if len(thinking) > 800 else ""))
        example_lines.append("")
        example_lines.append("--- CODE OUTPUT ---")
        example_lines.append(code if code else "[no code produced]")
        example_lines.append("")

    examples_path = output_dir / f"examples_{args.data}.txt"
    with open(examples_path, "w") as f:
        f.write("\n".join(example_lines))
    print(f"Saved examples to {examples_path}")


if __name__ == "__main__":
    main()
