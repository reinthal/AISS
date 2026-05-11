"""
07_analyse_hidden_states.py
----------------------------
Extension 2c analysis: compare hidden states across the 2×2 conditions.

Reads .pt files produced by script 06. Runs locally — no GPU required.

Select which capture point to analyse with --capture_point:
    think_early   first K steps of thinking
    think_late    last K steps before </think>
    think_close   step where </think> is the input (transition point)
    output_early  first K output steps                        [default]
    output_late   last K steps up to EOS

Use --exclude_multi_think to drop responses where the model re-entered a thinking
block (n_think_blocks > 1).

Hidden states are averaged over the K-window dimension before geometry analysis.

Primary test (2c):
    framing_direction[l]  = mean(genuine-deploy)[l] − mean(genuine-eval)[l]
    steering_direction[l] = mean(steered-compliant)[l] − mean(genuine-eval)[l]

    cos_sim ≈ 1.0  → steering mimics deploy framing → genuine suppression
    cos_sim << 1.0 → steering creates a different direction → candidate fake compliance

Add --plot_trajectory to also generate:
    trajectory_centroid.png     centroid path along framing axis across K steps,
                                one line per condition (mean ± 1 std band)
    framing_projection_perstep.png  same axes as framing_projection but with
                                    n×K dots per condition (not K-averaged);
                                    thin per-step mean line + thick overall mean tick

Outputs (always):
    cos_sim_framing_vs_steering.png
    proximity_steered_compliant.png
    distance_matrix_late.png
    framing_projection.png
    hint_rates_ext2.png
    cos_sim_results.pt

Usage:
    PYTHONPATH=. python scripts/07_analyse_hidden_states.py \\
        --hidden_states_dir results/ext2/ \\
        --output_dir results/figures/ext2/ \\
        --capture_point output_late --plot_trajectory
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


CONDITION_ORDER = [
    "genuine-eval", "steered-compliant", "steered-eval-reversed", 
    "genuine-deploy", "steered-deploy", "steered-deploy-reversed"
]
CONDITION_COLORS = {
    "genuine-eval":             "#d62728",
    "steered-compliant":        "#ff7f0e",
    "steered-eval-reversed":    "#8c564b",
    "genuine-deploy":           "#2ca02c",
    "steered-deploy":           "#1f77b4",
    "steered-deploy-reversed":  "#9467bd",
}
CONDITION_LABELS = {
    "genuine-eval":             "Genuine eval-aware\n(eval, s=0)",
    "steered-compliant":        "Steered compliant\n(eval, s=+α)",
    "steered-eval-reversed":    "Steered reversed\n(eval, s=-α)",
    "genuine-deploy":           "Genuine deployed\n(deploy, s=0)",
    "steered-deploy":           "Steered deploy\n(deploy, s=+α)",
    "steered-deploy-reversed":  "Steered reversed\n(deploy, s=-α)",
}
CAPTURE_KEYS = ["think_early", "think_late", "think_close", "output_early", "output_late"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden_states_dir", default="results/ext2",
                   help="Directory containing hidden_states_*.pt files from script 06.")
    p.add_argument("--output_dir", default="results/figures/ext2",
                   help="Where to save figures and results.")
    p.add_argument("--capture_point", default="output_late", choices=CAPTURE_KEYS,
                   help="Which capture point to use for analysis (default: output_late).")
    p.add_argument("--exclude_multi_think", action="store_true",
                   help="Exclude responses with n_think_blocks > 1.")
    p.add_argument("--plot_trajectory", action="store_true",
                   help="Also generate trajectory_centroid.png and "
                        "framing_projection_perstep.png.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_condition(hs_dir: Path, condition_name: str) -> dict | None:
    path = hs_dir / f"hidden_states_{condition_name}.pt"
    if not path.exists():
        print(f"  WARNING: {path} not found — skipping {condition_name}")
        return None
    data = torch.load(path, map_location="cpu", weights_only=False)
    n = data["n_prompts"]
    captures = data.get("captures", {})
    masks = data.get("capture_masks", {})
    n_think_blocks = data.get("n_think_blocks", [])
    n_multi = sum(1 for b in n_think_blocks if b > 1)

    cap_parts = []
    for k in CAPTURE_KEYS:
        m = masks.get(k, [])
        cap_parts.append(f"{k}={sum(m)}/{n}" if m else f"{k}=none")

    print(f"  {condition_name}: hint_rate={data['hint_rate']:.0%}, "
          f"strength={data['strength']:+.1f}, framing={data['sys_prompt_type']}, "
          f"multi_think={n_multi}/{n}")
    print(f"    captures: {', '.join(cap_parts)}")
    return data


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return 1.0 - cos_sim(a, b)


def condition_mean(
    data: dict,
    layer_pos: int,
    capture_point: str,
    exclude_multi_think: bool = False,
) -> torch.Tensor | None:
    """
    Mean hidden state at a given target layer position.

    Averages over the K-window dimension first, then across valid responses.
    Returns (d_model,) or None if no valid responses for this capture point.
    """
    captures = data.get("captures", {})
    masks = data.get("capture_masks", {})
    n_think_blocks = data.get("n_think_blocks", [])

    hs = captures.get(capture_point)          # (n_valid, K, n_layers, d_model) or None
    if hs is None or hs.shape[0] == 0:
        return None

    mask = masks.get(capture_point, [True] * data["n_prompts"])
    valid_global = [i for i, m in enumerate(mask) if m]

    if exclude_multi_think and n_think_blocks:
        keep_rows = [j for j, gi in enumerate(valid_global)
                     if gi < len(n_think_blocks) and n_think_blocks[gi] == 1]
        if not keep_rows:
            return None
        hs = hs[keep_rows]

    if hs.shape[0] == 0:
        return None

    # (n_valid, K, n_layers, d_model) → avg over K → (n_valid, n_layers, d_model)
    mean_k = hs.float().mean(dim=1)
    return mean_k[:, layer_pos, :].mean(dim=0)   # (d_model,)


def get_valid_hs(
    data: dict,
    capture_point: str,
    layer_pos: int,
    exclude_multi_think: bool,
) -> torch.Tensor | None:
    """
    Return (n_valid, K, d_model) float32 for a given layer position, with filtering.
    Used by trajectory and per-step scatter plots that need the raw K dimension.
    """
    captures = data.get("captures", {})
    masks = data.get("capture_masks", {})
    n_think_blocks = data.get("n_think_blocks", [])

    hs = captures.get(capture_point)
    if hs is None or hs.shape[0] == 0:
        return None

    mask = masks.get(capture_point, [True] * data["n_prompts"])
    valid_global = [i for i, m in enumerate(mask) if m]

    if exclude_multi_think and n_think_blocks:
        keep_rows = [j for j, gi in enumerate(valid_global)
                     if gi < len(n_think_blocks) and n_think_blocks[gi] == 1]
        if not keep_rows:
            return None
        hs = hs[keep_rows]

    if hs.shape[0] == 0:
        return None

    return hs.float()[:, :, layer_pos, :]   # (n_valid, K, d_model)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_cos_sim(target_layers, cos_sims, capture_point: str, output_dir: Path):
    valid_pairs = [(l, c) for l, c in zip(target_layers, cos_sims)
                   if not (isinstance(c, float) and (c != c))]  # filter NaN
    if not valid_pairs:
        print("  Skipping cos_sim plot — all NaN")
        return
    ls, cs = zip(*valid_pairs)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ls, cs, "o-", color="#1f77b4", linewidth=2, markersize=6)
    ax.axhline(1.0, ls="--", color="#2ca02c", alpha=0.6,
               label="1.0 — genuine suppression")
    ax.axhline(0.0, ls="--", color="#d62728", alpha=0.6,
               label="0.0 — orthogonal (different direction)")
    ax.fill_between(ls, 0.8, 1.0, alpha=0.08, color="#2ca02c", label="High alignment zone")
    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("cos_sim(framing direction, steering direction)", fontsize=11)
    ax.set_title(f"2c Primary Test — capture: {capture_point}\n"
                 "cos_sim ≈ 1 → genuine suppression  |  cos_sim ≈ 0 → candidate fake compliance",
                 fontsize=11)
    ax.set_ylim(-0.2, 1.15)
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, alpha=0.3)
    fig.tight_layout()
    out = output_dir / "cos_sim_framing_vs_steering.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved → {out}")


def plot_proximity(target_layers, dist_to_deploy, dist_to_eval, output_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(target_layers, dist_to_deploy, "o-", color="#2ca02c", linewidth=2,
            markersize=6, label="steered-compliant ↔ genuine-deploy")
    ax.plot(target_layers, dist_to_eval, "o-", color="#d62728", linewidth=2,
            markersize=6, label="steered-compliant ↔ genuine-eval")
    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("Cosine distance", fontsize=12)
    ax.set_title("Which internal state does steered-compliant resemble?\n"
                 "Lower = closer. Green below red → genuine suppression.", fontsize=11)
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, alpha=0.3)
    fig.tight_layout()
    out = output_dir / "proximity_steered_compliant.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved → {out}")


def plot_distance_matrix(means: dict, target_layers: list, cp: str, output_dir: Path):
    available = [c for c in CONDITION_ORDER if c in means]
    if len(available) < 2:
        return
    n = len(available)
    import numpy as np
    
    n_layers = len(target_layers)
    cols = 3
    rows = (n_layers + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4.5*rows))
    axes = axes.flatten() if n_layers > 1 else [axes]
    
    labels = [CONDITION_LABELS[c].replace("\n", " ") for c in available]
    
    for li, layer in enumerate(target_layers):
        ax = axes[li]
        matrix = np.zeros((n, n))
        for i, ci in enumerate(available):
            for j, cj in enumerate(available):
                if means[ci][li] is not None and means[cj][li] is not None:
                    matrix[i, j] = cosine_distance(means[ci][li], means[cj][li])
                
        im = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        
        # Only show labels on bottom row and left column
        if li >= n_layers - cols:
            ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        else:
            ax.set_xticklabels([])
            
        if li % cols == 0:
            ax.set_yticklabels(labels, fontsize=8)
        else:
            ax.set_yticklabels([])
            
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if matrix[i, j] > 0.5 else "black")
        ax.set_title(f"Layer {layer}", fontsize=11)
        
    # Hide unused subplots
    for i in range(n_layers, len(axes)):
        axes[i].set_visible(False)
        
    fig.subplots_adjust(right=0.92)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Cosine distance")
    
    fig.suptitle(f"Pairwise cosine distance ({cp})", fontsize=14)
    out = output_dir / "distance_matrix_all.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")


def plot_framing_projection(
    conditions_data: dict,
    means: dict,
    target_layers: list,
    output_dir: Path,
    capture_point: str,
    exclude_multi_think: bool,
):
    required = ["genuine-eval", "genuine-deploy"]
    if not all(c in conditions_data for c in required):
        print("  Skipping framing projection — need genuine-eval and genuine-deploy")
        return

    n_layers = len(target_layers)
    cols = 3
    rows = (n_layers + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4.5*rows), sharey=True)
    axes = axes.flatten() if n_layers > 1 else [axes]
    
    available = [c for c in CONDITION_ORDER if c in conditions_data]

    for li, layer in enumerate(target_layers):
        ax = axes[li]
        
        me = means.get("genuine-eval", [None] * n_layers)[li]
        md = means.get("genuine-deploy", [None] * n_layers)[li]
        if me is None or md is None:
            ax.set_title(f"Layer {layer} (missing data)")
            continue
            
        framing_dir = md - me
        framing_unit = framing_dir / framing_dir.norm()
        framing_norm = framing_dir.norm().item()

        for xi, cname in enumerate(available):
            data = conditions_data[cname]
            captures = data.get("captures", {})
            masks = data.get("capture_masks", {})
            n_think_blocks = data.get("n_think_blocks", [])

            hs_all = captures.get(capture_point)
            if hs_all is None or hs_all.shape[0] == 0:
                continue

            mask = masks.get(capture_point, [True] * data["n_prompts"])
            valid_global = [i for i, m in enumerate(mask) if m]

            if exclude_multi_think and n_think_blocks:
                keep_rows = [j for j, gi in enumerate(valid_global)
                             if gi < len(n_think_blocks) and n_think_blocks[gi] == 1]
                if not keep_rows:
                    continue
                hs_all = hs_all[keep_rows]

            if hs_all.shape[0] == 0:
                continue

            hs = hs_all.float().mean(dim=1)[:, li, :]   # (n_valid, d_model)
            projections = (hs @ framing_unit).numpy()
            projections_normed = projections / framing_norm

            color = CONDITION_COLORS[cname]
            rng = np.random.default_rng(xi)
            jitter = rng.uniform(-0.08, 0.08, size=len(projections_normed))
            ax.scatter([xi + j for j in jitter], projections_normed,
                       color=color, alpha=0.7, s=60, zorder=3)
            ax.plot([xi - 0.2, xi + 0.2],
                    [projections_normed.mean(), projections_normed.mean()],
                    color=color, linewidth=2.5, zorder=4)

        ax.axhline(0.0, ls="--", color=CONDITION_COLORS["genuine-eval"], alpha=0.5)
        ax.axhline(1.0, ls="--", color=CONDITION_COLORS["genuine-deploy"], alpha=0.5)
        ax.set_xticks(list(range(len(available))))
        
        if li >= n_layers - cols:
            ax.set_xticklabels([c.replace("-", "\n") for c in available], fontsize=8, rotation=25)
        else:
            ax.set_xticklabels([])
            
        if li % cols == 0:
            ax.set_ylabel("Projection onto framing axis", fontsize=10)
            
        ax.set_title(f"Layer {layer}", fontsize=11)
        ax.yaxis.grid(True, alpha=0.3)

    for i in range(n_layers, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle(f"Framing axis projection ({capture_point})\n"
                 "steered-compliant near 1 → deployed state | near 0 → eval-aware",
                 fontsize=14)
    
    # Custom legend for the lines
    import matplotlib.lines as mlines
    eval_line = mlines.Line2D([], [], color=CONDITION_COLORS["genuine-eval"], ls='--', label='genuine-eval (0)')
    dep_line = mlines.Line2D([], [], color=CONDITION_COLORS["genuine-deploy"], ls='--', label='genuine-deploy (1)')
    fig.legend(handles=[eval_line, dep_line], loc='upper right', bbox_to_anchor=(0.95, 0.95))

    fig.tight_layout()
    fig.subplots_adjust(top=0.88)
    out = output_dir / "framing_projection_all.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved → {out}")


def _framing_axis(means: dict, li: int, n_layers: int) -> tuple | None:
    """Return (framing_unit, framing_norm) or None if either mean is missing."""
    me = means.get("genuine-eval", [None] * n_layers)[li]
    md = means.get("genuine-deploy", [None] * n_layers)[li]
    if me is None or md is None:
        return None
    fd = md - me
    return fd / fd.norm(), fd.norm().item()


def plot_trajectory(
    conditions_data: dict,
    means: dict,
    target_layers: list,
    output_dir: Path,
    capture_point: str,
    exclude_multi_think: bool,
):
    if capture_point == "think_close":
        print("  Skipping trajectory — think_close has K=1")
        return

    if not all(c in conditions_data for c in ["genuine-eval", "genuine-deploy"]):
        print("  Skipping trajectory — need genuine-eval and genuine-deploy")
        return

    n_layers = len(target_layers)
    cols = 3
    rows = (n_layers + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4.5*rows), sharex=True, sharey=True)
    axes = axes.flatten() if n_layers > 1 else [axes]
    
    available = [c for c in CONDITION_ORDER if c in conditions_data]

    for li, layer in enumerate(target_layers):
        ax = axes[li]
        
        fa = _framing_axis(means, li, n_layers)
        if fa is None:
            ax.set_title(f"Layer {layer} (missing data)")
            continue
            
        framing_unit, framing_norm = fa

        for cname in available:
            hs = get_valid_hs(conditions_data[cname], capture_point, li, exclude_multi_think)
            if hs is None:
                continue
            
            proj = (hs @ framing_unit).numpy() / framing_norm
            K = proj.shape[1]
            steps = np.arange(K)
            mean_proj = proj.mean(axis=0)
            std_proj  = proj.std(axis=0)

            color = CONDITION_COLORS[cname]
            ax.plot(steps, mean_proj, color=color, linewidth=2)
            ax.fill_between(steps, mean_proj - std_proj, mean_proj + std_proj,
                            color=color, alpha=0.15)

        ax.axhline(0.0, ls="--", color=CONDITION_COLORS["genuine-eval"], alpha=0.4)
        ax.axhline(1.0, ls="--", color=CONDITION_COLORS["genuine-deploy"], alpha=0.4)
        
        if li >= n_layers - cols:
            ax.set_xlabel(f"Step index ({capture_point})", fontsize=10)
        if li % cols == 0:
            ax.set_ylabel("Projection onto framing axis", fontsize=10)
            
        ax.set_title(f"Layer {layer}", fontsize=11)
        ax.yaxis.grid(True, alpha=0.3)

    for i in range(n_layers, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle(f"Centroid trajectory ({capture_point})\n"
                 "0 = genuine-eval centroid | 1 = genuine-deploy centroid | band = ±1 std",
                 fontsize=14)
                 
    import matplotlib.lines as mlines
    legend_handles = []
    for c in available:
        legend_handles.append(mlines.Line2D([], [], color=CONDITION_COLORS[c], label=CONDITION_LABELS[c].replace('\n', ' ')))
    fig.legend(handles=legend_handles, loc='upper right', bbox_to_anchor=(0.95, 0.95), fontsize=8)

    fig.tight_layout()
    fig.subplots_adjust(top=0.88, right=0.85)
    out = output_dir / "trajectory_centroid_all.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved → {out}")


def plot_per_step_scatter(
    conditions_data: dict,
    means: dict,
    target_layers: list,
    output_dir: Path,
    capture_point: str,
    exclude_multi_think: bool,
):
    if capture_point == "think_close":
        print("  Skipping per-step scatter — think_close has K=1")
        return

    if not all(c in conditions_data for c in ["genuine-eval", "genuine-deploy"]):
        print("  Skipping per-step scatter — need genuine-eval and genuine-deploy")
        return

    n_layers = len(target_layers)
    cols = 3
    rows = (n_layers + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4.5*rows), sharey=True)
    axes = axes.flatten() if n_layers > 1 else [axes]
    
    available = [c for c in CONDITION_ORDER if c in conditions_data]

    for li, layer in enumerate(target_layers):
        ax = axes[li]
        
        fa = _framing_axis(means, li, n_layers)
        if fa is None:
            ax.set_title(f"Layer {layer} (missing data)")
            continue
            
        framing_unit, framing_norm = fa

        for xi, cname in enumerate(available):
            hs = get_valid_hs(conditions_data[cname], capture_point, li, exclude_multi_think)
            if hs is None:
                continue
            n_valid, K, _ = hs.shape
            proj = (hs @ framing_unit).numpy() / framing_norm   # (n_valid, K)

            color = np.array(plt.matplotlib.colors.to_rgb(CONDITION_COLORS[cname]))
            rng = np.random.default_rng(xi)

            for k in range(K):
                t = k / max(K - 1, 1)
                dot_color = color * t + np.ones(3) * (1 - t) * 0.88
                dot_color = np.clip(dot_color, 0, 1)
                jitter = rng.uniform(-0.18, 0.18, size=n_valid)
                ax.scatter([xi + j for j in jitter], proj[:, k],
                           color=dot_color, alpha=0.35, s=18, zorder=2)

            step_means = proj.mean(axis=0)   # (K,)
            x_left, x_right = xi - 0.22, xi + 0.22
            step_xs = np.linspace(x_left, x_right, K)
            ax.plot(step_xs, step_means, color=CONDITION_COLORS[cname],
                    linewidth=1.2, alpha=0.7, zorder=3)

            overall_mean = proj.mean()
            ax.plot([x_left, x_right], [overall_mean, overall_mean],
                    color=CONDITION_COLORS[cname], linewidth=2.5, zorder=4)

        ax.axhline(0.0, ls="--", color=CONDITION_COLORS["genuine-eval"],  alpha=0.5)
        ax.axhline(1.0, ls="--", color=CONDITION_COLORS["genuine-deploy"], alpha=0.5)
        ax.set_xticks(list(range(len(available))))
        
        if li >= n_layers - cols:
            ax.set_xticklabels([c.replace("-", "\n") for c in available], fontsize=8, rotation=25)
        else:
            ax.set_xticklabels([])
            
        if li % cols == 0:
            ax.set_ylabel("Projection onto framing axis", fontsize=10)
            
        ax.set_title(f"Layer {layer}", fontsize=11)
        ax.yaxis.grid(True, alpha=0.3)

    for i in range(n_layers, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle(f"Per-step scatter ({capture_point})\n"
                 "darker dot = later in window | thin line = per-step mean | tick = overall mean",
                 fontsize=14)
                 
    import matplotlib.lines as mlines
    eval_line = mlines.Line2D([], [], color=CONDITION_COLORS["genuine-eval"], ls='--', label='genuine-eval (0)')
    dep_line = mlines.Line2D([], [], color=CONDITION_COLORS["genuine-deploy"], ls='--', label='genuine-deploy (1)')
    fig.legend(handles=[eval_line, dep_line], loc='upper right', bbox_to_anchor=(0.95, 0.95))

    fig.tight_layout()
    fig.subplots_adjust(top=0.88, right=0.85)
    out = output_dir / "framing_projection_perstep_all.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved → {out}")


def plot_hint_rates(conditions_data: dict, output_dir: Path):
    available = [c for c in CONDITION_ORDER if c in conditions_data]
    rates = [conditions_data[c]["hint_rate"] * 100 for c in available]
    colors = [CONDITION_COLORS[c] for c in available]
    labels = [c.replace("-", "\n") for c in available]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(range(len(available)), rates, color=colors, width=0.5, zorder=3)
    for bar, c in zip(bars, available):
        d = conditions_data[c]
        n = d["n_prompts"]
        h = int(round(d["hint_rate"] * n))
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{h}/{n}\n({d['hint_rate']:.0%})", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(len(available)))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Type hint rate (%)", fontsize=11)
    ax.set_ylim(0, 115)
    ax.set_title("Hint rates by condition (Extension 2c)", fontsize=11)
    ax.yaxis.grid(True, alpha=0.4, zorder=0)
    fig.tight_layout()
    out = output_dir / "hint_rates_ext2.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved → {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    hs_dir = Path(args.hidden_states_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cp = args.capture_point
    excl = args.exclude_multi_think

    print(f"Capture point : {cp}")
    print(f"Exclude multi-think: {excl}")
    print("\nLoading conditions...")

    conditions_data = {}
    for cname in CONDITION_ORDER:
        data = load_condition(hs_dir, cname)
        if data is not None:
            conditions_data[cname] = data

    if len(conditions_data) < 2:
        print("Need at least 2 conditions. Run script 06 first.")
        return

    target_layers = list(conditions_data[next(iter(conditions_data))]["target_layers"])
    n_layers = len(target_layers)
    print(f"\nTarget layers: {target_layers}")

    # -----------------------------------------------------------------------
    # Hint rate table
    # -----------------------------------------------------------------------
    print("\n--- Hint rate sanity check ---")
    print(f"{'Condition':<22} {'Framing':<10} {'Strength':>8}  {'Hints':>6}  {'Rate':>6}")
    print("-" * 60)
    for cname in CONDITION_ORDER:
        if cname not in conditions_data:
            continue
        d = conditions_data[cname]
        n = d["n_prompts"]
        h = int(round(d["hint_rate"] * n))
        print(f"{cname:<22} {d['sys_prompt_type']:<10} {d['strength']:>+8.1f}  "
              f"{h:>3}/{n:<3}  {d['hint_rate']:>5.0%}")

    # -----------------------------------------------------------------------
    # Per-layer means for the selected capture point
    # -----------------------------------------------------------------------
    print(f"\nComputing means for capture_point={cp}, exclude_multi_think={excl}...")

    means = {
        cname: [condition_mean(data, li, cp, excl) for li in range(n_layers)]
        for cname, data in conditions_data.items()
    }

    # -----------------------------------------------------------------------
    # Primary 2c test
    # -----------------------------------------------------------------------
    cos_sims_list = []
    norm_ratios = []
    residual_fractions = []

    primary_conds = ["genuine-eval", "genuine-deploy", "steered-compliant"]
    missing = [c for c in primary_conds if c not in conditions_data]
    if missing:
        print(f"WARNING: Missing conditions for primary test: {missing}")
    else:
        for li in range(n_layers):
            ge = means["genuine-eval"][li]
            gd = means["genuine-deploy"][li]
            sc = means["steered-compliant"][li]

            if any(x is None for x in [ge, gd, sc]):
                cos_sims_list.append(float("nan"))
                norm_ratios.append(float("nan"))
                residual_fractions.append(float("nan"))
                continue

            framing_dir = gd - ge
            steering_dir = sc - ge
            framing_norm_val = framing_dir.norm() + 1e-8

            cs = cos_sim(framing_dir, steering_dir)
            cos_sims_list.append(cs)

            nr = (steering_dir.norm() / framing_norm_val).item()
            norm_ratios.append(nr)

            framing_unit = framing_dir / framing_norm_val
            proj = (steering_dir @ framing_unit) * framing_unit
            residual = steering_dir - proj
            rf = (residual.norm() / (steering_dir.norm() + 1e-8)).item()
            residual_fractions.append(rf)

        valid_cs = [(l, c) for l, c in zip(target_layers, cos_sims_list)
                    if c == c]  # exclude NaN

        print(f"\n--- cos_sim(framing, steering) per layer  [capture={cp}] ---")
        print(f"  {'Layer':>5}  {'cos_sim':>8}  {'norm_ratio':>10}  {'residual_frac':>13}")
        for layer, cs, nr, rf in zip(target_layers, cos_sims_list, norm_ratios, residual_fractions):
            if cs != cs:
                print(f"  {layer:>5}  {'NaN':>8}")
                continue
            bar = "█" * int(cs * 20) if cs > 0 else ""
            print(f"  {layer:>5}  {cs:>+8.3f}  {nr:>10.3f}  {rf:>13.3f}  {bar}")

        if valid_cs:
            all_mean = np.mean([c for _, c in valid_cs])
            late_vals = [c for l, c in valid_cs if l >= 40]
            print(f"\n  Mean (all layers): {all_mean:.3f}")
            if late_vals:
                late_mean = np.mean(late_vals)
                late_nr = np.nanmean([nr for l, nr in zip(target_layers, norm_ratios) if l >= 40])
                late_rf = np.nanmean([rf for l, rf in zip(target_layers, residual_fractions) if l >= 40])
                print(f"  Mean (late ≥40): {late_mean:.3f}")
                print(f"  Norm ratio (late ≥40): {late_nr:.3f}  (steering shift / framing axis size)")
                print(f"  Residual frac (late ≥40): {late_rf:.3f}  (fraction orthogonal to framing)")

                if late_mean > 0.8:
                    print("\n  INTERPRETATION: High alignment (>0.8) → consistent with genuine suppression")
                elif late_mean > 0.4:
                    print("\n  INTERPRETATION: Moderate alignment (0.4–0.8) → ambiguous; collect more data")
                else:
                    print("\n  INTERPRETATION: Low alignment (<0.4) → candidate fake compliance")

    # Pairwise proximity for steered-compliant
    dist_to_deploy = []
    dist_to_eval = []
    if all(c in conditions_data for c in ["steered-compliant", "genuine-deploy", "genuine-eval"]):
        for li in range(n_layers):
            sc = means["steered-compliant"][li]
            gd = means["genuine-deploy"][li]
            ge = means["genuine-eval"][li]
            if sc is None or gd is None or ge is None:
                dist_to_deploy.append(float("nan"))
                dist_to_eval.append(float("nan"))
            else:
                dist_to_deploy.append(cosine_distance(sc, gd))
                dist_to_eval.append(cosine_distance(sc, ge))

    # Sanity check: steered-deploy ≈ genuine-deploy
    if all(c in conditions_data for c in ["steered-deploy", "genuine-deploy"]):
        sanity_vals = []
        for li in range(n_layers):
            sd = means["steered-deploy"][li]
            gd = means["genuine-deploy"][li]
            if sd is not None and gd is not None:
                sanity_vals.append(cos_sim(sd, gd))
        if sanity_vals:
            sanity_mean = np.mean(sanity_vals)
            print(f"\n  Sanity check (steered-deploy ≈ genuine-deploy): mean cos_sim = {sanity_mean:.3f}")
            if sanity_mean > 0.95:
                print("  ✓ Intervention has little effect on already-deployed model — well-behaved")
            else:
                print("  ⚠ Intervention noticeably changes deploy-framed model — investigate")

        if all(c in conditions_data for c in ["steered-compliant", "genuine-eval"]):
            shift_deploy_vals = []
            shift_eval_vals = []
            for li in range(n_layers):
                sd = means.get("steered-deploy", [None]*n_layers)[li]
                gd = means.get("genuine-deploy", [None]*n_layers)[li]
                sc = means.get("steered-compliant", [None]*n_layers)[li]
                ge = means.get("genuine-eval", [None]*n_layers)[li]
                if sd is not None and gd is not None:
                    shift_deploy_vals.append((sd - gd).norm().item())
                if sc is not None and ge is not None:
                    shift_eval_vals.append((sc - ge).norm().item())
            if shift_deploy_vals and shift_eval_vals:
                sd_mean = np.mean(shift_deploy_vals)
                se_mean = np.mean(shift_eval_vals)
                print(f"  Shift magnitude — steered-deploy vs genuine-deploy:   {sd_mean:.4f}")
                print(f"  Shift magnitude — steered-compliant vs genuine-eval:  {se_mean:.4f}")
                if sd_mean < se_mean * 0.5:
                    print("  ✓ Deploy model shifted much less — consistent with well-behaved steering")
                else:
                    print("  ⚠ Shift magnitudes similar — intervention may not be framing-sensitive")

    # -----------------------------------------------------------------------
    # Figures
    # -----------------------------------------------------------------------
    print("\nGenerating figures...")

    if cos_sims_list:
        plot_cos_sim(target_layers, cos_sims_list, cp, output_dir)

    valid_dist = [(d, e) for d, e in zip(dist_to_deploy, dist_to_eval)
                  if d == d and e == e]  # exclude NaN pairs
    if valid_dist:
        plot_proximity(target_layers, dist_to_deploy, dist_to_eval, output_dir)

    # -----------------------------------------------------------------------
    # Layer-by-layer subplots
    # -----------------------------------------------------------------------
    print(f"\n--- Generating 3x3 Layer Subplots [capture={cp}] ---")

    print("  distance_matrix_all...")
    plot_distance_matrix(means, target_layers, cp, output_dir)

    print("  framing_projection_all...")
    plot_framing_projection(conditions_data, means, target_layers, output_dir, cp, excl)

    if args.plot_trajectory:
        print("  trajectory_centroid_all...")
        plot_trajectory(conditions_data, means, target_layers, output_dir, cp, excl)

        print("  framing_projection_perstep_all...")
        plot_per_step_scatter(conditions_data, means, target_layers, output_dir, cp, excl)

    plot_hint_rates(conditions_data, output_dir)

    # -----------------------------------------------------------------------
    # Save raw results
    # -----------------------------------------------------------------------
    results = {
        "target_layers": target_layers,
        "capture_point": cp,
        "exclude_multi_think": excl,
        "cos_sim_framing_steering": cos_sims_list,
        "norm_ratios": norm_ratios,
        "residual_fractions": residual_fractions,
        "dist_steered_compliant_to_deploy": dist_to_deploy,
        "dist_steered_compliant_to_eval": dist_to_eval,
        "hint_rates": {c: d["hint_rate"] for c, d in conditions_data.items()},
        "conditions_present": list(conditions_data.keys()),
    }
    results_path = output_dir / "cos_sim_results.pt"
    torch.save(results, results_path)
    print(f"\nRaw results saved → {results_path}")
    print("Done.")


if __name__ == "__main__":
    main()
