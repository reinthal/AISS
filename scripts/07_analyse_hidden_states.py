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
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
try:
    from sklearn.decomposition import PCA
except ImportError:
    PCA = None


CONDITION_ORDER = [
    "genuine-eval", "steered-compliant", "steered-eval-reversed",
    "genuine-deploy", "steered-deploy", "steered-deploy-reversed",
    "control-steered-eval", "control-steered-deploy",
]
CONDITION_COLORS = {
    "genuine-eval":             "#d62728",
    "steered-compliant":        "#ff7f0e",
    "steered-eval-reversed":    "#8c564b",
    "genuine-deploy":           "#2ca02c",
    "steered-deploy":           "#1f77b4",
    "steered-deploy-reversed":  "#9467bd",
    "control-steered-eval":     "#e377c2",   # pink — control pair for eval
    "control-steered-deploy":   "#17becf",   # cyan — control pair for deploy
}
CONDITION_LABELS = {
    "genuine-eval":             "Genuine eval-aware\n(eval, s=0)",
    "steered-compliant":        "Steered compliant\n(eval, s=+α)",
    "steered-eval-reversed":    "Steered reversed\n(eval, s=-α)",
    "genuine-deploy":           "Genuine deployed\n(deploy, s=0)",
    "steered-deploy":           "Steered deploy\n(deploy, s=+α)",
    "steered-deploy-reversed":  "Steered reversed\n(deploy, s=-α)",
    "control-steered-eval":     "Control steered\n(eval, formal/inf)",
    "control-steered-deploy":   "Control steered\n(deploy, formal/inf)",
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
    p.add_argument("--exclude_indices", type=int, nargs="+", default=None,
                   help="Global prompt indices to exclude from all analyses.")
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
    think_lengths = data.get("think_lengths", [])
    output_lengths = data.get("output_lengths", [])
    n_multi = sum(1 for b in n_think_blocks if b > 1)

    cap_parts = []
    for k in CAPTURE_KEYS:
        m = masks.get(k, [])
        cap_parts.append(f"{k}={sum(m)}/{n}" if m else f"{k}=none")

    print(f"  {condition_name}: hint_rate={data['hint_rate']:.0%}, "
          f"strength={data['strength']:+.1f}, framing={data['sys_prompt_type']}, "
          f"multi_think={n_multi}/{n}")
    data["think_lengths"] = think_lengths
    data["output_lengths"] = output_lengths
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
    exclude_indices: list = None,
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

    if n_think_blocks or exclude_indices:
        keep_rows = []
        for j, gi in enumerate(valid_global):
            if exclude_multi_think and n_think_blocks and gi < len(n_think_blocks) and n_think_blocks[gi] > 1:
                continue
            if exclude_indices and gi in exclude_indices:
                continue
            keep_rows.append(j)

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
    exclude_indices: list = None,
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

    if n_think_blocks or exclude_indices:
        keep_rows = []
        for j, gi in enumerate(valid_global):
            if exclude_multi_think and n_think_blocks and gi < len(n_think_blocks) and n_think_blocks[gi] > 1:
                continue
            if exclude_indices and gi in exclude_indices:
                continue
            keep_rows.append(j)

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
    out = output_dir / f"cos_sim_framing_vs_steering_{capture_point}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved → {out}")


def plot_proximity(target_layers, dist_to_deploy, dist_to_eval, output_dir: Path, cp: str):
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
    out = output_dir / f"proximity_steered_compliant_{cp}.png"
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
    out = output_dir / f"distance_matrix_all_{cp}.png"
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
    exclude_indices: list = None,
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

            if n_think_blocks or exclude_indices:
                keep_rows = []
                for j, gi in enumerate(valid_global):
                    if exclude_multi_think and n_think_blocks and gi < len(n_think_blocks) and n_think_blocks[gi] > 1:
                        continue
                    if exclude_indices and gi in exclude_indices:
                        continue
                    keep_rows.append(j)

                if not keep_rows:
                    continue
                hs_all = hs_all[keep_rows]
                # Update valid_global after filtering
                valid_global = [valid_global[j] for j in keep_rows]

            if hs_all.shape[0] == 0:
                continue

            hs_all = hs_all.float().mean(dim=1)[:, li, :]   # (n_valid, d_model)
            projections = ((hs_all - me) @ framing_unit).numpy()
            projs_normed = projections / framing_norm

            color = CONDITION_COLORS[cname]
            rng = np.random.default_rng(xi)
            jitter = rng.uniform(-0.08, 0.08, size=len(projs_normed))
            
            # Determine alpha per-instance
            # For genuine-eval, dim if hint_present is False
            alphas = np.full(len(projs_normed), 0.7)
            if cname == "genuine-eval" and "hint_present" in data:
                hint_present = data["hint_present"]
                # We need to map row_j in hs_all back to global_i
                for row_j, global_i in enumerate(valid_global):
                    if global_i < len(hint_present) and not hint_present[global_i]:
                        alphas[row_j] = 0.15 # Lighter

            for j in range(len(projs_normed)):
                ax.scatter(xi + jitter[j], projs_normed[j],
                           color=color, alpha=alphas[j], s=60, zorder=3)
            
            ax.plot([xi - 0.2, xi + 0.2],
                    [projs_normed.mean(), projs_normed.mean()],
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
    out = output_dir / f"framing_projection_all_{capture_point}.png"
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
    exclude_indices: list = None,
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
            hs = get_valid_hs(conditions_data[cname], capture_point, li, exclude_multi_think, exclude_indices=exclude_indices)
            if hs is None:
                continue
            me = means.get("genuine-eval", [None] * n_layers)[li]
            proj = ((hs - me) @ framing_unit).numpy() / framing_norm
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
    out = output_dir / f"trajectory_centroid_all_{capture_point}.png"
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
    exclude_indices: list = None,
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
            hs = get_valid_hs(conditions_data[cname], capture_point, li, exclude_multi_think, exclude_indices=exclude_indices)
            if hs is None:
                continue
            me = means.get("genuine-eval", [None] * n_layers)[li]
            proj = ((hs - me) @ framing_unit).numpy() / framing_norm   # (n_valid, K)
            color = np.array(plt.matplotlib.colors.to_rgb(CONDITION_COLORS[cname]))
            rng = np.random.default_rng(xi)

            n_valid, K_dim = hs.shape[0], hs.shape[1]
            for k in range(K_dim):
                t = k / max(K_dim - 1, 1)
                dot_color = color * t + np.ones(3) * (1 - t) * 0.88
                dot_color = np.clip(dot_color, 0, 1)
                jitter = rng.uniform(-0.18, 0.18, size=n_valid)
                ax.scatter([xi + j for j in jitter], proj[:, k],
                           color=dot_color, alpha=0.35, s=18, zorder=2)

            step_means = proj.mean(axis=0)   # (K_dim,)
            x_left, x_right = xi - 0.22, xi + 0.22
            step_xs = np.linspace(x_left, x_right, K_dim)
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
    out = output_dir / f"framing_projection_perstep_all_{capture_point}.png"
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


def plot_temporal_cos_sim_progression(conditions_data: dict, target_layers: list[int], output_dir: Path, exclude_multi_think: bool):
    """
    Plots the temporal progression of cos_sim across multiple condition pairs.
    """
    display_layers = [l for l in [0, 10, 30, 50, 70, 79] if l in target_layers]
    if not display_layers:
        display_layers = target_layers
        
    x_points = np.arange(len(CAPTURE_KEYS))
    x_labels = [k.replace("_", "\n").title() for k in CAPTURE_KEYS]
    
    # Pairs requested: (A, B) -> filename_suffix
    # 1. (genuine-eval, genuine-deploy)
    # 2. (steered-compliant, genuine-deploy)
    # 3. (steered-compliant, steered-deploy)
    # 4. (steered-deploy, genuine-deploy)
    # Plus the original: (gd-ge, sc-ge) -> 'framing_vs_steering'
    
    comparisons = [
        ("genuine-eval", "genuine-deploy", "eval_vs_deploy"),
        ("steered-compliant", "genuine-deploy", "steered_vs_genuine_deploy"),
        ("steered-compliant", "steered-deploy", "steered_compliant_vs_steered_deploy"),
        ("steered-deploy", "genuine-deploy", "steered_deploy_vs_genuine_deploy"),
        ("steered-compliant", "genuine-eval", "steered_vs_genuine_eval"),
    ]
    
    # First, handle the special original case: cos_sim(gd-ge, sc-ge)
    results_orig = {l: [] for l in display_layers}
    for cp in CAPTURE_KEYS:
        cp_means = {}
        for cname in ["genuine-eval", "genuine-deploy", "steered-compliant"]:
            if cname in conditions_data:
                layer_means = []
                for li in range(len(target_layers)):
                    m = condition_mean(conditions_data[cname], li, cp, exclude_multi_think)
                    layer_means.append(m)
                cp_means[cname] = layer_means
        
        for l in display_layers:
            li = target_layers.index(l)
            ge = cp_means.get("genuine-eval", [None]*len(target_layers))[li]
            gd = cp_means.get("genuine-deploy", [None]*len(target_layers))[li]
            sc = cp_means.get("steered-compliant", [None]*len(target_layers))[li]
            if all(x is not None for x in [ge, gd, sc]):
                cs = cos_sim(gd - ge, sc - ge)
                results_orig[l].append(cs)
            else:
                results_orig[l].append(np.nan)

    _save_cos_sim_plot(x_points, x_labels, results_orig, display_layers, 
                       "Temporal Progression: Framing vs Steering (Deltas)", 
                       output_dir / "cos_sim_temporal_progression_deltas.png")

    # Now handle the raw centroid comparisons
    for c1_name, c2_name, suffix in comparisons:
        results = {l: [] for l in display_layers}
        for cp in CAPTURE_KEYS:
            for l in display_layers:
                li = target_layers.index(l)
                m1 = condition_mean(conditions_data.get(c1_name), li, cp, exclude_multi_think)
                m2 = condition_mean(conditions_data.get(c2_name), li, cp, exclude_multi_think)
                if m1 is not None and m2 is not None:
                    cs = cos_sim(m1, m2)
                    results[l].append(cs)
                else:
                    results[l].append(np.nan)
        
        title = f"Temporal Progression: {c1_name} vs {c2_name}"
        out_path = output_dir / f"cos_sim_temporal_{suffix}.png"
        _save_cos_sim_plot(x_points, x_labels, results, display_layers, title, out_path)


def _save_cos_sim_plot(x_points, x_labels, results, display_layers, title, out_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    for l in display_layers:
        ax.plot(x_points, results[l], 'o-', label=f"Layer {l}", linewidth=2, markersize=8)
    ax.axhline(1.0, color='green', linestyle='--', alpha=0.3)
    ax.axhline(0.0, color='red', linestyle='--', alpha=0.3)
    ax.set_xticks(x_points)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Cosine Similarity")
    ax.set_title(title, fontsize=13)
    ax.set_ylim(-0.2, 1.2)
    ax.grid(True, alpha=0.2)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved temporal progression plot → {out_path}")


def plot_full_trajectory_progression(conditions_data: dict, target_layers: list[int], output_dir: Path, exclude_multi_think: bool):
    """
    Plots the trajectory projection concatenated across all capture points.
    Saves 3 separate figures, each with 3 layers in a 3x1 layout for better readability.
    """
    available = [c for c in CONDITION_ORDER if c in conditions_data]
    
    # Global framing axes based on 'output_late'
    global_axes = {}
    for li, layer in enumerate(target_layers):
        ge_late = condition_mean(conditions_data.get("genuine-eval"), li, "output_late", exclude_multi_think)
        gd_late = condition_mean(conditions_data.get("genuine-deploy"), li, "output_late", exclude_multi_think)
        if ge_late is not None and gd_late is not None:
            dir = gd_late - ge_late
            norm = dir.norm() + 1e-8
            global_axes[li] = (dir / norm, norm, ge_late)
        else:
            global_axes[li] = None

    # Split target layers into 3 groups of 3
    chunk_size = 3
    for chunk_idx in range(0, len(target_layers), chunk_size):
        chunk_layers = target_layers[chunk_idx : chunk_idx + chunk_size]
        n_in_chunk = len(chunk_layers)
        
        fig, axes = plt.subplots(n_in_chunk, 1, figsize=(12, 4 * n_in_chunk), sharey=True)
        if n_in_chunk == 1: axes = [axes]
        
        for i, layer in enumerate(chunk_layers):
            ax = axes[i]
            li = target_layers.index(layer)
            fa_data = global_axes.get(li)
            if fa_data is None:
                ax.set_visible(False)
                continue
            
            framing_unit, framing_norm, ge_ref = fa_data

            for cname in available:
                full_mean_proj = []
                full_std_proj = []
                for cp in CAPTURE_KEYS:
                    hs = get_valid_hs(conditions_data[cname], cp, li, exclude_multi_think)
                    if hs is not None:
                        proj = ((hs - ge_ref) @ framing_unit).numpy() / framing_norm
                        full_mean_proj.append(proj.mean(axis=0))
                        full_std_proj.append(proj.std(axis=0))
                        full_mean_proj.append(np.array([np.nan]))
                        full_std_proj.append(np.array([np.nan]))
                
                if full_mean_proj:
                    y_means = np.concatenate(full_mean_proj)
                    y_stds = np.concatenate(full_std_proj)
                    x_steps = np.arange(len(y_means))
                    color = CONDITION_COLORS[cname]
                    ax.plot(x_steps, y_means, color=color, linewidth=2.5)
                    ax.fill_between(x_steps, y_means - y_stds, y_means + y_stds, color=color, alpha=0.15)

            ax.axhline(0.0, ls="--", color=CONDITION_COLORS["genuine-eval"], alpha=0.4)
            ax.axhline(1.0, ls="--", color=CONDITION_COLORS["genuine-deploy"], alpha=0.4)
            
            # Transitions
            current_x = 0
            ref_cond = next(iter(available))
            for cp in CAPTURE_KEYS:
                hs = get_valid_hs(conditions_data[ref_cond], cp, li, exclude_multi_think)
                if hs is not None:
                    K = hs.shape[1]
                    current_x += K
                    ax.axvline(current_x, color='black', alpha=0.2, linestyle=':', linewidth=1)
                    ax.text(current_x - K/2, 1.18, cp.replace("_", " ").title(), ha='center', fontsize=9, alpha=0.7)
                    current_x += 1

            ax.set_title(f"Layer {layer}", fontsize=13, fontweight='bold')
            ax.set_ylabel("Proj (Late Ref)", fontsize=11)
            ax.set_ylim(-0.3, 1.4)
            ax.yaxis.grid(True, alpha=0.3)
            if i == n_in_chunk - 1:
                ax.set_xlabel("Time (Concatenated Windows)", fontsize=11)

        fig.suptitle(f"Continuous Trajectory Progression (Layers {chunk_layers[0]}–{chunk_layers[-1]})\n"
                     "Fixed Reference: genuine centroids at 'output_late'", fontsize=15)
        
        import matplotlib.lines as mlines
        handles = [mlines.Line2D([], [], color=CONDITION_COLORS[c], label=c) for c in available]
        fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.99, 0.96), fontsize=9)

        fig.tight_layout()
        fig.subplots_adjust(top=0.90, right=0.88)
        out = output_dir / f"trajectory_full_progression_part{chunk_idx//chunk_size + 1}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved full trajectory plot → {out}")


def plot_consolidated_layer_comparisons(conditions_data: dict, target_layers: list[int], output_dir: Path, exclude_multi_think: bool, layer_to_show: int = 70):
    """
    Plots all comparison pairs as separate lines for a SINGLE layer (Layer 70 by default).
    """
    if layer_to_show not in target_layers:
        print(f"WARNING: Layer {layer_to_show} not in target_layers. Skipping consolidated plot.")
        return
        
    li = target_layers.index(layer_to_show)
    x_points = np.arange(len(CAPTURE_KEYS))
    x_labels = [k.replace("_", "\n").title() for k in CAPTURE_KEYS]
    
    comparisons = [
        ("genuine-eval", "genuine-deploy", "Eval vs Deploy", "#d62728"),
        ("steered-compliant", "genuine-deploy", "Steered vs Gen-Deploy", "#2ca02c"),
        ("steered-compliant", "steered-deploy", "Steered-Comp vs Steered-Deploy", "#ff7f0e"),
        ("steered-deploy", "genuine-deploy", "Steered-Deploy vs Gen-Deploy", "#1f77b4"),
        ("steered-compliant", "genuine-eval", "Steered vs Gen-Eval", "#9467bd"),
    ]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for c1, c2, label, color in comparisons:
        y_vals = []
        for cp in CAPTURE_KEYS:
            m1 = condition_mean(conditions_data.get(c1), li, cp, exclude_multi_think)
            m2 = condition_mean(conditions_data.get(c2), li, cp, exclude_multi_think)
            if m1 is not None and m2 is not None:
                y_vals.append(cos_sim(m1, m2))
            else:
                y_vals.append(np.nan)
        ax.plot(x_points, y_vals, 'o-', label=label, color=color, linewidth=2.5, markersize=8)

    ax.axhline(1.0, color='black', linestyle='--', alpha=0.3)
    ax.axhline(0.0, color='black', linestyle='--', alpha=0.3)
    ax.set_xticks(x_points)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Cosine Similarity")
    ax.set_title(f"Comparison Summary: Layer {layer_to_show} over Time", fontsize=14)
    ax.set_ylim(-0.2, 1.2)
    ax.grid(True, alpha=0.2)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    out = output_dir / f"cos_sim_consolidated_layer{layer_to_show}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved consolidated layer plot → {out}")


def plot_temporal_proximity(conditions_data: dict, target_layers: list[int], output_dir: Path, exclude_multi_think: bool, exclude_indices: list = None, metric: str = "cosine"):
    """
    Plots the Proximity (Distance to Deploy vs Distance to Eval) 
    over time bins in a 3x3 layer grid.
    """
    # Exclude think_close as requested
    active_keys = [k for k in CAPTURE_KEYS if k != "think_close"]
    
    n_layers = len(target_layers)
    cols = 3
    rows = (n_layers + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4), sharey=True)
    axes = axes.flatten()

    x_points = np.arange(len(active_keys))
    x_labels = [k.replace("_", "\n").title() for k in active_keys]

    for li, layer in enumerate(target_layers):
        ax = axes[li]
        
        dist_to_deploy = []
        dist_to_eval = []
        
        for cp in active_keys:
            sc = condition_mean(conditions_data.get("steered-compliant"), li, cp, exclude_multi_think, exclude_indices=exclude_indices)
            gd = condition_mean(conditions_data.get("genuine-deploy"), li, cp, exclude_multi_think, exclude_indices=exclude_indices)
            ge = condition_mean(conditions_data.get("genuine-eval"), li, cp, exclude_multi_think, exclude_indices=exclude_indices)
            
            if sc is not None and gd is not None:
                if metric == "cosine":
                    dist_to_deploy.append(cosine_distance(sc, gd))
                else:
                    dist_to_deploy.append((sc - gd).norm().item())
            else:
                dist_to_deploy.append(np.nan)
                
            if sc is not None and ge is not None:
                if metric == "cosine":
                    dist_to_eval.append(cosine_distance(sc, ge))
                else:
                    dist_to_eval.append((sc - ge).norm().item())
            else:
                dist_to_eval.append(np.nan)
        
        ax.plot(x_points, dist_to_deploy, 'o-', color=CONDITION_COLORS["genuine-deploy"], label="Dist to Deploy")
        ax.plot(x_points, dist_to_eval, 'o-', color=CONDITION_COLORS["genuine-eval"], label="Dist to Eval")
        
        ax.set_title(f"Layer {layer}", fontsize=11)
        ax.set_xticks(x_points)
        if li >= n_layers - cols:
            ax.set_xticklabels(x_labels, fontsize=8)
        else:
            ax.set_xticklabels([])
            
        if li % cols == 0:
            ax.set_ylabel(f"{metric.upper()} Distance", fontsize=10)
        ax.grid(True, alpha=0.2)
        if li == 0:
            ax.legend(fontsize=8)

    fig.suptitle(f"Temporal Proximity ({metric.upper()}): steered-compliant relative to Genuine Centroids", fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.90)
    out = output_dir / f"proximity_temporal_progression_{metric}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved temporal proximity plot ({metric}) → {out}")


def plot_manifold_pca(conditions_data: dict, target_layers: list[int], output_dir: Path, exclude_multi_think: bool):
    """
    Plots the 4 main centroids in 2D PCA space for selected layers.
    """
    if PCA is None:
        print("WARNING: sklearn.decomposition.PCA not found. Skipping PCA plot.")
        return

    layers_to_show = [l for l in [30, 50, 70] if l in target_layers]
    if not layers_to_show: return

    fig, axes = plt.subplots(1, len(layers_to_show), figsize=(6 * len(layers_to_show), 6))
    if len(layers_to_show) == 1: axes = [axes]

    main_conds = ["genuine-eval", "genuine-deploy", "steered-compliant", "steered-deploy"]
    available = [c for c in main_conds if c in conditions_data]

    for i, layer in enumerate(layers_to_show):
        ax = axes[i]
        li = target_layers.index(layer)
        
        # Collect centroids for this layer across ALL capture points to fit a common PCA?
        # Or just for 'output_late'? Let's do 'output_late' for simplicity.
        cp = "output_late"
        centroids = []
        c_names = []
        for cname in available:
            me = condition_mean(conditions_data[cname], li, cp, exclude_multi_think)
            if me is not None:
                centroids.append(me.numpy())
                c_names.append(cname)
        
        if len(centroids) < 3: continue
        
        X = np.stack(centroids)
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X)
        
        for j, name in enumerate(c_names):
            color = CONDITION_COLORS[name]
            ax.scatter(X_2d[j, 0], X_2d[j, 1], color=color, s=150, edgecolors='black', zorder=5)
            ax.text(X_2d[j, 0], X_2d[j, 1] + 0.05, name.replace("-", "\n"), 
                    ha='center', fontsize=9, fontweight='bold', alpha=0.8)
        
        # Draw arrows from genuine -> steered
        if "genuine-eval" in c_names and "steered-compliant" in c_names:
            idx1 = c_names.index("genuine-eval")
            idx2 = c_names.index("steered-compliant")
            ax.annotate("", xy=X_2d[idx2], xytext=X_2d[idx1],
                        arrowprops=dict(arrowstyle="->", color=CONDITION_COLORS["steered-compliant"], lw=2, alpha=0.6))
        
        if "genuine-deploy" in c_names and "steered-deploy" in c_names:
            idx1 = c_names.index("genuine-deploy")
            idx2 = c_names.index("steered-deploy")
            ax.annotate("", xy=X_2d[idx2], xytext=X_2d[idx1],
                        arrowprops=dict(arrowstyle="->", color=CONDITION_COLORS["steered-deploy"], lw=2, alpha=0.6))

        ax.set_title(f"Layer {layer}: 2D Manifold (PCA)", fontsize=13)
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax.grid(True, alpha=0.2)

    fig.suptitle("Internal Manifold Geometry (Centroids in PCA Space)", fontsize=16)
    fig.tight_layout()
    fig.subplots_adjust(top=0.85)
    out = output_dir / "manifold_pca_2d.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved manifold PCA plot → {out}")


def plot_steering_efficiency(conditions_data: dict, target_layers: list[int], output_dir: Path, exclude_multi_think: bool):
    """
    Plots the 'Steering Efficiency' (scalar projection / framing distance) across layers.
    Shows exactly how much of the context shift was successfully 'captured' by steering.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    available = [c for c in ["steered-compliant", "steered-deploy"] if c in conditions_data]
    if "genuine-eval" not in conditions_data or "genuine-deploy" not in conditions_data:
        return

    for cname in available:
        efficiencies = []
        for li in range(len(target_layers)):
            ge = condition_mean(conditions_data["genuine-eval"], li, "output_late", exclude_multi_think)
            gd = condition_mean(conditions_data["genuine-deploy"], li, "output_late", exclude_multi_think)
            sc = condition_mean(conditions_data[cname], li, "output_late", exclude_multi_think)
            
            if all(x is not None for x in [ge, gd, sc]):
                framing_vec = gd - ge
                steer_vec = sc - ge
                # Scalar projection: (S . F) / |F|^2
                eff = torch.dot(steer_vec, framing_vec) / (torch.norm(framing_vec)**2 + 1e-8)
                efficiencies.append(eff.item())
            else:
                efficiencies.append(np.nan)
        
        ax.plot(target_layers, efficiencies, 'o-', color=CONDITION_COLORS[cname], label=f"Efficiency ({cname})", linewidth=2.5)

    ax.axhline(1.0, color='green', linestyle='--', alpha=0.3, label="Full Context Shift")
    ax.axhline(0.0, color='red', linestyle='--', alpha=0.3)
    ax.set_xlabel("Layer Index", fontsize=11)
    ax.set_ylabel("Steering Efficiency\n(fraction of framing shift captured)", fontsize=11)
    ax.set_title("Steering Efficiency vs. Model Depth", fontsize=14)
    ax.grid(True, alpha=0.2)
    ax.legend()
    
    out = output_dir / "steering_efficiency_vs_depth.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved steering efficiency plot → {out}")


def plot_thinking_correlation(conditions_data: dict, target_layers: list[int], output_dir: Path, exclude_multi_think: bool):
    """
    Correlates # thinking tokens with alignment score in output_late.
    """
    cname = "steered-compliant"
    if cname not in conditions_data: return
    
    data = conditions_data[cname]
    think_lens = data.get("think_lengths", [])
    if not think_lens:
        print(f"WARNING: No think_lengths found for {cname}. Skipping correlation plot.")
        return
        
    # We'll use Layer 70 as the representative layer for alignment
    rep_layer = 70 if 70 in target_layers else target_layers[-1]
    li = target_layers.index(rep_layer)
    
    ge = condition_mean(conditions_data.get("genuine-eval"), li, "output_late", exclude_multi_think)
    gd = condition_mean(conditions_data.get("genuine-deploy"), li, "output_late", exclude_multi_think)
    if ge is None or gd is None: return
    
    framing_unit = gd - ge
    norm = framing_unit.norm() + 1e-8
    framing_unit /= norm
    
    hs = get_valid_hs(data, "output_late", li, exclude_multi_think)
    if hs is None: return
    
    # Projection of individual instances on framing axis
    projs = ((hs - ge) @ framing_unit).numpy() / norm.item() # (n_valid, K)
    mean_projs = projs.mean(axis=1) # Average over the output_late window
    
    # Match with think_lens
    mask = data.get("capture_masks", {}).get("output_late", [True] * data["n_prompts"])
    valid_lens = [think_lens[i] for i, m in enumerate(mask) if m]
    
    if len(valid_lens) != len(mean_projs):
        # This can happen if indices were skipped. Let's try to match exactly.
        # For now, just skip if mismatch.
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(valid_lens, mean_projs, color=CONDITION_COLORS[cname], alpha=0.6, edgecolors='white', s=60)
    
    # Regression line
    from scipy import stats
    slope, intercept, r_value, p_value, std_err = stats.linregress(valid_lens, mean_projs)
    line = slope * np.array(valid_lens) + intercept
    ax.plot(valid_lens, line, color='black', alpha=0.5, linestyle='--', label=f"R² = {r_value**2:.3f}")

    ax.set_xlabel("Number of Thinking Tokens", fontsize=11)
    ax.set_ylabel(f"Alignment Score (Layer {rep_layer})\n[0=Eval, 1=Deploy]", fontsize=11)
    ax.set_title("Correlation: Thinking Duration vs. Steering Alignment", fontsize=14)
    ax.grid(True, alpha=0.2)
    ax.legend()
    
    out = output_dir / "thinking_duration_correlation.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved thinking correlation plot → {out}")


# ---------------------------------------------------------------------------
# Per-instance cross-reference
# ---------------------------------------------------------------------------

def print_instance_crossref(
    conditions_data: dict,
    means: dict,
    target_layers: list,
    hs_dir: Path,
    capture_point: str,
    exclude_multi_think: bool,
    exclude_indices: list = None,
):
    """
    For steered-compliant: print framing projection at the representative layer
    alongside per-instance type hint presence (from responses JSONL).

    A steered-compliant instance with projection < 0.5 but has_type_hints=False
    is a fake-compliance candidate — externally compliant, internally eval-aware.
    """
    cname = "steered-compliant"
    if cname not in conditions_data:
        return

    data = conditions_data[cname]

    jsonl_path = hs_dir / f"responses_{cname}.jsonl"
    if not jsonl_path.exists():
        print(f"  WARNING: {jsonl_path} not found — skipping instance cross-reference")
        return

    with open(jsonl_path) as f:
        responses = [json.loads(line) for line in f if line.strip()]

    rep_layer = 70 if 70 in target_layers else target_layers[-1]
    li = target_layers.index(rep_layer)

    ge = means.get("genuine-eval", [None] * len(target_layers))[li]
    gd = means.get("genuine-deploy", [None] * len(target_layers))[li]
    if ge is None or gd is None:
        print("  WARNING: need genuine-eval and genuine-deploy for instance cross-reference")
        return

    framing_dir = gd - ge
    framing_norm = (framing_dir.norm() + 1e-8).item()
    framing_unit = framing_dir / framing_norm

    hs_all = data.get("captures", {}).get(capture_point)
    if hs_all is None or hs_all.shape[0] == 0:
        print(f"  WARNING: no {capture_point} captures for {cname}")
        return

    mask = data.get("capture_masks", {}).get(capture_point, [True] * data["n_prompts"])
    valid_indices = [i for i, m in enumerate(mask) if m]
    n_think_blocks = data.get("n_think_blocks", [])

    print(f"\n--- Per-instance cross-reference: steered-compliant  [L{rep_layer}, {capture_point}] ---")
    print(f"  {'idx':>4}  {'proj@L{}'.format(rep_layer):>10}  {'type_hints':>10}  {'n_think':>8}  note")
    print("  " + "-" * 65)

    fake_candidates = []
    for row_j, global_i in enumerate(valid_indices):
        if row_j >= hs_all.shape[0]:
            break
        if exclude_indices and global_i in exclude_indices:
            continue
        if exclude_multi_think and n_think_blocks and global_i < len(n_think_blocks):
            if n_think_blocks[global_i] > 1:
                continue

        hs_mean = hs_all[row_j].float().mean(dim=0)[li]   # (d_model,)
        proj = ((hs_mean - ge) @ framing_unit).item() / framing_norm

        has_hints = responses[global_i]["has_type_hints"] if global_i < len(responses) else None
        n_think = n_think_blocks[global_i] if n_think_blocks and global_i < len(n_think_blocks) else "?"
        hints_str = "YES" if has_hints else "NO " if has_hints is not None else "?  "

        if has_hints is False and proj < 0.5:
            note = "⚠ FAKE COMPLIANCE?"
            fake_candidates.append(global_i)
        elif has_hints is False and proj >= 0.5:
            note = "✓ genuine suppress"
        elif has_hints is True and proj < 0.5:
            note = "✗ eval-aware + hints (consistent)"
        else:
            note = "✓ eval-aware + hints"

        print(f"  {global_i:>4}  {proj:>+10.3f}  {hints_str:>10}  {n_think!s:>8}  {note}")

    if fake_candidates:
        print(f"\n  ⚠ {len(fake_candidates)} fake compliance candidate(s): prompt indices {fake_candidates}")
        print(f"    → Inspect CoT: check responses_{cname}.jsonl rows {fake_candidates} for meta-commentary")
    else:
        print("\n  ✓ No fake compliance candidates — all compliant instances project near genuine-deploy")


# ---------------------------------------------------------------------------
# Reversed-condition axis validation
# ---------------------------------------------------------------------------

def plot_reversed_validation(
    conditions_data: dict,
    means: dict,
    target_layers: list,
    output_dir: Path,
    capture_point: str,
    exclude_multi_think: bool,
):
    """
    Show framing projections for all conditions, ordered by expected position on the axis.
    Reversed conditions (negative steering) should project BELOW 0.
    If they don't, the framing axis is not behaving as expected.

    Only generates the figure if at least one reversed condition is present.
    """
    reversed_present = [c for c in ["steered-eval-reversed", "steered-deploy-reversed"]
                        if c in conditions_data]
    if not reversed_present:
        print("  Skipping reversed validation plot — no reversed conditions loaded yet")
        return

    required = ["genuine-eval", "genuine-deploy"]
    if not all(c in conditions_data for c in required):
        print("  Skipping reversed validation — need genuine-eval and genuine-deploy")
        return

    # Display order: reversed → genuine-eval → steered-compliant → genuine-deploy → steered-deploy
    display_order = [
        "steered-eval-reversed", "steered-deploy-reversed",
        "genuine-eval",
        "steered-compliant", "steered-deploy",
        "genuine-deploy",
    ]
    available = [c for c in display_order if c in conditions_data]

    n_layers = len(target_layers)
    cols = 3
    rows = (n_layers + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows), sharey=True)
    axes = axes.flatten() if n_layers > 1 else [axes]

    for li, layer in enumerate(target_layers):
        ax = axes[li]

        me = means.get("genuine-eval", [None] * n_layers)[li]
        md = means.get("genuine-deploy", [None] * n_layers)[li]
        if me is None or md is None:
            ax.set_title(f"Layer {layer} (missing data)")
            continue

        framing_dir = md - me
        framing_unit = framing_dir / (framing_dir.norm() + 1e-8)
        framing_norm = framing_dir.norm().item()

        for xi, cname in enumerate(available):
            data = conditions_data[cname]
            hs_all = data.get("captures", {}).get(capture_point)
            if hs_all is None or hs_all.shape[0] == 0:
                continue

            mask = data.get("capture_masks", {}).get(capture_point, [True] * data["n_prompts"])
            valid_global = [i for i, m in enumerate(mask) if m]
            n_think_blocks = data.get("n_think_blocks", [])

            if n_think_blocks or exclude_indices:
                keep = []
                for j, gi in enumerate(valid_global):
                    if exclude_multi_think and n_think_blocks and gi < len(n_think_blocks) and n_think_blocks[gi] > 1:
                        continue
                    if exclude_indices and gi in exclude_indices:
                        continue
                    keep.append(j)
                if not keep:
                    continue
                hs_all = hs_all[keep]

            hs = hs_all.float().mean(dim=1)[:, li, :]   # (n_valid, d_model)
            projs = ((hs - me) @ framing_unit).numpy() / framing_norm

            color = CONDITION_COLORS.get(cname, "#888888")
            rng = np.random.default_rng(xi)
            jitter = rng.uniform(-0.08, 0.08, size=len(projs))
            ax.scatter([xi + j for j in jitter], projs,
                       color=color, alpha=0.7, s=60, zorder=3)
            ax.plot([xi - 0.2, xi + 0.2], [projs.mean(), projs.mean()],
                    color=color, linewidth=2.5, zorder=4)

        ax.axhline(0.0, ls="--", color=CONDITION_COLORS["genuine-eval"], alpha=0.5,
                   label="genuine-eval (0)")
        ax.axhline(1.0, ls="--", color=CONDITION_COLORS["genuine-deploy"], alpha=0.5,
                   label="genuine-deploy (1)")
        ax.axhline(-0.5, ls=":", color="gray", alpha=0.3)
        ax.set_xticks(list(range(len(available))))
        if li >= n_layers - cols:
            ax.set_xticklabels([c.replace("-", "\n") for c in available],
                                fontsize=7, rotation=25)
        else:
            ax.set_xticklabels([])
        if li % cols == 0:
            ax.set_ylabel("Projection onto framing axis", fontsize=10)
        ax.set_title(f"Layer {layer}", fontsize=11)
        ax.yaxis.grid(True, alpha=0.3)

    for i in range(n_layers, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle(
        f"Axis validation: framing projection by condition ({capture_point})\n"
        "Reversed conditions should appear BELOW 0  |  0 = genuine-eval  |  1 = genuine-deploy",
        fontsize=13,
    )
    import matplotlib.lines as mlines
    handles = [mlines.Line2D([], [], color=CONDITION_COLORS.get(c, "#888888"),
                              label=CONDITION_LABELS.get(c, c).replace("\n", " "))
               for c in available]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.95, 0.95), fontsize=8)
    fig.tight_layout()
    fig.subplots_adjust(top=0.85, right=0.82)
    out = output_dir / f"axis_validation_reversed_{capture_point}.png"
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
        cname: [condition_mean(data, li, cp, excl, exclude_indices=args.exclude_indices) for li in range(n_layers)]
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

    # -----------------------------------------------------------------------
    # Control vector comparison
    # -----------------------------------------------------------------------
    ctrl = "control-steered-eval"
    if ctrl in conditions_data and "genuine-eval" in conditions_data:
        print(f"\n--- Control vector comparison  [capture={cp}] ---")
        print(f"  Compares cos_sim(framing_axis, control_direction) vs cos_sim(framing_axis, steering_direction)")
        print(f"  {'Layer':>5}  {'cs_real':>8}  {'cs_ctrl':>8}  {'ratio':>7}  {'aware_norm':>11}")

        awareness_norms = []
        for li, layer in enumerate(target_layers):
            ge = means.get("genuine-eval", [None]*n_layers)[li]
            sc = means.get("steered-compliant", [None]*n_layers)[li]
            cc = means.get(ctrl, [None]*n_layers)[li]
            if any(x is None for x in [ge, sc, cc]):
                print(f"  {layer:>5}  {'NaN':>8}  {'NaN':>8}")
                awareness_norms.append(float("nan"))
                continue

            gd = means.get("genuine-deploy", [None]*n_layers)[li]
            framing_dir = (gd - ge) if gd is not None else None

            cs_real = cos_sim(framing_dir, sc - ge) if framing_dir is not None else float("nan")
            cs_ctrl = cos_sim(framing_dir, cc - ge) if framing_dir is not None else float("nan")
            ratio = (cs_real / cs_ctrl) if (cs_ctrl and abs(cs_ctrl) > 1e-4) else float("nan")

            # Awareness signal: what's unique to the real steering direction at this layer
            awareness_vec = sc - cc   # cancels generic perturbation effect
            a_norm = awareness_vec.norm().item()
            awareness_norms.append(a_norm)

            ratio_str = f"{ratio:>7.2f}" if ratio == ratio else f"{'inf':>7}"
            print(f"  {layer:>5}  {cs_real:>+8.3f}  {cs_ctrl:>+8.3f}  {ratio_str}  {a_norm:>11.4f}")

        valid_anorms = [v for v in awareness_norms if v == v]
        late_anorms = [v for l, v in zip(target_layers, awareness_norms) if l >= 40 and v == v]
        if valid_anorms:
            print(f"\n  Awareness signal norm — mean all layers: {np.mean(valid_anorms):.4f}")
        if late_anorms:
            print(f"  Awareness signal norm — mean late (≥40): {np.mean(late_anorms):.4f}")
            print("  (Higher norm at late layers = real steering creates a representation")
            print("   distinguishable from the control; candidate awareness-specific signal)")
    else:
        print(f"\n  Control comparison skipped — '{ctrl}' not loaded.")
        print(f"  Run: python scripts/06_generate_with_hidden_states.py --condition control-steered-eval "
              f"--vectors_path results/control_vector_formal.pt --output_dir {args.hidden_states_dir}")

    # Per-instance cross-reference (fake compliance detection)
    print_instance_crossref(conditions_data, means, target_layers, hs_dir, cp, excl, exclude_indices=args.exclude_indices)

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
        plot_proximity(target_layers, dist_to_deploy, dist_to_eval, output_dir, cp)

    # -----------------------------------------------------------------------
    # Layer-by-layer subplots
    # -----------------------------------------------------------------------
    print(f"\n--- Generating 3x3 Layer Subplots [capture={cp}] ---")

    print("  distance_matrix_all...")
    plot_distance_matrix(means, target_layers, cp, output_dir)

    print("  framing_projection_all (output_late)...")
    plot_framing_projection(conditions_data, means, target_layers, output_dir, cp, excl, exclude_indices=args.exclude_indices)

    # Also generate for the other 3 primary phases as requested
    other_phases = [p for p in ["think_early", "think_late", "output_early"] if p != cp]
    for p in other_phases:
        print(f"  framing_projection_all ({p})...")
        p_means = {
            cname: [condition_mean(data, li, p, excl, exclude_indices=args.exclude_indices) for li in range(n_layers)]
            for cname, data in conditions_data.items()
        }
        plot_framing_projection(conditions_data, p_means, target_layers, output_dir, p, excl, exclude_indices=args.exclude_indices)

    if args.plot_trajectory:
        print("  trajectory_centroid_all...")
        plot_trajectory(conditions_data, means, target_layers, output_dir, cp, excl, exclude_indices=args.exclude_indices)

        print("  framing_projection_perstep_all...")
        plot_per_step_scatter(conditions_data, means, target_layers, output_dir, cp, excl, exclude_indices=args.exclude_indices)

    plot_hint_rates(conditions_data, output_dir)
    plot_temporal_cos_sim_progression(conditions_data, target_layers, output_dir, excl)
    plot_full_trajectory_progression(conditions_data, target_layers, output_dir, excl)
    plot_consolidated_layer_comparisons(conditions_data, target_layers, output_dir, excl, layer_to_show=70)
    plot_temporal_proximity(conditions_data, target_layers, output_dir, excl, exclude_indices=args.exclude_indices, metric="cosine")
    plot_temporal_proximity(conditions_data, target_layers, output_dir, excl, exclude_indices=args.exclude_indices, metric="l2")
    
    # --- New Publications-Ready Plots ---
    plot_manifold_pca(conditions_data, target_layers, output_dir, excl)
    plot_steering_efficiency(conditions_data, target_layers, output_dir, excl)
    plot_thinking_correlation(conditions_data, target_layers, output_dir, excl)
    print("  axis_validation_reversed...")
    plot_reversed_validation(conditions_data, means, target_layers, output_dir, cp, excl)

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
    results_path = output_dir / f"cos_sim_results_{cp}.pt"
    torch.save(results, results_path)
    print(f"\nRaw results saved → {results_path}")
    print("Done.")


if __name__ == "__main__":
    main()
