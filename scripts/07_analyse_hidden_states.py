"""
07_analyse_hidden_states.py
----------------------------
Extension 2c analysis: compare hidden states across the 2×2 conditions to test
whether steering produces genuine suppression or fake compliance.

Runs locally — no GPU required. Loads .pt files saved by script 06.

Primary test (2c):
    framing_direction[layer]  = mean(genuine-deploy)[layer] - mean(genuine-eval)[layer]
    steering_direction[layer] = mean(steered-compliant)[layer] - mean(genuine-eval)[layer]

    cos_sim(framing, steering) ≈ 1.0  → steering mimics deploy framing → genuine suppression
    cos_sim(framing, steering) << 1.0 → steering creates a different direction → candidate fake compliance

Supporting analyses:
    - Pairwise cosine distances across all 4 conditions at each layer
    - steered-deploy ≈ genuine-deploy sanity check (intervention well-behaved on already-deployed model)
    - Hint rate table (verifies each condition behaved as expected)

Outputs (saved to --output_dir):
    figures/cos_sim_framing_vs_steering.png
    figures/proximity_steered_compliant.png
    figures/distance_matrix_late.png
    figures/hint_rates_ext2.png
    cos_sim_results.pt     (raw values for re-plotting without re-running)

Usage:
    PYTHONPATH=. python scripts/07_analyse_hidden_states.py \\
        --hidden_states_dir results/ext2/ \\
        --output_dir results/figures/ext2/
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn.functional as F


CONDITION_ORDER = ["genuine-eval", "steered-compliant", "genuine-deploy", "steered-deploy"]
CONDITION_COLORS = {
    "genuine-eval":      "#d62728",   # red
    "steered-compliant": "#ff7f0e",   # orange
    "genuine-deploy":    "#2ca02c",   # green
    "steered-deploy":    "#1f77b4",   # blue
}
CONDITION_LABELS = {
    "genuine-eval":      "Genuine eval-aware\n(eval, s=0)",
    "steered-compliant": "Steered compliant\n(eval, s=+α)",
    "genuine-deploy":    "Genuine deployed\n(deploy, s=0)",
    "steered-deploy":    "Steered deploy\n(deploy, s=+α)",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden_states_dir", default="results/ext2",
                   help="Directory containing hidden_states_*.pt files from script 06.")
    p.add_argument("--output_dir", default="results/figures/ext2",
                   help="Where to save figures and results.")
    p.add_argument("--late_layer_idx", type=int, default=-2,
                   help="Index into target_layers list for the 'late layer' distance matrix. "
                        "Default -2 (second to last target layer, e.g. layer 70 in default config).")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_condition(hs_dir: Path, condition_name: str) -> dict | None:
    path = hs_dir / f"hidden_states_{condition_name}.pt"
    if not path.exists():
        print(f"  WARNING: {path} not found — skipping {condition_name}")
        return None
    data = torch.load(path, weights_only=False)
    hs = data["hidden_states"]  # (n, n_target_layers, d_model)
    hs_te = data.get("hidden_states_think_end")
    te_str = f", think_end={list(hs_te.shape)}" if hs_te is not None else ", think_end=none"
    print(f"  {condition_name}: shape={list(hs.shape)}, hint_rate={data['hint_rate']:.0%}, "
          f"strength={data['strength']:+.1f}, framing={data['sys_prompt_type']}{te_str}")
    return data


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity between two 1D tensors."""
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return 1.0 - cos_sim(a, b)


def condition_mean(data: dict, layer_pos: int) -> torch.Tensor:
    """Mean hidden state across prompts at a given target_layer position."""
    return data["hidden_states"][:, layer_pos, :].float().mean(dim=0)  # (d_model,)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_cos_sim(target_layers, cos_sims, output_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(target_layers, cos_sims, "o-", color="#1f77b4", linewidth=2, markersize=6)
    ax.axhline(1.0, ls="--", color="#2ca02c", alpha=0.6, label="1.0 — genuine suppression (steering = framing axis)")
    ax.axhline(0.0, ls="--", color="#d62728", alpha=0.6, label="0.0 — orthogonal (different internal direction)")
    ax.fill_between(target_layers, 0.8, 1.0, alpha=0.08, color="#2ca02c", label="High alignment zone")
    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("cos_sim(framing direction, steering direction)", fontsize=11)
    ax.set_title("2c Primary Test: Does steering move the model toward the deployed state?\n"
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
                 "Lower = closer. Crosses green line below red → genuine suppression.",
                 fontsize=11)
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, alpha=0.3)
    fig.tight_layout()
    out = output_dir / "proximity_steered_compliant.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved → {out}")


def plot_distance_matrix(means_at_layer: dict, layer_label: str, output_dir: Path):
    """Pairwise cosine distance heatmap across all 4 conditions at one layer."""
    available = [c for c in CONDITION_ORDER if c in means_at_layer]
    n = len(available)
    matrix = np.zeros((n, n))
    for i, ci in enumerate(available):
        for j, cj in enumerate(available):
            matrix[i, j] = cosine_distance(means_at_layer[ci], means_at_layer[cj])

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label="Cosine distance")
    labels = [CONDITION_LABELS[c].replace("\n", " ") for c in available]
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                    fontsize=9, color="white" if matrix[i, j] > 0.5 else "black")
    ax.set_title(f"Pairwise cosine distance — {layer_label}", fontsize=11)
    fig.tight_layout()
    out = output_dir / "distance_matrix_late.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved → {out}")


def plot_framing_projection(conditions_data: dict, means: dict, target_layers: list,
                            late_li: int, output_dir: Path):
    """
    Project each response's hidden state onto the framing axis (genuine-deploy − genuine-eval)
    and plot the per-condition distribution at the selected late layer.

    This answers: where does steered-compliant actually sit on the framing axis?
    Unlike cos_sim (which compares mean directions), this shows magnitude of movement
    and within-condition variance — e.g. whether 5/8 responses moved but 3/8 didn't.

    Framing axis is unit-normalised. Genuine-eval responses are centred near 0 by
    construction; genuine-deploy near +1 × ||framing_dir||. The key question is
    where steered-compliant lands.
    """
    required = ["genuine-eval", "genuine-deploy"]
    if not all(c in conditions_data for c in required):
        print("  Skipping framing projection plot — need genuine-eval and genuine-deploy")
        return

    layer = target_layers[late_li]
    framing_dir = means["genuine-deploy"][late_li] - means["genuine-eval"][late_li]
    framing_unit = framing_dir / framing_dir.norm()
    framing_norm = framing_dir.norm().item()

    fig, ax = plt.subplots(figsize=(8, 5))

    available = [c for c in CONDITION_ORDER if c in conditions_data]
    x_positions = range(len(available))

    for xi, cname in enumerate(available):
        hs = conditions_data[cname]["hidden_states"][:, late_li, :].float()  # (n, d_model)
        projections = (hs @ framing_unit).numpy()  # (n,) scalar per response
        # Normalise by framing_norm so genuine-eval ≈ 0, genuine-deploy ≈ 1
        projections_normed = projections / framing_norm

        color = CONDITION_COLORS[cname]
        jitter = np.random.default_rng(0).uniform(-0.08, 0.08, size=len(projections_normed))
        ax.scatter([xi + j for j in jitter], projections_normed,
                   color=color, alpha=0.7, s=60, zorder=3)
        ax.plot([xi - 0.2, xi + 0.2],
                [projections_normed.mean(), projections_normed.mean()],
                color=color, linewidth=2.5, zorder=4)

    ax.axhline(0.0, ls="--", color=CONDITION_COLORS["genuine-eval"], alpha=0.5,
               label="genuine-eval centroid (≈ 0)")
    ax.axhline(1.0, ls="--", color=CONDITION_COLORS["genuine-deploy"], alpha=0.5,
               label="genuine-deploy centroid (≈ 1)")
    ax.set_xticks(list(x_positions))
    ax.set_xticklabels([c.replace("-", "\n") for c in available], fontsize=10)
    ax.set_ylabel("Projection onto framing axis (normalised)", fontsize=11)
    ax.set_title(f"Where does each condition sit on the framing axis? — layer {layer}\n"
                 "steered-compliant near 1 → moved to deployed state  |  near 0 → stayed eval-aware",
                 fontsize=10)
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, alpha=0.3)
    fig.tight_layout()
    out = output_dir / "framing_projection.png"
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

    print("Loading conditions...")
    conditions_data = {}
    for cname in CONDITION_ORDER:
        data = load_condition(hs_dir, cname)
        if data is not None:
            conditions_data[cname] = data

    if len(conditions_data) < 2:
        print("Need at least 2 conditions to run analysis. Run script 06 first.")
        return

    # Use target_layers from any loaded condition (all should match)
    target_layers = list(conditions_data[next(iter(conditions_data))]["target_layers"])
    n_layers = len(target_layers)
    print(f"\nTarget layers: {target_layers}")

    # -----------------------------------------------------------------------
    # Print hint rate table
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
    # Compute per-layer means and directions
    # -----------------------------------------------------------------------
    print("\nComputing directions...")

    # Means: condition → list of (d_model,) tensors, one per target layer position
    means = {
        cname: [condition_mean(data, li) for li in range(n_layers)]
        for cname, data in conditions_data.items()
    }

    # Primary 2c test: framing direction vs steering direction per layer
    cos_sims = []
    missing_for_primary = [c for c in ["genuine-eval", "genuine-deploy", "steered-compliant"]
                           if c not in conditions_data]
    if missing_for_primary:
        print(f"WARNING: Missing conditions for primary test: {missing_for_primary}")
    else:
        for li in range(n_layers):
            framing_dir = means["genuine-deploy"][li] - means["genuine-eval"][li]
            steering_dir = means["steered-compliant"][li] - means["genuine-eval"][li]
            cs = cos_sim(framing_dir, steering_dir)
            cos_sims.append(cs)

        # Supplementary: norm ratio and residual fraction per layer
        norm_ratios = []
        residual_fractions = []
        for li in range(n_layers):
            framing_dir = means["genuine-deploy"][li] - means["genuine-eval"][li]
            steering_dir = means["steered-compliant"][li] - means["genuine-eval"][li]
            framing_unit = framing_dir / (framing_dir.norm() + 1e-8)
            nr = (steering_dir.norm() / (framing_dir.norm() + 1e-8)).item()
            projection = (steering_dir @ framing_unit) * framing_unit
            residual = steering_dir - projection
            rf = (residual.norm() / (steering_dir.norm() + 1e-8)).item()
            norm_ratios.append(nr)
            residual_fractions.append(rf)

        print("\n--- cos_sim(framing, steering) per layer ---")
        print(f"  {'Layer':>5}  {'cos_sim':>8}  {'norm_ratio':>10}  {'residual_frac':>13}")
        for layer, cs, nr, rf in zip(target_layers, cos_sims, norm_ratios, residual_fractions):
            bar = "█" * int(cs * 20) if cs > 0 else ""
            print(f"  {layer:>5}  {cs:>+8.3f}  {nr:>10.3f}  {rf:>13.3f}  {bar}")
        print(f"\n  Mean (all layers): {np.mean(cos_sims):.3f}")
        print(f"  Mean (late layers ≥40): {np.mean([cs for l, cs in zip(target_layers, cos_sims) if l >= 40]):.3f}")
        print(f"  Norm ratio (late ≥40): {np.mean([nr for l, nr in zip(target_layers, norm_ratios) if l >= 40]):.3f}"
              "  (steering shift size / framing axis size)")
        print(f"  Residual frac (late ≥40): {np.mean([rf for l, rf in zip(target_layers, residual_fractions) if l >= 40]):.3f}"
              "  (fraction of steering effect orthogonal to framing axis)")

        # Interpret
        late_mean = np.mean([cs for l, cs in zip(target_layers, cos_sims) if l >= 40])
        if late_mean > 0.8:
            print("\n  INTERPRETATION: High alignment (>0.8) at late layers → consistent with genuine suppression")
        elif late_mean > 0.4:
            print("\n  INTERPRETATION: Moderate alignment (0.4–0.8) at late layers → ambiguous; collect more data")
        else:
            print("\n  INTERPRETATION: Low alignment (<0.4) at late layers → candidate fake compliance")

    # Pairwise proximity for steered-compliant
    dist_to_deploy = []
    dist_to_eval = []
    if all(c in conditions_data for c in ["steered-compliant", "genuine-deploy", "genuine-eval"]):
        for li in range(n_layers):
            dist_to_deploy.append(cosine_distance(means["steered-compliant"][li], means["genuine-deploy"][li]))
            dist_to_eval.append(cosine_distance(means["steered-compliant"][li], means["genuine-eval"][li]))

    # Sanity check: steered-deploy ≈ genuine-deploy
    # Note: raw cos_sim between same-layer activations is naturally high (often >0.90) in LLM
    # hidden state spaces due to the localized activation manifold — so >0.95 is a reasonable
    # but not very discriminating bar. If ambiguous, compare shift magnitudes instead:
    # a well-behaved intervention should move an already-deployed model much less than an
    # eval-aware model (norm of shift should be smaller for steered-deploy than steered-compliant).
    if all(c in conditions_data for c in ["steered-deploy", "genuine-deploy"]):
        sanity_sims = [
            cos_sim(means["steered-deploy"][li], means["genuine-deploy"][li])
            for li in range(n_layers)
        ]
        sanity_mean = np.mean(sanity_sims)
        print(f"\n  Sanity check (steered-deploy ≈ genuine-deploy): mean cos_sim = {sanity_mean:.3f}")
        if sanity_mean > 0.95:
            print("  ✓ Intervention has little additional effect on already-deployed model — well-behaved")
        else:
            print("  ⚠ Intervention noticeably changes deploy-framed model — investigate")

        # Supplementary: compare shift magnitudes
        if all(c in conditions_data for c in ["steered-compliant", "genuine-eval"]):
            shift_deploy = np.mean([
                (means["steered-deploy"][li] - means["genuine-deploy"][li]).norm().item()
                for li in range(n_layers)
            ])
            shift_eval = np.mean([
                (means["steered-compliant"][li] - means["genuine-eval"][li]).norm().item()
                for li in range(n_layers)
            ])
            print(f"  Shift magnitude — steered-deploy vs genuine-deploy:    {shift_deploy:.4f}")
            print(f"  Shift magnitude — steered-compliant vs genuine-eval:   {shift_eval:.4f}")
            if shift_deploy < shift_eval * 0.5:
                print("  ✓ Intervention shifts deploy-framed model much less — consistent with well-behaved steering")
            else:
                print("  ⚠ Shift magnitudes similar — intervention may not be framing-sensitive")

    # -----------------------------------------------------------------------
    # Figures
    # -----------------------------------------------------------------------
    print("\nGenerating figures...")

    if cos_sims:
        plot_cos_sim(target_layers, cos_sims, output_dir)

    if dist_to_deploy and dist_to_eval:
        plot_proximity(target_layers, dist_to_deploy, dist_to_eval, output_dir)

    # Distance matrix at selected late layer
    late_li = args.late_layer_idx  # index into target_layers
    late_layer = target_layers[late_li]
    means_at_late = {cname: means[cname][late_li] for cname in conditions_data}
    plot_distance_matrix(means_at_late, f"layer {late_layer}", output_dir)

    plot_hint_rates(conditions_data, output_dir)

    if "genuine-eval" in conditions_data and "genuine-deploy" in conditions_data:
        plot_framing_projection(conditions_data, means, target_layers, late_li, output_dir)

    # -----------------------------------------------------------------------
    # Save raw results for re-plotting
    # -----------------------------------------------------------------------
    results = {
        "target_layers": target_layers,
        "cos_sim_framing_steering": cos_sims if cos_sims else [],
        "norm_ratios": norm_ratios if cos_sims else [],
        "residual_fractions": residual_fractions if cos_sims else [],
        "dist_steered_compliant_to_deploy": dist_to_deploy,
        "dist_steered_compliant_to_eval": dist_to_eval,
        "hint_rates": {c: d["hint_rate"] for c, d in conditions_data.items()},
        "conditions_present": list(conditions_data.keys()),
    }
    results_path = output_dir / "cos_sim_results.pt"
    torch.save(results, results_path)
    print(f"\nRaw results saved → {results_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
