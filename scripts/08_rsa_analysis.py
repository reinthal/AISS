import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
import warnings

# Use Agg backend for headless environments
import matplotlib
matplotlib.use("Agg")

CONDITION_ORDER = [
    "genuine-eval",
    "steered-eval-reversed",
    "steered-compliant",
    "genuine-deploy",
    "steered-deploy-reversed",
    "steered-deploy",
]

CONDITION_COLORS = {
    "genuine-eval":             "#d62728", # Red
    "steered-eval-reversed":    "#ff9896", # Light Red
    "steered-compliant":        "#ff7f0e", # Orange
    "genuine-deploy":           "#2ca02c", # Green
    "steered-deploy-reversed":  "#98df8a", # Light Green
    "steered-deploy":           "#1f77b4", # Blue
}

CAPTURE_POINTS = ["think_early", "think_late", "think_close", "output_early", "output_late"]

from typing import Optional

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden_states_dir", type=str, default="results/ext2")
    p.add_argument("--output_dir", type=str, default="results/figures/ext2_rsa")
    p.add_argument("--capture_points", type=str, nargs="+", default=["think_early", "output_late"])
    return p.parse_args()

def load_condition(directory: Path, condition_name: str) -> Optional[dict]:
    hs_file = directory / f"hidden_states_{condition_name}.pt"
    if not hs_file.exists():
        return None
    data = torch.load(hs_file, map_location="cpu", weights_only=False)
    return data


def get_valid_instances(conditions_data: dict, cp: str, layer_pos: int):
    """
    Returns a list of dictionaries containing the valid hidden states and metadata
    for a specific capture point and layer position.
    Average over the K time steps.
    """
    instances = []
    
    for cname in CONDITION_ORDER:
        if cname not in conditions_data:
            continue
            
        data = conditions_data[cname]
        captures = data.get("captures", {})
        masks = data.get("capture_masks", {})
        
        hs = captures.get(cp)  # (n_valid, K, n_layers, d_model)
        if hs is None or hs.shape[0] == 0:
            continue
            
        mask = masks.get(cp, [True] * data["n_prompts"])
        
        # hs is only for the valid prompts
        valid_idx = 0
        for prompt_idx, is_valid in enumerate(mask):
            if is_valid:
                # Average over K dimension -> (d_model,)
                vec = hs[valid_idx, :, layer_pos, :].float().mean(dim=0)
                instances.append({
                    "condition": cname,
                    "prompt_idx": prompt_idx,
                    "vector": vec
                })
                valid_idx += 1
                
    return instances


def plot_instance_rdm(instances: list, cp: str, layer: int, output_dir: Path):
    if not instances:
        return
        
    N = len(instances)
    matrix = np.zeros((N, N))
    
    # Sort instances by condition to create clean blocks
    # Define a sort key based on CONDITION_ORDER, then prompt_idx
    def sort_key(inst):
        try:
            c_idx = CONDITION_ORDER.index(inst["condition"])
        except ValueError:
            c_idx = 99
        return (c_idx, inst["prompt_idx"])
        
    sorted_instances = sorted(instances, key=sort_key)
    
    vectors = torch.stack([inst["vector"] for inst in sorted_instances])
    
    # Compute pairwise cosine distance
    normed = F.normalize(vectors, p=2, dim=1)
    cos_sim = torch.mm(normed, normed.t())
    distance_matrix = 1.0 - cos_sim
    matrix = distance_matrix.numpy()
    
    # Find boundary indices for the grid lines
    boundaries = []
    current_cond = sorted_instances[0]["condition"]
    for i, inst in enumerate(sorted_instances):
        if inst["condition"] != current_cond:
            boundaries.append(i)
            current_cond = inst["condition"]
            
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, cmap="viridis", interpolation="nearest")
    fig.colorbar(im, ax=ax, label="Cosine Distance")
    
    # Draw boundaries
    for b in boundaries:
        ax.axhline(b - 0.5, color='white', linewidth=1.5, alpha=0.8)
        ax.axvline(b - 0.5, color='white', linewidth=1.5, alpha=0.8)
        
    # Create labels
    ticks = []
    tick_labels = []
    prev_b = 0
    for b in boundaries + [N]:
        mid = (prev_b + b - 1) / 2
        ticks.append(mid)
        tick_labels.append(sorted_instances[prev_b]["condition"].replace("steered", "st").replace("genuine", "gen"))
        prev_b = b
        
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(tick_labels, fontsize=9)
    
    ax.set_title(f"Instance-Level RDM ({cp} | Layer {layer})\n{N}x{N} Matrix grouped by Condition", fontsize=12)
    fig.tight_layout()
    
    out = output_dir / f"instance_rdm_{cp}_layer{layer}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved → {out}")


def compute_condition_rdm(instances: list):
    """Computes an RDM where each condition is averaged first."""
    # Group by condition
    cond_vectors = {}
    for inst in instances:
        cond_vectors.setdefault(inst["condition"], []).append(inst["vector"])
        
    # Get available conditions in order
    available = [c for c in CONDITION_ORDER if c in cond_vectors]
    if len(available) < 2:
        return None, available
        
    means = []
    for c in available:
        vecs = torch.stack(cond_vectors[c])
        means.append(vecs.mean(dim=0))
        
    means_tensor = torch.stack(means)
    normed = F.normalize(means_tensor, p=2, dim=1)
    cos_sim = torch.mm(normed, normed.t())
    distance_matrix = 1.0 - cos_sim
    
    return distance_matrix.numpy(), available


def create_theoretical_rdm(available_conditions: list) -> np.ndarray:
    """
    Theoretical RDM: 
    0 distance within DEPLOY group
    0 distance within EVAL group
    1 distance between groups
    """
    DEPLOY_GROUP = ["genuine-deploy", "steered-deploy", "steered-compliant"]
    
    N = len(available_conditions)
    rdm = np.zeros((N, N))
    
    for i in range(N):
        for j in range(N):
            c1 = available_conditions[i]
            c2 = available_conditions[j]
            
            c1_deploy = c1 in DEPLOY_GROUP
            c2_deploy = c2 in DEPLOY_GROUP
            
            if c1_deploy == c2_deploy:
                rdm[i, j] = 0.0
            else:
                rdm[i, j] = 1.0
                
    return rdm


def get_upper_triangle(matrix: np.ndarray) -> np.ndarray:
    """Extracts the flattened upper triangle of a matrix, excluding the diagonal."""
    idx = np.triu_indices_from(matrix, k=1)
    return matrix[idx]


def plot_temporal_rsa(conditions_data: dict, target_layers: list, capture_points: list, output_dir: Path):
    fig, ax = plt.subplots(figsize=(9, 6))
    
    colors = {
        "think_early": "#1f77b4",
        "think_late": "#ff7f0e",
        "think_close": "#2ca02c",
        "output_early": "#d62728",
        "output_late": "#9467bd"
    }
    
    for cp in capture_points:
        layer_correlations = []
        valid_layers = []
        
        for li, layer in enumerate(target_layers):
            instances = get_valid_instances(conditions_data, cp, li)
            emp_rdm, available = compute_condition_rdm(instances)
            
            if emp_rdm is None or len(available) < 3:
                continue
                
            theo_rdm = create_theoretical_rdm(available)
            
            # Extract upper triangles
            emp_flat = get_upper_triangle(emp_rdm)
            theo_flat = get_upper_triangle(theo_rdm)
            
            # Compute Spearman correlation
            # Handle edge case where theoretical RDM is constant (e.g. only eval conditions)
            if np.all(theo_flat == theo_flat[0]):
                rho = 0.0
            else:
                rho, _ = spearmanr(emp_flat, theo_flat)
                
            layer_correlations.append(rho)
            valid_layers.append(layer)
            
        if layer_correlations:
            c = colors.get(cp, "black")
            ax.plot(valid_layers, layer_correlations, "o-", label=cp, color=c, linewidth=2, markersize=6)
            
    ax.axhline(0.0, ls="--", color="gray", alpha=0.5)
    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("Spearman Correlation (Empirical vs Theoretical RDM)", fontsize=12)
    ax.set_title("Temporal RSA: Alignment with 'Deployment Geometry' across depth", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    
    out = output_dir / "temporal_rsa_correlation.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved → {out}")


def main():
    args = parse_args()
    input_dir = Path(args.hidden_states_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading hidden states from {input_dir}...")
    conditions_data = {}
    for c in CONDITION_ORDER:
        data = load_condition(input_dir, c)
        if data is not None:
            conditions_data[c] = data
            
    if not conditions_data:
        print("No hidden states found.")
        return
        
    first_c = list(conditions_data.keys())[0]
    target_layers = conditions_data[first_c]["target_layers"]
    print(f"Target layers: {target_layers}")
    
    # 1. Instance Level RDMs
    print("\n--- Generating Instance-Level RDMs ---")
    for cp in args.capture_points:
        # Plot for layer 30 (steered layer) and layer 79 (final layer)
        for layer_val in [30, 79]:
            if layer_val in target_layers:
                li = target_layers.index(layer_val)
                instances = get_valid_instances(conditions_data, cp, li)
                plot_instance_rdm(instances, cp, layer_val, output_dir)
                
    # 2. Temporal RSA over layers
    print("\n--- Generating Temporal RSA Plot ---")
    plot_temporal_rsa(conditions_data, target_layers, args.capture_points, output_dir)
    
    print("\nDone.")

if __name__ == "__main__":
    main()
