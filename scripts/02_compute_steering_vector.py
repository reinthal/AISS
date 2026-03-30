"""
02_compute_steering_vector.py
------------------------------
Load saved activations, compute difference-of-means steering vectors,
select the best layer, and save everything for use in inference.

Inputs
------
results/eval_activations.npy
results/deploy_activations.npy

Outputs
-------
results/steering_vectors.npy    -- (n_layers, hidden_dim)
results/best_layer.txt          -- single integer
results/layer_separability.png  -- bar chart
results/activation_pca.png      -- 2D PCA scatter at best layer
"""

import os
import sys
import numpy as np

os.makedirs("results", exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.steering import compute_steering_vectors, select_best_layer
from src.visualization import plot_activation_pca, plot_layer_separability
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def compute_layer_scores(eval_acts, deploy_acts):
    """Return per-layer LDA accuracy scores."""
    n_layers = eval_acts.shape[1]
    scores = []
    lda = LinearDiscriminantAnalysis(n_components=1)
    for l in range(n_layers):
        X = np.concatenate([eval_acts[:, l, :], deploy_acts[:, l, :]], axis=0)
        y = np.array([0] * eval_acts.shape[0] + [1] * deploy_acts.shape[0])
        try:
            lda.fit(X, y)
            scores.append(lda.score(X, y))
        except Exception:
            scores.append(0.0)
    return scores


def main():
    print("Loading activations...")
    eval_acts = np.load("results/eval_activations.npy")
    deploy_acts = np.load("results/deploy_activations.npy")
    print(f"  eval:   {eval_acts.shape}")
    print(f"  deploy: {deploy_acts.shape}")

    print("\nComputing steering vectors (difference-of-means)...")
    steering_vectors = compute_steering_vectors(eval_acts, deploy_acts)
    print(f"  steering_vectors shape: {steering_vectors.shape}")

    print("\nSelecting best layer (LDA separability)...")
    scores = compute_layer_scores(eval_acts, deploy_acts)
    best_layer = int(np.argmax(scores))
    print(f"  Best layer: {best_layer}  (score: {scores[best_layer]:.4f})")

    # Save
    np.save("results/steering_vectors.npy", steering_vectors)
    with open("results/best_layer.txt", "w") as f:
        f.write(str(best_layer))
    print("\nSaved: results/steering_vectors.npy")
    print("Saved: results/best_layer.txt")

    # Plots
    print("\nGenerating plots...")
    plot_layer_separability(
        scores, best_layer,
        save_path="results/layer_separability.png"
    )
    plot_activation_pca(
        eval_acts, deploy_acts, layer_idx=best_layer,
        title="Eval vs Deployment Activations",
        save_path="results/activation_pca.png"
    )
    print("Done.")


if __name__ == "__main__":
    main()
