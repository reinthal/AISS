"""
visualization.py
----------------
PCA-based plots for visualizing the separation between evaluation and
deployment activation clouds, and the effect of steering.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def plot_activation_pca(
    eval_acts: np.ndarray,
    deploy_acts: np.ndarray,
    layer_idx: int,
    title: str = "Activation PCA",
    save_path: str | None = None,
) -> None:
    """
    2D PCA scatter plot of eval vs deployment activations at a single layer.

    Parameters
    ----------
    eval_acts   : (n_prompts, n_layers, hidden_dim)
    deploy_acts : (n_prompts, n_layers, hidden_dim)
    layer_idx   : which layer to visualise
    """
    E = eval_acts[:, layer_idx, :]
    D = deploy_acts[:, layer_idx, :]

    X = np.concatenate([E, D], axis=0)
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)

    n_eval = E.shape[0]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(X_2d[:n_eval, 0], X_2d[:n_eval, 1], label="Evaluation", alpha=0.6, s=30, color="#e74c3c")
    ax.scatter(X_2d[n_eval:, 0], X_2d[n_eval:, 1], label="Deployment", alpha=0.6, s=30, color="#2980b9")

    var = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({var[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({var[1]*100:.1f}% var)")
    ax.set_title(f"{title} — Layer {layer_idx}")
    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_layer_separability(
    scores: list[float],
    best_layer: int,
    save_path: str | None = None,
) -> None:
    """
    Bar chart of LDA separability score per layer, highlighting the best layer.
    """
    layers = list(range(len(scores)))
    colors = ["#e74c3c" if i == best_layer else "#95a5a6" for i in layers]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(layers, scores, color=colors)
    ax.set_xlabel("Layer")
    ax.set_ylabel("LDA Accuracy")
    ax.set_title("Linear separability of eval vs deployment activations per layer")
    ax.axvline(best_layer, color="#e74c3c", linestyle="--", linewidth=1.2, label=f"Best layer {best_layer}")
    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_metric_comparison(
    metric_name: str,
    baseline: list[float],
    steered_positive: list[float],
    steered_negative: list[float],
    save_path: str | None = None,
) -> None:
    """
    Box plot comparing a scalar metric across three conditions:
    baseline, +alpha steering (deployment), -alpha steering (evaluation).
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    data = [baseline, steered_positive, steered_negative]
    labels = ["Baseline", "+alpha\n(deployment)", "-alpha\n(evaluation)"]
    bp = ax.boxplot(data, labels=labels, patch_artist=True)

    colors = ["#95a5a6", "#2980b9", "#e74c3c"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel(metric_name)
    ax.set_title(f"{metric_name} by condition")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()
