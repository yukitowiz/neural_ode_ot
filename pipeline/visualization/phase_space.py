from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from .base import save_plot


def plot_phase_portrait(pred_x_node: np.ndarray, out_dir: str) -> None:
    """[Tier 4-3] Phase portrait in PCA space with velocity arrows."""
    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)
    pca = PCA(n_components=2)
    emb = pca.fit_transform(gene_norm)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(emb[:, 0], emb[:, 1], "k-", alpha=0.2, linewidth=2)
    ax.scatter(
        emb[0, 0],
        emb[0, 1],
        c="green",
        s=300,
        marker="o",
        edgecolors="black",
        linewidth=2,
        label="Start",
        zorder=5,
    )
    ax.scatter(
        emb[-1, 0],
        emb[-1, 1],
        c="red",
        s=300,
        marker="*",
        edgecolors="black",
        linewidth=2,
        label="End",
        zorder=5,
    )

    n_arrows = min(10, len(emb) // 2)
    for i in np.linspace(0, len(emb) - 2, n_arrows, dtype=int):
        dx, dy = emb[i + 1, 0] - emb[i, 0], emb[i + 1, 1] - emb[i, 1]
        ax.arrow(
            emb[i, 0],
            emb[i, 1],
            dx,
            dy,
            head_width=0.3,
            head_length=0.2,
            fc="blue",
            ec="blue",
            alpha=0.5,
            zorder=4,
        )

    sc = ax.scatter(
        emb[:, 0],
        emb[:, 1],
        c=range(len(emb)),
        cmap="plasma",
        s=100,
        alpha=0.7,
        edgecolors="black",
        linewidth=0.5,
        zorder=3,
    )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.set_title(
        "Phase Portrait: Gene Expression Dynamics (Neural ODE)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=ax, label="Timepoint")
    save_plot(fig, os.path.join(out_dir, "phase_portrait.png"))
