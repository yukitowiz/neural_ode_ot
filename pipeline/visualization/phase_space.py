from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from .base import save_plot


def plot_phase_portrait(
    pred_x_node: np.ndarray,
    out_dir: str,
    t_continuous: np.ndarray | None = None,
) -> None:
    """[Tier 4-3] Phase portrait in PCA space across chronological timepoints."""
    arr = np.asarray(pred_x_node, dtype=float)
    if arr.ndim == 3:
        state_traj = arr.mean(axis=1)  # [T, G]
    elif arr.ndim == 2:
        state_traj = arr
    else:
        return

    if state_traj.shape[0] < 2 or state_traj.shape[1] < 2:
        return

    mean = state_traj.mean(axis=0, keepdims=True)
    std = state_traj.std(axis=0, keepdims=True)
    std = np.where(std == 0.0, 1.0, std)
    state_norm = (state_traj - mean) / std

    pca = PCA(n_components=2)
    emb = pca.fit_transform(state_norm)  # [T, 2]
    var_ratio = np.nan_to_num(pca.explained_variance_ratio_, nan=0.0)

    if t_continuous is not None:
        t_vals = np.asarray(t_continuous, dtype=float).ravel()
        if len(t_vals) == len(emb):
            color_vals = t_vals
            cbar_label = "Age (Years)"
        else:
            color_vals = np.arange(len(emb), dtype=float)
            cbar_label = "Timepoint Index"
    else:
        color_vals = np.arange(len(emb), dtype=float)
        cbar_label = "Timepoint Index"

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(emb[:, 0], emb[:, 1], "k-", alpha=0.25, linewidth=2, zorder=2)

    sc = ax.scatter(
        emb[:, 0],
        emb[:, 1],
        c=color_vals,
        cmap="plasma",
        s=90,
        alpha=0.85,
        edgecolors="black",
        linewidth=0.5,
        zorder=3,
    )

    span_x = float(np.ptp(emb[:, 0]))
    span_y = float(np.ptp(emb[:, 1]))
    span = max(span_x, span_y, 1e-6)
    head_width = 0.025 * span
    head_length = 0.030 * span

    n_arrows = max(1, min(10, len(emb) // 2))
    arrow_indices = np.unique(np.linspace(0, len(emb) - 2, n_arrows, dtype=int))
    for i in arrow_indices:
        dx = float(emb[i + 1, 0] - emb[i, 0])
        dy = float(emb[i + 1, 1] - emb[i, 1])
        if np.hypot(dx, dy) > 1e-12:
            ax.arrow(
                float(emb[i, 0]),
                float(emb[i, 1]),
                dx,
                dy,
                head_width=head_width,
                head_length=head_length,
                fc="royalblue",
                ec="royalblue",
                alpha=0.65,
                length_includes_head=True,
                zorder=4,
            )

    ax.scatter(
        emb[0, 0],
        emb[0, 1],
        c="green",
        s=260,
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

    ax.set_xlabel(f"PC1 ({var_ratio[0]:.1%})")
    ax.set_ylabel(f"PC2 ({var_ratio[1]:.1%})")
    ax.set_title(
        "Phase Portrait: Continuous Transcriptomic State Trajectory",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=ax, label=cbar_label)
    save_plot(fig, os.path.join(out_dir, "phase_portrait.png"), dpi=300)
