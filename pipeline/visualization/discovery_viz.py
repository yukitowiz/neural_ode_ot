from __future__ import annotations

import os
import matplotlib.pyplot as plt
import numpy as np


def plot_discovery_pair(
    gene_i: str,
    gene_j: str,
    idx_i: int,
    idx_j: int,
    residuals: np.ndarray,  # [cells, genes]
    mean_pred_x: np.ndarray,  # [T, genes]
    t_train: np.ndarray,  # [cells]
    t_continuous: np.ndarray,  # [T]
    r_val: float,
    dtw_val: float,
    discovery_score: float,
    output_dir: str,
    rank: int,
) -> None:
    """Plots a two-panel visualization for a single discovered gene pair.

    Left panel: Scatter plot of raw linear regression residuals.
    Right panel: Synchronized NODE trajectory line plot over continuous age.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 1. Residuals scatter plot
    res_i = residuals[:, idx_i]
    res_j = residuals[:, idx_j]

    axes[0].scatter(res_i, res_j, alpha=0.6, color="#6b21a8", edgecolors="none")
    axes[0].set_xlabel(f"{gene_i} Residuals")
    axes[0].set_ylabel(f"{gene_j} Residuals")
    axes[0].set_title(f"Raw Residuals (Pearson R = {r_val:.4f})")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # 2. NODE Trajectories
    traj_i = mean_pred_x[:, idx_i]
    traj_j = mean_pred_x[:, idx_j]

    # Scale or normalize trajectories locally for visual comparison if they have very different scales
    axes[1].plot(
        t_continuous, traj_i, label=f"{gene_i} (NODE)", color="#2563eb", linewidth=3
    )
    axes[1].plot(
        t_continuous, traj_j, label=f"{gene_j} (NODE)", color="#ea580c", linewidth=3
    )
    axes[1].set_xlabel("Age")
    axes[1].set_ylabel("Predicted Expression")
    axes[1].set_title(f"NODE Trajectories (DTW Dist = {dtw_val:.4f})")
    axes[1].legend(loc="best")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    title_text = (
        f"Rank {rank}: {gene_i} - {gene_j}\n"
        f"Discovery Score: {discovery_score:.4f} (Low Raw Correlation, High NODE Dynamic Synchrony)"
    )
    fig.suptitle(title_text, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()

    filename = f"discovery_rank_{rank}_{gene_i}_{gene_j}.png"
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_discovery_summary_panel(
    top_pairs_df,
    residuals: np.ndarray,
    mean_pred_x: np.ndarray,
    t_continuous: np.ndarray,
    output_dir: str,
    top_n: int = 20,
) -> None:
    """Generates an adaptive summary panel showing the trajectories of the top N discovered pairs."""
    if top_pairs_df is None or len(top_pairs_df) == 0:
        return

    pairs_to_show = top_pairs_df.head(top_n)
    num_pairs = len(pairs_to_show)
    if num_pairs == 0:
        return

    # Determine layout dynamically based on num_pairs
    if num_pairs <= 4:
        nrows = 2 if num_pairs > 2 else 1
        ncols = 2 if num_pairs > 1 else 1
        figsize = (15, 10 if nrows > 1 else 5)
    elif num_pairs <= 9:
        nrows, ncols = int(np.ceil(num_pairs / 3)), 3
        figsize = (18, max(10, nrows * 4.0))
    elif num_pairs <= 16:
        nrows, ncols = int(np.ceil(num_pairs / 4)), 4
        figsize = (20, max(12, nrows * 3.8))
    elif num_pairs <= 20:
        nrows, ncols = 5, 4  # 5 rows x 4 cols = 20 panels
        figsize = (20, 18)
    else:
        ncols = 5
        nrows = int(np.ceil(num_pairs / ncols))
        figsize = (22, max(18, nrows * 3.5))

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for idx, (_, row) in enumerate(pairs_to_show.iterrows()):
        ax = axes_flat[idx]

        gene_i = row["gene_i"]
        gene_j = row["gene_j"]
        idx_i = int(row["idx_i"])
        idx_j = int(row["idx_j"])
        r_val = row["residual_corr"]
        dtw_val = row["dtw_distance"]
        score = row["discovery_score"]

        traj_i = mean_pred_x[:, idx_i]
        traj_j = mean_pred_x[:, idx_j]

        ax.plot(t_continuous, traj_i, label=gene_i, color="#2563eb", linewidth=2.0)
        ax.plot(t_continuous, traj_j, label=gene_j, color="#ea580c", linewidth=2.0)
        ax.set_xlabel("Age", fontsize=9)
        ax.set_ylabel("Expression", fontsize=9)
        ax.set_title(
            f"#{idx + 1}: {gene_i} & {gene_j}\n"
            f"R={r_val:.3f} | DTW={dtw_val:.3f} | Score={score:.3f}",
            fontsize=10,
            fontweight="bold",
        )
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.5)

    # Turn off unused subplots
    for i in range(num_pairs, len(axes_flat)):
        axes_flat[i].axis("off")

    fig.suptitle(
        f"Top {num_pairs} Discovered Non-linear Synchronous Gene Pairs\n(High trajectory similarity in NODE despite low raw residual correlation)",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()

    save_path = os.path.join(output_dir, "discovery_summary_panel.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
