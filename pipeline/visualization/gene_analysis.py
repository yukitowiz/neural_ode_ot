"""Global gene analysis and ranking visualizations."""

import os
import numpy as np
import matplotlib.pyplot as plt

from .base import save_plot


def plot_global_ranked_genes_by_variance(
    adata_train,
    mean_pred_x: np.ndarray,
    out_dir: str,
    top_n: int = 20,
) -> None:
    """
    Scatter plot of top genes ranked by trajectory variance.

    X-axis: gene index (ranked), Y-axis: variance score
    """
    gene_rank_scores = np.var(mean_pred_x, axis=0)
    gene_rank_order = np.argsort(gene_rank_scores)[::-1]

    fig, ax = plt.subplots(figsize=(12, 6))

    # Top 20 in red, rest in blue
    colors = ["red" if i < top_n else "steelblue" for i in range(len(gene_rank_scores))]
    ax.scatter(
        range(len(gene_rank_scores)),
        gene_rank_scores[gene_rank_order],
        c=colors,
        alpha=0.6,
        s=50,
        edgecolors="black",
        linewidth=0.5,
    )

    # Annotate top 5
    for i in range(min(5, len(gene_rank_scores))):
        idx = gene_rank_order[i]
        gene_name = adata_train.var_names[idx]
        ax.annotate(
            gene_name,
            xy=(i, gene_rank_scores[idx]),
            xytext=(0, 10),
            textcoords="offset points",
            fontsize=8,
            ha="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
            arrowprops=dict(arrowstyle="->", color="black", lw=0.5),
        )

    ax.axvline(x=top_n, color="red", linestyle="--", alpha=0.5, label="Top 20")
    ax.set_xlabel("Gene Rank", fontsize=11)
    ax.set_ylabel("Trajectory Variance", fontsize=11)
    ax.set_title("Gene Ranking by Trajectory Variance", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_plot(fig, os.path.join(out_dir, "global_ranked_genes_by_variance.png"))


def plot_gene_rank_top_barchart(
    adata_train,
    mean_pred_x: np.ndarray,
    out_dir: str,
    top_n: int = 20,
) -> None:
    """
    Bar chart showing top 20 genes by trajectory variance.
    """
    gene_rank_scores = np.var(mean_pred_x, axis=0)
    gene_rank_order = np.argsort(gene_rank_scores)[::-1]

    top_indices = gene_rank_order[:top_n]
    top_genes = [adata_train.var_names[i] for i in top_indices]
    top_scores = gene_rank_scores[top_indices]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(
        range(top_n), top_scores, color=plt.cm.viridis(np.linspace(0, 1, top_n))
    )
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_genes, fontsize=9)
    ax.set_xlabel("Trajectory Variance", fontsize=11)
    ax.set_title("Top 20 Genes by Trajectory Variance", fontsize=12, fontweight="bold")
    ax.invert_yaxis()

    # Add value labels on bars
    for i, (bar, score) in enumerate(zip(bars, top_scores)):
        ax.text(score, i, f" {score:.4f}", va="center", fontsize=8)

    ax.grid(True, alpha=0.3, axis="x")
    save_plot(fig, os.path.join(out_dir, "gene_rank_top20.png"))


def plot_uncertainty_bands_top_genes(
    adata_train,
    mean_pred_x: np.ndarray,
    std_pred_x: np.ndarray,
    t_plot: np.ndarray,
    out_dir: str,
    top_n: int = 5,
) -> None:
    """
    Time series plot with uncertainty bands for top N genes.

    Parameters
    ----------
    mean_pred_x : [T, genes]
    std_pred_x : [T, genes]
    t_plot : [T]
    """
    gene_rank_scores = np.var(mean_pred_x, axis=0)
    gene_rank_order = np.argsort(gene_rank_scores)[::-1]

    top_indices = gene_rank_order[:top_n]
    top_genes = [adata_train.var_names[i] for i in top_indices]

    fig, axes = plt.subplots(top_n, 1, figsize=(12, 3 * top_n))
    if top_n == 1:
        axes = [axes]

    colors = plt.cm.tab10(np.linspace(0, 1, top_n))

    for ax_idx, (idx, gene_name, color) in enumerate(
        zip(top_indices, top_genes, colors)
    ):
        ax = axes[ax_idx]
        mean_traj = mean_pred_x[:, idx]
        std_traj = std_pred_x[:, idx]

        # Plot mean line
        ax.plot(t_plot, mean_traj, color=color, linewidth=2.5, label="Mean", zorder=3)

        # Plot uncertainty bands (±1σ, ±2σ)
        ax.fill_between(
            t_plot,
            mean_traj - std_traj,
            mean_traj + std_traj,
            alpha=0.3,
            color=color,
            label="±1σ",
            zorder=1,
        )
        ax.fill_between(
            t_plot,
            mean_traj - 2 * std_traj,
            mean_traj + 2 * std_traj,
            alpha=0.15,
            color=color,
            label="±2σ",
            zorder=0,
        )

        ax.set_ylabel(f"{gene_name}\n(normalized)", fontsize=10)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
        if ax_idx == top_n - 1:
            ax.set_xlabel("Timepoint", fontsize=11)

    fig.suptitle(
        f"Top {top_n} Genes: Expression Trajectories with Uncertainty Bands",
        fontsize=12,
        fontweight="bold",
        y=1.00,
    )
    plt.tight_layout()
    save_plot(fig, os.path.join(out_dir, "uncertainty_bands_top_genes.png"))
