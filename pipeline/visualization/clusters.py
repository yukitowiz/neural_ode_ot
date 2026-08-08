from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from .base import save_plot


def plot_cluster_summary_panel(
    c_label: int,
    top_indices: list[int],
    distances: np.ndarray,
    adata_train,
    pred_x_mean: np.ndarray,
    pred_x_samples: np.ndarray | None,
    cluster_to_target: dict[str, int],
    out_dir: str,
) -> None:
    """Detailed analysis panel for a single gene cluster."""
    gene_names = [adata_train.var_names[i] for i in top_indices]
    ref_genes_formatted = [
        f"{gene} ({cat})"
        for gene, (cluster_id, cat) in cluster_to_target.items()
        if cluster_id == c_label
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    # --- 1. Table ---
    axes[0].axis("off")
    # axes[0].set_title(f"Cluster {c_label} Top Genes", pad=12, fontweight="bold")
    cell_text = [
        [f"{r + 1}", gene_names[r], f"{distances[r]:.4f}"]
        for r in range(len(gene_names))
    ]
    table = axes[0].table(
        cellText=cell_text, colLabels=["Rank", "Gene", "Dist"], loc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)

    # --- 2. Trajectories ---
    for idx in top_indices:
        axes[1].plot(pred_x_mean[:, idx], linewidth=2, label=adata_train.var_names[idx])

    # タイトル部分にフォーマット済みのマーカーリストを表示
    axes[1].set_title(
        f"Representative Trajectories\n(Ref: {', '.join(ref_genes_formatted) if ref_genes_formatted else '-'})",
        fontsize=10
    )
    axes[1].set_xlabel("Time Step")
    axes[1].set_ylabel("Scaled Expression")
    axes[1].legend(fontsize=7, bbox_to_anchor=(1.05, 1))
    axes[1].grid(True, alpha=0.3)
    # 3. Uncertainty
    if pred_x_samples is not None and len(pred_x_samples) > 0:
        stack = np.stack(pred_x_samples)
        m, s = stack.mean(axis=0), stack.std(axis=0)
        for t_idx in top_indices:
            axes[2].plot(m[:, t_idx], color="black", linewidth=2, label=adata_train.var_names[t_idx])
            axes[2].fill_between(
                range(len(m)),
                m[:, t_idx] - s[:, t_idx],
                m[:, t_idx] + s[:, t_idx],
                alpha=0.2,
            )
            axes[2].set_title(f"Uncertainty Band: {adata_train.var_names[t_idx]}")
            axes[2].set_xlabel("Time Step")
            axes[2].set_ylabel("Scaled Expression")
            axes[2].legend(fontsize=7, bbox_to_anchor=(1.05, 1))
            axes[2].grid(True, alpha=0.3)
    else:
        axes[2].axis("off")

    # 4. Marker summary
    axes[3].axis("off")
    txt = f"Cluster {c_label}\n\nKnown Markers:\n"
    if ref_genes_formatted:
        # 見やすいように改行で結合
        txt += "\n".join([f"- {g}" for g in ref_genes_formatted]) + "\n\n"
    else:
        txt += "None\n\n"

    txt += "Top Representative:\n" + "\n".join([f"- {g}" for g in gene_names[:3]])
    axes[3].text(0.1, 0.5, txt, fontsize=11, va="center", family="monospace")

    fig.suptitle(f"Cluster {c_label} Analysis Summary", fontsize=16, fontweight="bold")
    save_plot(fig, os.path.join(out_dir, f"cluster_{c_label}_summary_panel.png"))


def plot_cluster_ranked_genes_table(
    c_label: int,
    top_indices: list[int],
    distances: np.ndarray,
    adata_train,
    out_dir: str,
) -> None:
    gene_names = [adata_train.var_names[i] for i in top_indices]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")
    cell_text = [
        [f"{r + 1}", gene_names[r], f"{distances[r]:.4f}"]
        for r in range(len(gene_names))
    ]
    table = ax.table(
        cellText=cell_text,
        colLabels=["Rank", "Gene", "Distance to Centroid"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(True)
    # table.set_fontsize(10)
    table.scale(1, 2)
    # ax.set_title(
    #     f"Cluster {c_label}: Ranked Representative Genes",
    #     pad=20,
    #     fontweight="bold",
    #     fontsize=12,
    # )
    save_plot(fig, os.path.join(out_dir, f"cluster_{c_label}_ranked_genes_table.png"))


def plot_cluster_representative_trajectories(
    c_label: int,
    top_indices: list[int],
    adata_train,
    pred_x_mean: np.ndarray,
    out_dir: str,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    for idx in top_indices:
        gene_name = adata_train.var_names[idx]
        ax.plot(
            pred_x_mean[:, idx],
            linewidth=2.5,
            label=gene_name,
        )
    ax.set_title(
        f"Cluster {c_label}: Representative Gene Trajectories",
        fontweight="bold",
        fontsize=14,
    )
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Scaled Expression")
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    save_plot(
        fig, os.path.join(out_dir, f"cluster_{c_label}_representative_trajectories.png")
    )


def plot_cluster_top_trajectories(
    c_label: int,
    top_indices: list[int],
    adata_train,
    mean_pred_x: np.ndarray,
    out_dir: str,
    n_top: int = 5,
) -> None:
    """
    Plot top N gene trajectories for a cluster with emphasis and styling.

    Parameters
    ----------
    top_indices : List of gene indices in the cluster
    n_top : Number of top genes to highlight
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    gene_names = [adata_train.var_names[i] for i in top_indices]
    colors = plt.cm.tab10(np.linspace(0, 1, len(top_indices)))

    # Plot all cluster genes, highlight top n_top
    for idx, (gene_idx, color) in enumerate(zip(top_indices, colors)):
        gene_name = adata_train.var_names[gene_idx]
        trajectory = mean_pred_x[:, gene_idx]

        if idx < n_top:
            # Top genes: thick, marked
            ax.plot(
                trajectory,
                linewidth=3,
                label=f"{gene_name} (Top {idx + 1})",
                color=color,
                alpha=0.9,
                zorder=10 - idx,
            )
        else:
            # Other genes: thin, faded
            ax.plot(trajectory, linewidth=1, alpha=0.3, color=color, zorder=1)

    ax.set_title(
        f"Cluster {c_label}: Top Gene Trajectories", fontweight="bold", fontsize=14
    )
    ax.set_xlabel("Time Step", fontsize=11)
    ax.set_ylabel("Scaled Expression", fontsize=11)
    ax.legend(loc="upper left", fontsize=10, framealpha=0.95)
    ax.grid(True, alpha=0.3)

    save_plot(fig, os.path.join(out_dir, f"cluster_{c_label}_top_trajectories.png"))


def plot_cluster_top_trajectories_with_violin(
    c_label: int,
    top_indices: list[int],
    adata_train,
    mean_pred_x: np.ndarray,
    x_train: np.ndarray,
    t_train: np.ndarray,
    out_dir: str,
    n_top: int = 5,
) -> None:
    """
    Plot top gene trajectories with real data distribution overlaid (violin plots).

    Parameters
    ----------
    x_train : [cells, genes] expression data
    t_train : [cells] time points (continuous, will be binned)
    """
    x_train_np = x_train.numpy() if hasattr(x_train, "numpy") else x_train
    t_train_np = t_train.numpy() if hasattr(t_train, "numpy") else t_train

    # Bin time points into ~20 bins for data distribution
    n_bins = min(20, int(mean_pred_x.shape[0]))
    t_bins = np.linspace(t_train_np.min(), t_train_np.max(), n_bins + 1)
    bin_centers = (t_bins[:-1] + t_bins[1:]) / 2

    gene_names = [adata_train.var_names[i] for i in top_indices]
    n_genes = min(len(top_indices), n_top)
    n_cols = max(1, int(np.ceil(np.sqrt(n_genes * 1.5))))
    n_rows = (n_genes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows))
    
    if n_genes == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for ax_idx, (gene_idx, ax) in enumerate(zip(top_indices[:n_top], axes)):
        gene_name = adata_train.var_names[gene_idx]
        trajectory = mean_pred_x[:, gene_idx]

        # Prepare data for violin plot
        gene_data = x_train_np[:, gene_idx]
        bin_indices = np.digitize(t_train_np, t_bins) - 1
        bin_indices = np.clip(bin_indices, 0, len(bin_centers) - 1)

        # Create violin data
        parts = []
        positions = []
        for b_idx in range(len(bin_centers)):
            mask = bin_indices == b_idx
            if np.sum(mask) > 0:
                parts.append(gene_data[mask])
                positions.append(bin_centers[b_idx])

        # Plot violin
        if len(parts) > 1:
            ax.violinplot(
                parts,
                positions=positions,
                widths=0.7,
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )

        # Overlay predicted trajectory
        t_pred = np.linspace(t_train_np.min(), t_train_np.max(), len(trajectory))
        ax.plot(t_pred, trajectory, "r-", linewidth=3, label="Predicted", zorder=10)

        ax.set_title(
            f"{gene_name} - Trajectory with Data Distribution",
            fontweight="bold",
            fontsize=12,
        )
        ax.set_xlabel("Time", fontsize=10)
        ax.set_ylabel("Expression (scaled)", fontsize=10)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)
        
    # Hide extra subplots
    for i in range(n_genes, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        f"Cluster {c_label}: Top Trajectories with Data Distribution (Violin)",
        fontweight="bold",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout()
    save_plot(
        fig,
        os.path.join(out_dir, f"cluster_{c_label}_top_trajectories_with_violin.png"),
    )


def plot_cluster_top_trajectories_with_boxplot(
    c_label: int,
    top_indices: list[int],
    adata_train,
    mean_pred_x: np.ndarray,
    x_train: np.ndarray,
    t_train: np.ndarray,
    out_dir: str,
    n_top: int = 5,
) -> None:
    """
    Plot top gene trajectories with real data distribution overlaid (box plots).
    """
    x_train_np = x_train.numpy() if hasattr(x_train, "numpy") else x_train
    t_train_np = t_train.numpy() if hasattr(t_train, "numpy") else t_train

    # Bin time points
    n_bins = min(20, int(mean_pred_x.shape[0]))
    t_bins = np.linspace(t_train_np.min(), t_train_np.max(), n_bins + 1)
    bin_centers = (t_bins[:-1] + t_bins[1:]) / 2

    n_genes = min(len(top_indices), n_top)
    n_cols = max(1, int(np.ceil(np.sqrt(n_genes * 1.5))))
    n_rows = (n_genes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows))
    
    if n_genes == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for ax_idx, (gene_idx, ax) in enumerate(zip(top_indices[:n_top], axes)):
        gene_name = adata_train.var_names[gene_idx]
        trajectory = mean_pred_x[:, gene_idx]

        # Prepare box plot data
        gene_data = x_train_np[:, gene_idx]
        bin_indices = np.digitize(t_train_np, t_bins) - 1
        bin_indices = np.clip(bin_indices, 0, len(bin_centers) - 1)

        parts = []
        positions = []
        for b_idx in range(len(bin_centers)):
            mask = bin_indices == b_idx
            if np.sum(mask) > 0:
                parts.append(gene_data[mask])
                positions.append(bin_centers[b_idx])

        # Plot box plot
        if len(parts) > 1:
            ax.boxplot(
                parts,
                positions=positions,
                widths=0.6,
                patch_artist=True,
                boxprops=dict(facecolor="lightblue", alpha=0.7),
                medianprops=dict(color="blue", linewidth=2),
            )

        # Overlay predicted trajectory
        t_pred = np.linspace(t_train_np.min(), t_train_np.max(), len(trajectory))
        ax.plot(
            t_pred,
            trajectory,
            "r-",
            linewidth=3,
            label="Predicted",
            zorder=10,
        )

        ax.set_title(
            f"{gene_name} - Trajectory with Data Distribution",
            fontweight="bold",
            fontsize=12,
        )
        ax.set_xlabel("Time", fontsize=10)
        ax.set_ylabel("Expression (scaled)", fontsize=10)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")

    # Hide extra subplots
    for i in range(n_genes, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        f"Cluster {c_label}: Top Trajectories with Data Distribution (Box Plot)",
        fontweight="bold",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout()
    save_plot(
        fig, os.path.join(out_dir, f"cluster_{c_label}_top_trajectories_with_box.png")
    )


def plot_cluster_top_trajectories_scatter_overlay(
    c_label: int,
    top_indices: list[int],
    adata_train,
    mean_pred_x: np.ndarray,
    x_train: np.ndarray,
    t_train: np.ndarray,
    out_dir: str,
    n_top: int = 5,
) -> None:
    """
    Plot top gene trajectories with real data points scattered (all data, semi-transparent).
    """
    x_train_np = x_train.numpy() if hasattr(x_train, "numpy") else x_train
    t_train_np = t_train.numpy() if hasattr(t_train, "numpy") else t_train

    n_genes = min(len(top_indices), n_top)
    n_cols = max(1, int(np.ceil(np.sqrt(n_genes * 1.5))))
    n_rows = (n_genes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows))
    
    if n_genes == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for ax_idx, (gene_idx, ax) in enumerate(zip(top_indices[:n_top], axes)):
        gene_name = adata_train.var_names[gene_idx]
        trajectory = mean_pred_x[:, gene_idx]

        # Scatter real data
        gene_data = x_train_np[:, gene_idx]
        scatter = ax.scatter(
            t_train_np, gene_data, alpha=0.2, s=10, c="gray", label="Real data points"
        )

        # Overlay predicted trajectory with confidence
        t_pred = np.linspace(t_train_np.min(), t_train_np.max(), len(trajectory))
        ax.plot(
            t_pred,
            trajectory,
            "r-",
            linewidth=3,
            label="Predicted mean",
            zorder=10,
        )

        ax.set_title(
            f"{gene_name} - Trajectory with Individual Cells",
            fontweight="bold",
            fontsize=12,
        )
        ax.set_xlabel("Time", fontsize=10)
        ax.set_ylabel("Expression (scaled)", fontsize=10)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)

    # Hide extra subplots
    for i in range(n_genes, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        f"Cluster {c_label}: Top Trajectories with Scatter Data Overlay",
        fontweight="bold",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout()
    save_plot(
        fig,
        os.path.join(out_dir, f"cluster_{c_label}_top_trajectories_with_scatter.png"),
    )


# ============================================================================
# Unified Y-Axis Scale Versions (all genes share same scale for comparison)
# ============================================================================


def plot_cluster_top_trajectories_with_violin_unified_yaxis(
    c_label: int,
    top_indices: list[int],
    adata_train,
    mean_pred_x: np.ndarray,
    x_train: np.ndarray,
    t_train: np.ndarray,
    out_dir: str,
    n_top: int = 5,
    y_limits_method="std",
) -> None:
    """
    Plot top gene trajectories with violin overlays using unified y-axis scale.
    Allows direct comparison across genes.
    """
    x_train_np = x_train.numpy() if hasattr(x_train, "numpy") else x_train
    t_train_np = t_train.numpy() if hasattr(t_train, "numpy") else t_train

    # Compute global y-limits from all genes
    if y_limits_method == "std":
        y_limits = (np.mean(x_train_np[:, top_indices[:n_top]]) - np.std(x_train_np[:, top_indices[:n_top]]),
                    np.mean(x_train_np[:, top_indices[:n_top]]) + np.std(x_train_np[:, top_indices[:n_top]]))
    else:
        y_min = np.min(x_train_np[:, top_indices[:n_top]])
        y_max = np.max(x_train_np[:, top_indices[:n_top]])
        y_margin = (y_max - y_min) * 0.1
        y_limits = (y_min - y_margin, y_max + y_margin)

    # Bin time points
    n_bins = min(20, int(mean_pred_x.shape[0]))
    t_bins = np.linspace(t_train_np.min(), t_train_np.max(), n_bins + 1)
    bin_centers = (t_bins[:-1] + t_bins[1:]) / 2

    n_genes = min(len(top_indices), n_top)
    n_cols = max(1, int(np.ceil(np.sqrt(n_genes * 1.5))))
    n_rows = (n_genes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows))
    
    if n_genes == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for ax_idx, (gene_idx, ax) in enumerate(zip(top_indices[:n_top], axes)):
        gene_name = adata_train.var_names[gene_idx]
        trajectory = mean_pred_x[:, gene_idx]

        gene_data = x_train_np[:, gene_idx]
        bin_indices = np.digitize(t_train_np, t_bins) - 1
        bin_indices = np.clip(bin_indices, 0, len(bin_centers) - 1)

        parts = []
        positions = []
        for b_idx in range(len(bin_centers)):
            mask = bin_indices == b_idx
            if np.sum(mask) > 0:
                parts.append(gene_data[mask])
                positions.append(bin_centers[b_idx])

        if len(parts) > 1:
            ax.violinplot(
                parts,
                positions=positions,
                widths=0.7,
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )

        t_pred = np.linspace(t_train_np.min(), t_train_np.max(), len(trajectory))
        ax.plot(t_pred, trajectory, "r-", linewidth=3, label="Predicted", zorder=10)

        ax.set_title(f"{gene_name}", fontweight="bold", fontsize=12)
        # 最後の行周辺でなくてもXラベルをつけておくか、一律でつける
        ax.set_xlabel("Time", fontsize=10)
        ax.set_ylabel("Expression (scaled)", fontsize=10)
        ax.set_ylim(y_limits)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)

    # Hide extra subplots
    for i in range(n_genes, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        f"Cluster {c_label}: Unified Y-Axis Violin Plots (Top {n_genes})",
        fontweight="bold",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout()
    save_plot(
        fig,
        os.path.join(
            out_dir, f"cluster_{c_label}_top_trajectories_violin_unified_yaxis.png"
        ),
    )


def plot_cluster_top_trajectories_with_boxplot_unified_yaxis(
    c_label: int,
    top_indices: list[int],
    adata_train,
    mean_pred_x: np.ndarray,
    x_train: np.ndarray,
    t_train: np.ndarray,
    out_dir: str,
    n_top: int = 5,
    y_limits_method: str = "std",
) -> None:
    """
    Plot top gene trajectories with box plot overlays using unified y-axis scale.
    """
    x_train_np = x_train.numpy() if hasattr(x_train, "numpy") else x_train
    t_train_np = t_train.numpy() if hasattr(t_train, "numpy") else t_train

    if y_limits_method == "std":
        y_limits = (np.mean(x_train_np[:, top_indices[:n_top]]) - np.std(x_train_np[:, top_indices[:n_top]]),
                    np.mean(x_train_np[:, top_indices[:n_top]]) + np.std(x_train_np[:, top_indices[:n_top]]))
    else:
        y_min = np.min(x_train_np[:, top_indices[:n_top]])
        y_max = np.max(x_train_np[:, top_indices[:n_top]])
        y_margin = (y_max - y_min) * 0.1
        y_limits = (y_min - y_margin, y_max + y_margin)

    n_bins = min(20, int(mean_pred_x.shape[0]))
    t_bins = np.linspace(t_train_np.min(), t_train_np.max(), n_bins + 1)
    bin_centers = (t_bins[:-1] + t_bins[1:]) / 2

    n_genes = min(len(top_indices), n_top)
    n_cols = max(1, int(np.ceil(np.sqrt(n_genes * 1.5))))
    n_rows = (n_genes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows))
    
    if n_genes == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for ax_idx, (gene_idx, ax) in enumerate(zip(top_indices[:n_top], axes)):
        gene_name = adata_train.var_names[gene_idx]
        trajectory = mean_pred_x[:, gene_idx]

        gene_data = x_train_np[:, gene_idx]
        bin_indices = np.digitize(t_train_np, t_bins) - 1
        bin_indices = np.clip(bin_indices, 0, len(bin_centers) - 1)

        parts = []
        positions = []
        for b_idx in range(len(bin_centers)):
            mask = bin_indices == b_idx
            if np.sum(mask) > 0:
                parts.append(gene_data[mask])
                positions.append(bin_centers[b_idx])

        if len(parts) > 1:
            ax.boxplot(
                parts,
                positions=positions,
                widths=0.6,
                patch_artist=True,
                boxprops=dict(facecolor="lightblue", alpha=0.7),
                medianprops=dict(color="blue", linewidth=2),
            )

        t_pred = np.linspace(t_train_np.min(), t_train_np.max(), len(trajectory))
        ax.plot(
            t_pred,
            trajectory,
            "r-",
            linewidth=3,
            label="Predicted",
            zorder=10,
        )

        ax.set_title(f"{gene_name}", fontweight="bold", fontsize=12)
        ax.set_xlabel("Time", fontsize=10)
        ax.set_ylabel("Expression (scaled)", fontsize=10)
        ax.set_ylim(y_limits)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")

    # Hide extra subplots
    for i in range(n_genes, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        f"Cluster {c_label}: Unified Y-Axis Box Plots (Top {n_genes})",
        fontweight="bold",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout()
    save_plot(
        fig,
        os.path.join(
            out_dir, f"cluster_{c_label}_top_trajectories_box_unified_yaxis.png"
        ),
    )


def plot_cluster_top_trajectories_scatter_unified_yaxis(
    c_label: int,
    top_indices: list[int],
    adata_train,
    mean_pred_x: np.ndarray,
    x_train: np.ndarray,
    t_train: np.ndarray,
    out_dir: str,
    n_top: int = 5,
    y_limits_method: str = "std",
) -> None:
    """
    Plot top gene trajectories with scatter overlays using unified y-axis scale.
    """
    x_train_np = x_train.numpy() if hasattr(x_train, "numpy") else x_train
    t_train_np = t_train.numpy() if hasattr(t_train, "numpy") else t_train

    if y_limits_method == "std":
        y_limits = (np.mean(x_train_np[:, top_indices[:n_top]]) - np.std(x_train_np[:, top_indices[:n_top]]),
                    np.mean(x_train_np[:, top_indices[:n_top]]) + np.std(x_train_np[:, top_indices[:n_top]]))
    else:
        y_min = np.min(x_train_np[:, top_indices[:n_top]])
        y_max = np.max(x_train_np[:, top_indices[:n_top]])
        y_margin = (y_max - y_min) * 0.1
        y_limits = (y_min - y_margin, y_max + y_margin)

    n_genes = min(len(top_indices), n_top)
    n_cols = max(1, int(np.ceil(np.sqrt(n_genes * 1.5))))
    n_rows = (n_genes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows))
    
    if n_genes == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for ax_idx, (gene_idx, ax) in enumerate(zip(top_indices[:n_top], axes)):
        gene_name = adata_train.var_names[gene_idx]
        trajectory = mean_pred_x[:, gene_idx]

        gene_data = x_train_np[:, gene_idx]
        ax.scatter(
            t_train_np, gene_data, alpha=0.2, s=10, c="gray", label="Real data points"
        )

        t_pred = np.linspace(t_train_np.min(), t_train_np.max(), len(trajectory))
        ax.plot(
            t_pred,
            trajectory,
            "r-",
            linewidth=3,
            label="Predicted",
            zorder=10,
        )

        ax.set_title(f"{gene_name}", fontweight="bold", fontsize=12)
        ax.set_xlabel("Time", fontsize=10)
        ax.set_ylabel("Expression (scaled)", fontsize=10)
        ax.set_ylim(y_limits)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)
        
    # Hide extra subplots
    for i in range(n_genes, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        f"Cluster {c_label}: Unified Y-Axis Scatter Plots (Top {n_genes})",
        fontweight="bold",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout()
    save_plot(
        fig,
        os.path.join(
            out_dir, f"cluster_{c_label}_top_trajectories_scatter_unified_yaxis.png"
        ),
    )


# ============================================================================
# Multi-Gene Single-Image Versions (5 genes per image, unified y-axis)
# ============================================================================


def plot_cluster_markers_multi_gene_violin(
    c_label: int,
    top_indices: list[int],
    adata_train,
    mean_pred_x: np.ndarray,
    x_train: np.ndarray,
    t_train: np.ndarray,
    out_dir: str,
    n_genes_per_image: int = 5,
    y_limits_method: str = "std",
) -> None:
    """
    Plot multiple genes (e.g. top 5) on single image with unified y-axis (Violin).
    """
    x_train_np = x_train.numpy() if hasattr(x_train, "numpy") else x_train
    t_train_np = t_train.numpy() if hasattr(t_train, "numpy") else t_train

    n_genes = min(len(top_indices), n_genes_per_image)
    if y_limits_method == "std":
        y_limits = (np.mean(x_train_np[:, top_indices[:n_genes]]) - np.std(x_train_np[:, top_indices[:n_genes]]),
                    np.mean(x_train_np[:, top_indices[:n_genes]]) + np.std(x_train_np[:, top_indices[:n_genes]]))
    else:
        y_min = np.min(x_train_np[:, top_indices[:n_genes]])
        y_max = np.max(x_train_np[:, top_indices[:n_genes]])
        y_margin = (y_max - y_min) * 0.1
        y_limits = (y_min - y_margin, y_max + y_margin)

    n_bins = min(20, int(mean_pred_x.shape[0]))
    t_bins = np.linspace(t_train_np.min(), t_train_np.max(), n_bins + 1)
    bin_centers = (t_bins[:-1] + t_bins[1:]) / 2

    # Create grid layout (2 rows x 3 cols typically for 5 genes)
    n_cols = max(1, int(np.ceil(np.sqrt(n_genes * 1.5))))
    n_rows = (n_genes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows))

    if n_genes == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for gene_pos, gene_idx in enumerate(top_indices[:n_genes]):
        ax = axes[gene_pos]
        gene_name = adata_train.var_names[gene_idx]
        trajectory = mean_pred_x[:, gene_idx]

        gene_data = x_train_np[:, gene_idx]
        bin_indices = np.digitize(t_train_np, t_bins) - 1
        bin_indices = np.clip(bin_indices, 0, len(bin_centers) - 1)

        parts = []
        positions = []
        for b_idx in range(len(bin_centers)):
            mask = bin_indices == b_idx
            if np.sum(mask) > 0:
                parts.append(gene_data[mask])
                positions.append(bin_centers[b_idx])

        if len(parts) > 1:
            ax.violinplot(
                parts,
                positions=positions,
                widths=0.7,
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )

        t_pred = np.linspace(t_train_np.min(), t_train_np.max(), len(trajectory))
        ax.plot(t_pred, trajectory, "r-", linewidth=2.5, label="Predicted", zorder=10)

        ax.set_title(f"{gene_name}", fontweight="bold", fontsize=11)
        ax.set_ylabel("Expression", fontsize=9)
        ax.set_xlabel("Time", fontsize=9)
        ax.set_ylim(y_limits)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

    # Hide extra subplots
    for i in range(n_genes, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        f"Cluster {c_label}: Top {n_genes} Markers (Violin, Unified Y-Axis)",
        fontweight="bold",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout()
    save_plot(
        fig, os.path.join(out_dir, f"cluster_{c_label}_top{n_genes}_markers_violin.png")
    )


def plot_cluster_markers_multi_gene_boxplot(
    c_label: int,
    top_indices: list[int],
    adata_train,
    mean_pred_x: np.ndarray,
    x_train: np.ndarray,
    t_train: np.ndarray,
    out_dir: str,
    n_genes_per_image: int = 5,
    y_limits_method: str = "std",
) -> None:
    """
    Plot multiple genes (e.g. top 5) on single image with unified y-axis (Box Plot).
    """
    x_train_np = x_train.numpy() if hasattr(x_train, "numpy") else x_train
    t_train_np = t_train.numpy() if hasattr(t_train, "numpy") else t_train

    n_genes = min(len(top_indices), n_genes_per_image)
    if y_limits_method == "std":
        y_limits = (np.mean(x_train_np[:, top_indices[:n_genes]]) - np.std(x_train_np[:, top_indices[:n_genes]]),
                    np.mean(x_train_np[:, top_indices[:n_genes]]) + np.std(x_train_np[:, top_indices[:n_genes]]))
    else:
        y_min = np.min(x_train_np[:, top_indices[:n_genes]])
        y_max = np.max(x_train_np[:, top_indices[:n_genes]])
        y_margin = (y_max - y_min) * 0.1
        y_limits = (y_min - y_margin, y_max + y_margin)

    n_bins = min(20, int(mean_pred_x.shape[0]))
    t_bins = np.linspace(t_train_np.min(), t_train_np.max(), n_bins + 1)
    bin_centers = (t_bins[:-1] + t_bins[1:]) / 2

    n_cols = max(1, int(np.ceil(np.sqrt(n_genes * 1.5))))
    n_rows = (n_genes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows))

    if n_genes == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for gene_pos, gene_idx in enumerate(top_indices[:n_genes]):
        ax = axes[gene_pos]
        gene_name = adata_train.var_names[gene_idx]
        trajectory = mean_pred_x[:, gene_idx]

        gene_data = x_train_np[:, gene_idx]
        bin_indices = np.digitize(t_train_np, t_bins) - 1
        bin_indices = np.clip(bin_indices, 0, len(bin_centers) - 1)

        parts = []
        positions = []
        for b_idx in range(len(bin_centers)):
            mask = bin_indices == b_idx
            if np.sum(mask) > 0:
                parts.append(gene_data[mask])
                positions.append(bin_centers[b_idx])

        if len(parts) > 1:
            ax.boxplot(
                parts,
                positions=positions,
                widths=0.6,
                patch_artist=True,
                boxprops=dict(facecolor="lightblue", alpha=0.7),
                medianprops=dict(color="blue", linewidth=2),
            )

        t_pred = np.linspace(t_train_np.min(), t_train_np.max(), len(trajectory))
        ax.plot(
            t_pred,
            trajectory,
            "r-",
            linewidth=2.5,
            label="Predicted",
            zorder=10,
        )

        ax.set_title(f"{gene_name}", fontweight="bold", fontsize=11)
        ax.set_ylabel("Expression", fontsize=9)
        ax.set_xlabel("Time", fontsize=9)
        ax.set_ylim(y_limits)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

    for i in range(n_genes, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        f"Cluster {c_label}: Top {n_genes} Markers (Box Plot, Unified Y-Axis)",
        fontweight="bold",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout()
    save_plot(
        fig,
        os.path.join(out_dir, f"cluster_{c_label}_top{n_genes}_markers_boxplot.png"),
    )


def plot_cluster_markers_multi_gene_scatter(
    c_label: int,
    top_indices: list[int],
    adata_train,
    mean_pred_x: np.ndarray,
    x_train: np.ndarray,
    t_train: np.ndarray,
    out_dir: str,
    n_genes_per_image: int = 5,
    y_limits_method="std",
) -> None:
    """
    Plot multiple genes (e.g. top 5) on single image with unified y-axis (Scatter).
    """
    x_train_np = x_train.numpy() if hasattr(x_train, "numpy") else x_train
    t_train_np = t_train.numpy() if hasattr(t_train, "numpy") else t_train

    n_genes = min(len(top_indices), n_genes_per_image)
    if y_limits_method == "std":
        y_limits = (np.mean(x_train_np[:, top_indices[:n_genes]]) - np.std(x_train_np[:, top_indices[:n_genes]]),
                    np.mean(x_train_np[:, top_indices[:n_genes]]) + np.std(x_train_np[:, top_indices[:n_genes]]))
    else:
        y_min = np.min(x_train_np[:, top_indices[:n_genes]])
        y_max = np.max(x_train_np[:, top_indices[:n_genes]])
        y_margin = (y_max - y_min) * 0.1
        y_limits = (y_min - y_margin, y_max + y_margin)

    n_cols = max(1, int(np.ceil(np.sqrt(n_genes * 1.5))))
    n_rows = (n_genes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows))

    if n_genes == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for gene_pos, gene_idx in enumerate(top_indices[:n_genes]):
        ax = axes[gene_pos]
        gene_name = adata_train.var_names[gene_idx]
        trajectory = mean_pred_x[:, gene_idx]

        gene_data = x_train_np[:, gene_idx]
        ax.scatter(t_train_np, gene_data, alpha=0.2, s=8, c="gray", label="Real data")

        t_pred = np.linspace(t_train_np.min(), t_train_np.max(), len(trajectory))
        ax.plot(
            t_pred,
            trajectory,
            "r-",
            linewidth=2.5,
            label="Predicted",
            zorder=10,
        )

        ax.set_title(f"{gene_name}", fontweight="bold", fontsize=11)
        ax.set_ylabel("Expression", fontsize=9)
        ax.set_xlabel("Time", fontsize=9)
        ax.set_ylim(y_limits)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

    for i in range(n_genes, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        f"Cluster {c_label}: Top {n_genes} Markers (Scatter, Unified Y-Axis)",
        fontweight="bold",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout()
    save_plot(
        fig,
        os.path.join(out_dir, f"cluster_{c_label}_top{n_genes}_markers_scatter.png"),
    )
