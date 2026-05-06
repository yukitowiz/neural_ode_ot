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
    import sys
    # DEBUG: Log what we received
    print(f"[DEBUG c{c_label}] top_indices={top_indices}, range: {min(top_indices)}-{max(top_indices)}", file=sys.stderr, flush=True)
    print(f"[DEBUG c{c_label}] pred_x_samples type={type(pred_x_samples)}, pred_x_mean shape={pred_x_mean.shape}", file=sys.stderr, flush=True)
    if isinstance(pred_x_samples, list) and len(pred_x_samples) > 0:
        print(f"[DEBUG c{c_label}] pred_x_samples[0] shape={pred_x_samples[0].shape}", file=sys.stderr, flush=True)
    
    gene_names = [adata_train.var_names[i] for i in top_indices]
    ref_genes = [k for k, v in cluster_to_target.items() if v == c_label]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    # 1. Table
    axes[0].axis("off")
    axes[0].set_title(f"Cluster {c_label} Top Genes", pad=12, fontweight='bold')
    cell_text = [[f"{r+1}", gene_names[r], f"{distances[r]:.4f}"] for r in range(len(gene_names))]
    table = axes[0].table(cellText=cell_text, colLabels=["Rank", "Gene", "Dist"], loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)

    # 2. Trajectories
    for idx in top_indices:
        axes[1].plot(pred_x_mean[:, idx], linewidth=2, label=adata_train.var_names[idx])
    axes[1].set_title(f"Representative Trajectories (Ref: {', '.join(ref_genes) if ref_genes else '-'})")
    axes[1].set_xlabel("Time Step")
    axes[1].set_ylabel("Scaled Expression")
    axes[1].legend(fontsize=7, bbox_to_anchor=(1.05, 1))
    axes[1].grid(True, alpha=0.3)

    # 3. Uncertainty
    if pred_x_samples is not None and len(pred_x_samples) > 0:
        stack = np.stack(pred_x_samples)
        m, s = stack.mean(axis=0), stack.std(axis=0)
        t_idx = top_indices[0]
        axes[2].plot(m[:, t_idx], color="black", linewidth=2)
        axes[2].fill_between(range(len(m)), m[:, t_idx]-s[:, t_idx], m[:, t_idx]+s[:, t_idx], alpha=0.2)
        axes[2].set_title(f"Uncertainty Band: {adata_train.var_names[t_idx]}")
        axes[2].set_xlabel("Time Step")
        axes[2].set_ylabel("Expression Level")
    else:
        axes[2].axis("off")

    # 4. Marker summary
    axes[3].axis("off")
    txt = f"Cluster {c_label}\n\nKnown Markers:\n{', '.join(ref_genes) if ref_genes else 'None'}\n\n"
    txt += "Top Representative:\n" + "\n".join([f"- {g}" for g in gene_names[:3]])
    axes[3].text(0.1, 0.5, txt, fontsize=12, va='center', family='monospace')

    fig.suptitle(f"Cluster {c_label} Analysis Summary", fontsize=16, fontweight='bold')
    save_plot(fig, os.path.join(out_dir, "clusters", f"cluster_{c_label}_summary_panel.png"))


def plot_cluster_ranked_genes_table(c_label: int, top_indices: list[int], distances: np.ndarray, adata_train, out_dir: str) -> None:
    gene_names = [adata_train.var_names[i] for i in top_indices]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")
    cell_text = [[f"{r+1}", gene_names[r], f"{distances[r]:.4f}"] for r in range(len(gene_names))]
    table = ax.table(cellText=cell_text, colLabels=["Rank", "Gene", "Distance to Centroid"], loc="center", cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax.set_title(f"Cluster {c_label}: Ranked Representative Genes", pad=20, fontweight='bold', fontsize=14)
    save_plot(fig, os.path.join(out_dir, "clusters", f"cluster_{c_label}_ranked_genes_table.png"))


def plot_cluster_representative_trajectories(c_label: int, top_indices: list[int], adata_train, pred_x_mean: np.ndarray, out_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    for idx in top_indices:
        gene_name = adata_train.var_names[idx]
        ax.plot(pred_x_mean[:, idx], linewidth=2.5, label=gene_name, marker='o', markersize=4)
    ax.set_title(f"Cluster {c_label}: Representative Gene Trajectories", fontweight='bold', fontsize=14)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Scaled Expression")
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    save_plot(fig, os.path.join(out_dir, "clusters", f"cluster_{c_label}_representative_trajectories.png"))
