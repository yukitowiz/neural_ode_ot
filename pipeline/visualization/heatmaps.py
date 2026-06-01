from __future__ import annotations

import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

try:
    import seaborn as sns
    _HAVE_SNS = True
except ImportError as exc:
    sns = None
    _HAVE_SNS = False
    _SEABORN_IMPORT_ERROR = exc
    warnings.warn("seaborn is not installed; falling back to matplotlib for heatmaps.")

from .base import save_plot


def plot_expression_heatmap(
    pred_x_node: np.ndarray,
    adata_train,
    out_dir: str,
    n_genes_show: int = 50,
) -> None:
    """[Tier 4-2] Heatmap of top-variance gene expression across timepoints."""
    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]
    
    # FIX: Calculate variance on raw data to find the truly dynamic genes
    raw_gene_vars = np.var(gene_trajs, axis=1)
    top_idx = np.argsort(raw_gene_vars)[-min(n_genes_show, len(raw_gene_vars)):][::-1]
    
    # Scale only for visualization (so colors are comparable)
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs.T).T  # Transpose correctly for scaling over time
    
    subset = gene_norm[top_idx]
    gene_names = adata_train.var_names[top_idx]

    fig, ax = plt.subplots(figsize=(12, 8))
    if _HAVE_SNS:
        sns.heatmap(
            subset, cmap="RdBu_r", center=0,
            cbar_kws={"label": "Expression (normalized)"},
            xticklabels=np.arange(subset.shape[1]),
            yticklabels=gene_names,
            ax=ax,
        )
    else:
        im = ax.imshow(subset, aspect="auto", cmap="RdBu_r")
        plt.colorbar(im, ax=ax, label="Expression (normalized)")
        ax.set_yticks(range(len(gene_names)))
        ax.set_yticklabels(gene_names, fontsize=7)
    ax.set_xlabel("Timepoint")
    ax.set_ylabel("Gene")
    ax.set_title(
        f"Gene Expression Heatmap (Top {len(gene_names)} by Raw Variance)",
        fontsize=12, fontweight="bold",
    )
    save_plot(fig, os.path.join(out_dir, "expression_heatmap.png"))


def plot_hierarchical_clustermap(
    pred_x_node: np.ndarray,
    adata_train,
    out_dir: str,
    n_genes_show: int = 100,
) -> None:
    """[Tier 4-HC] Hierarchical clustering heatmap (Clustermap) of gene trajectories."""
    if not _HAVE_SNS:
        return

    import pandas as pd
    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]
    
    # FIX: Calculate variance on raw data
    raw_gene_vars = np.var(gene_trajs, axis=1)
    top_idx = np.argsort(raw_gene_vars)[-min(n_genes_show, len(raw_gene_vars)):][::-1]
    
    # Scale only for visualization
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs.T).T
    
    subset = gene_norm[top_idx]
    gene_names = adata_train.var_names[top_idx]

    df = pd.DataFrame(subset, index=gene_names, columns=[f"T{i}" for i in range(subset.shape[1])])

    # Generate Clustermap
    g = sns.clustermap(
        df,
        cmap="RdBu_r",
        center=0,
        z_score=None,  # Already normalized
        col_cluster=True,
        row_cluster=True,
        figsize=(14, 12),
        cbar_kws={"label": "Expression (scaled)"},
    )
    g.fig.suptitle(f"Hierarchical Clustering of Gene Trajectories (Top {len(gene_names)})", 
                    fontsize=16, fontweight="bold", y=1.02)
    
    # Save the figure object directly using save_plot helper
    p = os.path.join(out_dir, "hierarchical_clustermap.png")
    g.savefig(p, dpi=300, bbox_inches='tight')
    plt.close(g.fig)
