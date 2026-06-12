from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
# import umap.umap_ as umap
import cuml.manifold.umap as umap

from .base import save_plot
from target_gene_sets import genes_in_data

def plot_umap(adata_train, emb, labels, title:str, filename:str, out_dir: str, overlay_genes=False, separate_noise=False):
    marker_groups = genes_in_data(adata_train.var_names)
    marker_idx_list = [
        i for i, g in enumerate(adata_train.var_names)
        if any(g in genes for genes in marker_groups.values())
    ]

    fig, ax = plt.subplots(figsize=(10, 8))
    if separate_noise:
        noise_mask = (labels == -1)
        ax.scatter(emb[noise_mask, 0], emb[noise_mask, 1], c='lightgray', s=20, label='Noise', alpha=0.3)
        sc = ax.scatter(emb[~noise_mask, 0], emb[~noise_mask, 1], c=labels[~noise_mask], cmap="Spectral", s=50, alpha=0.6)
    else:
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=labels, cmap="Spectral", s=50, alpha=0.6)
    if overlay_genes:
        for idx in marker_idx_list:
            g = adata_train.var_names[idx]
            ax.scatter(emb[idx, 0], emb[idx, 1], color="red", s=120,
                       edgecolors="black", linewidth=1.5, zorder=5)
            ax.annotate(
                f"{g} (C{labels[idx]})", (emb[idx, 0], emb[idx, 1]),
                xytext=(5, 5), textcoords="offset points", fontsize=5, fontweight="normal",
                bbox=dict(boxstyle="round,pad=0.1", facecolor="yellow", alpha=0.5),
            )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    plt.colorbar(sc, ax=ax, label="Dynamic Cluster")
    ax.grid(True, alpha=0.3)
    save_plot(fig, os.path.join(out_dir, filename))

def plot_kinematic_ablation_umap(
    pred_x_node: np.ndarray,
    adata_train,
    out_dir: str,
) -> None:
    """[Tier 4-KA] Kinematic ablation: pos / pos+vel / pos+vel+acc UMAPs."""
    pred_mean = pred_x_node.mean(axis=1)  # [T, genes]
    x_traj = pred_mean.T  # [genes, T]
    v_traj = np.gradient(x_traj, axis=1)
    a_traj = np.gradient(v_traj, axis=1)

    scaler = StandardScaler()
    x_norm = scaler.fit_transform(x_traj)
    xv_norm = scaler.fit_transform(np.hstack([x_traj, v_traj]))
    xva_norm = scaler.fit_transform(np.hstack([x_traj, v_traj, a_traj]))

    mode_specs = [
        ("pos", x_norm, "Position only", "kinematic_umap_pos.png"),
        ("pos_vel", xv_norm, "Position + Velocity", "kinematic_umap_pos_vel.png"),
        ("full", xva_norm, "Position + Velocity + Acceleration", "kinematic_umap_full.png"),
    ]

    summary_rows = []
    for mode_name, features, title_suffix, filename in mode_specs:
        emb = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=42, verbose=True).fit_transform(features)
        k = max(2, min(8, features.shape[0] // 5))
        labels = KMeans(n_clusters=k, random_state=42, n_init=5).fit_predict(features)
        sil = float("nan")
        if len(np.unique(labels)) > 1 and features.shape[0] > len(np.unique(labels)):
            try:
                sil = silhouette_score(features, labels)
            except Exception as exc:
                warnings.warn(f"Silhouette score calculation failed for mode {mode_name!r}: {exc}")
        summary_rows.append({
            "mode": mode_name,
            "n_genes": int(features.shape[0]),
            "n_features": int(features.shape[1]),
            "n_clusters": int(k),
            "silhouette": float(sil) if sil == sil else float("nan"),
            "output_file": filename,
        })

        title = f"Kinematic Trajectory Clustering: {title_suffix}"
        marker_groups = genes_in_data(adata_train.var_names)
        marker_idx_list = [
            i for i, g in enumerate(adata_train.var_names)
            if any(g in genes for genes in marker_groups.values())
        ]
        plot_umap(emb, labels, marker_idx_list, title, filename, outdir)

    pd.DataFrame(summary_rows).to_csv(os.path.join(out_dir, "kinematic_umap_ablation_summary.csv"), index=False)


def plot_selected_genes_lineplot(
    pred_x_node: np.ndarray,
    adata_train,
    out_dir: str,
) -> None:
    """[Tier 4-4] Line plot of selected marker genes across timepoints."""
    gene_trajs = pred_x_node.mean(axis=1).T
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)

    marker_groups = genes_in_data(adata_train.var_names)
    selected_genes: list[str] = list({g for genes in marker_groups.values() for g in genes})

    marker_indices = []
    for gene in selected_genes:
        try:
            idx = adata_train.var_names.get_loc(gene)
            marker_indices.append((idx, gene))
        except KeyError:
            pass

    if not marker_indices:
        return

    marker_indices = sorted(marker_indices, key=lambda x: np.var(gene_norm[x[0], :]), reverse=True)[:15]

    fig, ax = plt.subplots(figsize=(14, 6))
    colors = plt.cm.tab20(np.linspace(0, 1, len(marker_indices)))
    timepoints = range(gene_norm.shape[1])
    for (idx, gene_name), color in zip(marker_indices, colors):
        ax.plot(timepoints, gene_norm[idx, :], linestyle="-", label=gene_name,
                linewidth=2.5, markersize=7, color=color, alpha=0.8)
    ax.set_xlabel("Timepoint", fontsize=11)
    ax.set_ylabel("Expression (normalized)", fontsize=11)
    ax.set_title("Marker Gene Expression Trajectories (Top 15 by Variance)", fontsize=12, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", ncol=1, fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_plot(fig, os.path.join(out_dir, "selected_genes_lineplot.png"))
