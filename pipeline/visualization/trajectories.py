from __future__ import annotations

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np

# import umap.umap_ as umap
import cuml.manifold.umap as umap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from misc.target_gene_sets import genes_in_data

from .base import save_plot

# ---------------------------------------------------------------------------
# Internal helpers (ported from train_timeseries_uncertainty_merged_tier4_viz)
# ---------------------------------------------------------------------------


def _filter_low_variance_genes(
    features: np.ndarray,
    gene_names,
    variance_threshold: float = 0.1,
    max_genes: int | None = None,
):
    """Return (filtered_features, selected_indices)."""
    stds = np.std(features, axis=1)
    mean_std = np.mean(stds)
    threshold = variance_threshold * mean_std if mean_std > 0 else 0.0
    selected = np.where(stds >= threshold)[0]
    if max_genes is not None and len(selected) > max_genes:
        top = np.argsort(stds[selected])[::-1][:max_genes]
        selected = selected[top]
        selected.sort()
    return features[selected], selected


def _estimate_optimal_n_clusters(features: np.ndarray, max_clusters: int = 15) -> int:
    n = features.shape[0]
    max_clusters = min(max_clusters, max(2, n // 5))
    scores_sil, scores_db = [], []
    for k in range(2, max_clusters + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=3)
        labels = km.fit_predict(features)
        scores_sil.append(silhouette_score(features, labels) if k < n else -1.0)
        scores_db.append(davies_bouldin_score(features, labels))
    best_sil = np.argmax(scores_sil)
    best_db = np.argmin(scores_db)
    if best_sil == best_db:
        return int(best_sil) + 2
    sil_n = np.array(scores_sil)
    db_n = np.array(scores_db)
    sil_n = (sil_n - sil_n.min()) / (sil_n.max() - sil_n.min() + 1e-8)
    db_n = (db_n - db_n.min()) / (db_n.max() - db_n.min() + 1e-8)
    return int(np.argmax(sil_n - db_n)) + 2


def _optimize_umap_parameters(features: np.ndarray):
    param_grid = {
        "n_neighbors": [5, 10, 15, 20],
        "min_dist": [0.01, 0.05, 0.1, 0.3],
        "metric": ["euclidean"],
    }
    combos = [
        {"n_neighbors": nn, "min_dist": md, "metric": m}
        for nn in param_grid["n_neighbors"]
        for md in param_grid["min_dist"]
        for m in param_grid["metric"]
    ]
    best_score = -np.inf
    best_params = combos[0]
    best_embedding = None
    for params in combos:
        try:
            emb = umap.UMAP(
                n_neighbors=params["n_neighbors"],
                min_dist=params["min_dist"],
                metric=params["metric"],
                random_state=42,
                verbose=True,
            ).fit_transform(features)
            k = min(8, max(2, features.shape[0] // 50))
            labels = KMeans(n_clusters=k, random_state=42, n_init=3).fit_predict(emb)
            score = silhouette_score(emb, labels)
            if score > best_score:
                best_score = score
                best_params = params.copy()
                best_embedding = emb
        except Exception as exc:
            warnings.warn(f"UMAP parameter search failed for params={params!r}: {exc}")
    if best_embedding is None:
        best_embedding = umap.UMAP(random_state=42, verbose=True).fit_transform(
            features
        )
    return best_params, best_embedding


# ---------------------------------------------------------------------------
# Public plotting functions
# ---------------------------------------------------------------------------


def plot_umap_gene_trajectories(
    pred_x_node: np.ndarray,
    adata_train,
    out_dir: str,
) -> np.ndarray:
    """Tier 1 optimised UMAP of gene trajectories. Returns full cluster_labels array."""

    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)

    gene_norm_filtered, selected_idx = _filter_low_variance_genes(
        gene_norm, adata_train.var_names.tolist(), variance_threshold=0.1
    )

    optimal_k = _estimate_optimal_n_clusters(gene_norm_filtered)
    km = KMeans(n_clusters=optimal_k, random_state=42, n_init=5)
    labels_filtered = km.fit_predict(gene_norm_filtered)

    best_params, best_emb = _optimize_umap_parameters(gene_norm_filtered)

    cluster_labels_full = np.zeros(gene_norm.shape[0], dtype=int)
    cluster_labels_full[selected_idx] = labels_filtered

    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(
        best_emb[:, 0],
        best_emb[:, 1],
        c=labels_filtered,
        cmap="tab10",
        s=20,
        alpha=0.7,
        edgecolors="gray",
        linewidth=0.5,
    )

    marker_groups = genes_in_data(adata_train.var_names)
    marker_idx_full = [
        i
        for i, g in enumerate(adata_train.var_names)
        if any(g in genes for genes in marker_groups.values())
    ]
    for idx_full in marker_idx_full:
        hits = np.where(selected_idx == idx_full)[0]
        if len(hits):
            i_f = hits[0]
            ax.scatter(
                best_emb[i_f, 0],
                best_emb[i_f, 1],
                color="red",
                s=150,
                edgecolors="black",
                linewidth=1.5,
                zorder=5,
            )
            ax.annotate(
                str(adata_train.var_names[idx_full]),
                (best_emb[i_f, 0], best_emb[i_f, 1]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=9,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.5),
            )

    ax.set_title(
        f"UMAP of Gene Trajectories (Optimized)\n"
        f"n_clusters={optimal_k}, "
        f"UMAP(n_neighbors={best_params['n_neighbors']}, min_dist={best_params['min_dist']})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("UMAP 1", fontsize=11)
    ax.set_ylabel("UMAP 2", fontsize=11)
    handles, labels_list = sc.legend_elements()
    ax.legend(
        handles,
        labels_list,
        title="Gene Cluster",
        loc="center left",
        bbox_to_anchor=(1.05, 0.5),
    )
    save_plot(fig, os.path.join(out_dir, "umap_gene_clusters_auto.png"))
    return cluster_labels_full


def plot_umap_kinematic_clusters(
    pred_x_node: np.ndarray,
    cluster_labels_dyn: np.ndarray,
    adata_train,
    out_dir: str,
) -> None:
    """Explicitly visualize the provided kinematic clusters on UMAP."""
    gene_trajs = pred_x_node.mean(axis=1).T
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)

    # Use the same filter logic as auto-plot to ensure spatial consistency
    gene_norm_filtered, selected_idx = _filter_low_variance_genes(
        gene_norm, adata_train.var_names.tolist(), variance_threshold=0.1
    )
    labels_selected = cluster_labels_dyn[selected_idx]
    n_clusters = len(np.unique(cluster_labels_dyn))

    # Optimize UMAP parameters for this filtered set
    best_params, best_emb = _optimize_umap_parameters(gene_norm_filtered)

    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(
        best_emb[:, 0],
        best_emb[:, 1],
        c=labels_selected,
        cmap="tab10",
        s=20,
        alpha=0.7,
        edgecolors="gray",
        linewidth=0.5,
    )

    # Re-draw markers
    marker_groups = genes_in_data(adata_train.var_names)
    marker_idx_full = [
        i
        for i, g in enumerate(adata_train.var_names)
        if any(g in genes for genes in marker_groups.values())
    ]
    for idx_full in marker_idx_full:
        hits = np.where(selected_idx == idx_full)[0]
        if len(hits):
            i_f = hits[0]
            ax.scatter(
                best_emb[i_f, 0],
                best_emb[i_f, 1],
                color="red",
                s=150,
                edgecolors="black",
                linewidth=1.5,
                zorder=5,
            )
            ax.annotate(
                str(adata_train.var_names[idx_full]),
                (best_emb[i_f, 0], best_emb[i_f, 1]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=9,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.5),
            )

    ax.set_title(
        f"UMAP of Kinematic Clusters\nn_clusters={n_clusters}, "
        f"UMAP(n_neighbors={best_params['n_neighbors']}, min_dist={best_params['min_dist']})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("UMAP 1", fontsize=11)
    ax.set_ylabel("UMAP 2", fontsize=11)
    handles, labels_list = sc.legend_elements()
    ax.legend(
        handles,
        labels_list,
        title="Kinematic Cluster",
        loc="center left",
        bbox_to_anchor=(1.05, 0.5),
    )
    save_plot(fig, os.path.join(out_dir, "umap_gene_clusters_kinematic.png"))


def plot_umap_gene_trajectories_tier3_stratified(
    pred_x_node: np.ndarray,
    adata_train,
    out_dir: str,
) -> None:
    """[Tier 3-2] Variance-stratified UMAP grouping."""

    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]
    gene_vars = np.var(gene_trajs, axis=1)
    p33, p66 = np.percentile(gene_vars, 33.3), np.percentile(gene_vars, 66.6)

    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)

    marker_groups = genes_in_data(adata_train.var_names)

    groups = [
        ("High Variance (Top 33%)", gene_vars >= p66),
        ("Mid Variance (Middle 33%)", (gene_vars >= p33) & (gene_vars < p66)),
        ("Low Variance (Bottom 33%)", gene_vars < p33),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for (name, mask), ax in zip(groups, axes):
        if mask.sum() == 0:
            ax.text(0.5, 0.5, f"No genes in {name}", ha="center", va="center")
            ax.set_title(name)
            continue
        group_data = gene_norm[mask]
        group_names = adata_train.var_names[mask]
        n = mask.sum()
        nn = min(3, n - 1) if n < 5 else (5 if n < 20 else 15)
        md = 0.1 if n < 5 else (0.05 if n < 20 else 0.01)
        reducer = umap.UMAP(n_neighbors=nn, min_dist=md, random_state=42, verbose=True)
        emb = reducer.fit_transform(group_data)
        k = max(2, min(5, n // 5))
        labels = KMeans(n_clusters=k, random_state=42, n_init=5).fit_predict(group_data)
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=labels, cmap="tab10", s=30, alpha=0.7)
        for i, g in enumerate(group_names):
            if any(g in genes for genes in marker_groups.values()):
                ax.scatter(
                    emb[i, 0],
                    emb[i, 1],
                    color="red",
                    s=150,
                    edgecolors="black",
                    linewidth=1.5,
                    zorder=5,
                )
                ax.annotate(
                    str(g),
                    (emb[i, 0], emb[i, 1]),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=8,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.5),
                )
        ax.set_title(f"{name}\n({n} genes)", fontsize=11, fontweight="bold")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        handles, labels_list = sc.legend_elements()
        ax.legend(
            handles,
            labels_list,
            title="Cluster",
            loc="center left",
            bbox_to_anchor=(1.05, 0.5),
        )
    plt.tight_layout()
    save_plot(fig, os.path.join(out_dir, "umap_gene_clusters_tier3_stratified.png"))


def plot_pca_trajectory_with_arrows(pred_x_node: np.ndarray, out_dir: str) -> None:
    """[Tier 4-1] PCA trajectory with directional arrows."""
    gene_trajs = pred_x_node.mean(axis=1).T
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)
    pca = PCA(n_components=2)
    emb = pca.fit_transform(gene_norm)

    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(
        emb[:, 0],
        emb[:, 1],
        c=range(len(emb)),
        cmap="viridis",
        s=50,
        edgecolors="black",
        linewidth=0.5,
        zorder=3,
    )
    for i in range(len(emb) - 1):
        dx, dy = emb[i + 1, 0] - emb[i, 0], emb[i + 1, 1] - emb[i, 1]
        ax.arrow(
            emb[i, 0],
            emb[i, 1],
            dx,
            dy,
            head_width=0.2,
            head_length=0.15,
            fc="black",
            ec="black",
            alpha=0.3,
            zorder=2,
        )
    ax.set_title(
        f"PCA Trajectory with Arrows\nExplained Variance: {pca.explained_variance_ratio_.sum():.3f}",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    plt.colorbar(sc, ax=ax, label="Timepoint")
    ax.grid(True, alpha=0.3)
    save_plot(fig, os.path.join(out_dir, "pca_trajectory_with_arrows.png"))


def plot_umap_trajectory_with_arrows(pred_x_node: np.ndarray, out_dir: str) -> None:
    """[Tier 4-1b] UMAP trajectory with directional arrows."""
    gene_trajs = pred_x_node.mean(axis=1).T
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)
    emb = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=42,
        verbose=True,
    ).fit_transform(gene_norm)

    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(
        emb[:, 0],
        emb[:, 1],
        c=range(len(emb)),
        cmap="viridis",
        s=50,
        edgecolors="black",
        linewidth=0.5,
        zorder=3,
    )
    for i in range(len(emb) - 1):
        dx, dy = emb[i + 1, 0] - emb[i, 0], emb[i + 1, 1] - emb[i, 1]
        ax.arrow(
            emb[i, 0],
            emb[i, 1],
            dx,
            dy,
            head_width=0.2,
            head_length=0.15,
            fc="black",
            ec="black",
            alpha=0.3,
            zorder=2,
        )
    ax.set_title("UMAP Trajectory with Arrows", fontsize=12, fontweight="bold")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    plt.colorbar(sc, ax=ax, label="Timepoint")
    ax.grid(True, alpha=0.3)
    save_plot(fig, os.path.join(out_dir, "umap_trajectory_with_arrows.png"))
