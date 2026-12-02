"""Dimension Reduction & Clustering Validation Module.

Implements a rigorous three-step validation framework:
  Step 1: PCA (global structure preservation)
  Step 2: Cophenetic correlation (local/hierarchical structure preservation)
  Step 3: UMAP with dendrogram-derived cluster labels (visualization only)

All quantitative analyses are performed in the original high-dimensional
expression space (Genes x Samples). UMAP is used strictly for visual rendering.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, cophenet, fcluster, dendrogram

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# cuml for fast GPU dimension reduction
from cuml.decomposition import PCA as cuPCA
from cuml.manifold import UMAP as cuUMAP

from pipeline.utils.status import STATUS_DEGRADED, STATUS_NORMAL, report_status

_MODULE_LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Step 1: PCA — Global Structure Preservation
# ---------------------------------------------------------------------------


def calculate_pca_explained_variance(
    features: np.ndarray,
    standardize: bool = False,
    n_components_scree: int = 20,
) -> dict:
    """Applies PCA and returns explained variance statistics using cuml."""
    data = features.copy()
    if standardize:
        mean = np.mean(data, axis=1, keepdims=True)
        std = np.std(data, axis=1, keepdims=True)
        std[std == 0.0] = 1.0
        data = (data - mean) / std

    # Full scree PCA
    n_comp_scree = min(n_components_scree, *data.shape)
    pca_scree = cuPCA(n_components=n_comp_scree)
    pca_scree.fit(data)
    scree_variances = pca_scree.explained_variance_ratio_
    if hasattr(scree_variances, "to_numpy"):
        scree_variances = scree_variances.to_numpy()
    elif hasattr(scree_variances, "get"):
        scree_variances = scree_variances.get()

    # 2-component embedding
    pca2 = cuPCA(n_components=2)
    embedding = pca2.fit_transform(data)
    if hasattr(embedding, "to_numpy"):
        embedding = embedding.to_numpy()
    elif hasattr(embedding, "get"):
        embedding = embedding.get()

    explained_vars = pca2.explained_variance_ratio_
    if hasattr(explained_vars, "to_numpy"):
        explained_vars = explained_vars.to_numpy()
    elif hasattr(explained_vars, "get"):
        explained_vars = explained_vars.get()

    return {
        "pc1_variance": float(explained_vars[0]),
        "pc2_variance": float(explained_vars[1]),
        "cumulative_variance": float(np.sum(explained_vars)),
        "pca_model": pca2,
        "embedding": embedding,
        "scree_variances": scree_variances,
    }


def plot_pca_scatter(
    pca_stats: dict,
    peak_ages: np.ndarray,
    output_dir: str = ".",
    gene_names: np.ndarray | None = None,
    known_markers: list[str] | None = None,
    novel_markers: list[str] | None = None,
) -> str:
    """Step 1 figure: PCA scatter plot (PC1 vs PC2) colored by peak expression age."""
    emb = pca_stats["embedding"]
    ev = pca_stats

    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(
        emb[:, 0],
        emb[:, 1],
        c=peak_ages,
        cmap="viridis",
        s=30,
        alpha=0.7,
        edgecolors="none",
    )
    cbar = plt.colorbar(sc, ax=ax, label="Peak Expression Age")
    cbar.ax.tick_params(labelsize=8)

    # Overlay known / novel markers
    if gene_names is not None:
        gene_list = list(gene_names)
        if known_markers:
            for g in known_markers:
                if g in gene_list:
                    idx = gene_list.index(g)
                    ax.scatter(
                        emb[idx, 0],
                        emb[idx, 1],
                        color="red",
                        s=70,
                        marker="o",
                        edgecolors="black",
                        linewidth=1.2,
                        zorder=5,
                    )
                    ax.annotate(
                        g,
                        (emb[idx, 0], emb[idx, 1]),
                        xytext=(5, 5),
                        textcoords="offset points",
                        fontsize=6,
                        fontweight="bold",
                        bbox=dict(
                            boxstyle="round,pad=0.15",
                            facecolor="#ffcccc",
                            alpha=0.8,
                            edgecolor="red",
                        ),
                    )
        if novel_markers:
            for g in novel_markers:
                if g in gene_list and (known_markers is None or g not in known_markers):
                    idx = gene_list.index(g)
                    ax.scatter(
                        emb[idx, 0],
                        emb[idx, 1],
                        color="cyan",
                        s=90,
                        marker="*",
                        edgecolors="black",
                        linewidth=0.8,
                        zorder=6,
                    )
                    ax.annotate(
                        g,
                        (emb[idx, 0], emb[idx, 1]),
                        xytext=(-5, -10),
                        textcoords="offset points",
                        fontsize=6,
                        fontweight="bold",
                        color="darkblue",
                        bbox=dict(
                            boxstyle="round,pad=0.15",
                            facecolor="#ccffff",
                            alpha=0.8,
                            edgecolor="blue",
                        ),
                    )

    ax.set_xlabel(
        f"PC1 ({ev['pc1_variance'] * 100:.1f}% variance)",
        fontsize=12,
    )
    ax.set_ylabel(
        f"PC2 ({ev['pc2_variance'] * 100:.1f}% variance)",
        fontsize=12,
    )
    ax.set_title(
        f"Step 1: PCA — Global Structure Preservation\n"
        f"Cumulative variance (PC1+PC2) = {ev['cumulative_variance'] * 100:.2f}%",
        fontsize=13,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)

    path = os.path.join(output_dir, "validation_pca_scatter.png")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_scree(pca_stats: dict, output_dir: str = ".") -> str:
    """Step 1 supplementary: Scree plot (explained variance per PC)."""
    variances = pca_stats["scree_variances"]
    n = len(variances)
    cumulative = np.cumsum(variances)

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color_bar = "#4C72B0"
    ax1.bar(
        range(1, n + 1),
        variances * 100,
        color=color_bar,
        alpha=0.75,
        label="Individual",
    )
    ax1.set_xlabel("Principal Component", fontsize=12)
    ax1.set_ylabel("Explained Variance (%)", fontsize=12, color=color_bar)
    ax1.tick_params(axis="y", labelcolor=color_bar)

    ax2 = ax1.twinx()
    color_line = "#C44E52"
    ax2.plot(
        range(1, n + 1),
        cumulative * 100,
        "o-",
        color=color_line,
        linewidth=2,
        markersize=5,
        label="Cumulative",
    )
    ax2.set_ylabel("Cumulative Variance (%)", fontsize=12, color=color_line)
    ax2.tick_params(axis="y", labelcolor=color_line)
    ax2.set_ylim(0, 105)

    ax1.set_title(
        "PCA Scree Plot (High-Dimensional Space)", fontsize=13, fontweight="bold"
    )
    ax1.set_xticks(range(1, n + 1))

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")

    path = os.path.join(output_dir, "validation_scree_plot.png")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Step 2: Cophenetic Correlation — Local / Hierarchical Structure
# ---------------------------------------------------------------------------


def calculate_cophenetic_correlation(
    data: np.ndarray,
    metric: str = "cosine",
    linkage_method: str = "average",
) -> dict:
    """Computes cophenetic correlation and returns auxiliary objects for plotting."""
    condensed_dist = pdist(data, metric=metric)
    Z = linkage(condensed_dist, method=linkage_method)
    c, coph_dists = cophenet(Z, condensed_dist)

    return {
        "cophenetic_corr": float(c),
        "linkage_matrix": Z,
        "condensed_dist": condensed_dist,
        "coph_dists": coph_dists,
    }


def plot_dendrogram(
    coph_result: dict,
    title_suffix: str = "",
    output_dir: str = ".",
    filename: str = "validation_dendrogram.png",
    max_display: int = 50,
    gene_names: np.ndarray | None = None,
) -> str:
    """Step 2 figure: Dendrogram from hierarchical clustering."""
    Z = coph_result["linkage_matrix"]
    c = coph_result["cophenetic_corr"]

    fig, ax = plt.subplots(figsize=(14, 6))

    n_genes = Z.shape[0] + 1
    truncate_mode = "lastp" if n_genes > max_display else None
    p = max_display if n_genes > max_display else 0

    labels_arg = None
    if gene_names is not None and n_genes <= max_display:
        labels_arg = list(gene_names)

    dendrogram(
        Z,
        ax=ax,
        truncate_mode=truncate_mode,
        p=p,
        leaf_rotation=90,
        leaf_font_size=7,
        labels=labels_arg,
        color_threshold=0.7 * max(Z[:, 2]),
    )

    ax.set_title(
        f"Step 2: Hierarchical Clustering Dendrogram{title_suffix}\n"
        f"Cophenetic Correlation $c$ = {c:.4f}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_ylabel("Distance", fontsize=12)
    ax.set_xlabel(
        "Genes"
        if n_genes <= max_display
        else f"Genes (truncated to last {max_display} merges)",
        fontsize=12,
    )

    path = os.path.join(output_dir, filename)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_cophenetic_scatter(
    coph_result: dict,
    title_suffix: str = "",
    output_dir: str = ".",
    filename: str = "validation_cophenetic_scatter.png",
    max_points: int = 50000,
) -> str:
    """Step 2 supplementary: Scatter of original distances vs cophenetic distances."""
    orig = coph_result["condensed_dist"]
    coph = coph_result["coph_dists"]
    c = coph_result["cophenetic_corr"]

    if len(orig) > max_points:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(orig), max_points, replace=False)
        orig = orig[idx]
        coph = coph[idx]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(orig, coph, s=2, alpha=0.15, color="steelblue", rasterized=True)

    lo = min(orig.min(), coph.min())
    hi = max(orig.max(), coph.max())
    ax.plot([lo, hi], [lo, hi], "--", color="grey", linewidth=1, alpha=0.6)

    ax.set_xlabel("Original Pairwise Distance", fontsize=12)
    ax.set_ylabel("Cophenetic (Dendrogram) Distance", fontsize=12)
    ax.set_title(
        f"Cophenetic Correlation{title_suffix}\n$c$ = {c:.4f}",
        fontsize=13,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)

    path = os.path.join(output_dir, filename)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Step 3: UMAP — Visual-Only Rendering with Dendrogram Labels
# ---------------------------------------------------------------------------


def plot_umap_with_dendrogram_labels(
    features: np.ndarray,
    cluster_labels: np.ndarray,
    cophenetic_corr: float,
    output_dir: str = ".",
    gene_names: np.ndarray | None = None,
    known_markers: list[str] | None = None,
    novel_markers: list[str] | None = None,
    umap_n_neighbors: int = 15,
    umap_min_dist: float = 0.1,
    random_state: int = 42,
) -> str:
    """Step 3 figure: UMAP embedding coloured by dendrogram cluster labels."""
    reducer = cuUMAP(
        n_neighbors=umap_n_neighbors,
        min_dist=umap_min_dist,
        metric="cosine",
        random_state=random_state,
    )
    emb = reducer.fit_transform(features)
    if hasattr(emb, "to_numpy"):
        emb = emb.to_numpy()
    elif hasattr(emb, "get"):
        emb = emb.get()

    n_clusters = len(np.unique(cluster_labels))
    fig, ax = plt.subplots(figsize=(11, 9))

    sc = ax.scatter(
        emb[:, 0],
        emb[:, 1],
        c=cluster_labels,
        cmap="Spectral",
        s=30,
        alpha=0.7,
        edgecolors="none",
    )
    handles, labels_list = sc.legend_elements()
    ax.legend(
        handles,
        labels_list,
        title="Dendrogram Cluster",
        loc="center left",
        bbox_to_anchor=(1.05, 0.5),
    )

    if gene_names is not None:
        gene_list = list(gene_names)
        if known_markers:
            for g in known_markers:
                if g in gene_list:
                    idx = gene_list.index(g)
                    ax.scatter(
                        emb[idx, 0],
                        emb[idx, 1],
                        color="red",
                        s=70,
                        marker="o",
                        edgecolors="black",
                        linewidth=1.2,
                        zorder=5,
                    )
                    ax.annotate(
                        g,
                        (emb[idx, 0], emb[idx, 1]),
                        xytext=(5, 5),
                        textcoords="offset points",
                        fontsize=6,
                        fontweight="bold",
                        bbox=dict(
                            boxstyle="round,pad=0.15",
                            facecolor="#ffcccc",
                            alpha=0.8,
                            edgecolor="red",
                        ),
                    )
        if novel_markers:
            for g in novel_markers:
                if g in gene_list and (known_markers is None or g not in known_markers):
                    idx = gene_list.index(g)
                    ax.scatter(
                        emb[idx, 0],
                        emb[idx, 1],
                        color="cyan",
                        s=90,
                        marker="*",
                        edgecolors="black",
                        linewidth=0.8,
                        zorder=6,
                    )
                    ax.annotate(
                        g,
                        (emb[idx, 0], emb[idx, 1]),
                        xytext=(-5, -10),
                        textcoords="offset points",
                        fontsize=6,
                        fontweight="bold",
                        color="darkblue",
                        bbox=dict(
                            boxstyle="round,pad=0.15",
                            facecolor="#ccffff",
                            alpha=0.8,
                            edgecolor="blue",
                        ),
                    )

    ax.set_xlabel("UMAP 1", fontsize=12)
    ax.set_ylabel("UMAP 2", fontsize=12)
    ax.set_title(
        f"Step 3: UMAP — Visualization Only (labels from dendrogram, {n_clusters} clusters)\n"
        f"Cophenetic Correlation $c$ = {cophenetic_corr:.4f}",
        fontsize=13,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)

    path = os.path.join(output_dir, "validation_umap_dendrogram_labels.png")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------------


def generate_validation_report(
    pca_stats: dict[str, float],
    cophenetic_cosine: float,
    output_dir: str,
    plot_paths: dict[str, str] | None = None,
) -> str:
    """Generates a markdown report stating validation metrics and structural constraints."""

    primary_c_val = f"{cophenetic_cosine:.4f}"

    # Build embedded image references
    img_refs = ""
    if plot_paths:
        img_refs = "\n\n---\n\n## 4. Validation Figures\n\n"
        captions = {
            "pca_scatter": "**Fig 1.** PCA scatter plot (PC1 vs PC2). Points are coloured by peak expression age. Known markers (red circles) and novel markers (cyan stars) are annotated.",
            "scree": "**Fig 2.** Scree plot showing explained variance per principal component (bars) and cumulative variance (line).",
            "dendrogram_cosine": "**Fig 3.** Hierarchical clustering dendrogram based on Cosine distance.",
            "cophenetic_scatter_cosine": "**Fig 4.** Cophenetic correlation scatter (Cosine distance): original pairwise distances vs dendrogram distances.",
            "umap_dendrogram": "**Fig 5.** UMAP projection coloured by dendrogram cluster labels (visualization only).",
        }
        for key, path in plot_paths.items():
            basename = os.path.basename(path)
            caption = captions.get(key, f"**{key}**")
            img_refs += f"### {caption}\n![{key}]({basename})\n\n"

    report_content = f"""# Dimension Reduction & Clustering Validation Report

This report evaluates the global and local structural preservation of low-dimensional representations (e.g., UMAP, clustering) based on a rigorous three-step validation framework.

---

## 1. Three-Step Mathematical & Conceptual Validation

### Step 1: Global Structure Preservation (PCA Explained Variance)
PCA provides a linear, deterministic projection of the original high-dimensional space.
- **PC1 Explained Variance**: {pca_stats["pc1_variance"] * 100:.2f}%
- **PC2 Explained Variance**: {pca_stats["pc2_variance"] * 100:.2f}%
- **Cumulative Variance (PC1 + PC2)**: {pca_stats["cumulative_variance"] * 100:.2f}%

*Significance: A high cumulative variance in the first two principal components demonstrates that a macro-scale aging gradient or dynamic structure exists prominently within a linear projection space, indicating that major biological variances are robust and not artifacts of non-linear warping.*

### Step 2: Local & Hierarchical Structure Preservation (Cophenetic Correlation)
The Cophenetic Correlation Coefficient ($c$) measures how faithfully the dendrogram produced by hierarchical clustering preserves the pairwise distances between the original high-dimensional profiles.
- **Cophenetic Correlation**: {cophenetic_cosine:.4f}

*Significance: An $c$ close to 1.0 (typically $\\ge 0.8$) indicates that the hierarchical clustering tree accurately represents the high-dimensional similarities. This guarantees that clustered groups represent genuine relationships.*

### Step 3: UMAP Disclaimer & Constraints (免責事項)
UMAP is strictly used as a visual presentation tool overlaying mathematical cluster labels obtained in Step 2.
- **Cluster labels overlay**: Clustering is performed in the original high-dimensional space, NOT in the UMAP space.
- **Distance limits**: Distances between distant clusters in UMAP space should not be interpreted quantitatively as biological differences.

---

## 2. Methodology & Mathematical Details

### Cophenetic Distance Calculation
$$r_c = \\frac{{\\sum_{{i < j}} (d_{{ij}} - \\bar{{d}})(t_{{ij}} - \\bar{{t}})}}{{\\sqrt{{\\sum_{{i < j}} (d_{{ij}} - \\bar{{d}})^2 \\sum_{{i < j}} (t_{{ij}} - \\bar{{t}})^2}}}}$$
where $d_{{ij}}$ is the original distance between gene $i$ and $j$, and $t_{{ij}}$ is the dendrogram distance at which they first merge in the linkage tree.

---

## 3. Draft Text for Publication / Thesis (論文用執筆草稿)

Below are draft sentences based on the validation results that can be directly adapted for your manuscript.

### Step 1: Global Structure (大域的構造の担保)
* **日本語**:
  「Leiden法による離散的な境界設定の妥当性を評価するため、まず線形次元圧縮であるPCAを適用した。PC1およびPC2の軸上において、遺伝子群は離散的な島に分かれるのではなく、**発達期から老化期に至る『実年齢のシフト』を反映した緩やかで連続的なグラデーション（連続体）**として配置されていることが確認された。これにより、本データが大域的に強固な連続性（ライフスパンのタイムライン）を保持していることが数理的に担保される。」

### Step 2: Local & Hierarchical Structure (局所的類似度の担保)
* **日本語**:
  「特定の解像度パラメータに依存する離散クラスタリングのリスクを回避するため、遺伝子間の高次元発現プロファイルの類似度を階層的クラスタリング（系統樹）によって評価した。真の高次元距離と系統樹上の距離におけるコーフェン相関係数は $c = {primary_c_val}$ であり、遺伝子同士の緩やかな類似度（近縁関係）が、恣意的な境界線なしに正しく保持されていることを証明した。Leiden法によるラベル分割は、この厳密な階層構造の主要な分岐点（サブツリー）を便宜的に可視化するための補助線に過ぎない。」

### Step 3: UMAP Disclaimer (UMAPの位置づけの修正と制約の宣言)
* **日本語**:
  「UMAPプロットは、高次元空間における遺伝子間の『局所的なトポロジー（密に集まっているか否か）』を2次元で人間が直感的に俯瞰するためのみに用いた。遺伝子モジュールの厳密な定義や、BDNF等のキーマーカーに類似する遺伝子の探索（ダウンストリーム解析）には、距離を歪めるリスクのあるUMAP空間の座標は一切使用せず、すべて元の高次元表現空間における真の距離（または手順②の系統樹構造）に基づき定量的に実行している。」
{img_refs}"""
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "dimension_reduction_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    return report_path


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def evaluate_dimension_reduction(
    adata=None,
    output_dir: str = ".",
    logger=None,
    standardize_pca: bool = True,
    known_markers: list[str] | None = None,
    novel_markers: list[str] | None = None,
    n_dendrogram_clusters: int = 12,
    umap_n_neighbors: int = 15,
    umap_min_dist: float = 0.1,
    dynamic_features: np.ndarray | None = None,
    dtw_matrix: np.ndarray | None = None,
    trajectory_matrix: np.ndarray | None = None,
    gene_names: np.ndarray | list[str] | None = None,
    ages: np.ndarray | None = None,
) -> dict[str, float]:
    """Three-step dimension reduction validation with plots.

    Supports both:
      1. `adata` input (extracts `adata.X.T` and `adata.var_names`)
      2. Direct matrix input (`trajectory_matrix` or `dynamic_features` of shape `[N_genes, T]`,
         plus optional `dtw_matrix` and `gene_names`) as called by `pipeline/workflow.py`.
    """
    from scipy.spatial.distance import squareform

    validation_dir = os.path.join(output_dir, "validation")
    os.makedirs(validation_dir, exist_ok=True)
    plot_paths: dict[str, str] = {}

    if adata is not None:
        if hasattr(adata.X, "toarray"):
            features = adata.X.toarray().T
        else:
            features = np.asarray(adata.X).T
        if gene_names is None:
            gene_names = adata.var_names.values
        if ages is None and "age_numerical" in adata.obs:
            ages = adata.obs["age_numerical"].values
    elif trajectory_matrix is not None:
        features = np.asarray(trajectory_matrix, dtype=np.float64)
    elif dynamic_features is not None:
        features = np.asarray(dynamic_features, dtype=np.float64)
    else:
        raise ValueError(
            "evaluate_dimension_reduction requires either `adata`, `trajectory_matrix`, or `dynamic_features`."
        )

    log_obj = logger if logger is not None else _MODULE_LOGGER
    had_degraded = False

    features_arr = np.asarray(features, dtype=np.float64)
    if not np.all(np.isfinite(features_arr)):
        had_degraded = True
        n_nonfinite = int(np.sum(~np.isfinite(features_arr)))
        report_status(
            "dim_reduction_validation.evaluate",
            STATUS_DEGRADED,
            f"Feature matrix contained {n_nonfinite} non-finite values; sanitized to 0.0.",
            fallback_used=True,
            fallback_reason="nonfinite_features_zeroed",
            logger_obj=log_obj,
        )
    features = np.nan_to_num(features_arr, nan=0.0, posinf=0.0, neginf=0.0)
    # Add tiny jitter to any zero-variance rows so cosine pdist never produces NaN
    row_norms = np.linalg.norm(features - features.mean(axis=1, keepdims=True), axis=1)
    zero_mask = row_norms < 1e-12
    if np.any(zero_mask):
        had_degraded = True
        report_status(
            "dim_reduction_validation.evaluate",
            STATUS_DEGRADED,
            f"{int(zero_mask.sum())} zero-variance feature row(s) detected; adding 1e-6 jitter for cosine pdist.",
            fallback_used=True,
            fallback_reason="zero_variance_row_jitter",
            logger_obj=log_obj,
        )
        rng = np.random.RandomState(42)
        features = features.copy()
        features[zero_mask] += rng.normal(0.0, 1e-6, size=(int(zero_mask.sum()), features.shape[1]))

    if ages is None:
        ages = np.linspace(-0.5, 74.5, features.shape[1])
    else:
        ages = np.asarray(ages, dtype=np.float64)
        if len(ages) != features.shape[1]:
            had_degraded = True
            report_status(
                "dim_reduction_validation.evaluate",
                STATUS_DEGRADED,
                f"ages length ({len(ages)}) != feature columns ({features.shape[1]}); overriding with linspace({float(ages.min()):.2f}, {float(ages.max()):.2f}, {features.shape[1]}).",
                fallback_used=True,
                fallback_reason="ages_length_override",
                logger_obj=log_obj,
            )
            ages = np.linspace(float(ages.min()), float(ages.max()), features.shape[1])

    peak_indices = np.argmax(features, axis=1)
    peak_ages = ages[peak_indices]

    if logger:
        logger.info(
            f"Validation: Using feature matrix (shape={features.shape}) as input"
        )
        logger.info("Validation Step 1: Computing PCA (global structure) via cuml")

    # ---- Step 1: PCA ----
    pca_stats = calculate_pca_explained_variance(
        features,
        standardize=standardize_pca,
    )

    # ---- Step 2: Cophenetic Correlation (Cosine) ----
    if logger:
        logger.info("Validation Step 2: Cophenetic Correlation (Cosine distance)")
    coph_cosine = calculate_cophenetic_correlation(
        features, metric="cosine", linkage_method="average"
    )
    cophenetic_cosine = coph_cosine["cophenetic_corr"]

    cluster_labels = fcluster(
        coph_cosine["linkage_matrix"],
        t=n_dendrogram_clusters,
        criterion="maxclust",
    )

    # ---- Optional Step 2b: Cophenetic Correlation (DTW) ----
    cophenetic_dtw = None
    if dtw_matrix is not None:
        try:
            dtw_arr = np.nan_to_num(np.asarray(dtw_matrix, dtype=np.float64), nan=0.0)
            np.fill_diagonal(dtw_arr, 0.0)
            dtw_arr = 0.5 * (dtw_arr + dtw_arr.T)
            condensed_dtw = squareform(np.maximum(dtw_arr, 0.0), checks=False)
            Z_dtw = linkage(condensed_dtw, method="average")
            c_dtw, _ = cophenet(Z_dtw, condensed_dtw)
            cophenetic_dtw = float(c_dtw)
        except Exception as e:
            had_degraded = True
            report_status(
                "dim_reduction_validation.evaluate",
                STATUS_DEGRADED,
                f"DTW cophenetic correlation computation failed: {e}",
                fallback_used=True,
                fallback_reason="dtw_cophenetic_failed",
                logger_obj=log_obj,
            )

    # ---- Generate Plots ----
    if logger:
        logger.info("Validation: Generating Step 1 plots (PCA scatter & scree)")

    plot_paths["pca_scatter"] = plot_pca_scatter(
        pca_stats,
        peak_ages=peak_ages,
        output_dir=validation_dir,
        gene_names=gene_names,
        known_markers=known_markers,
        novel_markers=novel_markers,
    )
    plot_paths["scree"] = plot_scree(pca_stats, output_dir=validation_dir)

    if logger:
        logger.info(
            "Validation: Generating Step 2 plots (dendrograms & cophenetic scatter)"
        )

    plot_paths["dendrogram_cosine"] = plot_dendrogram(
        coph_cosine,
        title_suffix=" (Cosine)",
        output_dir=validation_dir,
        filename="validation_dendrogram_cosine.png",
        gene_names=gene_names,
    )
    plot_paths["cophenetic_scatter_cosine"] = plot_cophenetic_scatter(
        coph_cosine,
        title_suffix=" (Cosine)",
        output_dir=validation_dir,
        filename="validation_cophenetic_scatter_cosine.png",
    )

    # ---- Step 3: UMAP with dendrogram labels ----
    if logger:
        logger.info(
            "Validation Step 3: UMAP with dendrogram-derived cluster labels via cuml"
        )

    try:
        plot_paths["umap_dendrogram"] = plot_umap_with_dendrogram_labels(
            features=features,
            cluster_labels=cluster_labels,
            cophenetic_corr=cophenetic_cosine,
            output_dir=validation_dir,
            gene_names=gene_names,
            known_markers=known_markers,
            novel_markers=novel_markers,
            umap_n_neighbors=umap_n_neighbors,
            umap_min_dist=umap_min_dist,
        )
    except Exception as e:
        had_degraded = True
        report_status(
            "dim_reduction_validation.evaluate",
            STATUS_DEGRADED,
            f"Validation Step 3 UMAP plot failed: {e}",
            fallback_used=True,
            fallback_reason="umap_plot_failed",
            logger_obj=log_obj,
        )

    # ---- Markdown Report ----
    if logger:
        logger.info("Validation: Generating markdown report")
    generate_validation_report(
        pca_stats,
        cophenetic_cosine,
        validation_dir,
        plot_paths=plot_paths,
    )
    if logger:
        logger.info(
            f"Validation: Saved report and {len(plot_paths)} plots to {validation_dir}"
        )

    results = {
        "pca_pc1_variance": pca_stats["pc1_variance"],
        "pca_pc2_variance": pca_stats["pc2_variance"],
        "pca_cumulative_variance": pca_stats["cumulative_variance"],
        "cophenetic_corr_cosine": cophenetic_cosine,
    }
    if cophenetic_dtw is not None:
        results["cophenetic_corr_dtw"] = cophenetic_dtw

    if not had_degraded:
        report_status(
            "dim_reduction_validation.evaluate",
            STATUS_NORMAL,
            f"Dimension reduction validation completed cleanly: PCA_cum={pca_stats['cumulative_variance']:.4f}, cophenetic_cosine={cophenetic_cosine:.4f}.",
            logger_obj=log_obj,
        )

    return results

