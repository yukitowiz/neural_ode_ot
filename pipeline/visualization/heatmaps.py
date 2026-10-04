from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd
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
    top_idx = np.argsort(raw_gene_vars)[-min(n_genes_show, len(raw_gene_vars)) :][::-1]

    # Scale only for visualization (so colors are comparable)
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(
        gene_trajs.T
    ).T  # Transpose correctly for scaling over time

    subset = gene_norm[top_idx]
    gene_names = adata_train.var_names[top_idx]

    fig, ax = plt.subplots(figsize=(12, 8))
    if _HAVE_SNS:
        sns.heatmap(
            subset,
            cmap="RdBu_r",
            center=0,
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
        fontsize=12,
        fontweight="bold",
    )
    save_plot(fig, os.path.join(out_dir, "expression_heatmap.png"))


def plot_hierarchical_clustermap(
    pred_x_node: np.ndarray,
    adata_train,
    out_dir: str,
    n_genes_show: int = 100,
    metric: str = "euclidean",
    novel_markers: list | None = None,
    sindy_cluster_results: dict | None = None,
) -> None:
    """[Tier 4-HC] Hierarchical clustering heatmap (Clustermap) of gene trajectories.

    Optionally accepts novel_markers (list of gene names) and sindy_cluster_results
    to produce a secondary figure with custom y-tick labels highlighting those genes.
    """
    if not _HAVE_SNS:
        return

    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]

    # FIX: Calculate variance on raw data
    raw_gene_vars = np.var(gene_trajs, axis=1)
    top_idx = np.argsort(raw_gene_vars)[-min(n_genes_show, len(raw_gene_vars)) :][::-1]

    # Scale only for visualization
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs.T).T

    subset = gene_norm[top_idx]
    gene_names = adata_train.var_names[top_idx]

    df = pd.DataFrame(
        subset, index=gene_names, columns=[f"T{i}" for i in range(subset.shape[1])]
    )

    # Generate Clustermap
    g = sns.clustermap(
        df,
        metric=metric,
        cmap="RdBu_r",
        center=0,
        z_score=None,  # Already normalized
        col_cluster=True,
        row_cluster=True,
        figsize=(14, 12),
        cbar_kws={"label": "Row Z-score"},
    )
    g.fig.suptitle(
        f"Hierarchical Clustering of Gene Trajectories (Top {len(gene_names)})",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )

    # Save the default figure
    p = os.path.join(out_dir, "hierarchical_clustermap.png")
    g.savefig(p, dpi=300, bbox_inches="tight")

    # Create an additional version with custom y-tick labels highlighting novel/SINDy genes
    try:
        ordered_genes = list(g.data2d.index)
        gene_to_idx = {gene: i for i, gene in enumerate(ordered_genes)}

        # Collect important genes to highlight
        highlight_genes = []
        if novel_markers:
            highlight_genes.extend([g for g in novel_markers if g in gene_to_idx])

        # Try to extract representative genes from sindy_cluster_results
        sindy_reps = []
        if sindy_cluster_results:
            for c, res in sindy_cluster_results.items():
                if isinstance(res, dict):
                    for key in (
                        "representative_genes",
                        "representative_gene",
                        "top_genes",
                        "genes",
                    ):
                        v = res.get(key)
                        if isinstance(v, (list, tuple)):
                            sindy_reps.extend([gg for gg in v if isinstance(gg, str)])
                        elif isinstance(v, str):
                            sindy_reps.append(v)
        if sindy_reps:
            highlight_genes.extend([g for g in sindy_reps if g in gene_to_idx])

        # Unique preserve order
        seen = set()
        highlight_genes = [x for x in highlight_genes if not (x in seen or seen.add(x))]

        n_genes_visible = len(ordered_genes)
        max_ticks = min(n_genes_visible, 20)

        # Start with highlight positions
        tick_positions = [gene_to_idx[g] for g in highlight_genes]

        # Fill remaining ticks evenly
        if len(tick_positions) < max_ticks:
            candidates = list(np.linspace(0, n_genes_visible - 1, max_ticks, dtype=int))
            for c in candidates:
                if c not in tick_positions:
                    tick_positions.append(c)
                if len(tick_positions) >= max_ticks:
                    break

        tick_positions = sorted(set(tick_positions))
        tick_labels = []
        for pos in tick_positions:
            gene = ordered_genes[pos]
            label = gene
            if novel_markers and gene in novel_markers:
                label = f"{gene} (novel)"
            elif gene in sindy_reps:
                label = f"{gene} (SINDy)"
            tick_labels.append(label)

        # Apply ticks and save
        g.ax_heatmap.set_yticks(tick_positions)
        g.ax_heatmap.set_yticklabels(tick_labels, fontsize=6)
        g.fig.subplots_adjust(right=0.80)
        custom_path = os.path.join(out_dir, "hierarchical_clustermap_customticks.png")
        g.savefig(custom_path, dpi=300, bbox_inches="tight")
    except Exception as e:
        # Don't let failure of custom ticks break the pipeline
        print(f"[WARN] Failed to apply custom ticks to heatmap: {e}")

    plt.close(g.fig)


def _prepare_hierarchical_clustermap_df(
    pred_x_node: np.ndarray,
    adata_train,
    n_genes_show: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]
    raw_gene_vars = np.var(gene_trajs, axis=1)
    top_idx = np.argsort(raw_gene_vars)[-min(n_genes_show, len(raw_gene_vars)) :][::-1]

    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs.T).T

    subset = gene_norm[top_idx]
    gene_names = adata_train.var_names[top_idx]
    df = pd.DataFrame(
        subset, index=gene_names, columns=[f"T{i}" for i in range(subset.shape[1])]
    )
    return df, top_idx, raw_gene_vars


def plot_hierarchical_clustermap_time_ordered(
    pred_x_node: np.ndarray,
    adata_train,
    out_dir: str,
    n_genes_show: int = 100,
    metric: str = "euclidean",
    filename_suffix: str = "",
) -> None:
    """Hierarchical clustermap with time axis preserved in chronological order."""
    if not _HAVE_SNS:
        return

    df, _, _ = _prepare_hierarchical_clustermap_df(
        pred_x_node, adata_train, n_genes_show
    )

    g = sns.clustermap(
        df,
        metric=metric,
        cmap="vlag",
        center=0,
        z_score=None,
        col_cluster=False,
        row_cluster=True,
        figsize=(14, 12),
        cbar_kws={"label": "Row Z-score"},
    )
    g.ax_heatmap.set_title(
        "Time-Ordered Hierarchical Clustermap", pad=18, fontweight="bold"
    )
    g.ax_heatmap.set_xlabel("Timepoint")
    g.ax_heatmap.set_ylabel("Gene")
    # g.ax_heatmap.tick_params(axis='x', rotation=90, labelsize=8)
    g.ax_heatmap.tick_params(axis="y", labelsize=6)
    g.fig.suptitle(
        f"Hierarchical Clustering of Gene Trajectories (Top {len(df.index)} by Variance, Time Preserved)",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    g.savefig(
        os.path.join(
            out_dir, f"hierarchical_clustermap_time_ordered{filename_suffix}.png"
        ),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(g.fig)


def plot_hierarchical_clustermap_sindy_annotated(
    pred_x_node: np.ndarray,
    adata_train,
    out_dir: str,
    cluster_labels: np.ndarray | None = None,
    sindy_cluster_results: dict | None = None,
    n_genes_show: int = 100,
    metric: str = "euclidean",
    filename_suffix: str = "",
) -> None:
    """Hierarchical clustermap with time preserved, row colors, and SINDy summary annotations."""
    if not _HAVE_SNS:
        return

    df, top_idx, raw_gene_vars = _prepare_hierarchical_clustermap_df(
        pred_x_node, adata_train, n_genes_show
    )
    gene_names = list(df.index)

    row_colors = None
    gene_to_cluster: dict[str, int] = {}
    if (
        cluster_labels is not None
        and len(top_idx) > 0
        and len(cluster_labels) > int(top_idx.max())
    ):
        top_labels = np.asarray(cluster_labels)[top_idx]
        unique_labels = sorted({int(v) for v in top_labels.tolist()})
        palette = sns.color_palette("tab20", n_colors=max(len(unique_labels), 1))
        color_lookup = {
            label: palette[i % len(palette)] for i, label in enumerate(unique_labels)
        }
        gene_to_cluster = {
            gene: int(label) for gene, label in zip(gene_names, top_labels.tolist())
        }
        row_colors = pd.DataFrame(
            {
                "Kinematic cluster": [
                    color_lookup[int(gene_to_cluster[gene])] for gene in gene_names
                ]
            },
            index=gene_names,
        )

    g = sns.clustermap(
        df,
        metric=metric,
        cmap="vlag",
        center=0,
        z_score=None,
        col_cluster=False,
        row_cluster=True,
        row_colors=row_colors,
        figsize=(15, 13),
        cbar_kws={"label": "Row Z-score"},
    )

    ordered_genes = list(g.data2d.index)
    full_gene_var_lookup = {
        str(gene): float(var) for gene, var in zip(adata_train.var_names, raw_gene_vars)
    }
    gene_var_lookup = {
        gene: full_gene_var_lookup.get(str(gene), float("nan"))
        for gene in ordered_genes
    }
    ordered_labels = []
    for gene in ordered_genes:
        if gene in gene_to_cluster:
            ordered_labels.append(
                f"{gene} | C{gene_to_cluster[gene]} | var={gene_var_lookup[gene]:.2f}"
            )
        else:
            ordered_labels.append(f"{gene} | var={gene_var_lookup[gene]:.2f}")

    g.ax_heatmap.set_xlabel("Timepoint")
    g.ax_heatmap.set_ylabel("Gene")
    # g.ax_heatmap.tick_params(axis='x', rotation=90, labelsize=8)
    # Only set y-ticks for the actual number of visible rows after clustering
    n_genes_visible = len(ordered_genes)
    if n_genes_visible > 0:
        # tick_positions = np.linspace(
        #     0, n_genes_visible - 1, min(n_genes_visible, 20), dtype=int
        # )
        # tick_labels = [
        #     ordered_labels[i] if i < len(ordered_labels) else f"Gene {i}"
        #     for i in tick_positions
        # ]
        # g.ax_heatmap.set_yticks(tick_positions)
        # g.ax_heatmap.set_yticklabels(tick_labels, fontsize=5)
        g.ax_heatmap.tick_params(axis="y", labelsize=6)
    g.fig.subplots_adjust(right=0.80)

    if sindy_cluster_results:
        summary_lines = ["SINDy summary"]
        for c in sorted(sindy_cluster_results):
            res = sindy_cluster_results[c]
            if "error" in res:
                summary_lines.append(f"C{c}: FAILED")
                continue
            summary_lines.append(
                f"C{c}: R2={res.get('r2', float('nan')):.3f} "
                f"nz={res.get('nonzero', 0)} "
                f"bd={res.get('forward_simulation_bounded', False)}"
            )
        g.fig.text(
            0.985,
            0.50,
            "\n".join(summary_lines),
            ha="right",
            va="center",
            fontsize=8,
            family="monospace",
            bbox={
                "boxstyle": "round",
                "facecolor": "white",
                "alpha": 0.85,
                "edgecolor": "0.7",
            },
        )

    g.fig.suptitle(
        f"Hierarchical Clustering with SINDy Annotations (Top {len(df.index)} by Variance)",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    g.savefig(
        os.path.join(
            out_dir, f"hierarchical_clustermap_sindy_annotated{filename_suffix}.png"
        ),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(g.fig)


def plot_hierarchical_clustermap_stratified_sindy_annotated(
    pred_x_node: np.ndarray,
    adata_train,
    out_dir: str,
    cluster_labels: np.ndarray | None = None,
    sindy_cluster_results: dict | None = None,
    n_per_category: int = 40,
    metric: str = "euclidean",
    filename_suffix: str = "",
) -> None:
    """Option A: Stratified clustermap selecting equal numbers (e.g. 40 each) of
    Developmental Decrease, Aging Increase, and Transient Dynamic genes.
    """
    if not _HAVE_SNS:
        return

    gene_trajs = pred_x_node.mean(axis=1).T  # [G, T]
    raw_gene_vars = np.var(gene_trajs, axis=1)
    var_names = np.array(adata_train.var_names)

    T = gene_trajs.shape[1]
    t0 = gene_trajs[:, 0]
    t_mid = gene_trajs[:, max(1, T // 5)]  # ~adolescence/early adulthood
    t_end = gene_trajs[:, -1]

    diff_overall = t_end - t0
    diff_adult = t_end - t_mid

    dec_mask = diff_overall < -0.3
    inc_mask = (diff_overall > 0.3) | (diff_adult > 0.25)
    peak_score = np.abs(t_mid - 0.5 * (t0 + t_end))
    transient_mask = (~dec_mask) & (~inc_mask)

    top_dec = np.where(dec_mask)[0][
        np.argsort(raw_gene_vars[dec_mask])[-n_per_category:][::-1]
    ]
    top_inc = np.where(inc_mask)[0][
        np.argsort(raw_gene_vars[inc_mask])[-n_per_category:][::-1]
    ]
    transient_metric = peak_score[transient_mask] * np.sqrt(
        raw_gene_vars[transient_mask]
    )
    top_transient = np.where(transient_mask)[0][
        np.argsort(transient_metric)[-n_per_category:][::-1]
    ]

    selected_idx = np.concatenate([top_dec, top_inc, top_transient])
    gene_names = list(var_names[selected_idx])

    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs.T).T
    subset = gene_norm[selected_idx]

    pattern_labels = (
        ["Developmental Decrease"] * len(top_dec)
        + ["Aging Increase"] * len(top_inc)
        + ["Transient Dynamic"] * len(top_transient)
    )
    pattern_palette = {
        "Developmental Decrease": "#e74c3c",
        "Aging Increase": "#3498db",
        "Transient Dynamic": "#2ecc71",
    }

    row_colors_dict: dict[str, list] = {
        "Pattern": [pattern_palette[p] for p in pattern_labels]
    }

    if cluster_labels is not None and len(cluster_labels) > int(selected_idx.max()):
        top_labels = np.asarray(cluster_labels)[selected_idx]
        unique_labels = sorted({int(v) for v in top_labels.tolist()})
        palette = sns.color_palette("tab20", n_colors=max(len(unique_labels), 1))
        color_lookup = {
            label: palette[i % len(palette)] for i, label in enumerate(unique_labels)
        }
        row_colors_dict["Kinematic cluster"] = [
            color_lookup[int(lbl)] for lbl in top_labels
        ]

    row_colors = pd.DataFrame(row_colors_dict, index=gene_names)
    df = pd.DataFrame(subset, index=gene_names, columns=[f"T{i}" for i in range(T)])

    g = sns.clustermap(
        df,
        metric=metric,
        cmap="vlag",
        center=0,
        z_score=None,
        col_cluster=False,
        row_cluster=True,
        row_colors=row_colors,
        figsize=(15, 14),
        cbar_kws={"label": "Row Z-score"},
    )
    g.ax_heatmap.set_title(
        "Time-Ordered Stratified Clustermap (40 Each)", pad=18, fontweight="bold"
    )
    g.ax_heatmap.set_xlabel("Timepoint")
    g.ax_heatmap.set_ylabel("Gene")
    g.ax_heatmap.tick_params(axis="y", labelsize=6)
    g.fig.suptitle(
        f"Stratified Hierarchical Clustermap ({len(top_dec)} Dec / {len(top_inc)} Inc / {len(top_transient)} Trans, Total {len(gene_names)})",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    os.makedirs(out_dir, exist_ok=True)
    g.savefig(
        os.path.join(
            out_dir,
            f"hierarchical_clustermap_stratified_sindy_annotated{filename_suffix}.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(g.fig)


def plot_hierarchical_clustermap_kinematic_balanced_sindy_annotated(
    pred_x_node: np.ndarray,
    adata_train,
    out_dir: str,
    cluster_labels: np.ndarray | None = None,
    sindy_cluster_results: dict | None = None,
    target_total: int = 120,
    metric: str = "euclidean",
    filename_suffix: str = "",
) -> None:
    """Option B: Balanced clustermap selecting representative high-variance genes
    equally from each Kinematic Cluster.
    """
    if not _HAVE_SNS or cluster_labels is None:
        return

    gene_trajs = pred_x_node.mean(axis=1).T  # [G, T]
    raw_gene_vars = np.var(gene_trajs, axis=1)
    var_names = np.array(adata_train.var_names)
    T = gene_trajs.shape[1]

    cluster_labels_arr = np.asarray(cluster_labels)
    unique_clusters = sorted(list(set(cluster_labels_arr)))
    if len(unique_clusters) == 0:
        return

    per_cluster = max(1, target_total // len(unique_clusters))
    selected_idx_list = []
    for c in unique_clusters:
        c_genes = np.where(cluster_labels_arr == c)[0]
        if len(c_genes) == 0:
            continue
        c_sorted = c_genes[np.argsort(raw_gene_vars[c_genes])[::-1]]
        selected_idx_list.extend(c_sorted[:per_cluster].tolist())

    selected_idx = np.array(selected_idx_list)
    gene_names = list(var_names[selected_idx])

    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs.T).T
    subset = gene_norm[selected_idx]

    top_labels = cluster_labels_arr[selected_idx]
    palette = sns.color_palette("tab20", n_colors=max(len(unique_clusters), 1))
    color_lookup = {
        label: palette[i % len(palette)] for i, label in enumerate(unique_clusters)
    }
    row_colors = pd.DataFrame(
        {"Kinematic cluster": [color_lookup[int(lbl)] for lbl in top_labels]},
        index=gene_names,
    )
    df = pd.DataFrame(subset, index=gene_names, columns=[f"T{i}" for i in range(T)])

    g = sns.clustermap(
        df,
        metric=metric,
        cmap="vlag",
        center=0,
        z_score=None,
        col_cluster=False,
        row_cluster=True,
        row_colors=row_colors,
        figsize=(15, 14),
        cbar_kws={"label": "Row Z-score"},
    )
    g.ax_heatmap.set_title(
        "Time-Ordered Kinematic Balanced Clustermap", pad=18, fontweight="bold"
    )
    g.ax_heatmap.set_xlabel("Timepoint")
    g.ax_heatmap.set_ylabel("Gene")
    g.ax_heatmap.tick_params(axis="y", labelsize=6)
    g.fig.suptitle(
        f"Kinematic-Balanced Hierarchical Clustermap ({len(unique_clusters)} Clusters, Total {len(gene_names)} Genes)",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    os.makedirs(out_dir, exist_ok=True)
    g.savefig(
        os.path.join(
            out_dir,
            f"hierarchical_clustermap_kinematic_balanced_sindy_annotated{filename_suffix}.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(g.fig)
