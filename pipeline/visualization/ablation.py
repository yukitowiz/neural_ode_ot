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
from misc.target_gene_sets import genes_in_data


def plot_umap(
    adata_train,
    emb,
    labels,
    title: str,
    filename: str,
    out_dir: str,
    overlay_genes: bool = False,
    separate_noise: bool = False,
    known_markers: list | None = None,
    novel_markers: list | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    # --- 1. 背景のUMAP散布図を描画 ---
    if separate_noise:
        noise_mask = labels == -1
        ax.scatter(
            emb[noise_mask, 0],
            emb[noise_mask, 1],
            c="lightgray",
            s=20,
            label="Noise",
            alpha=0.3,
        )
        sc = ax.scatter(
            emb[~noise_mask, 0],
            emb[~noise_mask, 1],
            c=labels[~noise_mask],
            cmap="Spectral",
            s=50,
            alpha=0.6,
        )
    else:
        sc = ax.scatter(
            emb[:, 0], emb[:, 1], c=labels, cmap="Spectral", s=50, alpha=0.6
        )

    # --- 2. 遺伝子のオーバーレイ ---
    if overlay_genes:
        # Known Markers の描画 (赤色の丸)
        if known_markers:
            # adata_train に存在する既知マーカーのインデックスを取得
            known_idx_list = [
                adata_train.var_names.get_loc(g)
                for g in known_markers
                if g in adata_train.var_names
            ]

            for idx in known_idx_list:
                g = adata_train.var_names[idx]
                ax.scatter(
                    emb[idx, 0],
                    emb[idx, 1],
                    color="red",
                    s=75,
                    marker="o",
                    edgecolors="black",
                    linewidth=1.5,
                    zorder=6,
                )
                ax.annotate(
                    f"{g} (C{labels[idx]})",
                    (emb[idx, 0], emb[idx, 1]),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=6.5,
                    fontweight="bold",
                    color="#990000",
                    bbox=dict(
                        boxstyle="round,pad=0.15",
                        facecolor="#ffebee",
                        alpha=0.85,
                        edgecolor="#d32f2f",
                    ),
                    zorder=7,
                )

        # Novel Markers の描画 (青緑色の星)
        if novel_markers:
            # adata_train に存在する新規マーカーのインデックスを取得
            novel_idx_list = [
                adata_train.var_names.get_loc(g)
                for g in novel_markers
                if g in adata_train.var_names
            ]

            # Known と被っている場合は Novel 側から除外 (描画の重複を防ぐ)
            if known_markers:
                novel_idx_list = [
                    idx
                    for idx in novel_idx_list
                    if adata_train.var_names[idx] not in known_markers
                ]

            for idx in novel_idx_list:
                g = adata_train.var_names[idx]
                ax.scatter(
                    emb[idx, 0],
                    emb[idx, 1],
                    color="cyan",
                    s=110,
                    marker="*",
                    edgecolors="black",
                    linewidth=1.2,
                    zorder=6,
                )
                ax.annotate(
                    f"{g}",
                    (emb[idx, 0], emb[idx, 1]),
                    xytext=(-5, -10),
                    textcoords="offset points",
                    fontsize=6,
                    fontweight="bold",
                    color="#004d40",
                    bbox=dict(
                        boxstyle="round,pad=0.15",
                        facecolor="#e0f7fa",
                        alpha=0.85,
                        edgecolor="#00838f",
                    ),
                    zorder=7,
                )

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    handles, labels_list = sc.legend_elements()
    extra_handles = []
    if overlay_genes:
        if known_markers:
            extra_handles.append(
                plt.Line2D([0], [0], marker="o", color="w", label="Known Markers",
                           markerfacecolor="red", markeredgecolor="black", markersize=8)
            )
        if novel_markers:
            extra_handles.append(
                plt.Line2D([0], [0], marker="*", color="w", label="Novel Candidates (|Z|>3)",
                           markerfacecolor="cyan", markeredgecolor="black", markersize=10)
            )
    ax.legend(
        handles + extra_handles,
        labels_list + [h.get_label() for h in extra_handles],
        title="Clusters & Markers",
        loc="center left",
        bbox_to_anchor=(1.05, 0.5),
        frameon=True,
    )
    ax.grid(True, alpha=0.3)
    save_plot(fig, os.path.join(out_dir, filename))


def plot_kinematic_peak_age_umap(
    mean_pred_x: np.ndarray,
    t_continuous: np.ndarray,
    umap_embedding: np.ndarray,
    filename: str,
    out_dir: str,
    logger,
):
    try:
        # mean_pred_x が [T, genes] の形状であると仮定します。
        # 各遺伝子が「何番目の時間ステップ(T)で最大値を取るか」を取得します。
        # ※もし変数が target_trajectory [genes, T] の場合は np.argmax(target_trajectory, axis=1) にしてください
        peak_indices = np.argmax(mean_pred_x, axis=0)

        # インデックスを実際の年齢に変換 (t_continuous または t_plot を使用)
        # テンソルの場合は .numpy() を付けます
        t_array = (
            t_continuous.numpy()
            if hasattr(t_continuous, "numpy")
            else np.array(t_continuous)
        )
        peak_ages = t_array[peak_indices]

        fig, ax = plt.subplots(figsize=(10, 8))

        # ピーク年齢をカラーマップ (turbo は時系列のグラデーションに最適です) にマッピング
        # 遺伝子数が多いので点サイズ(s)は小さめの15程度が見やすいです
        sc_age = ax.scatter(
            umap_embedding[:, 0],
            umap_embedding[:, 1],
            c=peak_ages,
            cmap="turbo",
            s=15,
            alpha=0.7,
        )

        ax.set_title(
            "Kinematic Trajectory UMAP\n(Colored by Peak Expression Age)",
            fontsize=14,
            fontweight="bold",
        )
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")

        # カラーバーの追加
        cbar = plt.colorbar(sc_age, ax=ax)
        cbar.set_label("Peak Expression Age (Years)", fontsize=12)

        ax.grid(True, alpha=0.3)

        age_umap_filename = f"{os.path.basename(filename)}_colored_by_peak_age.png"
        save_plot(fig, os.path.join(out_dir, age_umap_filename))
        logger.info("Saved Gene UMAP colored by Peak Age")

    except Exception as e:
        logger.warning(f"Failed to plot Gene UMAP colored by Peak Age: {e}")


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
        (
            "full",
            xva_norm,
            "Position + Velocity + Acceleration",
            "kinematic_umap_full.png",
        ),
    ]

    summary_rows = []
    for mode_name, features, title_suffix, filename in mode_specs:
        emb = umap.UMAP(
            n_neighbors=15,
            min_dist=0.1,
            metric="euclidean",
            random_state=42,
            verbose=True,
        ).fit_transform(features)
        k = max(2, min(8, features.shape[0] // 5))
        labels = KMeans(n_clusters=k, random_state=42, n_init=5).fit_predict(features)
        sil = float("nan")
        if len(np.unique(labels)) > 1 and features.shape[0] > len(np.unique(labels)):
            try:
                sil = silhouette_score(features, labels)
            except Exception as exc:
                warnings.warn(
                    f"Silhouette score calculation failed for mode {mode_name!r}: {exc}"
                )
        summary_rows.append(
            {
                "mode": mode_name,
                "n_genes": int(features.shape[0]),
                "n_features": int(features.shape[1]),
                "n_clusters": int(k),
                "silhouette": float(sil) if sil == sil else float("nan"),
                "output_file": filename,
            }
        )

        title = f"Kinematic Trajectory Clustering: {title_suffix}"
        marker_groups = genes_in_data(adata_train.var_names)
        marker_idx_list = [
            i
            for i, g in enumerate(adata_train.var_names)
            if any(g in genes for genes in marker_groups.values())
        ]
        plot_umap(emb, labels, marker_idx_list, title, filename, out_dir)

    pd.DataFrame(summary_rows).to_csv(
        os.path.join(out_dir, "kinematic_umap_ablation_summary.csv"), index=False
    )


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
    selected_genes: list[str] = list(
        {g for genes in marker_groups.values() for g in genes}
    )

    marker_indices = []
    for gene in selected_genes:
        if gene in adata_train.var_names:
            idx = adata_train.var_names.get_loc(gene)
            marker_indices.append((idx, gene))

    if not marker_indices:
        return

    marker_indices = sorted(
        marker_indices, key=lambda x: np.var(gene_norm[x[0], :]), reverse=True
    )[:15]

    fig, ax = plt.subplots(figsize=(14, 6))
    colors = plt.cm.tab20(np.linspace(0, 1, len(marker_indices)))
    timepoints = range(gene_norm.shape[1])
    for (idx, gene_name), color in zip(marker_indices, colors):
        ax.plot(
            timepoints,
            gene_norm[idx, :],
            linestyle="-",
            label=gene_name,
            linewidth=2.5,
            markersize=7,
            color=color,
            alpha=0.8,
        )
    ax.set_xlabel("Timepoint", fontsize=11)
    ax.set_ylabel("Expression (normalized)", fontsize=11)
    ax.set_title(
        "Marker Gene Expression Trajectories (Top 15 by Variance)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", ncol=1, fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_plot(fig, os.path.join(out_dir, "selected_genes_lineplot.png"))
