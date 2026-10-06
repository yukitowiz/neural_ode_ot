from __future__ import annotations

import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from .base import save_plot


def save_marker_plots(
    available_markers: list[str],
    adata_train,
    mean_pred_x: np.ndarray,
    std_pred_x: np.ndarray,
    t_plot: np.ndarray,
    cluster_labels: np.ndarray | None,
    x_train,
    t_train,
    x_test,
    t_test,
    out_dir: str,
    test_age_min: float | None = None,
    test_age_max: float | None = None,
    are_all_data_used_for_train: bool = True,
    mean_pred_x_branch1: np.ndarray | None = None,
    std_pred_x_branch1: np.ndarray | None = None,
    branch_age: float | None = None,
) -> None:
    """
    Save per-marker trajectory/uncertainty/cluster plots.

    Parameters
    ----------
    x_train, t_train : torch.Tensor  (train cells × genes, train ages)
    x_test, t_test   : torch.Tensor  (test cells × genes, test ages)
    """
    if not available_markers:
        return

    # normalize gene trajectories once for cluster plots
    gene_trajectories = mean_pred_x.T  # [genes, T]
    # scaler_g = StandardScaler()
    # try:
    #     gene_trajectories_norm = scaler_g.fit_transform(gene_trajectories.T).T
    # except Exception as exc:
    #     warnings.warn(f"Marker trajectory normalization failed; using raw trajectories: {exc}")
    #     gene_trajectories_norm = gene_trajectories.copy()

    t_train_np = t_train.numpy() if hasattr(t_train, "numpy") else np.asarray(t_train)
    t_test_np = t_test.numpy() if hasattr(t_test, "numpy") else np.asarray(t_test)
    x_train_np = x_train.numpy() if hasattr(x_train, "numpy") else np.asarray(x_train)
    x_test_np = x_test.numpy() if hasattr(x_test, "numpy") else np.asarray(x_test)
    test_mask = None
    if (
        not are_all_data_used_for_train
        and test_age_min is not None
        and test_age_max is not None
    ):
        test_mask = (t_test_np >= test_age_min) & (t_test_np <= test_age_max)

    def _save(fig, path):
        try:
            fig.savefig(path, dpi=300, bbox_inches="tight")
        except Exception as exc:
            warnings.warn(f"Failed to save marker figure to {path!r}: {exc}")
        finally:
            plt.close(fig)

    for marker in available_markers:
        if marker not in adata_train.var_names:
            continue
        idx = adata_train.var_names.get_loc(marker)

        # ---- 1: Raw ribbon ----
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(
            t_plot,
            mean_pred_x[:, idx] - 2 * std_pred_x[:, idx],
            mean_pred_x[:, idx] + 2 * std_pred_x[:, idx],
            color="red",
            alpha=0.2,
            label="Uncertainty (Br0)",
        )
        ax.plot(
            t_plot,
            mean_pred_x[:, idx],
            color="red",
            linewidth=2,
            label="Mean Trajectory (Br0)" if mean_pred_x_branch1 is not None else "Mean Trajectory",
        )
        if mean_pred_x_branch1 is not None:
            ax.plot(
                t_plot,
                mean_pred_x_branch1[:, idx],
                color="darkorange",
                linestyle="--",
                linewidth=2,
                label="Mean Trajectory (Br1)",
            )
            if std_pred_x_branch1 is not None:
                ax.fill_between(
                    t_plot,
                    mean_pred_x_branch1[:, idx] - 2 * std_pred_x_branch1[:, idx],
                    mean_pred_x_branch1[:, idx] + 2 * std_pred_x_branch1[:, idx],
                    color="darkorange",
                    alpha=0.15,
                    label="Uncertainty (Br1)",
                )
        if branch_age is not None:
            ax.axvline(
                x=branch_age,
                color="purple",
                linestyle=":",
                linewidth=2,
                label=f"Branch ({branch_age:.1f}y)",
            )
        ax.scatter(
            t_train_np,
            x_train_np[:, idx],
            color="blue",
            alpha=0.1,
            s=10,
            label="Train Cells",
        )
        if test_mask is not None and test_mask.any():
            ax.scatter(
                t_test_np[test_mask],
                x_test_np[test_mask, idx],
                color="green",
                alpha=0.1,
                s=10,
                label="Test Cells",
            )
        ax.set_title(f"Predicted Trajectory: {marker}")
        ax.set_xlabel("Age")
        ax.set_ylabel("Expression Level")
        ax.legend(loc="upper right")
        _save(fig, os.path.join(out_dir, f"trajectory_raw_{marker}.png"))

        # ---- 2: Z-score ribbon ----
        # marker_mean = mean_pred_x[:, idx].mean()
        # marker_std = mean_pred_x[:, idx].std() + 1e-8
        # mean_norm = (mean_pred_x[:, idx] - marker_mean) / marker_std
        # std_norm = std_pred_x[:, idx] / marker_std
        # train_norm = (x_train_np[:, idx] - marker_mean) / marker_std

        # fig, ax = plt.subplots(figsize=(10, 5))
        # ax.fill_between(t_plot, mean_norm - 2 * std_norm, mean_norm + 2 * std_norm,
        #                 color="red", alpha=0.2)
        # ax.plot(t_plot, mean_norm, color="red", linewidth=2)
        # ax.scatter(t_train_np, train_norm, color="blue", alpha=0.1, s=10)
        # if test_mask is not None and test_mask.any():
        #     test_norm = (x_test_np[test_mask, idx] - marker_mean) / marker_std
        #     ax.scatter(t_test_np[test_mask], test_norm, color="green", alpha=0.1, s=10)
        # ax.set_title(f"Predicted Trajectory: {marker}")
        # ax.set_xlabel("Age")
        # ax.set_ylabel("Expression")
        # _save(fig, os.path.join(out_dir, f"trajectory_norm_{marker}.png"))
        # _save(fig, os.path.join(out_dir, f"traj_z_{marker}.png"))

        # ---- 3: Raw dot plot ----
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(
            t_plot,
            mean_pred_x[:, idx],
            color="red",
            linewidth=2,
            label="Mean Trajectory (Br0)" if mean_pred_x_branch1 is not None else "Mean Trajectory",
        )
        ax.fill_between(
            t_plot,
            mean_pred_x[:, idx] - 2 * std_pred_x[:, idx],
            mean_pred_x[:, idx] + 2 * std_pred_x[:, idx],
            color="red",
            alpha=0.15,
            label="Uncertainty (Br0)",
        )
        if mean_pred_x_branch1 is not None:
            ax.plot(
                t_plot,
                mean_pred_x_branch1[:, idx],
                color="darkorange",
                linestyle="--",
                linewidth=2,
                label="Mean Trajectory (Br1)",
            )
            if std_pred_x_branch1 is not None:
                ax.fill_between(
                    t_plot,
                    mean_pred_x_branch1[:, idx] - 2 * std_pred_x_branch1[:, idx],
                    mean_pred_x_branch1[:, idx] + 2 * std_pred_x_branch1[:, idx],
                    color="darkorange",
                    alpha=0.15,
                    label="Uncertainty (Br1)",
                )
        if branch_age is not None:
            ax.axvline(
                x=branch_age,
                color="purple",
                linestyle=":",
                linewidth=2,
                label=f"Branch ({branch_age:.1f}y)",
            )
        ax.scatter(t_train_np, x_train_np[:, idx], color="blue", alpha=0.1, s=8, label="Train Cells")
        if test_mask is not None and test_mask.any():
            ax.scatter(
                t_test_np[test_mask],
                x_test_np[test_mask, idx],
                color="green",
                alpha=0.1,
                s=8,
                label="Test Cells",
            )
        ax.set_title(f"Predicted Trajectory: {marker}")
        ax.set_xlabel("Age")
        ax.set_ylabel("Expression Level")
        ax.legend(loc="upper right")
        _save(fig, os.path.join(out_dir, f"trajectory_raw_dot_{marker}.png"))

        # ---- 4: Z-score dot plot ----
        # fig, ax = plt.subplots(figsize=(10, 5))
        # ax.plot(t_plot, mean_norm, color="red", linewidth=2)
        # ax.fill_between(t_plot, mean_norm - 2 * std_norm, mean_norm + 2 * std_norm,
        #                 color="red", alpha=0.15)
        # ax.scatter(t_train_np, train_norm, color="blue", alpha=0.1, s=8)
        # if test_mask is not None and test_mask.any():
        #     test_norm = (x_test_np[test_mask, idx] - marker_mean) / marker_std
        #     ax.scatter(t_test_np[test_mask], test_norm, color="green", alpha=0.1, s=8)
        # ax.set_title(f"Predicted Trajectory: {marker}")
        # ax.set_xlabel("Age")
        # ax.set_ylabel("Expression")
        # _save(fig, os.path.join(out_dir, f"trajectory_norm_dot_{marker}.png"))

        # ---- 5: Violin ----
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.fill_between(
            t_plot,
            mean_pred_x[:, idx] - 2 * std_pred_x[:, idx],
            mean_pred_x[:, idx] + 2 * std_pred_x[:, idx],
            color="red",
            alpha=0.2,
            label="Uncertainty (Br0)",
        )
        ax.plot(
            t_plot,
            mean_pred_x[:, idx],
            color="red",
            linewidth=2,
            label="Mean Trajectory (Br0)" if mean_pred_x_branch1 is not None else "Mean Trajectory",
        )
        if mean_pred_x_branch1 is not None:
            ax.plot(
                t_plot,
                mean_pred_x_branch1[:, idx],
                color="darkorange",
                linestyle="--",
                linewidth=2,
                label="Mean Trajectory (Br1)",
            )
            if std_pred_x_branch1 is not None:
                ax.fill_between(
                    t_plot,
                    mean_pred_x_branch1[:, idx] - 2 * std_pred_x_branch1[:, idx],
                    mean_pred_x_branch1[:, idx] + 2 * std_pred_x_branch1[:, idx],
                    color="darkorange",
                    alpha=0.15,
                    label="Uncertainty (Br1)",
                )
        if branch_age is not None:
            ax.axvline(
                x=branch_age,
                color="purple",
                linestyle=":",
                linewidth=2,
                label=f"Branch ({branch_age:.1f}y)",
            )
        uniq_train_ages = np.unique(t_train_np)
        train_data = [x_train_np[t_train_np == a, idx] for a in uniq_train_ages]
        if train_data:
            try:
                parts = ax.violinplot(
                    train_data, positions=uniq_train_ages, widths=3.0, showmeans=True
                )
                for pc in parts.get("bodies", []):
                    pc.set_facecolor("blue")
                    pc.set_alpha(0.3)
                for k in ["cbars", "cmaxes", "cmins", "cmeans"]:
                    if k in parts:
                        parts[k].set_color("blue")
                        parts[k].set_linewidth(1.0)
            except Exception as exc:
                warnings.warn(f"Failed to render violin plot for {marker!r}: {exc}")
        if test_mask is not None and test_mask.any():
            uniq_test_ages = np.unique(t_test_np[test_mask])
            test_data = [
                x_test_np[(t_test_np == a) & test_mask, idx] for a in uniq_test_ages
            ]
            if test_data:
                try:
                    parts_t = ax.violinplot(
                        test_data, positions=uniq_test_ages, widths=3.0, showmeans=True
                    )
                    for pc in parts_t.get("bodies", []):
                        pc.set_facecolor("green")
                        pc.set_alpha(0.3)
                    for k in ["cbars", "cmaxes", "cmins", "cmeans"]:
                        if k in parts_t:
                            parts_t[k].set_color("green")
                            parts_t[k].set_linewidth(1.0)
                except Exception as exc:
                    warnings.warn(
                        f"Failed to render test violin plot for {marker!r}: {exc}"
                    )
        ax.set_title(f"Decoded Trajectory & Cell Distribution: {marker}")
        ax.set_xlabel("Age")
        ax.set_ylabel("Expression Level")
        ax.legend(loc="upper right")
        _save(fig, os.path.join(out_dir, f"trajectory_violin_{marker}.png"))

        # ---- 6: Similar genes (raw + norm) ----
        marker_traj = mean_pred_x[:, idx]
        corrs = []
        for gi in range(mean_pred_x.shape[1]):
            if gi == idx:
                corrs.append(-1.0)
                continue
            ti = mean_pred_x[:, gi]
            r = (
                pearsonr(marker_traj, ti)[0]
                if (np.std(ti) > 1e-6 and np.std(marker_traj) > 1e-6)
                else 0.0
            )
            corrs.append(r)
        corrs = np.array(corrs)
        n_genes = 3
        top_idx = np.argsort(corrs)[-n_genes:][::-1]
        colors_sim = ["blue", "green", "orange"]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(
            t_plot,
            marker_traj - 2 * std_pred_x[:, idx],
            marker_traj + 2 * std_pred_x[:, idx],
            color="black",
            alpha=0.1,
        )
        ax.plot(
            t_plot, marker_traj, color="black", linewidth=3, label=f"{marker} (Target)"
        )
        for j, gi in enumerate(top_idx):
            sim = mean_pred_x[:, gi]
            ax.fill_between(
                t_plot,
                sim - 2 * std_pred_x[:, gi],
                sim + 2 * std_pred_x[:, gi],
                color=colors_sim[j],
                alpha=0.1,
            )
            ax.plot(
                t_plot,
                sim,
                color=colors_sim[j],
                linestyle="--",
                label=f"{adata_train.var_names[gi]} (r={corrs[gi]:.2f})",
            )
        # ax.set_ylim(marker_traj.min() - 0.1, marker_traj.max() + 0.1)
        ax.set_title(f"Trajectories Similar to {marker}")
        ax.set_xlabel("Age")
        ax.set_ylabel("Expression Level")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper right")
        _save(fig, os.path.join(out_dir, f"similar_to_{marker}_raw.png"))

        n_genes = 10  # ここを好きな数に変更（または関数の引数 cfg.plots.n_similar_genes などにする）
        top_idx = np.argsort(corrs)[-n_genes:][::-1]

        # カラーマップから、n_genesの数だけ均等に色を取得する
        # tab10は最大10色までくっきり分かれるのでお勧めです（それ以上の場合は 'viridis' などを使用）
        cmap = plt.cm.get_cmap("tab10", max(10, n_genes))
        colors_sim = [cmap(i) for i in range(n_genes)]
        # =============

        fig, ax = plt.subplots(figsize=(10, 5))

        # ターゲット遺伝子(黒)の描画
        ax.fill_between(
            t_plot,
            marker_traj - 2 * std_pred_x[:, idx],
            marker_traj + 2 * std_pred_x[:, idx],
            color="black",
            alpha=0.15,
        )
        ax.plot(
            t_plot, marker_traj, color="black", linewidth=3, label=f"{marker} (Target)"
        )

        # 似ている遺伝子たちの描画
        for j, gi in enumerate(top_idx):
            sim = mean_pred_x[:, gi]
            c = colors_sim[j]  # 動的に割り当てた色を使用

            # 不確実性の帯（重なりすぎを防ぐため alpha=0.1 と薄めに設定）
            ax.fill_between(
                t_plot,
                sim - 2 * std_pred_x[:, gi],
                sim + 2 * std_pred_x[:, gi],
                color=c,
                alpha=0.1,
            )

            # 軌跡の線
            ax.plot(
                t_plot,
                sim,
                color=c,
                linestyle="--",
                linewidth=2,
                label=f"{adata_train.var_names[gi]} (r={corrs[gi]:.2f})",
            )

        # Y軸の範囲を少し広げて見やすくする（オプション）
        # all_vals = np.concatenate([marker_traj, mean_pred_x[:, top_idx].flatten()])
        # margin = (all_vals.max() - all_vals.min()) * 0.1
        # ax.set_ylim(all_vals.min() - margin, all_vals.max() + margin)

        ax.set_title(f"Trajectories Similar to {marker}")
        ax.set_xlabel("Age")
        ax.set_ylabel("Expression Level")
        ax.legend(
            bbox_to_anchor=(1.05, 1), loc="upper left"
        )  # upper rightだと枠外に見切れることがあるのでleftを推奨

        _save(fig, os.path.join(out_dir, f"similar_to_{marker}_raw_{n_genes}.png"))

        # fig, ax = plt.subplots(figsize=(10, 5))
        # mmean, mstd_val = marker_traj.mean(), marker_traj.std() + 1e-8
        # mt = (marker_traj - mmean) / mstd_val
        # ms = std_pred_x[:, idx] / mstd_val
        # ax.fill_between(t_plot, mt - 2 * ms, mt + 2 * ms, color="black", alpha=0.1)
        # ax.plot(t_plot, mt, color="black", linewidth=3, label=f"{marker} (Target)")
        # for j, gi in enumerate(top_idx):
        #     sim = mean_pred_x[:, gi]
        #     smean, sstd = sim.mean(), sim.std() + 1e-8
        #     st = (sim - smean) / sstd
        #     ss = std_pred_x[:, gi] / sstd
        #     ax.fill_between(t_plot, st - 2 * ss, st + 2 * ss, color=colors_sim[j], alpha=0.1)
        #     ax.plot(t_plot, st, color=colors_sim[j], linestyle="--",
        #             label=f"{adata_train.var_names[gi]} (r={corrs[gi]:.2f})")
        # ax.set_title(f"Trajectories Similar to {marker}")
        # ax.set_xlabel("Age")
        # ax.set_ylabel("Normalized Expression Level")
        # ax.legend(bbox_to_anchor=(1.05, 1), loc="upper right")
        # _save(fig, os.path.join(out_dir, f"similar_to_{marker}_norm.png"))

        # ---- 7: Cluster trajectories ----
        if cluster_labels is not None:
            try:
                c_label = int(cluster_labels[idx])
                cluster_gene_idx = np.where(cluster_labels == c_label)[0]
                fig, ax = plt.subplots(figsize=(10, 5))
                for gi in cluster_gene_idx:
                    if gi != idx:
                        ax.plot(
                            t_plot,
                            gene_trajectories[gi],
                            color="gray",
                            alpha=0.05,
                            linewidth=1,
                        )
                ax.plot(
                    t_plot,
                    gene_trajectories[idx],
                    color="red",
                    linewidth=3,
                    label=f"{marker} (Target)",
                )
                # ax.set_ylim(gene_trajectories[cluster_gene_idx].min() - 0.1, gene_trajectories[cluster_gene_idx].max() + 0.1)
                ax.set_title(f"Cluster {c_label} Trajectories (Target: {marker})")
                ax.set_xlabel("Age")
                ax.set_ylabel("Expression Level")
                ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
                _save(
                    fig, os.path.join(out_dir, f"cluster_{c_label}_traj_{marker}.png")
                )
            except Exception as exc:
                warnings.warn(f"Failed to render violin plot for {marker!r}: {exc}")


def plot_marker_cluster_summary(
    available_markers: list[str],
    adata_train,
    cluster_labels: np.ndarray | None,
    gene_trajectories_norm: np.ndarray,
    out_dir: str,
) -> None:
    """
    Heatmap: marker genes × clusters, showing mean normalized expression.

    Parameters
    ----------
    cluster_labels : [genes] - cluster assignment for each gene
    gene_trajectories_norm : [genes, T] - normalized trajectories
    """
    if cluster_labels is None or not available_markers:
        return

    marker_indices = []
    for marker in available_markers:
        if marker in adata_train.var_names:
            marker_indices.append(adata_train.var_names.get_loc(marker))

    if not marker_indices:
        return

    T = gene_trajectories_norm.shape[1]
    heatmap_data = np.zeros((len(marker_indices), T))

    for mi, gene_idx in enumerate(marker_indices):
        c_label = int(cluster_labels[gene_idx])
        cluster_genes = np.where(cluster_labels == c_label)[0]
        # そのクラスタの「時間ごとの平均軌跡」を計算
        heatmap_data[mi, :] = gene_trajectories_norm[cluster_genes].mean(axis=0)

    # 横軸を時間(T)、縦軸をマーカー遺伝子にしてヒートマップを描画
    fig, ax = plt.subplots(figsize=(10, max(4, len(marker_indices) * 0.3)))
    im = ax.imshow(heatmap_data, cmap="RdBu_r", aspect="auto", vmin=-1, vmax=1)
    ax.set_xlabel("Time Step", fontsize=11)
    ax.set_ylabel("Marker Gene (and its Cluster Mean)", fontsize=11)
    ax.set_yticks(range(len(marker_indices)))
    ax.set_yticklabels(available_markers, fontsize=9)
    ax.set_title(
        "Cluster Mean Trajectories containing Marker Genes",
        fontweight="bold",
        fontsize=12,
    )
    plt.colorbar(im, ax=ax, label="Mean Normalized Expression")
    plt.tight_layout()
    save_plot(fig, os.path.join(out_dir, "marker_cluster_summary.png"))


def plot_marker_trajectory_comparison(
    available_markers: list[str],
    adata_train,
    mean_pred_x: np.ndarray,
    std_pred_x: np.ndarray,
    t_plot: np.ndarray,
    out_dir: str,
) -> None:
    """
    Multi-marker comparison: all markers on one plot for direct comparison.
    """
    if not available_markers:
        return

    marker_indices = []
    for marker in available_markers:
        if marker in adata_train.var_names:
            marker_indices.append(adata_train.var_names.get_loc(marker))

    if not marker_indices:
        return

    # Normalize each marker independently for fair comparison
    fig, ax = plt.subplots(figsize=(14, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, len(marker_indices)))

    for idx, (gene_idx, color) in enumerate(zip(marker_indices, colors)):
        marker = available_markers[idx]
        mean_traj = mean_pred_x[:, gene_idx]
        std_traj = std_pred_x[:, gene_idx]

        # Normalize
        m, s = mean_traj.mean(), mean_traj.std() + 1e-8
        mean_norm = (mean_traj - m) / s
        std_norm = std_traj / s

        ax.plot(
            t_plot, mean_norm, color=color, linewidth=2.5, label=marker, zorder=10 - idx
        )
        ax.fill_between(
            t_plot,
            mean_norm - std_norm,
            mean_norm + std_norm,
            color=color,
            alpha=0.2,
            zorder=1,
        )

    ax.set_xlabel("Timepoint", fontsize=11)
    ax.set_ylabel("Expression", fontsize=11)
    ax.set_title("Multi-Marker Trajectory Comparison", fontweight="bold", fontsize=12)
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)

    save_plot(fig, os.path.join(out_dir, "marker_trajectory_comparison.png"))


def plot_target_gene_rank_table(
    available_markers: list[str],
    adata_train,
    mean_pred_x: np.ndarray,
    out_dir: str,
) -> None:
    """
    Table: rank marker genes by trajectory variance.
    """
    if not available_markers:
        return

    marker_indices = []
    marker_names = []
    for marker in available_markers:
        if marker in adata_train.var_names:
            idx = adata_train.var_names.get_loc(marker)
            marker_indices.append(idx)
            marker_names.append(marker)

    if not marker_indices:
        return

    # Compute variance
    variances = np.var(mean_pred_x, axis=0)[marker_indices]
    sort_idx = np.argsort(variances)[::-1]

    fig, ax = plt.subplots(figsize=(10, max(4, len(marker_names) * 0.4)))
    ax.axis("off")

    cell_text = []
    for rank, idx in enumerate(sort_idx, start=1):
        cell_text.append([str(rank), marker_names[idx], f"{variances[idx]:.6f}"])

    table = ax.table(
        cellText=cell_text,
        colLabels=["Rank", "Gene", "Trajectory Variance"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    ax.set_title(
        "Target Gene Rankings by Trajectory Variance",
        pad=20,
        fontweight="bold",
        fontsize=12,
    )

    save_plot(fig, os.path.join(out_dir, "target_gene_rank_table.png"))


def plot_similar_genes_correlation_heatmap(
    adata_train,
    mean_pred_x: np.ndarray,
    out_dir: str,
    top_n_genes: int = 30,
) -> None:
    """
    Correlation heatmap for top N genes by variance (co-expression patterns).
    """
    # Select top genes
    gene_scores = np.var(mean_pred_x, axis=0)
    top_indices = np.argsort(gene_scores)[::-1][:top_n_genes]

    # Compute Pearson correlation matrix
    selected_trajs = mean_pred_x[:, top_indices]  # [T, top_n]
    corr_matrix = np.corrcoef(selected_trajs.T)  # [top_n, top_n]

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr_matrix, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)

    gene_labels = [adata_train.var_names[i] for i in top_indices]
    ax.set_xticks(range(top_n_genes))
    ax.set_yticks(range(top_n_genes))
    ax.set_xticklabels(gene_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(gene_labels, fontsize=8)

    ax.set_title(
        f"Co-Expression Heatmap (Top {top_n_genes} Genes)",
        fontweight="bold",
        fontsize=12,
    )
    plt.colorbar(im, ax=ax, label="Pearson Correlation")
    plt.tight_layout()

    save_plot(fig, os.path.join(out_dir, "similar_genes_correlation_heatmap.png"))


def plot_high_kinematic_score_genes(
    adata_train,
    pred_z_samples: np.ndarray,
    mean_pred_x: np.ndarray,
    t_continuous: np.ndarray,
    out_dir: str,
    top_n_genes=30,
    scoring_method: str = "peak",
    mean_pred_x_branch1: np.ndarray | None = None,
    std_pred_x: np.ndarray | None = None,
    std_pred_x_branch1: np.ndarray | None = None,
    branch_age: float | None = None,
) -> None:
    """
    Line plot of high kinematic score genes over time using specified scoring method.
    Supports single trajectory, branched trajectories (Br0: solid, Br1: dashed),
    and SDE diffusion uncertainty bands.
    """
    # ==========================================
    # 1. 基本的な速度 (Velocity) の計算
    # ==========================================
    z_mean_traj = pred_z_samples.mean(dim=(0, 2)).cpu().numpy()
    t_vals = t_continuous.cpu().numpy()
    dt = np.diff(t_vals)  # [99]

    dz = np.diff(z_mean_traj, axis=0)  # [99, 64]
    system_velocity = np.linalg.norm(dz, axis=1) / dt  # [99]
    
    dx = np.diff(mean_pred_x, axis=0)  # [99, 56200]
    gene_velocity = dx / dt[:, None]  # [99, 56200]

    # ==========================================
    # 2. 手法ごとの左図 (System Metric) と 右図 (Gene Score) の計算
    # ==========================================
    if scoring_method == "peak":
        # Left side: System Velocity
        left_t_vals = t_vals[:-1]
        left_metric = system_velocity
        left_title = "System-wide Brain Plasticity ($||dz/dt||$)"
        left_ylabel = "Latent Velocity"
        
        peak_idx = np.argmax(left_metric)
        peak_age = t_vals[peak_idx]
        
        # Right side: Gene Velocity at peak
        score = np.abs(gene_velocity[peak_idx, :])
        score_label = "Peak Velocity (Approach A)"
        show_peak_line = True

    elif scoring_method == "tv":
        # Left side: Cumulative System Variation
        left_t_vals = t_vals[:-1]
        left_metric = np.cumsum(system_velocity * dt)
        left_title = r"Cumulative System Variation ($\int ||dz/dt|| dt$)"
        left_ylabel = "Cumulative Variation"
        
        peak_age = None
        
        # Right side: Total Variation of genes
        score = np.sum(np.abs(gene_velocity) * dt[:, None], axis=0)
        score_label = "Total Variation (Approach B)"
        show_peak_line = False

    elif scoring_method == "accel":
        # Left side: System Acceleration
        dt_accel = np.diff(t_vals[:-1])
        dv_sys = np.diff(system_velocity) # [98]
        left_metric = np.abs(dv_sys) / dt_accel
        left_t_vals = t_vals[:-2]
        left_title = "System-wide Brain Acceleration ($||d^2z/dt^2||$)"
        left_ylabel = "Latent Acceleration"
        
        peak_idx = np.argmax(left_metric)
        peak_age = left_t_vals[peak_idx]
        
        # Right side: Max Acceleration of genes
        dv_gene = np.diff(gene_velocity, axis=0) # [98, 56200]
        accel_gene = dv_gene / dt_accel[:, None]
        score = np.max(np.abs(accel_gene), axis=0)
        score_label = "Max Acceleration (Approach C)"
        show_peak_line = True

    else:
        raise ValueError(f"Unknown scoring_method: {scoring_method}")

    top_n_genes_list = list()
    if type(top_n_genes) == int:
        top_n_genes_list.append(top_n_genes)
    elif type(top_n_genes) == list:
        top_n_genes_list.extend(top_n_genes)
    for top_n_genes in top_n_genes_list:
        n_rank_order = np.argsort(score)[::-1]
        top_n_gene_names = [
            adata_train.var_names[i] for i in n_rank_order[:top_n_genes]
        ]
        print(f"Top Kinematic Genes ({scoring_method}): {top_n_gene_names}")

        # ==========================================
        # 4. 可視化 (プロット関数)
        # ==========================================
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # --- Plot 1: System Metric (左側のシステム指標推移) ---
        axes[0].plot(left_t_vals, left_metric, color="black", linewidth=2)
        if show_peak_line and peak_age is not None:
            axes[0].axvline(
                x=peak_age,
                color="red",
                linestyle="--",
                label=f"Peak ({peak_age:.1f}y)",
            )
        if branch_age is not None:
            axes[0].axvline(
                x=branch_age,
                color="purple",
                linestyle=":",
                linewidth=2,
                label=f"Branch ({branch_age:.1f}y)",
            )
        axes[0].set_title(left_title)
        axes[0].set_xlabel("Age (Time)")
        axes[0].set_ylabel(left_ylabel)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # --- Plot 2: Top Kinematic Genes (トップ遺伝子の軌跡) ---
        # 上位の遺伝子の発現変動を描画 (Branch 0: 実線, Branch 1: 破線, SDE: 帯)
        colors = plt.cm.tab10(np.linspace(0, 1, top_n_genes))
        for idx, gene_idx in enumerate(n_rank_order[:top_n_genes]):
            gene_name = adata_train.var_names[gene_idx]
            c = colors[idx]
            lbl = f"{gene_name} (Br0)" if mean_pred_x_branch1 is not None else gene_name
            axes[1].plot(
                t_vals,
                mean_pred_x[:, gene_idx],
                label=lbl,
                color=c,
                linewidth=2,
            )

            # SDE diffusion band for Branch 0
            if std_pred_x is not None:
                s0 = std_pred_x[:, gene_idx]
                axes[1].fill_between(
                    t_vals,
                    mean_pred_x[:, gene_idx] - s0,
                    mean_pred_x[:, gene_idx] + s0,
                    color=c,
                    alpha=0.15,
                )

            # Branch 1 trajectory (dashed line)
            if mean_pred_x_branch1 is not None:
                axes[1].plot(
                    t_vals,
                    mean_pred_x_branch1[:, gene_idx],
                    linestyle="--",
                    color=c,
                    linewidth=2,
                    alpha=0.85,
                )
                if std_pred_x_branch1 is not None:
                    s1 = std_pred_x_branch1[:, gene_idx]
                    axes[1].fill_between(
                        t_vals,
                        mean_pred_x_branch1[:, gene_idx] - s1,
                        mean_pred_x_branch1[:, gene_idx] + s1,
                        color=c,
                        alpha=0.10,
                    )

        if show_peak_line and peak_age is not None:
            axes[1].axvline(x=peak_age, color="red", linestyle="--", alpha=0.5)
        if branch_age is not None:
            axes[1].axvline(
                x=branch_age,
                color="purple",
                linestyle=":",
                linewidth=2,
                label=f"Branch ({branch_age:.1f}y)",
            )
        axes[1].set_title(f"Top Driver Genes by Kinematic Score ({score_label})")
        axes[1].set_xlabel("Age (Time)")
        axes[1].set_ylabel("Decoded Expression Level")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(
                out_dir,
                f"kinematic_score_genes_{scoring_method}_trajectory_top{top_n_genes}.png",
            ),
            dpi=300,
        )
        plt.close()

    # If branching is present, also generate a detailed 2x3 grid for top 6 divergent genes
    if mean_pred_x_branch1 is not None:
        plot_bifurcated_genes_grid(
            adata_train,
            mean_pred_x,
            mean_pred_x_branch1,
            t_vals,
            out_dir,
            n_rank_order[:6],
            branch_age=branch_age if branch_age is not None else 45.0,
            std_b0=std_pred_x,
            std_b1=std_pred_x_branch1,
        )


def plot_bifurcated_genes_grid(
    adata_train,
    mean_pred_x_b0: np.ndarray,
    mean_pred_x_b1: np.ndarray,
    t_vals: np.ndarray,
    out_dir: str,
    gene_indices: list[int] | np.ndarray,
    branch_age: float = 45.0,
    std_b0: np.ndarray | None = None,
    std_b1: np.ndarray | None = None,
) -> None:
    """Generates an individual 2x3 panel plot for top bifurcated genes."""
    n_plots = min(len(gene_indices), 6)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for i in range(n_plots):
        idx = gene_indices[i]
        gene_name = adata_train.var_names[idx]
        ax = axes[i]

        # Branch 0 (e.g. Healthy / Baseline)
        ax.plot(
            t_vals,
            mean_pred_x_b0[:, idx],
            color="tab:blue",
            linewidth=2.5,
            label="Branch 0 (Baseline)",
        )
        if std_b0 is not None:
            ax.fill_between(
                t_vals,
                mean_pred_x_b0[:, idx] - std_b0[:, idx],
                mean_pred_x_b0[:, idx] + std_b0[:, idx],
                color="tab:blue",
                alpha=0.2,
            )

        # Branch 1 (e.g. Diverged / Accelerated)
        ax.plot(
            t_vals,
            mean_pred_x_b1[:, idx],
            color="tab:orange",
            linestyle="--",
            linewidth=2.5,
            label="Branch 1 (Diverged)",
        )
        if std_b1 is not None:
            ax.fill_between(
                t_vals,
                mean_pred_x_b1[:, idx] - std_b1[:, idx],
                mean_pred_x_b1[:, idx] + std_b1[:, idx],
                color="tab:orange",
                alpha=0.15,
            )

        ax.axvline(
            x=branch_age,
            color="purple",
            linestyle=":",
            linewidth=2,
            label=f"Branching ({branch_age:.1f}y)",
        )
        ax.set_title(f"Gene: {gene_name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Age (Time)")
        ax.set_ylabel("Expression Level")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Bifurcated Aging Trajectories Across Top Divergent Genes", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(
        os.path.join(out_dir, "bifurcated_genes_trajectory_grid.png"),
        dpi=300,
    )
    sub_markers = os.path.join(out_dir, "plots", "markers")
    if os.path.exists(os.path.join(out_dir, "plots")):
        os.makedirs(sub_markers, exist_ok=True)
        plt.savefig(
            os.path.join(sub_markers, "bifurcated_genes_trajectory_grid.png"),
            dpi=300,
        )
    plt.close()

