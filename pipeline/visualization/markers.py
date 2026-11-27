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
    velocity_mode: str = "gene_linear",
    add_postnatal_inset: bool = True,
    stratify_by_epoch: bool = False,
    epoch_windows: list[tuple[str, float, float]] | None = None,
) -> None:
    """
    Line plot of system-wide transition rate and top kinematic driver genes over time.

    Parameters
    ----------
    velocity_mode : {"gene_linear", "latent", "gene_log_age"}
        Coordinate space for the left system-transition curve:
          - "gene_linear": Decoded transcriptomic transition rate ||dx/dt|| (default;
            coordinate-invariant under nonlinear decoders and exposes adult re-acceleration).
          - "latent": Latent phase-space speed ||dz/dt||.
          - "gene_log_age": Proportional log-age transition rate ||dx / d log2(t + 1)||.
    add_postnatal_inset : bool
        When True and velocity_mode == "gene_linear" (with scoring_method == "peak"),
        adds a 10–74.5y adult zoom inset so perinatal dominance does not flatten adult waves.
    stratify_by_epoch : bool
        When True, renders a 3-epoch stratified driver panel (perinatal / midlife / late-life)
        on the right half instead of single-peak genes, eliminating epoch conflation.
    """
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    if velocity_mode not in ("gene_linear", "latent", "gene_log_age"):
        raise ValueError(
            f"Unknown velocity_mode={velocity_mode!r}; expected 'gene_linear', 'latent', or 'gene_log_age'."
        )

    # ==========================================
    # 1. 基本的な速度 (Velocity) の計算
    # ==========================================
    z_mean_traj = (
        pred_z_samples.mean(dim=(0, 2)).cpu().numpy()
        if hasattr(pred_z_samples, "cpu")
        else np.asarray(pred_z_samples).mean(axis=(0, 2))
    )
    t_vals = (
        t_continuous.cpu().numpy().flatten()
        if hasattr(t_continuous, "cpu")
        else np.asarray(t_continuous).flatten()
    )
    dt = np.diff(t_vals)  # [T-1]
    dlog2_t = np.diff(np.log2(np.maximum(t_vals + 1.0, 1e-3)))  # [T-1]

    dz = np.diff(z_mean_traj, axis=0)  # [T-1, D]
    latent_velocity = np.linalg.norm(dz, axis=1) / dt  # [T-1]

    dx = np.diff(mean_pred_x, axis=0)  # [T-1, G]
    gene_velocity = dx / dt[:, None]  # [T-1, G]
    gene_speed_linear = np.linalg.norm(gene_velocity, axis=1)  # [T-1]
    gene_speed_log2 = np.linalg.norm(dx / dlog2_t[:, None], axis=1)  # [T-1]

    if velocity_mode == "latent":
        system_velocity = latent_velocity
        left_t_base = t_vals[:-1]
        vel_title_base = "System-Wide Latent Phase-Space Speed ($||dz/dt||$)"
        vel_ylabel_base = "Latent Speed ($||dz/dt||$, units / yr)"
        tv_title_base = r"Cumulative Latent Variation ($\int ||dz/dt||\,dt$)"
        accel_title_base = "System-Wide Latent Acceleration ($||d^2z/dt^2||$)"
        accel_ylabel_base = "Latent Acceleration"
    elif velocity_mode == "gene_log_age":
        system_velocity = gene_speed_log2
        left_t_base = 0.5 * (t_vals[:-1] + t_vals[1:])
        vel_title_base = r"Proportional Log-Age Transition Rate ($||dx / d\log_2(t+1)||$)"
        vel_ylabel_base = r"Turnover per Age Doubling ($z$-norm / $\log_2(t+1)$)"
        tv_title_base = r"Cumulative Log-Age Transcriptomic Variation"
        accel_title_base = r"Log-Age Transcriptomic Acceleration"
        accel_ylabel_base = "Log-Age Acceleration"
    else:  # "gene_linear"
        system_velocity = gene_speed_linear
        left_t_base = t_vals[:-1]
        vel_title_base = "System-Wide Transcriptomic Transition Rate ($||dx/dt||$)"
        vel_ylabel_base = "Gene-Space Speed ($||dx/dt||$, $z$-norm / yr)"
        tv_title_base = r"Cumulative Transcriptomic Variation ($\int ||dx/dt||\,dt$)"
        accel_title_base = "System-Wide Transcriptomic Acceleration ($||d^2x/dt^2||$)"
        accel_ylabel_base = "Transcriptomic Acceleration"

    # ==========================================
    # 2. 手法ごとの左図 (System Metric) と 右図 (Gene Score) の計算
    # ==========================================
    if scoring_method == "peak":
        left_t_vals = left_t_base
        left_metric = system_velocity
        left_title = vel_title_base
        left_ylabel = vel_ylabel_base

        peak_idx = int(np.argmax(left_metric))
        peak_age = float(left_t_vals[peak_idx])

        score = np.abs(gene_velocity[peak_idx, :])
        score_label = f"Peak Rate @ {peak_age:.1f}y"
        show_peak_line = True

    elif scoring_method == "tv":
        left_t_vals = left_t_base
        step_w = dlog2_t if velocity_mode == "gene_log_age" else dt
        left_metric = np.cumsum(system_velocity * step_w)
        left_title = tv_title_base
        left_ylabel = "Cumulative Variation"

        peak_idx = int(np.argmax(system_velocity))
        peak_age = None

        score = np.sum(np.abs(gene_velocity) * dt[:, None], axis=0)
        score_label = "Total Variation (Approach B)"
        show_peak_line = False

    elif scoring_method == "accel":
        dt_accel = np.diff(left_t_base)
        dv_sys = np.diff(system_velocity)
        left_metric = np.abs(dv_sys) / dt_accel
        left_t_vals = left_t_base[:-1]
        left_title = accel_title_base
        left_ylabel = accel_ylabel_base

        peak_idx = int(np.argmax(left_metric))
        peak_age = float(left_t_vals[peak_idx])

        dv_gene = np.diff(gene_velocity, axis=0)
        accel_gene = dv_gene / np.diff(t_vals[:-1])[:, None]
        score = np.max(np.abs(accel_gene), axis=0)
        score_label = "Max Acceleration (Approach C)"
        show_peak_line = True

    else:
        raise ValueError(f"Unknown scoring_method: {scoring_method}")

    top_n_genes_list = list()
    if isinstance(top_n_genes, int):
        top_n_genes_list.append(top_n_genes)
    elif isinstance(top_n_genes, list):
        top_n_genes_list.extend(top_n_genes)

    default_epochs = epoch_windows or [
        ("Perinatal (-0.5–1.5y)", -0.5, 1.5),
        ("Midlife (39–47y)", 39.0, 47.0),
        ("Late-Life (60–74.5y)", 60.0, 74.5),
    ]

    for top_n in top_n_genes_list:
        n_rank_order = np.argsort(score)[::-1]
        top_n_gene_names = [adata_train.var_names[i] for i in n_rank_order[:top_n]]
        print(f"Top Kinematic Genes ({scoring_method}, {velocity_mode}): {top_n_gene_names}")

        # ==========================================
        # 4. 可視化 (プロット関数)
        # ==========================================
        if stratify_by_epoch:
            import matplotlib.gridspec as gridspec

            fig = plt.figure(figsize=(15, 5.2))
            outer = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.05], wspace=0.22, right=0.89)
            ax_left = fig.add_subplot(outer[0, 0])
            right_gs = gridspec.GridSpecFromSubplotSpec(
                len(default_epochs), 1, subplot_spec=outer[0, 1], hspace=0.40
            )
            ax_right = None
        else:
            fig, axes = plt.subplots(1, 2, figsize=(15, 5))
            ax_left, ax_right = axes[0], axes[1]
            right_gs = None

        # --- Plot 1: System Metric (左側のシステム指標推移) ---
        ax_left.plot(left_t_vals, left_metric, color="#0072B2" if velocity_mode != "latent" else "#1F2937", linewidth=2.2)
        if show_peak_line and peak_age is not None:
            peak_lbl = (
                f"Perinatal Peak ({peak_age:.1f}y)"
                if peak_age <= 2.0
                else f"Peak ({peak_age:.1f}y)"
            )
            ax_left.axvline(
                x=peak_age,
                color="#D55E00",
                linestyle="--",
                label=peak_lbl,
            )
        if branch_age is not None:
            ax_left.axvline(
                x=branch_age,
                color="purple",
                linestyle=":",
                linewidth=2,
                label=f"Branch ({branch_age:.1f}y)",
            )
        ax_left.set_title(left_title, fontweight="bold")
        ax_left.set_xlabel("Age (years)")
        ax_left.set_ylabel(left_ylabel)
        ax_left.legend(loc="upper right" if not (add_postnatal_inset and velocity_mode == "gene_linear" and scoring_method == "peak") else "lower right", fontsize=8.5)
        ax_left.grid(True, alpha=0.3)

        # Optional adult 10-74.5y zoom inset for linear gene-space velocity
        if (
            add_postnatal_inset
            and velocity_mode == "gene_linear"
            and scoring_method == "peak"
            and np.any(left_t_vals >= 10.0)
        ):
            m_ad = left_t_vals >= 10.0
            ax_in = inset_axes(ax_left, width="56%", height="54%", loc="upper right", borderpad=1.0)
            ax_in.plot(left_t_vals[m_ad], left_metric[m_ad], color="#0072B2", linewidth=1.8)
            m_mid = (left_t_vals >= 30.0) & (left_t_vals <= 55.0)
            if np.any(m_mid):
                mid_i = int(np.where(m_mid)[0][np.argmax(left_metric[m_mid])])
                ax_in.axvline(left_t_vals[mid_i], color="#D55E00", linestyle=":", linewidth=1.1)
                ax_in.scatter([left_t_vals[mid_i]], [left_metric[mid_i]], color="#D55E00", s=24, zorder=5)
            ax_in.set_title("Adult Zoom (10–74.5y)", fontsize=8.0, fontweight="bold", pad=2)
            ax_in.tick_params(labelsize=7.0)
            ax_in.grid(True, alpha=0.25)

        # --- Plot 2: Right Panel (Epoch-stratified OR single-peak with non-overflowing legend) ---
        if stratify_by_epoch and right_gs is not None:
            track_colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
            axes_r = []
            for e_idx, (ep_lbl, t_lo, t_hi) in enumerate(default_epochs):
                ax_e = fig.add_subplot(right_gs[e_idx, 0], sharex=axes_r[0] if axes_r else None)
                axes_r.append(ax_e)
                ax_e.axvspan(t_lo, t_hi, color="#E5E7EB", alpha=0.5, zorder=0)
                mask = (t_vals[:-1] >= t_lo) & (t_vals[:-1] <= t_hi)
                if not np.any(mask):
                    mask[int(np.argmin(np.abs(t_vals[:-1] - 0.5 * (t_lo + t_hi))))] = True
                ep_scores = np.mean(np.abs(gene_velocity[mask, :]), axis=0)
                ep_order = np.argsort(ep_scores)[::-1][:5]
                for c_i, g_idx in enumerate(ep_order):
                    g_name = adata_train.var_names[g_idx]
                    c = track_colors[c_i % len(track_colors)]
                    ax_e.plot(t_vals, mean_pred_x[:, g_idx], color=c, linewidth=1.7, label=g_name)
                    if std_pred_x is not None:
                        s0 = std_pred_x[:, g_idx]
                        ax_e.fill_between(t_vals, mean_pred_x[:, g_idx] - s0, mean_pred_x[:, g_idx] + s0, color=c, alpha=0.12)
                ax_e.set_title(ep_lbl, fontsize=9.0, fontweight="bold", loc="left", pad=3)
                ax_e.set_ylabel("Expr (z)", fontsize=8.0)
                ax_e.grid(True, alpha=0.25)
                ax_e.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=7.5)
                if e_idx < len(default_epochs) - 1:
                    plt.setp(ax_e.get_xticklabels(), visible=False)
                else:
                    ax_e.set_xlabel("Age (years)")
        else:
            colors = plt.cm.tab10(np.linspace(0, 1, max(top_n, 1)))
            max_legend_items = 12
            for idx, gene_idx in enumerate(n_rank_order[:top_n]):
                gene_name = adata_train.var_names[gene_idx]
                c = colors[idx]
                lbl = (
                    (f"{gene_name} (Br0)" if mean_pred_x_branch1 is not None else gene_name)
                    if idx < max_legend_items
                    else "_nolegend_"
                )
                ax_right.plot(
                    t_vals,
                    mean_pred_x[:, gene_idx],
                    label=lbl,
                    color=c,
                    linewidth=1.8 if idx < max_legend_items else 1.2,
                    alpha=0.95 if idx < max_legend_items else 0.45,
                )

                if std_pred_x is not None:
                    s0 = std_pred_x[:, gene_idx]
                    ax_right.fill_between(
                        t_vals,
                        mean_pred_x[:, gene_idx] - s0,
                        mean_pred_x[:, gene_idx] + s0,
                        color=c,
                        alpha=0.12,
                    )

                if mean_pred_x_branch1 is not None:
                    ax_right.plot(
                        t_vals,
                        mean_pred_x_branch1[:, gene_idx],
                        linestyle="--",
                        color=c,
                        linewidth=1.8,
                        alpha=0.85,
                    )
                    if std_pred_x_branch1 is not None:
                        s1 = std_pred_x_branch1[:, gene_idx]
                        ax_right.fill_between(
                            t_vals,
                            mean_pred_x_branch1[:, gene_idx] - s1,
                            mean_pred_x_branch1[:, gene_idx] + s1,
                            color=c,
                            alpha=0.10,
                        )

            if show_peak_line and peak_age is not None:
                ax_right.axvline(x=peak_age, color="#D55E00", linestyle="--", alpha=0.5)
            if branch_age is not None:
                ax_right.axvline(
                    x=branch_age,
                    color="purple",
                    linestyle=":",
                    linewidth=2,
                    label=f"Branch ({branch_age:.1f}y)",
                )
            ax_right.set_title(f"Top Driver Genes ({score_label}, Top-{min(top_n, max_legend_items)} labeled)", fontweight="bold")
            ax_right.set_xlabel("Age (years)")
            ax_right.set_ylabel("Decoded Expression Level (z)")
            ax_right.legend(
                loc="upper right",
                ncol=2,
                fontsize=7.5,
                framealpha=0.88,
            )
            ax_right.grid(True, alpha=0.3)

        if not stratify_by_epoch:
            plt.tight_layout()
        plt.savefig(
            os.path.join(
                out_dir,
                f"kinematic_score_genes_{scoring_method}_trajectory_top{top_n}.png",
            ),
            dpi=300,
            bbox_inches="tight",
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

