from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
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
    test_age_min: float = 30.0,
    test_age_max: float = 40.0,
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
    scaler_g = StandardScaler()
    try:
        gene_trajectories_norm = scaler_g.fit_transform(gene_trajectories.T).T
    except Exception:
        gene_trajectories_norm = gene_trajectories.copy()

    t_train_np = t_train.numpy() if hasattr(t_train, "numpy") else np.asarray(t_train)
    t_test_np = t_test.numpy() if hasattr(t_test, "numpy") else np.asarray(t_test)
    x_train_np = x_train.numpy() if hasattr(x_train, "numpy") else np.asarray(x_train)
    x_test_np = x_test.numpy() if hasattr(x_test, "numpy") else np.asarray(x_test)
    test_mask = (t_test_np >= test_age_min) & (t_test_np <= test_age_max)

    def _save(fig, path):
        try:
            fig.savefig(path, dpi=300, bbox_inches="tight")
        except Exception:
            pass
        finally:
            plt.close(fig)

    for marker in available_markers:
        if marker not in adata_train.var_names:
            continue
        idx = adata_train.var_names.get_loc(marker)

        # ---- 1: Raw ribbon ----
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(t_plot,
                        mean_pred_x[:, idx] - 2 * std_pred_x[:, idx],
                        mean_pred_x[:, idx] + 2 * std_pred_x[:, idx],
                        color="red", alpha=0.2, label="Uncertainty (95% CI)")
        ax.plot(t_plot, mean_pred_x[:, idx], color="red", linewidth=2, label="Mean Trajectory")
        ax.scatter(t_train_np, x_train_np[:, idx], color="blue", alpha=0.1, s=10, label="Train Cells")
        if test_mask.any():
            ax.scatter(t_test_np[test_mask], x_test_np[test_mask, idx],
                       color="green", alpha=0.1, s=10, label="Test Cells")
        ax.set_title(f"Predicted Trajectory: {marker} (Raw Scale)")
        ax.set_xlabel("Age (Numerical)")
        ax.set_ylabel("Expression Level")
        ax.legend(loc="upper right")
        _save(fig, os.path.join(out_dir, f"trajectory_raw_{marker}.png"))

        # ---- 2: Z-score ribbon ----
        marker_mean = mean_pred_x[:, idx].mean()
        marker_std = mean_pred_x[:, idx].std() + 1e-8
        mean_norm = (mean_pred_x[:, idx] - marker_mean) / marker_std
        std_norm = std_pred_x[:, idx] / marker_std
        train_norm = (x_train_np[:, idx] - marker_mean) / marker_std

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(t_plot, mean_norm - 2 * std_norm, mean_norm + 2 * std_norm,
                        color="red", alpha=0.2)
        ax.plot(t_plot, mean_norm, color="red", linewidth=2)
        ax.scatter(t_train_np, train_norm, color="blue", alpha=0.1, s=10)
        if test_mask.any():
            test_norm = (x_test_np[test_mask, idx] - marker_mean) / marker_std
            ax.scatter(t_test_np[test_mask], test_norm, color="green", alpha=0.1, s=10)
        ax.set_title(f"Predicted Trajectory: {marker} (Z-score Normalized)")
        ax.set_xlabel("Age (Numerical)")
        ax.set_ylabel("Z-scored Expression")
        _save(fig, os.path.join(out_dir, f"trajectory_norm_{marker}.png"))
        _save(fig, os.path.join(out_dir, f"traj_z_{marker}.png"))

        # ---- 3: Raw dot plot ----
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(t_plot, mean_pred_x[:, idx], color="red", linewidth=2)
        ax.fill_between(t_plot,
                        mean_pred_x[:, idx] - 2 * std_pred_x[:, idx],
                        mean_pred_x[:, idx] + 2 * std_pred_x[:, idx],
                        color="red", alpha=0.15)
        ax.scatter(t_train_np, x_train_np[:, idx], color="blue", alpha=0.1, s=8)
        if test_mask.any():
            ax.scatter(t_test_np[test_mask], x_test_np[test_mask, idx],
                       color="green", alpha=0.1, s=8)
        ax.set_title(f"Predicted Trajectory: {marker} (Raw Dot)")
        ax.set_xlabel("Age (Numerical)")
        ax.set_ylabel("Expression Level")
        _save(fig, os.path.join(out_dir, f"trajectory_raw_dot_{marker}.png"))

        # ---- 4: Z-score dot plot ----
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(t_plot, mean_norm, color="red", linewidth=2)
        ax.fill_between(t_plot, mean_norm - 2 * std_norm, mean_norm + 2 * std_norm,
                        color="red", alpha=0.15)
        ax.scatter(t_train_np, train_norm, color="blue", alpha=0.1, s=8)
        if test_mask.any():
            test_norm = (x_test_np[test_mask, idx] - marker_mean) / marker_std
            ax.scatter(t_test_np[test_mask], test_norm, color="green", alpha=0.1, s=8)
        ax.set_title(f"Predicted Trajectory: {marker} (Z-score Dot)")
        ax.set_xlabel("Age (Numerical)")
        ax.set_ylabel("Z-scored Expression")
        _save(fig, os.path.join(out_dir, f"trajectory_norm_dot_{marker}.png"))

        # ---- 5: Violin ----
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.fill_between(t_plot,
                        mean_pred_x[:, idx] - 2 * std_pred_x[:, idx],
                        mean_pred_x[:, idx] + 2 * std_pred_x[:, idx],
                        color="red", alpha=0.2)
        ax.plot(t_plot, mean_pred_x[:, idx], color="red", linewidth=2)
        uniq_train_ages = np.unique(t_train_np)
        train_data = [x_train_np[t_train_np == a, idx] for a in uniq_train_ages]
        if train_data:
            try:
                parts = ax.violinplot(train_data, positions=uniq_train_ages, widths=3.0, showmeans=True)
                for pc in parts.get("bodies", []):
                    pc.set_facecolor("blue")
                    pc.set_alpha(0.3)
            except Exception:
                pass
        if test_mask.any():
            uniq_test_ages = np.unique(t_test_np[test_mask])
            test_data = [x_test_np[(t_test_np == a) & test_mask, idx] for a in uniq_test_ages]
            if test_data:
                try:
                    parts_t = ax.violinplot(test_data, positions=uniq_test_ages, widths=3.0, showmeans=True)
                    for pc in parts_t.get("bodies", []):
                        pc.set_facecolor("green")
                        pc.set_alpha(0.3)
                except Exception:
                    pass
        ax.set_title(f"Decoded Trajectory & Cell Distribution: {marker}")
        ax.set_xlabel("Age (Numerical)")
        ax.set_ylabel("Expression Level")
        _save(fig, os.path.join(out_dir, f"trajectory_violin_{marker}.png"))

        # ---- 6: Similar genes (raw + norm) ----
        marker_traj = mean_pred_x[:, idx]
        corrs = []
        for gi in range(mean_pred_x.shape[1]):
            if gi == idx:
                corrs.append(-1.0)
                continue
            ti = mean_pred_x[:, gi]
            r = pearsonr(marker_traj, ti)[0] if (np.std(ti) > 1e-6 and np.std(marker_traj) > 1e-6) else 0.0
            corrs.append(r)
        corrs = np.array(corrs)
        top_idx = np.argsort(corrs)[-3:][::-1]
        colors_sim = ["blue", "green", "orange"]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(t_plot, marker_traj - 2 * std_pred_x[:, idx],
                        marker_traj + 2 * std_pred_x[:, idx], color="black", alpha=0.1)
        ax.plot(t_plot, marker_traj, color="black", linewidth=3, label=f"{marker} (Target)")
        for j, gi in enumerate(top_idx):
            sim = mean_pred_x[:, gi]
            ax.fill_between(t_plot, sim - 2 * std_pred_x[:, gi], sim + 2 * std_pred_x[:, gi],
                            color=colors_sim[j], alpha=0.1)
            ax.plot(t_plot, sim, color=colors_sim[j], linestyle="--",
                    label=f"{adata_train.var_names[gi]} (r={corrs[gi]:.2f})")
        ax.set_title(f"Trajectories Similar to {marker} (Raw Scale)")
        ax.set_xlabel("Age (Numerical)")
        ax.set_ylabel("Expression Level")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper right")
        _save(fig, os.path.join(out_dir, f"similar_to_{marker}_raw.png"))

        fig, ax = plt.subplots(figsize=(10, 5))
        mmean, mstd_val = marker_traj.mean(), marker_traj.std() + 1e-8
        mt = (marker_traj - mmean) / mstd_val
        ms = std_pred_x[:, idx] / mstd_val
        ax.fill_between(t_plot, mt - 2 * ms, mt + 2 * ms, color="black", alpha=0.1)
        ax.plot(t_plot, mt, color="black", linewidth=3, label=f"{marker} (Target)")
        for j, gi in enumerate(top_idx):
            sim = mean_pred_x[:, gi]
            smean, sstd = sim.mean(), sim.std() + 1e-8
            st = (sim - smean) / sstd
            ss = std_pred_x[:, gi] / sstd
            ax.fill_between(t_plot, st - 2 * ss, st + 2 * ss, color=colors_sim[j], alpha=0.1)
            ax.plot(t_plot, st, color=colors_sim[j], linestyle="--",
                    label=f"{adata_train.var_names[gi]} (r={corrs[gi]:.2f})")
        ax.set_title(f"Trajectories Similar to {marker} (Z-score normalized)")
        ax.set_xlabel("Age (Numerical)")
        ax.set_ylabel("Normalized Expression Level")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper right")
        _save(fig, os.path.join(out_dir, f"similar_to_{marker}_norm.png"))

        # ---- 7: Cluster trajectories ----
        if cluster_labels is not None:
            try:
                c_label = int(cluster_labels[idx])
                cluster_gene_idx = np.where(cluster_labels == c_label)[0]
                fig, ax = plt.subplots(figsize=(10, 5))
                for gi in cluster_gene_idx:
                    if gi != idx:
                        ax.plot(t_plot, gene_trajectories_norm[gi], color="gray", alpha=0.05, linewidth=1)
                ax.plot(t_plot, gene_trajectories_norm[idx], color="red", linewidth=3,
                        label=f"{marker} (Target)")
                ax.set_title(f"Cluster {c_label} Trajectories (Target: {marker})")
                ax.set_xlabel("Age (Numerical)")
                ax.set_ylabel("Z-scored Expression Level")
                ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
                _save(fig, os.path.join(out_dir, f"cluster_{c_label}_traj_{marker}.png"))
            except Exception:
                pass
