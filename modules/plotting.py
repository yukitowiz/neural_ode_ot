import os
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
import torch

def to_np(x):
    """Tensor または NumPy 配列を安全に NumPy 配列に変換"""
    if x is None: return None
    if isinstance(x, np.ndarray): return x
    if hasattr(x, "detach"): x = x.detach()
    if hasattr(x, "cpu"): x = x.cpu()
    if hasattr(x, "numpy"): return x.numpy()
    return np.array(x)

def ensure_sub_dir(out_dir, sub_name):
    path = os.path.join(out_dir, "plots", sub_name)
    os.makedirs(path, exist_ok=True)
    return path

def _save_fig(fig, out_dir, sub_dir, name, dpi=300):
    save_path = ensure_sub_dir(out_dir, sub_dir)
    fig.savefig(os.path.join(save_path, name), dpi=dpi, bbox_inches="tight")
    plt.close(fig)

def plot_cluster_summary_panel(c_label, top_indices, distances, adata_train, pred_x_mean, pred_x_samples, cluster_to_target, out_dir):
    gene_names = [adata_train.var_names[i] for i in top_indices]
    ref_genes = [k for k, v in cluster_to_target.items() if v == c_label]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    # 1. Table
    axes[0].axis("off")
    axes[0].set_title(f"Cluster {c_label} Top Genes", pad=12, fontweight='bold')
    cell_text = [[f"{r+1}", gene_names[r], f"{distances[r]:.4f}"] for r in range(len(gene_names))]
    table = axes[0].table(cellText=cell_text, colLabels=["Rank", "Gene", "Dist"], loc="center")
    table.auto_set_font_size(False); table.set_fontsize(9)

    # 2. Trajectories
    for idx in top_indices:
        axes[1].plot(pred_x_mean[:, idx], linewidth=2, label=adata_train.var_names[idx])
    axes[1].set_title(f"Representative Trajectories (Ref: {', '.join(ref_genes) if ref_genes else '-'})")
    axes[1].set_xlabel("Time Step"); axes[1].set_ylabel("Scaled Expression")
    axes[1].legend(fontsize=7, bbox_to_anchor=(1.05, 1)); axes[1].grid(True, alpha=0.3)

    # 3. Uncertainty
    if pred_x_samples is not None and len(pred_x_samples) > 0:
        stack = np.stack(pred_x_samples)
        m, s = stack.mean(axis=0), stack.std(axis=0)
        t_idx = top_indices[0]
        axes[2].plot(m[:, t_idx], color="black", linewidth=2)
        axes[2].fill_between(range(len(m)), m[:, t_idx]-s[:, t_idx], m[:, t_idx]+s[:, t_idx], alpha=0.2)
        axes[2].set_title(f"Uncertainty Band: {adata_train.var_names[t_idx]}")
        axes[2].set_xlabel("Time Step"); axes[2].set_ylabel("Expression Level")
    else:
        axes[2].axis("off")

    # 4. Marker summary
    axes[3].axis("off")
    txt = f"Cluster {c_label}\n\nKnown Markers:\n{', '.join(ref_genes) if ref_genes else 'None'}\n\n"
    txt += "Top Representative:\n" + "\n".join([f"- {g}" for g in gene_names[:3]])
    axes[3].text(0.1, 0.5, txt, fontsize=12, va='center', family='monospace')

    fig.suptitle(f"Cluster {c_label} Analysis Summary", fontsize=16, fontweight='bold')
    _save_fig(fig, out_dir, "clusters", f"cluster_{c_label}_summary_panel.png")

def plot_umap_gene_trajectories(umap_embedding, cluster_labels, adata_train, target_markers, cluster_to_target, out_dir):
    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(umap_embedding[:, 0], umap_embedding[:, 1], c=cluster_labels, cmap="tab10", s=15, alpha=0.5, edgecolors='none')
    for g in target_markers:
        if g in adata_train.var_names:
            idx = adata_train.var_names.get_loc(g)
            c_label = cluster_labels[idx]
            cluster_to_target[g] = c_label
            ax.scatter(umap_embedding[idx, 0], umap_embedding[idx, 1], color="red", s=180, edgecolors="black", linewidth=1.5, zorder=10)
            ax.annotate(g, (umap_embedding[idx, 0], umap_embedding[idx, 1]), xytext=(6, 6), textcoords="offset points", fontweight='bold', fontsize=12, bbox=dict(boxstyle='round,pad=0.2', fc='yellow', alpha=0.7))
    ax.set_title("Gene Dynamics Manifold (Kinematic UMAP)", fontsize=15, fontweight='bold')
    ax.set_xlabel("UMAP Dimension 1"); ax.set_ylabel("UMAP Dimension 2")
    cb = plt.colorbar(sc, ax=ax); cb.set_label("Dynamic Cluster Label")
    ax.grid(True, alpha=0.2)
    _save_fig(fig, out_dir, "kinematics", "kinematic_umap_clusters.png")

def save_marker_plots(available_markers, adata_train, mean_pred_x, std_pred_x, t_plot, cluster_labels, out_dir, x_train=None, t_train=None):
    """マーカーごとの全バリエーションを保存"""
    xt = to_np(x_train)
    tt = to_np(t_train)
    tp = to_np(t_plot)
    
    for marker in tqdm(available_markers, desc="Saving Detailed Marker Plots"):
        idx = adata_train.var_names.get_loc(marker)
        m_traj = mean_pred_x[:, idx]
        m_std = std_pred_x[:, idx]
        
        # 1. Trajectory Raw
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(tp, m_traj - 2*m_std, m_traj + 2*m_std, color='red', alpha=0.2, label="95% CI")
        ax.plot(tp, m_traj, color='red', linewidth=2.5, label="Predicted Mean")
        ax.set_title(f"Predicted Trajectory: {marker} (Raw Scale)", fontweight='bold')
        ax.set_xlabel("Age (Numerical)"); ax.set_ylabel("Expression Level (Log-TPM)")
        ax.legend(); ax.grid(True, alpha=0.3)
        _save_fig(fig, out_dir, "markers", f"trajectory_raw_{marker}.png")

        # 2. Trajectory Raw + Dots
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(tp, m_traj - 2*m_std, m_traj + 2*m_std, color='red', alpha=0.2)
        ax.plot(tp, m_traj, color='red', linewidth=2.5)
        if xt is not None and tt is not None:
            ax.scatter(tt, xt[:, idx], color='blue', alpha=0.1, s=8, label='Original Distribution')
        ax.set_title(f"Trajectory with Cell Distribution: {marker}", fontweight='bold')
        ax.set_xlabel("Age"); ax.set_ylabel("Expression Level")
        ax.legend(); ax.grid(True, alpha=0.3)
        _save_fig(fig, out_dir, "markers", f"trajectory_raw_dot_{marker}.png")

        # 3. Similar to
        corrs = []
        for i in range(mean_pred_x.shape[1]):
            r, _ = pearsonr(m_traj, mean_pred_x[:, i]) if i != idx else (-1, 0)
            corrs.append(r)
        top_idx = np.argsort(corrs)[-5:][::-1]
        
        fig, ax = plt.subplots(figsize=(10, 5))
        m_m, m_s = m_traj.mean(), m_traj.std() + 1e-8
        ax.plot(tp, (m_traj - m_m)/m_s, color='black', linewidth=3, label=f"{marker} (Target)")
        for gi in top_idx:
            s_tr = mean_pred_x[:, gi]
            s_nm = (s_tr - s_tr.mean()) / (s_tr.std() + 1e-8)
            ax.plot(tp, s_nm, linestyle='--', label=f"{adata_train.var_names[gi]} (r={corrs[gi]:.2f})")
        ax.set_title(f"Dynamics Similar to {marker}", fontweight='bold')
        ax.set_xlabel("Age"); ax.set_ylabel("Normalized Expression")
        ax.legend(bbox_to_anchor=(1.05, 1)); ax.grid(True, alpha=0.3)
        _save_fig(fig, out_dir, "markers", f"similar_to_{marker}.png")

        # 4. Violin Plot
        try:
            if xt is not None and tt is not None:
                fig, ax = plt.subplots(figsize=(12, 6))
                unique_ages = np.unique(tt)
                data_list = [xt[tt == a, idx] for a in unique_ages]
                ax.violinplot(data_list, positions=unique_ages, widths=4.0, showmeans=True)
                ax.plot(tp, m_traj, color='red', linewidth=3, label="ODE Mean")
                ax.set_title(f"Population Distribution Violin: {marker}", fontweight='bold')
                ax.set_xlabel("Age"); ax.set_ylabel("Expression")
                ax.grid(True, alpha=0.3)
                _save_fig(fig, out_dir, "markers", f"trajectory_violin_{marker}.png")
        except: plt.close()

def plot_similarity_heatmap(pred_x_mean, cluster_representative_genes, adata_train, out_dir):
    genes, trajs = [], []
    for c, idxs in cluster_representative_genes.items():
        for i in idxs:
            genes.append(adata_train.var_names[i])
            trajs.append(pred_x_mean[:, i])
    if not trajs: return
    corr = np.corrcoef(np.array(trajs))
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(genes))); ax.set_xticklabels(genes, rotation=90, fontsize=9)
    ax.set_yticks(range(len(genes))); ax.set_yticklabels(genes, fontsize=9)
    ax.set_title("Gene Trajectory Correlation (Module Representatives)", fontsize=14, fontweight='bold')
    plt.colorbar(im, label="Pearson Correlation")
    _save_fig(fig, out_dir, "kinematics", "similar_genes_correlation_heatmap.png")

def plot_marker_summary(cluster_to_target, cluster_representative_genes, adata_train, pred_x_mean, out_dir):
    rows = []
    for m, c in cluster_to_target.items():
        reps = [adata_train.var_names[i] for i in cluster_representative_genes.get(c, [])]
        rows.append([m, f"Cluster {c}", ", ".join(reps[:3])])
    if not rows: return
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis("off")
    ax.table(cellText=rows, colLabels=["Known Marker", "Cluster", "Top Rep Genes"], loc="center", cellLoc='left')
    ax.set_title("Marker-to-Cluster Assignment Summary", pad=20, fontweight='bold', fontsize=14)
    _save_fig(fig, out_dir, "kinematics", "marker_cluster_summary.png")

def plot_uncertainty_bands(t_axis, pred_x_mean, pred_x_samples, gene_names, out_dir):
    if pred_x_samples is None or len(pred_x_samples) == 0: return
    stack = np.stack(pred_x_samples)
    std = stack.std(axis=0).mean(axis=0)
    top_uncert = np.argsort(std)[-10:]
    fig, ax = plt.subplots(figsize=(12, 7))
    for i in top_uncert:
        ax.plot(t_axis, pred_x_mean[:, i], label=f"{gene_names[i]} (High Uncert)")
    ax.set_title("Top 10 Genes with Highest Trajectory Uncertainty", fontweight='bold', fontsize=14)
    ax.set_xlabel("Age (Numerical)"); ax.set_ylabel("Scaled Expression")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8); ax.grid(True, alpha=0.3)
    _save_fig(fig, out_dir, "kinematics", "uncertainty_bands_top_genes.png")

def plot_cluster_ranked_genes_table(c_label, top_indices, distances, adata_train, out_dir):
    """クラスタのランク付き遺伝子テーブルをプロット"""
    gene_names = [adata_train.var_names[i] for i in top_indices]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")
    cell_text = [[f"{r+1}", gene_names[r], f"{distances[r]:.4f}"] for r in range(len(gene_names))]
    table = ax.table(cellText=cell_text, colLabels=["Rank", "Gene", "Distance to Centroid"], 
                     loc="center", cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax.set_title(f"Cluster {c_label}: Ranked Representative Genes", pad=20, fontweight='bold', fontsize=14)
    _save_fig(fig, out_dir, "clusters", f"cluster_{c_label}_ranked_genes_table.png")

def plot_cluster_representative_trajectories(c_label, top_indices, adata_train, pred_x_mean, out_dir):
    """クラスタの代表遺伝子の軌道をプロット"""
    fig, ax = plt.subplots(figsize=(12, 6))
    for idx in top_indices:
        gene_name = adata_train.var_names[idx]
        ax.plot(pred_x_mean[:, idx], linewidth=2.5, label=gene_name, marker='o', markersize=4)
    ax.set_title(f"Cluster {c_label}: Representative Gene Trajectories", fontweight='bold', fontsize=14)
    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Scaled Expression", fontsize=12)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    _save_fig(fig, out_dir, "clusters", f"cluster_{c_label}_representative_trajectories.png")

def plot_cluster_top_trajectories(c_label, top_indices, adata_train, pred_x_mean, pred_x_samples, out_dir):
    """クラスタのトップ遺伝子の軌道と不確実性をプロット"""
    if len(top_indices) == 0:
        return
    
    n_plots = min(3, len(top_indices))
    fig, axes = plt.subplots(1, n_plots, figsize=(4*n_plots, 5))
    if n_plots == 1:
        axes = [axes]
    
    for plot_idx, gene_idx in enumerate(top_indices[:n_plots]):
        ax = axes[plot_idx]
        gene_name = adata_train.var_names[gene_idx]
        m_traj = pred_x_mean[:, gene_idx]
        
        if pred_x_samples is not None and len(pred_x_samples) > 0:
            stack = np.stack(pred_x_samples)
            s_traj = stack[:, :, gene_idx]
            mean_traj = s_traj.mean(axis=0)
            std_traj = s_traj.std(axis=0)
            t_steps = np.arange(len(mean_traj))
            ax.fill_between(t_steps, mean_traj - 2*std_traj, mean_traj + 2*std_traj, 
                            color='blue', alpha=0.2, label="95% CI")
            ax.plot(t_steps, mean_traj, color='blue', linewidth=2.5, label="Mean Prediction")
        else:
            ax.plot(m_traj, color='blue', linewidth=2.5, label="Trajectory")
        
        ax.set_title(f"{gene_name}", fontweight='bold', fontsize=11)
        ax.set_xlabel("Time Step", fontsize=10)
        ax.set_ylabel("Scaled Expression", fontsize=10)
        ax.grid(True, alpha=0.3)
        if plot_idx == 0:
            ax.legend(fontsize=9)
    
    fig.suptitle(f"Cluster {c_label}: Top Trajectories", fontsize=14, fontweight='bold')
    plt.tight_layout()
    _save_fig(fig, out_dir, "clusters", f"cluster_{c_label}_top_trajectories.png")

def plot_global_ranked_genes(pred_x_mean, adata_train, out_dir, top_n=30):
    """軌道分散に基づく全遺伝子のランキングをプロット"""
    gene_scores = np.var(pred_x_mean, axis=0)
    ranked_idx = np.argsort(gene_scores)[::-1][:min(top_n, len(gene_scores))]
    ranked_names = [adata_train.var_names[i] for i in ranked_idx]
    ranked_scores = gene_scores[ranked_idx]
    
    fig, ax = plt.subplots(figsize=(12, max(4, 0.35 * len(ranked_idx) + 2)))
    ax.barh(range(len(ranked_idx))[::-1], ranked_scores[::-1], color="steelblue")
    ax.set_yticks(range(len(ranked_idx))[::-1])
    ax.set_yticklabels(ranked_names[::-1])
    ax.set_xlabel("Variance across predicted trajectory")
    ax.set_title(f"Top {top_n} Global Ranked Genes by Trajectory Variance", fontweight='bold')
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    _save_fig(fig, out_dir, "kinematics", "global_ranked_genes_by_variance.png")

def plot_marker_trajectory_comparison(pred_x_mean, adata_train, marker_genes, out_dir):
    """主要なマーカー遺伝子の軌道を一括比較プロット"""
    available = [g for g in marker_genes if g in adata_train.var_names]
    if not available:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    for g in available:
        idx = adata_train.var_names.get_loc(g)
        ax.plot(np.arange(pred_x_mean.shape[0]), pred_x_mean[:, idx], linewidth=2, label=g)
    ax.set_title("Known Marker Trajectory Comparison", fontweight='bold', fontsize=14)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Scaled Expression")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    _save_fig(fig, out_dir, "kinematics", "marker_trajectory_comparison.png")

def plot_cluster_comparison_heatmap(pred_x_mean, cluster_representative_genes, adata_train, out_dir):
    """クラスタ代表遺伝子の相互相関ヒートマップ"""
    if not cluster_representative_genes:
        return
    cluster_ids = sorted(cluster_representative_genes.keys())
    if len(cluster_ids) < 2:
        return
    
    all_indices = []
    labels = []
    for c in cluster_ids:
        all_indices.extend(cluster_representative_genes[c])
        labels.extend([f"C{c}:{adata_train.var_names[i]}" for i in cluster_representative_genes[c]])
        
    if not all_indices:
        return
        
    data = pred_x_mean[:, all_indices].T
    corr = np.corrcoef(data)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("Cluster Representative Correlation Heatmap", fontweight='bold', fontsize=14)
    plt.colorbar(im, label="Pearson Correlation")
    _save_fig(fig, out_dir, "kinematics", "cluster_representative_correlation_heatmap.png")

