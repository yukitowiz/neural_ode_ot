import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchdiffeq import odeint
import ot
from scipy.spatial.distance import cdist
from tqdm.auto import tqdm
from sklearn.preprocessing import StandardScaler
from . import utils, plotting, clustering, models

# ==========================================
# 共通ユーティリティ (v12/v13 準拠)
# ==========================================

def filter_low_variance_genes(X_scaled, variance_percentile=30):
    """低分散遺伝子を除外する (v13の実装を再現)"""
    variances = np.var(X_scaled, axis=0)
    threshold = np.percentile(variances, variance_percentile)
    gene_mask = variances >= threshold
    return gene_mask, variances

def compute_ot_trajectories(z_train, t_train, num_bins=30, ot_cfg=None):
    """潜在空間でのOT軌道計算。Unbalanced OT に完全対応。"""
    if ot_cfg is None: ot_cfg = {}
    sinkhorn_eps = ot_cfg.get('sinkhorn_eps', 0.1)
    use_unbalanced = ot_cfg.get('unbalanced', False)
    reg_m = ot_cfg.get('reg_m', 1.0)

    z_cpu = z_train.detach().cpu().numpy()
    t_cpu = t_train.detach().cpu().numpy().flatten()
    edges = np.histogram_bin_edges(t_cpu, bins=num_bins)
    age_bins = np.digitize(t_cpu, bins=edges)
    unique_bins = np.unique(age_bins)
    
    Z_binned = [z_cpu[(age_bins == b).flatten()] for b in unique_bins if np.any(age_bins == b)]
    t_binned = [t_cpu[(age_bins == b).flatten()].mean().item() for b in unique_bins if np.any(age_bins == b)]
    
    ot_trajs = [Z_binned[0]]
    curr_Z = Z_binned[0]
    for i in range(len(Z_binned) - 1):
        Z1, Z2 = curr_Z, Z_binned[i+1]
        a, b = np.ones(len(Z1))/len(Z1), np.ones(len(Z2))/len(Z2)
        M = cdist(Z1, Z2, metric='sqeuclidean')
        if M.max() > 0: M /= M.max()
        
        if use_unbalanced:
            try:
                P = ot.unbalanced.sinkhorn_knopp_unbalanced(a, b, M, sinkhorn_eps, reg_m)
            except:
                P = ot.sinkhorn(a, b, M, sinkhorn_eps)
        else:
            P = ot.sinkhorn(a, b, M, sinkhorn_eps)
            
        curr_Z = (P / a[:, None]) @ Z2
        ot_trajs.append(curr_Z)
        
    device = z_train.device
    return torch.tensor(np.array(ot_trajs), dtype=torch.float32).to(device), torch.tensor(t_binned, dtype=torch.float32).to(device)

# ==========================================
# 訓練ロジック
# ==========================================

def train_autoencoder(model, x_train, t_train, x_all=None, t_all=None, pretrain_epochs=30, finetune_epochs=30, lr=1e-3, use_cov_loss=False, cov_weight=0.1):
    device = next(model.parameters()).device
    is_transformer = isinstance(model, (models.TimeAwareAutoencoder, models.TimeAwareTransformer))
    
    def prepare_t(t):
        if is_transformer:
            if t.dim() == 1: return t.unsqueeze(0).unsqueeze(-1)
            if t.dim() == 2: return t.unsqueeze(0)
        else:
            if t.dim() == 1: return t.unsqueeze(1)
        return t

    def prepare_x(x):
        if is_transformer and x.dim() == 2: return x.unsqueeze(0)
        return x

    if x_all is not None and t_all is not None and pretrain_epochs > 0:
        opt_pre = optim.Adam(model.parameters(), lr=lr)
        xa, ta = prepare_x(x_all.to(device)), prepare_t(t_all.to(device))
        for _ in tqdm(range(pretrain_epochs), desc="AE Pre-training"):
            opt_pre.zero_grad()
            recon = model.decode(model.encode(xa, ta))
            loss = F.smooth_l1_loss(recon, xa)
            loss.backward(); opt_pre.step()

    opt_ft = optim.Adam(model.parameters(), lr=lr/10.0)
    xt, tt = prepare_x(x_train.to(device)), prepare_t(t_train.to(device))
    for _ in tqdm(range(finetune_epochs), desc="AE Fine-tuning"):
        opt_ft.zero_grad()
        z = model.encode(xt, tt)
        recon = model.decode(z)
        loss = F.smooth_l1_loss(recon, xt)
        if use_cov_loss:
            loss += cov_weight * compute_covariance_loss(recon, xt)
        loss.backward(); opt_ft.step()
    return model

def train_latent_node(node_model, z0, t_tensor, target_trajs, node_cfg, epochs=150):
    device = next(node_model.parameters()).device
    raw_model_type = node_cfg.get('model_type')
    model_type = str(raw_model_type).lower() if raw_model_type else 'node'
    diffusion_net = node_cfg.get('diffusion_net')
    
    params = list(node_model.parameters())
    if model_type == "sde" and diffusion_net is not None:
        diffusion_net.to(device)
        params += list(diffusion_net.parameters())
    
    optimizer = optim.Adam(params, lr=node_cfg.get('lr', 1e-3))
    for _ in tqdm(range(epochs), desc=f"{model_type.upper()} Training"):
        optimizer.zero_grad()
        pred_z = odeint(node_model, z0, t_tensor, method='rk4')
        loss = F.smooth_l1_loss(pred_z, target_trajs)
        
        if node_cfg.get('use_covariance_loss'):
            loss += node_cfg.get('cov_loss_weight', 0.1) * compute_covariance_loss(pred_z, target_trajs)
        if node_cfg.get('use_mmd_loss'):
            loss += node_cfg.get('mmd_loss_weight', 0.1) * mmd_loss(pred_z, target_trajs)
        if node_cfg.get('use_swd_loss'):
            loss += node_cfg.get('swd_loss_weight', 0.1) * sliced_wasserstein_loss(pred_z, target_trajs, node_cfg.get('swd_projections', 16))
        if node_cfg.get('trapping_enabled'):
            loss += node_cfg.get('trapping_weight', 0.1) * trapping_sindy_penalty(pred_z, margin=node_cfg.get('trapping_margin', 0.0))
        if model_type == "sde" and diffusion_net is not None:
            loss += node_cfg.get('sde_diffusion_weight', 0.1) * diffusion_net(pred_z).mean()
            
        loss.backward(); optimizer.step()
    return node_model

# ==========================================
# 解析と評価
# ==========================================

def compute_covariance_loss(pred_z, target_z):
    """
    共分散行列のMSEを計算する。
    遺伝子数(D)がサンプル数(N)より圧倒的に多い場合のメモリ不足を防ぐため、
    N x N の行列演算（Frobeniusノルムの性質）を利用した効率的な計算を行う。
    """
    pred_flat = pred_z.reshape(-1, pred_z.shape[-1])
    target_flat = target_z.reshape(-1, target_z.shape[-1])
    
    N, D = pred_flat.shape
    
    # 中心化
    pred_centered = pred_flat - pred_flat.mean(dim=0, keepdim=True)
    target_centered = target_flat - target_flat.mean(dim=0, keepdim=True)
    n_minus_1 = max(N - 1, 1)

    # 遺伝子数(D)がサンプル数(N)より大きい場合は、N x N のトリックを使用
    if D > N:
        # MSE = ||1/n A^T A - 1/n B^T B||_F^2 / D^2
        #     = 1/(n^2 D^2) * (||AA^T||_F^2 + ||BB^T||_F^2 - 2||AB^T||_F^2)
        
        # A @ A.t() は (N x N)
        AA_t = pred_centered @ pred_centered.t()
        BB_t = target_centered @ target_centered.t()
        AB_t = pred_centered @ target_centered.t()
        
        # 精度落ちを防ぐため double で計算
        term1 = torch.sum(AA_t.double() * AA_t.double())
        term2 = torch.sum(BB_t.double() * BB_t.double())
        term3 = torch.sum(AB_t.double() * AB_t.double())
        
        fro_sq = (term1 + term2 - 2 * term3) / (n_minus_1 ** 2)
        # 誤差による負の値を防ぎ、もとの精度に戻す
        return (torch.clamp(fro_sq, min=0.0) / (D ** 2)).to(pred_z.dtype)
    else:
        # 通常の計算 (D が小さい場合)
        pred_cov = (pred_centered.t() @ pred_centered) / n_minus_1
        target_cov = (target_centered.t() @ target_centered) / n_minus_1
        return F.mse_loss(pred_cov, target_cov)

def mmd_loss(x, y, sigma=None):
    x_flat = x.reshape(-1, x.shape[-1])
    y_flat = y.reshape(-1, y.shape[-1])
    if sigma is None:
        with torch.no_grad():
            xy = torch.cat([x_flat, y_flat], dim=0)
            dists = torch.cdist(xy, xy, p=2)
            sigma = torch.median(dists[dists > 0])
            if not torch.isfinite(sigma) or sigma.item() <= 0:
                sigma = torch.tensor(1.0, device=xy.device, dtype=xy.dtype)
    gamma = 1.0 / (2.0 * sigma ** 2)
    def kernel(a, b): return torch.exp(-gamma * torch.cdist(a, b, p=2) ** 2)
    return kernel(x_flat, x_flat).mean() + kernel(y_flat, y_flat).mean() - 2.0 * kernel(x_flat, y_flat).mean()

def sliced_wasserstein_loss(x, y, num_projections=16):
    x_flat, y_flat = x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])
    dim = x_flat.shape[1]
    losses = []
    for _ in range(max(int(num_projections), 1)):
        direction = torch.randn(dim, device=x_flat.device)
        direction /= (torch.norm(direction) + 1e-12)
        xp, yp = torch.sort(x_flat @ direction, dim=0).values, torch.sort(y_flat @ direction, dim=0).values
        losses.append(torch.mean(torch.abs(xp - yp)))
    return torch.stack(losses).mean()

def trapping_sindy_penalty(traj, margin=0.0):
    traj_flat = traj.reshape(-1, traj.shape[-1])
    centered = traj_flat - traj_flat.mean(dim=0, keepdim=True)
    radial = (centered * traj_flat).sum(dim=-1)
    return torch.mean(F.relu(radial + margin) ** 2)

def evaluate_performance(pred_x_mean, x_test_true):
    from scipy.stats import wasserstein_distance
    pm = pred_x_mean[len(pred_x_mean)//2].flatten()
    target = x_test_true.detach().cpu().numpy().flatten()
    w_dist = wasserstein_distance(pm, target)
    smoothness = np.linalg.norm(np.diff(pred_x_mean, n=2, axis=0))
    local_vars = [np.var(pred_x_mean[i+1] - pred_x_mean[i]) for i in range(len(pred_x_mean)-1)]
    
    # 確実に Python 標準の float に変換する
    return {
        "EMD": float(w_dist),
        "smoothness": float(smoothness),
        "local_continuity": float(1.0 / (1.0 + np.mean(local_vars)))
    }

def run_kinematic_analysis(pred_x_mean, adata_train, clustering_cfg, out_dir, target_markers, pred_x_samples=None, t_cont=None, x_train=None, t_train=None):
    if torch.is_tensor(pred_x_mean): pred_x_mean = pred_x_mean.detach().cpu().numpy()
    x_traj, x_norm, v_norm, a_norm, dynamic_features = clustering.compute_dynamic_features(pred_x_mean)
    
    # Kinematic ablation analysis (multiple UMAP views)
    try:
        from target_gene_sets import TARGET_GENE_GROUPS
        clustering.perform_ablation_analysis(
            x_norm, v_norm, dynamic_features, adata_train, out_dir,
            clustering_cfg.get("umap_n_neighbors", 15),
            clustering_cfg.get("umap_min_dist", 0.1),
            clustering_cfg.get("umap_metric", "euclidean"),
            clustering_cfg.get("random_state", 42),
            clustering_cfg.get("ablation_min_clusters", 4),
            clustering_cfg.get("ablation_max_clusters", 8),
            TARGET_GENE_GROUPS
        )
    except Exception as e:
        print(f"Ablation analysis failed: {e}")
    
    kmeans, labels, emb = clustering.perform_kinematic_clustering(
        dynamic_features, clustering_cfg.get("n_clusters", 8),
        clustering_cfg.get("umap_n_neighbors", 15), clustering_cfg.get("umap_min_dist", 0.1),
        clustering_cfg.get("umap_metric", "euclidean"), clustering_cfg.get("random_state", 42)
    )
    cluster_to_target = {}
    plotting.plot_umap_gene_trajectories(emb, labels, adata_train, target_markers, cluster_to_target, out_dir)
    cluster_representative_genes = {}
    for i in tqdm(range(clustering_cfg.get("n_clusters", 8)), desc="Generating Cluster Summaries"):
        indices = np.where(labels == i)[0]
        if len(indices) > 0:
            dists = np.linalg.norm(dynamic_features[indices] - kmeans.cluster_centers_[i], axis=1)
            top_indices = indices[np.argsort(dists)[:5]].tolist()
            cluster_representative_genes[i] = top_indices
            plotting.plot_cluster_summary_panel(i, top_indices, dists[np.argsort(dists)[:5]], adata_train, pred_x_mean, pred_x_samples, cluster_to_target, out_dir)
            # 新しいプロット関数の呼び出し
            plotting.plot_cluster_ranked_genes_table(i, top_indices, dists[np.argsort(dists)[:5]], adata_train, out_dir)
            plotting.plot_cluster_representative_trajectories(i, top_indices, adata_train, pred_x_mean, out_dir)
            plotting.plot_cluster_top_trajectories(i, top_indices, adata_train, pred_x_mean, pred_x_samples, out_dir)
    
    # 新しいグローバル可視化の追加
    plotting.plot_global_ranked_genes(pred_x_mean, adata_train, out_dir)
    plotting.plot_marker_trajectory_comparison(pred_x_mean, adata_train, target_markers, out_dir)
    plotting.plot_cluster_comparison_heatmap(pred_x_mean, cluster_representative_genes, adata_train, out_dir)
    
    plotting.plot_similarity_heatmap(pred_x_mean, cluster_representative_genes, adata_train, out_dir)
    plotting.plot_marker_summary(cluster_to_target, cluster_representative_genes, adata_train, pred_x_mean, out_dir)
    if t_cont is not None:
        plotting.plot_uncertainty_bands(t_cont, pred_x_mean, pred_x_samples, adata_train.var_names.tolist(), out_dir)
        plotting.save_marker_plots([m for m in target_markers if m in adata_train.var_names], adata_train, pred_x_mean, np.stack(pred_x_samples).std(axis=0) if pred_x_samples else np.zeros_like(pred_x_mean), t_cont, labels, out_dir, x_train=x_train, t_train=t_train)
    return kmeans, labels, emb, cluster_to_target, cluster_representative_genes, x_traj

def save_gene_rankings_and_summary(pred_x_mean, adata_train, out_dir, perf, target_markers=None):
    """遺伝子ランク情報と評価サマリーを保存 (v12/v13 準拠の完全版)"""
    if target_markers is None:
        target_markers = []
    
    # 遺伝子ランキング (分散ベース)
    gene_rank_scores = np.var(pred_x_mean, axis=0)
    gene_rank_order = np.argsort(gene_rank_scores)[::-1]
    gene_ranked_names = [adata_train.var_names[i] for i in gene_rank_order]
    
    # ターゲット遺伝子ランクの構築 (TARGET_GENE_GROUPS を考慮)
    target_gene_rank_lines = []
    try:
        from target_gene_sets import TARGET_GENE_GROUPS
        for group_name, genes in TARGET_GENE_GROUPS.items():
            target_gene_rank_lines.append(f"{group_name}:")
            for gene in genes:
                if gene in adata_train.var_names:
                    idx_loc = adata_train.var_names.get_loc(gene)
                    # gene_rank_order において idx_loc がどこにあるか
                    rank = np.where(gene_rank_order == idx_loc)[0][0] + 1
                    target_gene_rank_lines.append(f"  - {gene}: #{rank}")
    except ImportError:
        target_gene_rank_lines.append("Target gene ranks:")
        for gene in target_markers:
            if gene in adata_train.var_names:
                idx_loc = adata_train.var_names.get_loc(gene)
                rank = np.where(gene_rank_order == idx_loc)[0][0] + 1
                target_gene_rank_lines.append(f"  - {gene}: #{rank}")
    
    # top20_gene_ranks.txt
    top20_text = "Top 20 genes by trajectory variance\n"
    for i, gene in enumerate(gene_ranked_names[:20], start=1):
        score = gene_rank_scores[gene_rank_order[i - 1]]
        top20_text += f"{i:02d}. {gene}  score={score:.6f}\n"
    top20_text += "\n" + "\n".join(target_gene_rank_lines) + "\n"
    utils.save_text(out_dir, "top20_gene_ranks.txt", top20_text)
    
    # summary.txt
    summary_text = "=== Rank summary ===\n"
    summary_text += "Evaluation summary\n"
    summary_text += f"  EMD: {perf.get('EMD', 0):.4f}\n"
    summary_text += f"  Smoothness: {perf.get('smoothness', 0):.4f}\n"
    summary_text += f"  scTRAM: {perf.get('local_continuity', 0):.4e}\n"
    if "scTRAM_local_continuity" in perf:
        summary_text += f"  scTRAM local continuity: {perf['scTRAM_local_continuity']:.4f}\n"
    
    summary_text += "\n" + "\n".join(target_gene_rank_lines) + "\n"
    summary_text += "\nTop 20 genes by trajectory variance\n"
    for i, gene in enumerate(gene_ranked_names[:20], start=1):
        score = gene_rank_scores[gene_rank_order[i - 1]]
        summary_text += f"{i:02d}. {gene}  score={score:.6f}\n"
    utils.save_text(out_dir, "summary.txt", summary_text)
    
    # evaluation_summary.txt
    eval_summary_text = "Evaluation summary\n"
    eval_summary_text += f"EMD: {perf.get('EMD', 0):.4f}\n"
    eval_summary_text += f"Smoothness: {perf.get('smoothness', 0):.4f}\n"
    eval_summary_text += f"scTRAM: {perf.get('local_continuity', 0):.4e}\n"
    eval_summary_text += f"scTRAM local continuity: {perf.get('local_continuity', 1.0):.4f}\n"
    eval_summary_text += f"scTRAM sequential EMD: {perf.get('EMD', 0):.4e}\n"
    utils.save_text(out_dir, "evaluation_summary.txt", eval_summary_text)

def run_sindy_analysis(x_traj, cluster_representative_genes, t_cont, adata_train, sindy_cfg, out_dir):
    """モジュール単位のSINDy解析 (R2スコアと前方安定性チェックを含む)"""
    import pysindy as ps
    import io as py_io
    import contextlib
    
    poly = ps.PolynomialLibrary(degree=sindy_cfg.get('degree', 2), include_interaction=True)
    threshold = sindy_cfg.get('threshold', 0.01)
    alpha = sindy_cfg.get('alpha', 0.05)
    optimizer_sindy = ps.STLSQ(threshold=threshold, alpha=alpha)
    
    diff_method_name = sindy_cfg.get('differentiation', 'FiniteDifference')
    if diff_method_name == 'SmoothedFiniteDifference':
        diff_method = ps.SmoothedFiniteDifference()
    elif diff_method_name == 'Spline':
        diff_method = ps.Spline()
    else:
        diff_method = ps.FiniteDifference()

    results_text = []
    sindy_metrics = {"models": {}}
    
    for c, top in tqdm(cluster_representative_genes.items(), desc="Running Module SINDy"):
        feat_names = [adata_train.var_names[i] for i in top]
        module_traj = x_traj[top].T
        
        # 特徴量の標準化
        if sindy_cfg.get('feature_standardize', True):
            scaler_feat = StandardScaler()
            module_traj_std = scaler_feat.fit_transform(module_traj)
        else:
            module_traj_std = module_traj
            
        try:
            model = ps.SINDy(optimizer=optimizer_sindy, feature_library=poly, differentiation_method=diff_method)
            model.fit(module_traj_std, t=t_cont, feature_names=feat_names)
            
            # R2 スコア
            r2 = model.score(module_traj_std, t=t_cont)
            
            # テキスト化
            buf = py_io.StringIO()
            with contextlib.redirect_stdout(buf):
                print(f"Cluster {c} Equations (R2={r2:.4f}):")
                model.print()
            eq_text = buf.getvalue()
            results_text.append(eq_text)
            utils.save_text(out_dir, f"sindy_cluster_{c}_equations.txt", eq_text)
            
            # 前方安定性評価
            stability = utils.evaluate_forward_stability(
                model_sindy=model, module_traj_std=module_traj_std, t_eval=t_cont
            )
            
            # メトリクス集計
            coeffs = model.coefficients()
            nonzero = int(np.sum(np.abs(coeffs) > 1e-8))
            max_coeff = float(np.max(np.abs(coeffs))) if coeffs.size > 0 else 0.0
            
            sindy_metrics["models"][c] = {
                "r2": float(r2),
                "nonzero": nonzero,
                "max_coeff": max_coeff,
                **stability
            }
            
        except Exception as e:
            error_msg = f"Cluster {c} SINDy failed: {e}"
            results_text.append(error_msg)
            
    all_eqs = "\n\n".join(results_text)
    utils.save_text(out_dir, "sindy_equations.txt", all_eqs)
    return sindy_metrics
