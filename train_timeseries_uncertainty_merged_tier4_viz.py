#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
neural_ode_ot/train_timeseries_uncertainty_merged.py

統合版スクリプト (Deprecated: 新規実装は `pipeline/` 配下を利用):
 - 複数の過去バージョンから「良いところ取り」をして統合したワークフロー
 - 項目: データ読み込み(またはモック), ロバストAutoencoder, 潜在空間でのOT,
         Neural ODE学習(MC Dropoutでの不確実性), 定量評価(EMD, Smoothness, scTRAM-like continuity),
         教師なしクラスタリング(UMAP), SINDyによる方程式抽出と自動診断/改善候補の提示,
         因果探索(簡易なGranger)のフレームワーク
 - 特にSINDyが "0.000" や低いR^2を示す場合の診断ログと自動的な再試行を実装
 - 日本語コメント／出力あり（研究向け）

出力:
 - 画像・ログを `OUT_DIR` に保存
 - SINDy の診断結果を詳細に出力して、改善案を表示および自動試行します
"""
from datetime import datetime
import os
import sys
import math
import warnings

import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
import scipy
import scipy.sparse
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance, pearsonr
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from target_gene_sets import (
    TARGET_GENE_GROUPS,
    flatten_target_genes,
    genes_in_data,
    iter_target_genes_within_data,
    summary_header_lines,
)
from torchdiffeq import odeint

import ot
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import umap.umap_ as umap
import pysindy as ps

# Optional: statsmodels for Granger (if installed)
try:
    from statsmodels.tsa.stattools import grangercausalitytests
    _HAVE_GRANGER = True
except Exception:
    _HAVE_GRANGER = False

from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# ユーザー設定 (必要に応じて変更)
# ==========================================
GTEX_ALL_H5AD = "./data/gtex.h5ad"
GTEX_BRAIN_H5AD = "./data/gtex_brain.h5ad"

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = f"./results_merged_{timestamp}"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cpu")  # 研究段階ではCPUでも動くが、可能なら 'cuda' に変更
PRINT_VERBOSE = True

def log(msg):
    if PRINT_VERBOSE:
        print(msg)

log(f"結果出力ディレクトリ: {OUT_DIR}")

# ==========================================
# ヘルパー関数
# ==========================================
def to_tensor(X_mat, dtype=torch.float32):
    if scipy.sparse.issparse(X_mat):
        X_mat = X_mat.toarray()
    return torch.tensor(X_mat, dtype=dtype)

def ensure_dense(np_or_scipy_matrix):
    if scipy.sparse.issparse(np_or_scipy_matrix):
        return np_or_scipy_matrix.toarray()
    return np.array(np_or_scipy_matrix)

# ==========================================
# データ読み込みまたはモック生成
# ==========================================
def load_or_make_mock(n_samples=2000, n_genes=200, seed=42):
    np.random.seed(seed)
    if os.path.exists(GTEX_ALL_H5AD) and os.path.exists(GTEX_BRAIN_H5AD):
        log("H5ADファイルを検出。読み込みを開始します...")
        adata_all = ad.read_h5ad(GTEX_ALL_H5AD)
        adata_brain = ad.read_h5ad(GTEX_BRAIN_H5AD)
    else:
        raise FileNotFoundError(
            f"Required H5AD files not found: {GTEX_ALL_H5AD}, {GTEX_BRAIN_H5AD}"
        )
    return adata_all, adata_brain

adata_all, adata_brain = load_or_make_mock()
# テスト区間 (年齢の一部分を隠すシナリオ)
adata_brain = adata_brain[adata_brain.obs.sort_values('age_numerical').index].copy()
test_mask = (adata_brain.obs['age_numerical'] >= 30.0) & (adata_brain.obs['age_numerical'] <= 40.0)
adata_train = adata_brain[~test_mask].copy()
adata_test = adata_brain[test_mask].copy()

# tensors
t_train = torch.tensor(adata_train.obs['age_numerical'].values, dtype=torch.float32)
x_train = to_tensor(adata_train.X)
t_test = torch.tensor(adata_test.obs['age_numerical'].values, dtype=torch.float32)
x_test_true = to_tensor(adata_test.X)

log(f"Train samples: {x_train.shape}, Test samples: {x_test_true.shape}")

# ==========================================
# Autoencoder: Robust (Huber/Correlation options)
# ==========================================
class RobustCellAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + 1, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, hidden_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, input_dim)
        )
    def encode(self, x, t):
        # x: [batch, genes]; t: [batch,1]
        xt = torch.cat([x, t], dim=-1)
        return self.encoder(xt)
    def decode(self, z):
        return self.decoder(z)

class VariationalAutoencoder(nn.Module):
    """
    [Tier 3-3] 変分自己符号化器 (VAE)
    Autoencoder を確率的潜在変数モデルに拡張
    """
    def __init__(self, input_dim, hidden_dim=64, latent_dim=32):
        super().__init__()

        # Encoder: input_dim -> hidden_dim -> (mu, logvar) of latent_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder: latent_dim -> hidden_dim -> input_dim
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

        self.latent_dim = latent_dim

    def encode(self, x):
        """潜在空間に符号化"""
        h = torch.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """再パラメータ化トリック"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z

    def decode(self, z):
        """潜在空間から復号"""
        h = torch.relu(self.fc3(z))
        x_recon = torch.sigmoid(self.fc4(h))
        return x_recon

    def forward(self, x):
        """順方向パス"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar, z

def batch_pearson_loss(pred, target):
    # pred/target: [batch, genes]
    pred_mean = pred.mean(dim=1, keepdim=True)
    target_mean = target.mean(dim=1, keepdim=True)
    pred_c = pred - pred_mean
    target_c = target - target_mean
    cov = (pred_c * target_c).mean(dim=1)
    pred_var = pred_c.var(dim=1) + 1e-8
    target_var = target_c.var(dim=1) + 1e-8
    corr = cov / torch.sqrt(pred_var * target_var)
    return 1.0 - corr.mean()

# ==========================================
# Tier 2-1: 相関構造損失関数
# ==========================================
def correlation_preservation_loss(pred, target, weight=0.05):
    """
    遺伝子間相関を保つ損失関数 (Tier 2-1)

    Args:
        pred: [Ncells, genes] 予測値
        target: [Ncells, genes] ターゲット値
        weight: 損失の重み

    Returns:
        相関保存損失スカラー
    """
    pred_centered = pred - pred.mean(dim=0, keepdim=True)
    target_centered = target - target.mean(dim=0, keepdim=True)

    pred_cov = (pred_centered.T @ pred_centered) / max(pred_centered.shape[0] - 1, 1)
    target_cov = (target_centered.T @ target_centered) / max(target_centered.shape[0] - 1, 1)

    corr_loss = torch.norm(pred_cov - target_cov, p='fro') / (target_cov.shape[0] ** 2 + 1e-8)

    return corr_loss * weight


# ==========================================
# Tier 2-3: NODE 多様性損失関数
# ==========================================
def diversity_loss(pred_z, z0, weight=0.1):
    """
    軌跡の多様性を保つ損失関数 (Tier 2-3)
    初期状態での分散を保つことで、セル間の多様性を維持

    Args:
        pred_z: [T, Ncells, zdim] 予測軌跡
        z0: [Ncells, zdim] 初期状態
        weight: 損失の重み

    Returns:
        多様性損失スカラー
    """
    z0_var = z0.var(dim=0).mean()
    pred_z0_var = pred_z[0].var(dim=0).mean()

    div_loss = F.mse_loss(pred_z0_var, z0_var)

    return div_loss * weight


# ==========================================
# Tier 3-1: MMD/SWD 複合正則化損失
# ==========================================
def mmd_loss(x, y, kernel='rbf', bandwidth=1.0, weight=0.1):
    """
    Maximum Mean Discrepancy (MMD) 損失
    2つの分布の相似性を計測するカーネルベースの指標

    Args:
        x: [N, d] サンプル1
        y: [M, d] サンプル2
        kernel: カーネルタイプ ('rbf' or 'linear')
        bandwidth: RBF カーネルの帯域幅
        weight: 損失の重み

    Returns:
        MMD 損失スカラー
    """
    def rbf_kernel(x, y, bandwidth):
        # RBF kernel: exp(-||x-y||^2 / (2*bandwidth^2))
        dist = torch.cdist(x, y, p=2)
        return torch.exp(-dist ** 2 / (2 * bandwidth ** 2))

    def linear_kernel(x, y):
        return torch.mm(x, y.t())

    # サンプルサイズを統一
    n = min(x.shape[0], y.shape[0])
    x = x[:n]
    y = y[:n]

    if kernel == 'rbf':
        K_xx = rbf_kernel(x, x, bandwidth)
        K_yy = rbf_kernel(y, y, bandwidth)
        K_xy = rbf_kernel(x, y, bandwidth)
    else:  # linear
        K_xx = linear_kernel(x, x)
        K_yy = linear_kernel(y, y)
        K_xy = linear_kernel(x, y)

    # MMD^2 = ||mean(K_xx) - mean(K_yy) - 2*mean(K_xy)||^2
    mmd_xx = K_xx.mean()
    mmd_yy = K_yy.mean()
    mmd_xy = K_xy.mean()

    mmd = mmd_xx + mmd_yy - 2 * mmd_xy

    return torch.clamp(mmd, min=0.0) * weight


def sliced_wasserstein_loss(x, y, n_projections=50, weight=0.1):
    """
    Sliced Wasserstein Distance (SWD) 損失
    ランダム投影を通じた Wasserstein 距離の近似

    Args:
        x: [N, d] サンプル1
        y: [M, d] サンプル2
        n_projections: ランダム投影数
        weight: 損失の重み

    Returns:
        SWD 損失スカラー
    """
    d = x.shape[1]

    # サンプルサイズを統一
    n = min(x.shape[0], y.shape[0])
    x = x[:n]
    y = y[:n]

    # ランダム単位ベクトルで投影
    swd_total = 0.0
    for _ in range(n_projections):
        # ランダムな方向ベクトルを生成
        theta = torch.randn(d, device=x.device)
        theta = theta / (torch.norm(theta) + 1e-8)

        # 1次元に投影
        x_proj = torch.mm(x, theta.unsqueeze(1)).squeeze(1)
        y_proj = torch.mm(y, theta.unsqueeze(1)).squeeze(1)

        # ソート
        x_proj_sorted = torch.sort(x_proj)[0]
        y_proj_sorted = torch.sort(y_proj)[0]

        # L2 ノルムで差分を計算
        swd_total += torch.norm(x_proj_sorted - y_proj_sorted, p=2)

    swd = swd_total / n_projections

    return swd * weight


def combined_distribution_matching_loss(x, y, use_mmd=True, use_swd=True,
                                       mmd_weight=0.05, swd_weight=0.05,
                                       bandwidth=1.0, n_projections=50):
    """
    [Tier 3-1] MMD と SWD を組み合わせた複合正則化損失
    潜在空間の分布をターゲット分布に合わせる

    Args:
        x: [N, d] 予測潜在表現
        y: [M, d] ターゲット潜在表現
        use_mmd: MMD を使用するか
        use_swd: SWD を使用するか
        mmd_weight: MMD の重み
        swd_weight: SWD の重み
        bandwidth: RBF カーネルの帯域幅
        n_projections: SWD のプロジェクション数

    Returns:
        複合損失スカラー
    """
    loss = 0.0

    if use_mmd:
        loss += mmd_loss(x, y, kernel='rbf', bandwidth=bandwidth, weight=mmd_weight)

    if use_swd:
        loss += sliced_wasserstein_loss(x, y, n_projections=n_projections, weight=swd_weight)

    return loss


# training autoencoder [Tier 2-1 改良版]
def train_autoencoder(x_train, t_train, hidden_dim=64, epochs=50, lr=1e-3,
                      use_corr_loss=False, corr_loss_weight=0.1, use_covariance_loss=True, cov_loss_weight=0.05,
                      use_distribution_matching=False, mmd_weight=0.05, swd_weight=0.05):
    """
    [Tier 3-1 改良版] Autoencoder 学習
    - 基本損失: Smooth L1
    - Tier 2-1: 共分散損失で遺伝子間相関を保護
    - Tier 3-1: MMD/SWD 複合正則化で潜在分布をマッチング
    """
    model = RobustCellAutoencoder(input_dim=x_train.shape[1], hidden_dim=hidden_dim).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=lr)
    x_batch = x_train.unsqueeze(0).to(DEVICE)  # shape [1, Ncells, genes]
    t_batch = t_train.unsqueeze(0).unsqueeze(-1).to(DEVICE)  # [1, Ncells, 1]
    model.train()

    if use_distribution_matching:
        log("[Tier 3-1] Autoencoder training with MMD/SWD distribution matching...")
    elif use_covariance_loss:
        log("[Tier 2-1] Autoencoder training with covariance preservation...")
    else:
        log("Autoencoder training...")

    for epoch in tqdm(range(epochs), desc="Autoencoder Training [Tier 3-1]" if use_distribution_matching else "Autoencoder Training [Tier 2-1]"):
        opt.zero_grad()
        z = model.encode(x_batch, t_batch)
        pred = model.decode(z)

        # 基本損失
        loss_h = F.smooth_l1_loss(pred, x_batch)
        loss_total = loss_h

        # [Tier 2-1] 共分散損失を追加 (遺伝子間相関を保つ)
        if use_covariance_loss and not use_distribution_matching:
            pred_sq = pred.squeeze(0)  # [Ncells, genes]
            x_batch_sq = x_batch.squeeze(0)
            loss_cov = correlation_preservation_loss(pred_sq, x_batch_sq, weight=cov_loss_weight)
            loss_total = loss_total + loss_cov

        # [Tier 3-1] MMD/SWD 複合正則化を追加
        if use_distribution_matching:
            # 潜在空間で分布マッチング
            z = model.encode(x_batch, t_batch).squeeze(0)  # [Ncells, zdim]
            # ターゲット: 原点中心の単位ガウス分布
            z_target = torch.randn_like(z)
            loss_dist = combined_distribution_matching_loss(
                z, z_target,
                use_mmd=True, use_swd=True,
                mmd_weight=mmd_weight, swd_weight=swd_weight
            )
            loss_total = loss_total + loss_dist

        # オプション: 既存の相関損失
        if use_corr_loss and not use_distribution_matching:
            loss_corr = batch_pearson_loss(pred.squeeze(0), x_batch.squeeze(0))
            loss_total = loss_total + corr_loss_weight * loss_corr

        loss_total.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        z_train = model.encode(x_batch, t_batch).squeeze(0).cpu()

    if use_distribution_matching:
        log("[Tier 3-1] Autoencoder training completed with distribution matching")
    else:
        log("[Tier 2-1] Autoencoder training completed")
    return model, z_train

# [Tier 3-1] MMD/SWD 複合正則化を有効化
model_hybrid, z_train_tensor = train_autoencoder(x_train, t_train, hidden_dim=64, epochs=50,
                                                 use_corr_loss=False, use_covariance_loss=True, cov_loss_weight=0.05,
                                                 use_distribution_matching=True, mmd_weight=0.05, swd_weight=0.05)

# [Tier 3-3] VAE 学習 (オプション)
def train_vae_tier3(x_train, t_train, latent_dim=32, epochs=50, lr=1e-3, beta=1.0):
    """
    [Tier 3-3] VAE 学習
    - Reconstruction loss: L2
    - KL divergence: 潜在分布を標準ガウスに規則化
    """
    model = VariationalAutoencoder(input_dim=x_train.shape[1], latent_dim=latent_dim).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=lr)
    x_batch = x_train.unsqueeze(0).to(DEVICE)  # [1, Ncells, genes]
    model.train()

    log("[Tier 3-3] VAE training with KL regularization...")

    for epoch in tqdm(range(epochs), desc="VAE Training [Tier 3-3]"):
        opt.zero_grad()
        x_recon, mu, logvar, z = model(x_batch.squeeze(0))

        # Reconstruction loss
        loss_recon = F.mse_loss(x_recon, x_batch.squeeze(0))

        # KL divergence
        loss_kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

        # Combined loss
        loss = loss_recon + beta * loss_kl / x_train.shape[0]

        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        _, _, _, z_train = model(x_batch.squeeze(0))
        z_train = z_train.cpu()

    log("[Tier 3-3] VAE training completed")
    return model, z_train

# [Tier 3-3] VAE モデルの使用 (Tier 2 Autoencoder と並行して実行可能)
# model_vae, z_train_vae = train_vae_tier3(x_train, t_train, latent_dim=32, epochs=50, beta=0.01)

# ==========================================
# 最適輸送(OT)による潜在空間軌道の構築
# ==========================================
def build_ot_trajectory(Z, t, num_bins=5, reg=0.1):
    # Z: [Ncells, zdim] numpy or tensor
    Z_np = Z.detach().cpu().numpy() if isinstance(Z, torch.Tensor) else np.array(Z)
    age_bins = np.digitize(t.numpy(), bins=np.histogram_bin_edges(t.numpy(), bins=num_bins))
    unique_bins = np.unique(age_bins)
    Z_binned = [Z_np[age_bins == b] for b in unique_bins]
    t_binned = [t.numpy()[age_bins == b].mean() for b in unique_bins]
    ot_trajs = []
    current_Z = Z_binned[0]
    ot_trajs.append(current_Z)
    for i in range(len(unique_bins)-1):
        Z1, Z2 = current_Z, Z_binned[i+1]
        if len(Z1) == 0 or len(Z2) == 0:
            ot_trajs.append(current_Z)
            continue
        a, b = np.ones(len(Z1))/len(Z1), np.ones(len(Z2))/len(Z2)
        M = cdist(Z1, Z2, metric='sqeuclidean')
        if M.max() > 0:
            M = M / M.max()
        P = ot.sinkhorn(a, b, M, reg)
        Z1_mapped = (P / a[:, None]) @ Z2
        ot_trajs.append(Z1_mapped)
        current_Z = Z1_mapped
    ot_trajs = np.array(ot_trajs, dtype=np.float32)  # [time_bins, cells, zdim]
    t_binned = np.array(t_binned, dtype=np.float32)
    return torch.tensor(ot_trajs), torch.tensor(t_binned)


# ==========================================
# Tier 2-2: 高解像度・安定化OT軌跡
# ==========================================
def build_ot_trajectory_tier2(Z, t, num_bins=30, reg_start=0.1, reg_end=0.01,
                              normalize_cells=True, smooth=True):
    """
    [Tier 2-2] 改良版OT軌跡計算

    改善点:
    1. 高解像度化: num_bins = 5 → 30-50
    2. セル数正規化: 各ビン間でセル数を統一
    3. 適応的正則化: Sinkhorn eps を段階的に調整
    4. 平滑化: Savitzky-Golay フィルタ適用

    Args:
        Z: [Ncells, zdim] 潜在空間座標
        t: [Ncells] 時間値
        num_bins: 時間ビン数 (デフォルト30)
        reg_start: 初期Sinkhorn正則化 (大きい=安定的)
        reg_end: 最終Sinkhorn正則化 (小さい=正確)
        normalize_cells: セル数正規化フラグ
        smooth: Savitzky-Golay 平滑化フラグ

    Returns:
        ot_trajs_torch: [time_bins, cells_per_bin, zdim] テンソル
        t_binned: [time_bins] 各ビンの時間値
    """
    log(f"[Tier 2-2] Building high-resolution OT trajectory (num_bins={num_bins})...")

    Z_np = Z.detach().cpu().numpy() if isinstance(Z, torch.Tensor) else np.array(Z)
    t_np = t.numpy() if isinstance(t, torch.Tensor) else np.array(t)

    # ビニング
    age_bins = np.digitize(t_np, bins=np.histogram_bin_edges(t_np, bins=num_bins))
    unique_bins = np.unique(age_bins)
    Z_binned = [Z_np[age_bins == b] for b in unique_bins]
    t_binned = [t_np[age_bins == b].mean() for b in unique_bins]

    # [Tier 2-2] セル数正規化
    if normalize_cells:
        min_cells = min([len(zb) for zb in Z_binned])
        min_cells = max(min_cells, 5)  # 最小5セル
        Z_binned_norm = []
        for zb in Z_binned:
            if len(zb) > min_cells:
                idx = np.random.choice(len(zb), min_cells, replace=False)
                Z_binned_norm.append(zb[idx])
            else:
                Z_binned_norm.append(zb)
        Z_binned = Z_binned_norm
        log(f"[Tier 2-2] Cell normalization: min_cells={min_cells}")

    # OT計算 (適応的正則化)
    ot_trajs = []
    current_Z = Z_binned[0]
    ot_trajs.append(current_Z)

    for i in range(len(unique_bins) - 1):
        Z1, Z2 = current_Z, Z_binned[i + 1]

        if len(Z1) == 0 or len(Z2) == 0:
            ot_trajs.append(current_Z)
            continue

        # [Tier 2-2] 適応的正則化: 段階的に減少
        progress = i / max(len(unique_bins) - 2, 1)
        reg = reg_start + (reg_end - reg_start) * progress

        a = np.ones(len(Z1)) / len(Z1)
        b = np.ones(len(Z2)) / len(Z2)

        M = cdist(Z1, Z2, metric='sqeuclidean')
        if M.max() > 0:
            M = M / M.max()

        P = ot.sinkhorn(a, b, M, reg)
        Z1_mapped = (P / (a[:, None] + 1e-10)) @ Z2

        ot_trajs.append(Z1_mapped)
        current_Z = Z1_mapped

    ot_trajs = np.array(ot_trajs, dtype=np.float32)  # [time_bins, cells, zdim]
    t_binned = np.array(t_binned, dtype=np.float32)

    # [Tier 2-2] Savitzky-Golay 平滑化
    if smooth and ot_trajs.shape[0] > 5:
        from scipy.signal import savgol_filter
        window_length = min(5, ot_trajs.shape[0] if ot_trajs.shape[0] % 2 == 1 else ot_trajs.shape[0] - 1)
        if window_length >= 3:
            for i in range(ot_trajs.shape[1]):  # 各セル
                for j in range(ot_trajs.shape[2]):  # 各次元
                    ot_trajs[:, i, j] = savgol_filter(ot_trajs[:, i, j], window_length, 2)
        log(f"[Tier 2-2] Applied Savitzky-Golay smoothing (window={window_length})")

    log(f"[Tier 2-2] High-resolution OT trajectory complete: shape={ot_trajs.shape}")

    return torch.tensor(ot_trajs), torch.tensor(t_binned)


# [Tier 2-2] 高解像度OT軌跡を使用
ot_trajectories_z, t_tensor = build_ot_trajectory_tier2(z_train_tensor, t_train, num_bins=30,
                                                        reg_start=0.1, reg_end=0.01,
                                                        normalize_cells=True, smooth=True)
z0 = ot_trajectories_z[0]

# ==========================================
# Neural ODE: 学習・予測・不確実性評価 (MC Dropout)
# ==========================================
class VectorFieldNet(nn.Module):
    def __init__(self, dim, dropout_p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 64),
            nn.Tanh(),
            nn.Dropout(p=dropout_p),
            nn.Linear(64, dim)
        )
    def forward(self, t, z):
        # odeint expects signature (t, z)
        return self.net(z)

def train_node(node_vf, z0, t_obs, ot_trajs, epochs=150, lr=1e-3,
               use_diversity_loss=False, diversity_weight=0.1):
    """
    [Tier 2-3 改良版] NODE 学習
    - 基本損失: Smooth L1
    - Tier 2-3: 多様性損失を追加（セル間異質性を保持）
    """
    node_vf = node_vf.to(DEVICE)
    opt = optim.Adam(node_vf.parameters(), lr=lr)
    node_vf.train()

    desc_prefix = "NODE Training [Tier 2-3]" if use_diversity_loss else "NODE Training"

    for _ in tqdm(range(epochs), desc=desc_prefix):
        opt.zero_grad()
        pred_z = odeint(node_vf, z0.to(DEVICE), t_obs.to(DEVICE), method='rk4')

        # 基本損失
        loss = F.smooth_l1_loss(pred_z, ot_trajs.to(DEVICE))

        # [Tier 2-3] 多様性損失を追加
        if use_diversity_loss:
            loss_div = diversity_loss(pred_z, z0.to(DEVICE), weight=diversity_weight)
            loss = loss + loss_div

        loss.backward()
        opt.step()

    return node_vf

node_vf = VectorFieldNet(dim=z_train_tensor.shape[1], dropout_p=0.1)
# [Tier 2-3] NODE に多様性損失を追加
node_vf = train_node(node_vf, z0, t_tensor, ot_trajectories_z, epochs=150,
                     use_diversity_loss=True, diversity_weight=0.1)

log("[Tier 2-3] NODE training completed with diversity preservation")
log("[Tier 2 実装完了] Tier 2-1, 2-2, 2-3 すべてが適用されました")

def sample_node_predictions(node_vf, z0, t_continuous, n_samples=30):
    node_vf.train()  # enable dropout during prediction (MC Dropout)
    preds = []
    with torch.no_grad():
        for _ in range(n_samples):
            z0_sampled = z0 + z0.std(dim=0) * 0.1 * torch.randn_like(z0)
            pred_z = odeint(node_vf, z0_sampled.to(DEVICE), t_continuous.to(DEVICE), method='rk4')
            preds.append(pred_z.cpu().unsqueeze(0))
    preds_tensor = torch.cat(preds, dim=0)  # [n_samples, time_steps, cells, zdim]
    return preds_tensor

t_continuous = torch.linspace(t_tensor.min().item(), t_tensor.max().item(), steps=50)
pred_z_samples = sample_node_predictions(node_vf, z0, t_continuous, n_samples=30)

# decode predictions -> expression space
with torch.no_grad():
    # pred_z_samples: [n_samples, T, cells, zdim] ; decoder expects [n_samples*T*cells, zdim] if batched
    n_samples, T, Ncells, zdim = pred_z_samples.shape
    # decode per-sample/time/cell
    pred_x_samples = []
    for s in range(n_samples):
        z_s = pred_z_samples[s]  # [T, cells, zdim]
        # decode each timepoint and take per-cell expression
        decoded = model_hybrid.decode(z_s)  # [T, cells, genes]
        pred_x_samples.append(decoded.unsqueeze(0))
    pred_x_samples = torch.cat(pred_x_samples, dim=0)  # [n_samples, T, cells, genes]

# aggregated summaries
mean_pred_x = pred_x_samples.mean(dim=(0, 2)).numpy()  # [T, genes]
std_pred_x = pred_x_samples.std(dim=(0, 2)).numpy()    # [T, genes]
pred_x_node = pred_x_samples.mean(dim=0).numpy()       # [T, cells, genes]

# ==========================================
# 定量評価: EMD, Smoothness, Manifold Continuity
# ==========================================
def evaluate_wasserstein(pred_x_traj, target_x_dist):
    pred_midpoint = pred_x_traj[len(pred_x_traj)//2]
    # flatten both distributions (caveat: high-dim flattened EMD is rough)
    return wasserstein_distance(pred_midpoint.flatten(), target_x_dist.numpy().flatten())

def evaluate_smoothness(traj):
    # traj: [T, cells, genes] or [T, genes]
    if traj.ndim == 3:
        traj_mean = traj.mean(axis=1)
    else:
        traj_mean = traj
    d2x = np.diff(traj_mean, n=2, axis=0)
    return np.linalg.norm(d2x)

def evaluate_manifold_continuity(traj):
    # measured as mean variance across genes over time
    return np.var(traj.mean(axis=1), axis=0).mean()

# ==========================================
# Tier 1 改善: 低分散フィルタ, クラスタ自動決定, UMAP最適化
# ==========================================

def filter_low_variance_genes(features, gene_names, variance_threshold=0.1, max_genes=None, out_dir=OUT_DIR):
    """
    低分散遺伝子をフィルタリングしてノイズを減らす

    Args:
        features: [n_genes, n_features] の numpy 配列
        gene_names: 遺伝子名のリスト (長さ n_genes)
        variance_threshold: 相対分散閾値 (0.0-1.0, デフォルト 0.1)
                           全遺伝子の分散の mean を基準に除外
        max_genes: 最大選択遺伝子数 (None なら制限なし)
        out_dir: 診断情報を保存するディレクトリ

    Returns:
        filtered_features: [n_selected, n_features]
        selected_indices: 選択された遺伝子のインデックス
        diagnostics: 診断情報の辞書
    """
    n_genes, n_features = features.shape
    feature_stds = np.std(features, axis=1)
    mean_std = np.mean(feature_stds)

    # 分散に基づくフィルタ
    threshold = variance_threshold * mean_std if mean_std > 0 else 0
    valid_mask = feature_stds >= threshold
    selected_indices = np.where(valid_mask)[0]

    # max_genes による制限
    if max_genes is not None and len(selected_indices) > max_genes:
        top_indices = np.argsort(feature_stds[selected_indices])[::-1][:max_genes]
        selected_indices = selected_indices[top_indices]
        selected_indices.sort()

    filtered_features = features[selected_indices]

    diagnostics = {
        'n_original': n_genes,
        'n_filtered': len(selected_indices),
        'threshold': float(threshold),
        'mean_std': float(mean_std),
        'n_removed': n_genes - len(selected_indices),
        'removal_rate': (n_genes - len(selected_indices)) / n_genes if n_genes > 0 else 0.0,
    }

    log(f"[Tier 1-2] Low-variance filter: {n_genes} -> {len(selected_indices)} genes "
        f"(removed {diagnostics['n_removed']}, {100*diagnostics['removal_rate']:.1f}%)")

    return filtered_features, selected_indices, diagnostics


def estimate_optimal_n_clusters(features, max_clusters=15, method='silhouette'):
    """
    複数手法で最適なクラスタ数を推定

    Args:
        features: [n_samples, n_features] の numpy 配列
        max_clusters: 試す最大クラスタ数
        method: 'silhouette', 'elbow', 'davies_bouldin', 'all' のいずれか

    Returns:
        optimal_n_clusters: 推奨されるクラスタ数
        scores_dict: 各手法のスコア辞書
    """
    from sklearn.metrics import silhouette_score, davies_bouldin_score

    n_samples = features.shape[0]
    max_clusters = min(max_clusters, max(2, n_samples // 5))

    scores_silhouette = []
    scores_davies_bouldin = []
    inertias = []

    log(f"[Tier 1-3] Estimating optimal n_clusters (max={max_clusters})...")

    for n_clusters in tqdm(range(2, max_clusters + 1), desc="Cluster estimation"):
        kmeans_temp = KMeans(n_clusters=n_clusters, random_state=42, n_init=3)
        labels_temp = kmeans_temp.fit_predict(features)

        # Silhouette score (高いほど良い)
        if n_clusters < n_samples:
            sil_score = silhouette_score(features, labels_temp)
            scores_silhouette.append(sil_score)
        else:
            scores_silhouette.append(-1.0)

        # Davies-Bouldin Index (低いほど良い)
        db_score = davies_bouldin_score(features, labels_temp)
        scores_davies_bouldin.append(db_score)

        # Elbow (inertia の変化)
        inertias.append(kmeans_temp.inertia_)

    # 最適値を決定
    best_sil_idx = np.argmax(scores_silhouette)
    best_db_idx = np.argmin(scores_davies_bouldin)

    # Silhouette と Davies-Bouldin の投票
    if best_sil_idx == best_db_idx:
        best_idx = best_sil_idx
    else:
        # 両方のスコアを正規化して平均
        sil_norm = (np.array(scores_silhouette) - min(scores_silhouette)) / (max(scores_silhouette) - min(scores_silhouette) + 1e-8)
        db_norm = (np.array(scores_davies_bouldin) - min(scores_davies_bouldin)) / (max(scores_davies_bouldin) - min(scores_davies_bouldin) + 1e-8)
        combined = sil_norm - db_norm  # Silhouette は高い方が良い、DB は低い方が良い
        best_idx = np.argmax(combined)

    optimal_n_clusters = best_idx + 2

    scores_dict = {
        'silhouette': [float(s) for s in scores_silhouette],
        'davies_bouldin': [float(s) for s in scores_davies_bouldin],
        'optimal_n_clusters': int(optimal_n_clusters)
    }

    log(f"[Tier 1-3] Optimal n_clusters: {optimal_n_clusters} "
        f"(silhouette={scores_silhouette[best_idx]:.4f}, "
        f"davies_bouldin={scores_davies_bouldin[best_idx]:.4f})")

    return optimal_n_clusters, scores_dict


def optimize_umap_parameters(features, param_grid=None, n_trials=None):
    """
    グリッドサーチで最適な UMAP パラメータを見つける

    Args:
        features: [n_samples, n_features] の numpy 配列
        param_grid: パラメータグリッド
        n_trials: グリッドサーチ試行数制限

    Returns:
        best_params: 最適なパラメータ辞書
        best_embedding: 最適パラメータでの embedding
    """
    from sklearn.metrics import silhouette_score

    if param_grid is None:
        param_grid = {
            'n_neighbors': [5, 10, 15, 20],
            'min_dist': [0.01, 0.05, 0.1, 0.3],
            'metric': ['euclidean']
        }

    # グリッド展開
    param_combinations = []
    for nn in param_grid.get('n_neighbors', [15]):
        for md in param_grid.get('min_dist', [0.1]):
            for m in param_grid.get('metric', ['euclidean']):
                param_combinations.append({
                    'n_neighbors': nn,
                    'min_dist': md,
                    'metric': m
                })

    if n_trials is not None and len(param_combinations) > n_trials:
        import random
        random.seed(42)
        param_combinations = random.sample(param_combinations, n_trials)

    best_score = -np.inf
    best_params = param_combinations[0]
    best_embedding = None

    log(f"[Tier 1-1] Optimizing UMAP parameters ({len(param_combinations)} combinations)...")

    for params in tqdm(param_combinations, desc="UMAP optimization"):
        try:
            reducer = umap.UMAP(
                n_neighbors=params['n_neighbors'],
                min_dist=params['min_dist'],
                metric=params['metric'],
                random_state=42
            )
            embedding = reducer.fit_transform(features)

            # UMAP embedding の cohesion をスコアリング
            kmeans_temp = KMeans(n_clusters=min(8, max(2, features.shape[0] // 50)), random_state=42, n_init=3)
            labels_temp = kmeans_temp.fit_predict(embedding)
            score = silhouette_score(embedding, labels_temp)

            if score > best_score:
                best_score = score
                best_params = params.copy()
                best_embedding = embedding

        except Exception as e:
            log(f"Warning: UMAP optimization failed for params {params}: {e}")

    log(f"[Tier 1-1] Best UMAP params: n_neighbors={best_params['n_neighbors']}, "
        f"min_dist={best_params['min_dist']}, metric={best_params['metric']} "
        f"(silhouette={best_score:.4f})")

    return best_params, best_embedding

w_dist_node = evaluate_wasserstein(pred_x_node, x_test_true)
smoothness_node = evaluate_smoothness(pred_x_node)
continuity_node = evaluate_manifold_continuity(pred_x_node)

log("\n=== 生成モデルの定量的評価 ===")
log(f"EMD (Neural ODE vs Test dist): {w_dist_node:.6f}")
log(f"Smoothness (norm of 2nd diff): {smoothness_node:.6f}")
log(f"Manifold Continuity (trajectory variance): {continuity_node:.6e}")

# ==========================================
# 教師なしクラスタリング(UMAP)とプロット保存
# ==========================================
def plot_umap_gene_trajectories(pred_x_node, adata_train, out_dir=OUT_DIR):
    """
    改良版 UMAP 可視化: Tier 1 の 3 つの改善を適用
    1. 低分散遺伝子のフィルタリング (Tier 1-2)
    2. 最適なクラスタ数の自動決定 (Tier 1-3)
    3. UMAP パラメータの最適化 (Tier 1-1)
    """
    # gene_trajectories: mean over cells -> [T, genes] -> transpose to [genes, T]
    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]

    # 標準化
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)

    log("\n=== UMAP 可視化の改良版 (Tier 1 適用) ===")

    # [Tier 1-2] 低分散遺伝子をフィルタリング
    gene_norm_filtered, selected_gene_indices, var_diag = filter_low_variance_genes(
        gene_norm,
        adata_train.var_names.tolist(),
        variance_threshold=0.1,
        max_genes=None,
        out_dir=out_dir
    )

    log(f"Original genes: {gene_norm.shape[0]}, Filtered genes: {gene_norm_filtered.shape[0]}")

    # [Tier 1-3] 最適なクラスタ数を推定
    optimal_n_clusters, cluster_scores = estimate_optimal_n_clusters(
        gene_norm_filtered,
        max_clusters=15,
        method='silhouette'
    )

    # KMeans でクラスタ割り当て (フィルタ済みデータで実行)
    kmeans = KMeans(n_clusters=optimal_n_clusters, random_state=42, n_init=5)
    cluster_labels_filtered = kmeans.fit_predict(gene_norm_filtered)

    # [Tier 1-1] UMAP パラメータの最適化
    best_umap_params, best_embedding = optimize_umap_parameters(
        gene_norm_filtered,
        param_grid={
            'n_neighbors': [5, 10, 15, 20],
            'min_dist': [0.01, 0.05, 0.1, 0.3],
            'metric': ['euclidean']
        },
        n_trials=None
    )

    # 元の遺伝子インデックスにマッピング（全遺伝子に対してクラスタ割り当てを再構成）
    cluster_labels_full = np.zeros(gene_norm.shape[0], dtype=int)
    cluster_labels_full[selected_gene_indices] = cluster_labels_filtered

    # プロット
    fig, ax = plt.subplots(figsize=(10, 8))

    # フィルタ済みデータのみを表示
    sc = ax.scatter(
        best_embedding[:, 0],
        best_embedding[:, 1],
        c=cluster_labels_filtered,
        cmap='tab10',
        s=20,
        alpha=0.7,
        edgecolors='gray',
        linewidth=0.5
    )

    # 既知マーカー遺伝子を注釈
    marker_groups = genes_in_data(adata_train.var_names)
    marker_idx_full = [
        i for i, g in enumerate(adata_train.var_names)
        if any(g in genes for genes in marker_groups.values())
    ]

    # フィルタ済みインデックス内での位置を検出
    for idx_full in marker_idx_full:
        if idx_full in selected_gene_indices:
            idx_filtered = np.where(selected_gene_indices == idx_full)[0][0]
            ax.scatter(
                best_embedding[idx_filtered, 0],
                best_embedding[idx_filtered, 1],
                color='red',
                s=150,
                edgecolors='black',
                linewidth=1.5,
                zorder=5,
                marker='*'
            )
            ax.annotate(
                str(adata_train.var_names[idx_full]),
                (best_embedding[idx_filtered, 0], best_embedding[idx_filtered, 1]),
                textcoords='offset points',
                xytext=(5, 5),
                fontsize=9,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5)
            )

    ax.set_title(f"UMAP of Gene Trajectories (Tier 1 Optimized)\n"
                 f"n_clusters={optimal_n_clusters}, "
                 f"UMAP(n_neighbors={best_umap_params['n_neighbors']}, min_dist={best_umap_params['min_dist']})",
                 fontsize=12, fontweight='bold')
    ax.set_xlabel("UMAP 1", fontsize=11)
    ax.set_ylabel("UMAP 2", fontsize=11)

    cbar = plt.colorbar(sc, ax=ax, label="Gene Cluster")

    p = os.path.join(out_dir, "umap_gene_clusters_tier1.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    log(f"Saved improved UMAP: {p}")

    # 全遺伝子のクラスタラベルを返す（元のインデックスに対応）
    return cluster_labels_full

cluster_labels = plot_umap_gene_trajectories(pred_x_node, adata_train)

def plot_umap_gene_trajectories_tier3_stratified(pred_x_node, adata_train, out_dir=OUT_DIR):
    """
    [Tier 3-2] 分散別 UMAP グループ化
    遺伝子を分散レベル（高分散、中分散、低分散）で分類し、
    各グループに対して異なる UMAP パラメータを適用

    Args:
        pred_x_node: [T, Ncells, genes] 予測軌跡
        adata_train: 学習データ
        out_dir: 出力ディレクトリ
    """
    # gene_trajectories をセル平均で計算
    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]
    gene_vars = np.var(gene_trajs, axis=1)   # [genes]

    # 分散を 3 グループに分類
    var_33_percentile = np.percentile(gene_vars, 33.3)
    var_66_percentile = np.percentile(gene_vars, 66.6)

    high_var_idx = gene_vars >= var_66_percentile      # 上位 33%
    mid_var_idx = (gene_vars >= var_33_percentile) & (gene_vars < var_66_percentile)  # 中位 33%
    low_var_idx = gene_vars < var_33_percentile        # 下位 33%

    # 標準化
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)

    # 3 グループの UMAP を別々に生成
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    groups = [
        ('High Variance (Top 33%)', high_var_idx, axes[0]),
        ('Mid Variance (Middle 33%)', mid_var_idx, axes[1]),
        ('Low Variance (Bottom 33%)', low_var_idx, axes[2])
    ]

    for group_name, idx_mask, ax in groups:
        if idx_mask.sum() == 0:
            ax.text(0.5, 0.5, f'No genes in {group_name}', ha='center', va='center')
            ax.set_title(group_name)
            continue

        group_data = gene_norm[idx_mask]
        group_var_names = adata_train.var_names[idx_mask]

        # 各グループに異なるパラメータを適用
        if idx_mask.sum() < 5:
            # グループが小さい場合は簡単なパラメータ
            reducer = umap.UMAP(n_neighbors=min(3, idx_mask.sum()-1), min_dist=0.1, random_state=42)
        elif idx_mask.sum() < 20:
            # 中程度のグループ
            reducer = umap.UMAP(n_neighbors=5, min_dist=0.05, random_state=42)
        else:
            # 大きなグループ（高分散遺伝子）
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.01, random_state=42)

        embedding = reducer.fit_transform(group_data)

        # クラスタリング（各グループ内）
        n_clusters = max(2, min(5, idx_mask.sum() // 5))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5)
        cluster_labels = kmeans.fit_predict(group_data)

        # プロット
        sc_plot = ax.scatter(
            embedding[:, 0], embedding[:, 1],
            c=cluster_labels, cmap='tab10', s=30, alpha=0.7,
            edgecolors='gray', linewidth=0.5
        )

        # マーカー遺伝子を注釈
        marker_groups = genes_in_data(adata_train.var_names)
        for i, g in enumerate(group_var_names):
            if any(g in genes for genes in marker_groups.values()):
                ax.scatter(embedding[i, 0], embedding[i, 1],
                          color='red', s=150, edgecolors='black', linewidth=1.5,
                          zorder=5, marker='*')
                ax.annotate(str(g), (embedding[i, 0], embedding[i, 1]),
                           textcoords='offset points', xytext=(5, 5),
                           fontsize=8, fontweight='bold',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))

        ax.set_title(f"{group_name}\n({idx_mask.sum()} genes)", fontsize=11, fontweight='bold')
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        plt.colorbar(sc_plot, ax=ax, label="Cluster")

    plt.tight_layout()
    p = os.path.join(out_dir, "umap_gene_clusters_tier3_stratified.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    log(f"[Tier 3-2] Saved stratified UMAP: {p}")


def plot_pca_trajectory_with_arrows(pred_x_node, adata_train, out_dir=OUT_DIR):
    """
    [Tier 4-1] PCA + trajectory with arrows visualization
    シンプルで直感的な軌跡表現：時間軸に沿った矢印で流れを表現

    Args:
        pred_x_node: [T, Ncells, genes] 予測軌跡
        adata_train: 学習データ
        out_dir: 出力ディレクトリ
    """
    from sklearn.decomposition import PCA

    # 遺伝子軌跡の計算
    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)

    # PCA で2次元に縮約
    pca = PCA(n_components=2)
    pca_embedding = pca.fit_transform(gene_norm)

    fig, ax = plt.subplots(figsize=(10, 8))

    # 時間でカラーリング
    scatter = ax.scatter(pca_embedding[:, 0], pca_embedding[:, 1],
                        c=range(len(pca_embedding)), cmap='viridis', s=50,
                        edgecolors='black', linewidth=0.5, zorder=3)

    # 軌跡を矢印で表現
    for i in range(len(pca_embedding)-1):
        dx = pca_embedding[i+1, 0] - pca_embedding[i, 0]
        dy = pca_embedding[i+1, 1] - pca_embedding[i, 1]
        ax.arrow(pca_embedding[i, 0], pca_embedding[i, 1],
                dx, dy, head_width=0.2, head_length=0.15,
                fc='black', ec='black', alpha=0.3, zorder=2)

    ax.set_title(f'PCA Trajectory with Arrows\nExplained Variance: {pca.explained_variance_ratio_.sum():.3f}',
                fontsize=12, fontweight='bold')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    cbar = plt.colorbar(scatter, ax=ax, label='Timepoint')
    ax.grid(True, alpha=0.3)

    p = os.path.join(out_dir, "pca_trajectory_with_arrows.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    log(f"[Tier 4-1] Saved PCA trajectory: {p}")


def plot_umap_trajectory_with_arrows(pred_x_node, adata_train, out_dir=OUT_DIR):
    """
    [Tier 4-1b] UMAP + trajectory with arrows visualization
    軌跡付きUMAP：UMAPで縮約した空間での軌跡を矢印で表現

    Args:
        pred_x_node: [T, Ncells, genes] 予測軌跡
        adata_train: 学習データ
        out_dir: 出力ディレクトリ
    """
    # 遺伝子軌跡の計算
    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)

    # UMAP で2次元に縮約
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='euclidean', random_state=42)
    umap_embedding = reducer.fit_transform(gene_norm)

    fig, ax = plt.subplots(figsize=(10, 8))

    # 時間でカラーリング
    scatter = ax.scatter(umap_embedding[:, 0], umap_embedding[:, 1],
                        c=range(len(umap_embedding)), cmap='viridis', s=50,
                        edgecolors='black', linewidth=0.5, zorder=3)

    # 軌跡を矢印で表現
    for i in range(len(umap_embedding)-1):
        dx = umap_embedding[i+1, 0] - umap_embedding[i, 0]
        dy = umap_embedding[i+1, 1] - umap_embedding[i, 1]
        ax.arrow(umap_embedding[i, 0], umap_embedding[i, 1],
                dx, dy, head_width=0.2, head_length=0.15,
                fc='black', ec='black', alpha=0.3, zorder=2)

    ax.set_title(f'UMAP Trajectory with Arrows',
                fontsize=12, fontweight='bold')
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    cbar = plt.colorbar(scatter, ax=ax, label='Timepoint')
    ax.grid(True, alpha=0.3)

    p = os.path.join(out_dir, "umap_trajectory_with_arrows.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    log(f"[Tier 4-1b] Saved UMAP trajectory: {p}")


def plot_kinematic_ablation_umap(pred_x_node, adata_train, out_dir=OUT_DIR):
    """
    [Tier 4-KA] Kinematic ablation study
    位置のみ / 位置+速度 / 位置+速度+加速度 を個別の画像として保存する

    Outputs:
      - kinematic_umap_pos.png
      - kinematic_umap_pos_vel.png
      - kinematic_umap_full.png
      - kinematic_umap_ablation_summary.csv

    Args:
        pred_x_node: [T, Ncells, genes] 予測軌跡
        adata_train: 学習データ
        out_dir: 出力ディレクトリ
    """
    from sklearn.metrics import silhouette_score

    pred_x_mean = pred_x_node.mean(axis=1)  # [T, genes]
    x_traj = pred_x_mean.T                  # [genes, T]
    v_traj = np.gradient(x_traj, axis=1)    # 速度
    a_traj = np.gradient(v_traj, axis=1)    # 加速度

    scaler = StandardScaler()
    x_norm = scaler.fit_transform(x_traj)
    xv_norm = scaler.fit_transform(np.hstack([x_traj, v_traj]))
    xva_norm = scaler.fit_transform(np.hstack([x_traj, v_traj, a_traj]))

    mode_specs = [
        ("pos", x_norm, "Position only", "kinematic_umap_pos.png"),
        ("pos_vel", xv_norm, "Position + Velocity", "kinematic_umap_pos_vel.png"),
        ("full", xva_norm, "Position + Velocity + Acceleration", "kinematic_umap_full.png"),
    ]

    marker_groups = genes_in_data(adata_train.var_names)
    marker_idx_list = [
        i for i, g in enumerate(adata_train.var_names)
        if any(g in genes for genes in marker_groups.values())
    ]

    summary_rows = []

    for mode_name, features, title_suffix, filename in mode_specs:
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='euclidean', random_state=42)
        embedding = reducer.fit_transform(features)

        n_clusters = max(2, min(8, features.shape[0] // 5))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5)
        cluster_labels = kmeans.fit_predict(features)

        sil = np.nan
        if len(np.unique(cluster_labels)) > 1 and features.shape[0] > len(np.unique(cluster_labels)):
            try:
                sil = silhouette_score(features, cluster_labels)
            except Exception as e:
                log(f"Warning: silhouette failed for {mode_name}: {e}")

        summary_rows.append({
            "mode": mode_name,
            "n_genes": int(features.shape[0]),
            "n_features": int(features.shape[1]),
            "n_clusters": int(n_clusters),
            "silhouette": float(sil) if sil == sil else np.nan,
            "output_file": filename,
        })

        fig, ax = plt.subplots(figsize=(10, 8))
        scatter = ax.scatter(
            embedding[:, 0],
            embedding[:, 1],
            c=cluster_labels,
            cmap='tab10',
            s=50,
            alpha=0.6
        )

        for idx in marker_idx_list:
            g = adata_train.var_names[idx]
            c_label = cluster_labels[idx]
            ax.scatter(
                embedding[idx, 0],
                embedding[idx, 1],
                color='red',
                s=120,
                edgecolors='black',
                linewidth=1.5,
                zorder=5
            )
            ax.annotate(
                f"{g} (C{c_label})",
                (embedding[idx, 0], embedding[idx, 1]),
                xytext=(5, 5),
                textcoords='offset points',
                fontsize=9,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5)
            )

        ax.set_title(
            f"Kinematic Trajectory Clustering\n{title_suffix}",
            fontsize=12,
            fontweight='bold'
        )
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        plt.colorbar(scatter, ax=ax, label="Dynamic Cluster")
        ax.grid(True, alpha=0.3)

        p = os.path.join(out_dir, filename)
        plt.savefig(p, dpi=300, bbox_inches='tight')
        plt.close()
        log(f"[Tier 4-KA] Saved kinematic ablation UMAP ({mode_name}): {p} | silhouette={sil}")

    summary_path = os.path.join(out_dir, "kinematic_umap_ablation_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    log(f"[Tier 4-KA] Saved ablation summary: {summary_path}")

    if summary_rows:
        log("[Tier 4-KA] Ablation summary:")
        for row in summary_rows:
            sil_str = f"{row['silhouette']:.4f}" if row["silhouette"] == row["silhouette"] else "nan"
            log(
                f"  mode={row['mode']:<7} "
                f"n_features={row['n_features']:<4} "
                f"n_clusters={row['n_clusters']:<2} "
                f"silhouette={sil_str} "
                f"file={row['output_file']}"
            )


def plot_expression_heatmap(pred_x_node, adata_train, out_dir=OUT_DIR, n_genes_show=50):
    """
    [Tier 4-2] Heatmap of gene expression across timepoints
    詳細な発現パターン分析：分散が大きい遺伝子の時間変化を2次元熱図で表現

    Args:
        pred_x_node: [T, Ncells, genes] 予測軌跡
        adata_train: 学習データ
        out_dir: 出力ディレクトリ
        n_genes_show: 表示する遺伝子数（分散上位）
    """
    import seaborn as sns

    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)

    # 分散が大きい遺伝子を選択
    gene_vars = np.var(gene_norm, axis=1)
    top_idx = np.argsort(gene_vars)[-min(n_genes_show, len(gene_vars)):][::-1]
    subset = gene_norm[top_idx]
    gene_names = adata_train.var_names[top_idx]

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(subset, cmap='RdBu_r', center=0,
               cbar_kws={'label': 'Expression (normalized)'},
               xticklabels=np.arange(subset.shape[1]),
               yticklabels=gene_names, ax=ax)
    ax.set_xlabel('Timepoint')
    ax.set_ylabel('Gene')
    ax.set_title(f'Gene Expression Heatmap (Top {min(n_genes_show, len(gene_vars))} by Variance)',
                fontsize=12, fontweight='bold')

    p = os.path.join(out_dir, "expression_heatmap.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    log(f"[Tier 4-2] Saved expression heatmap: {p}")


def plot_phase_portrait(pred_x_node, adata_train, out_dir=OUT_DIR):
    """
    [Tier 4-3] Phase portrait: 2D state space with trajectory and velocity field
    ODE系の動的特性を表現：状態空間での軌跡と速度ベクトル

    Args:
        pred_x_node: [T, Ncells, genes] 予測軌跡
        adata_train: 学習データ
        out_dir: 出力ディレクトリ
    """
    from sklearn.decomposition import PCA

    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)

    # PCA で2次元に縮約
    pca = PCA(n_components=2)
    pca_embedding = pca.fit_transform(gene_norm)

    fig, ax = plt.subplots(figsize=(10, 8))

    # 軌跡を線で表現
    ax.plot(pca_embedding[:, 0], pca_embedding[:, 1], 'k-', alpha=0.2, linewidth=2)

    # スタートポイント
    ax.scatter(pca_embedding[0, 0], pca_embedding[0, 1],
              c='green', s=300, marker='o', edgecolors='black', linewidth=2,
              label='Start', zorder=5)

    # エンドポイント
    ax.scatter(pca_embedding[-1, 0], pca_embedding[-1, 1],
              c='red', s=300, marker='*', edgecolors='black', linewidth=2,
              label='End', zorder=5)

    # 速度ベクトルを矢印で表現（疎に表示）
    n_arrows = min(10, len(pca_embedding)//2)
    for i in np.linspace(0, len(pca_embedding)-2, n_arrows, dtype=int):
        dx = pca_embedding[i+1, 0] - pca_embedding[i, 0]
        dy = pca_embedding[i+1, 1] - pca_embedding[i, 1]
        ax.arrow(pca_embedding[i, 0], pca_embedding[i, 1],
                dx, dy, head_width=0.3, head_length=0.2,
                fc='blue', ec='blue', alpha=0.5, zorder=4)

    # タイムポイントをカラーリング
    scatter = ax.scatter(pca_embedding[:, 0], pca_embedding[:, 1],
                        c=range(len(pca_embedding)), cmap='plasma', s=100,
                        alpha=0.7, edgecolors='black', linewidth=0.5, zorder=3)

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    ax.set_title('Phase Portrait: Gene Expression Dynamics (Neural ODE)',
                fontsize=12, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax, label='Timepoint')

    p = os.path.join(out_dir, "phase_portrait.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    log(f"[Tier 4-3] Saved phase portrait: {p}")


def plot_selected_genes_lineplot(pred_x_node, adata_train, out_dir=OUT_DIR):
    """
    [Tier 4-4] Line plot of selected marker genes across timepoints
    重要遺伝子の詳細な時間変化：マーカー遺伝子の軌跡を個別にプロット

    Args:
        pred_x_node: [T, Ncells, genes] 予測軌跡
        adata_train: 学習データ
        out_dir: 出力ディレクトリ
    """
    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)

    # マーカー遺伝子を取得
    marker_groups = genes_in_data(adata_train.var_names)
    selected_genes = []
    for genes in marker_groups.values():
        selected_genes.extend(genes)
    selected_genes = list(set(selected_genes))  # 重複削除

    # マーカー遺伝子のインデックスを取得
    marker_indices = []
    for gene in selected_genes:
        try:
            idx = adata_train.var_names.get_loc(gene)
            marker_indices.append((idx, gene))
        except KeyError:
            pass

    if not marker_indices:
        log("[Tier 4-4] No marker genes found in data")
        return

    # 分散でソート（上位を表示）
    marker_indices = sorted(marker_indices,
                           key=lambda x: np.var(gene_norm[x[0], :]),
                           reverse=True)[:15]  # 上位15個

    fig, ax = plt.subplots(figsize=(14, 6))

    colors = plt.cm.tab20(np.linspace(0, 1, len(marker_indices)))
    timepoints = range(gene_norm.shape[1])

    for (idx, gene_name), color in zip(marker_indices, colors):
        trajectory = gene_norm[idx, :]
        ax.plot(timepoints, trajectory, marker='o', label=gene_name,
               linewidth=2.5, markersize=7, color=color, alpha=0.8)

    ax.set_xlabel('Timepoint', fontsize=11)
    ax.set_ylabel('Expression (normalized)', fontsize=11)
    ax.set_title('Marker Gene Expression Trajectories (Top 15 by Variance)',
                fontsize=12, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=1, fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    p = os.path.join(out_dir, "selected_genes_lineplot.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    log(f"[Tier 4-4] Saved selected genes line plot: {p}")


# [Tier 3-2] 分散別 UMAP グループ化を実行
plot_umap_gene_trajectories_tier3_stratified(pred_x_node, adata_train)

# ==========================================
# [Tier 4] 追加の可視化手法を実行
# ==========================================
log("\n=== [Tier 4] Advanced Visualization Methods ===")

# [Tier 4-1] PCA + trajectory with arrows
plot_pca_trajectory_with_arrows(pred_x_node, adata_train)

# [Tier 4-1b] UMAP + trajectory with arrows
plot_umap_trajectory_with_arrows(pred_x_node, adata_train)

# [Tier 4-KA] Kinematic ablation UMAPs (v12.py style)
plot_kinematic_ablation_umap(pred_x_node, adata_train)

# [Tier 4-2] Gene expression heatmap
plot_expression_heatmap(pred_x_node, adata_train, n_genes_show=50)

# [Tier 4-3] Phase portrait
plot_phase_portrait(pred_x_node, adata_train)

# [Tier 4-4] Selected marker genes line plot
plot_selected_genes_lineplot(pred_x_node, adata_train)

# ==========================================
# SINDy のフィッティングと自動診断/改善ルーチン
# ==========================================
def sindy_diagnostics_and_fit(traj, t_vals, gene_names, out_dir=OUT_DIR,
                              degree=2, include_interaction=False,
                              threshold=0.01, alpha=0.05, max_attempts=3):
    """
    traj: [T, genes] numpy array (mean trajectory per gene recommended)
    t_vals: 1D array of timepoints corresponding to traj
    Returns: fitted model or None, plus diagnostics dict
    自動診断:
      - もし多くの係数がゼロ or R^2が低ければ、差分手法/閾値/正規化を変えて再試行
      - 出力には「何を変えたか」を明確に表示
    """
    diagnostics = {}
    traj = np.array(traj)
    T, G = traj.shape
    diagnostics['input_shape'] = traj.shape
    diagnostics['time_span'] = (t_vals.min(), t_vals.max())
    diagnostics['variance_per_gene'] = np.var(traj, axis=0)
    diagnostics['genes_with_low_variance'] = np.where(diagnostics['variance_per_gene'] < 1e-6)[0].tolist()
    # baseline fit config
    attempted_configs = []
    model = None

    # Helper to check zero-coefs or degenerate model
    def check_model(m):
        try:
            coefs = np.array(m.coefficients())  # [out_dim, n_features]
            # check per-output all-zero
            all_zero = np.all(np.isclose(coefs, 0.0, atol=1e-9), axis=1)
            n_zero_outputs = int(np.sum(all_zero))
            # R^2 score
            try:
                score = m.score(traj, t=t_vals)
            except Exception:
                score = float('nan')
            return {'coefficients': coefs, 'n_zero_outputs': n_zero_outputs, 'r2': score}
        except Exception as e:
            return {'error': str(e)}

    # Preprocess: scale inputs for stability
    scaler = StandardScaler()
    traj_scaled = scaler.fit_transform(traj)

    # Try multiple configurations
    configs = []
    # 1: baseline
    configs.append({'diff_method': ps.FiniteDifference(), 'threshold': threshold, 'alpha': alpha, 'scale': True, 'note': 'baseline finite-diff'})
    # 2: smoothed finite diff + lower threshold
    configs.append({'diff_method': ps.SmoothedFiniteDifference(), 'threshold': max(1e-4, threshold/10), 'alpha': alpha, 'scale': True, 'note': 'smoothed diff, lower threshold'})
    # 3: smoothed + no scaling (sometimes scaling causes near-zero)
    configs.append({'diff_method': ps.SmoothedFiniteDifference(), 'threshold': max(1e-6, threshold/100), 'alpha': alpha, 'scale': False, 'note': 'smoothed diff, lower threshold, no scaling'})

    # Limit to max_attempts
    configs = configs[:max_attempts]

    for cfg in configs:
        attempted_configs.append(cfg)
        diagnostics.setdefault('attempts', []).append(cfg)
        log(f"Attempting SINDy fit: {cfg['note']} (threshold={cfg['threshold']})")
        try:
            diff_method = cfg['diff_method']
            optimizer = ps.STLSQ(threshold=cfg['threshold'], alpha=cfg['alpha'])
            poly_lib = ps.PolynomialLibrary(degree=degree, include_interaction=include_interaction)
            model_candidate = ps.SINDy(optimizer=optimizer, feature_library=poly_lib, differentiation_method=diff_method)
            X_input = traj_scaled if cfg['scale'] else traj
            model_candidate.fit(X_input, t=t_vals)
            stats = check_model(model_candidate)
            diagnostics.setdefault('models', []).append({'cfg': cfg, 'stats': stats})
            log(f"  -> R^2 (approx): {stats.get('r2')}")
            if stats.get('n_zero_outputs', 0) < max(1, traj.shape[1]//5) and (not math.isnan(stats.get('r2', float('nan')))) and stats.get('r2', -1) > 0.0:
                model = model_candidate
                diagnostics['selected_cfg'] = cfg
                diagnostics['selected_stats'] = stats
                break
            else:
                log("  -> Model flagged as degenerate (many-zero outputs or low R^2). Will try next config.")
        except Exception as e:
            log(f"  -> SINDy fit failed for config {cfg['note']}: {e}")
            diagnostics.setdefault('errors', []).append({'cfg': cfg, 'error': str(e)})

    # Final diagnostics summary
    if model is None:
        log("SINDy: すべての試行が失敗または退化と判断されました。最後のモデルを返します（あるいはNone）。")
        if diagnostics.get('models'):
            diagnostics['final_stats'] = diagnostics['models'][-1]['stats']
        else:
            diagnostics['final_stats'] = None
    else:
        log("SINDy: 良好なモデルを選択しました。")
    diagnostics['attempted_configs'] = attempted_configs
    diagnostics['scaler_mean'] = scaler.mean_.tolist()
    diagnostics['scaler_scale'] = scaler.scale_.tolist()
    return model, diagnostics

# 実行: SINDy on top-genes (少数で可視化しやすい)
traj_mean = pred_x_node.mean(axis=1)  # [T, genes]
# pick first 3 genes for compactness (or known markers if exist)
selected_gene_count = min(6, traj_mean.shape[1])
selected_traj = traj_mean[:, :selected_gene_count]
tvals = t_continuous.numpy()

# --- 新機能: SINDy モデルの保存 / 読み込み と グリッド探索 ---
import pickle
import json

def save_sindy_model(model, path):
    """Pickle で SINDy モデルを保存する（上書き可）"""
    try:
        with open(path, "wb") as fh:
            pickle.dump(model, fh)
        log(f"SINDy model saved to {path}")
        return True
    except Exception as e:
        log(f"Failed to save model to {path}: {e}")
        return False

def load_sindy_model(path):
    """Pickle から SINDy モデルを読み込む"""
    try:
        with open(path, "rb") as fh:
            model = pickle.load(fh)
        log(f"SINDy model loaded from {path}")
        return model
    except Exception as e:
        log(f"Failed to load model from {path}: {e}")
        return None

def validate_sindy_by_integration(model_sindy, X0, t_vals, true_traj, out_dir=OUT_DIR, name="sindy_validation", scaler=None, scale_flag=False):
    """
    model_sindy: fitted pysindy model
    X0: initial condition shape [n_vars] OR [1, n_vars]
    t_vals: 1D numpy array
    true_traj: numpy array [T, n_vars]
    scaler: optional sklearn StandardScaler fitted on training data (if model was trained on scaled data)
    scale_flag: if True and scaler is None, this function will fit a scaler on true_traj (WARNING: potential data leakage).
    Returns: dict with mse, r2, simulated (in original unscaled space)
    Saves per-variable comparison plots and metrics JSON in out_dir.
    """
    from scipy.integrate import odeint as sp_odeint
    import json
    from sklearn.preprocessing import StandardScaler

    X0 = np.array(X0).ravel()
    t_vals = np.array(t_vals)
    true_traj = np.array(true_traj)

    # If scale_flag is enabled, operate in scaled space. This is the correct
    # behavior when the SINDy model was fit on standardized data.
    used_scaler = None
    if scale_flag:
        if scaler is not None:
            used_scaler = scaler
        else:
            # WARNING: fitting scaler on the true trajectory leaks information.
            used_scaler = StandardScaler().fit(true_traj)
            log("Warning: validate_sindy_by_integration is fitting a scaler on the true trajectory (possible data leakage).")

    try:
        if used_scaler is not None:
            traj_scaled = used_scaler.transform(true_traj)
            X0_scaled = traj_scaled[0:1, :].ravel()

            def f_scaled(x, t):
                x_row = x.reshape(1, -1)
                dx_scaled = model_sindy.predict(x_row)
                return dx_scaled.ravel()

            sim_scaled = sp_odeint(f_scaled, X0_scaled, t_vals)
            sim = used_scaler.inverse_transform(sim_scaled)
        else:
            def f_raw(x, t):
                x_row = x.reshape(1, -1)
                dx = model_sindy.predict(x_row)
                return dx.ravel()

            sim = sp_odeint(f_raw, X0, t_vals)
    except Exception as e:
        log(f"SINDy integration failed: {e}")
        return {"error": str(e)}

    # compute mse and r2 vs true_traj
    mse = float(np.mean((sim - true_traj) ** 2))
    ss_res = float(np.sum((true_traj - sim) ** 2))
    ss_tot = float(np.sum((true_traj - np.mean(true_traj, axis=0)) ** 2)) + 1e-12
    r2 = 1 - ss_res / ss_tot

    # save sim vs true plot for each variable (up to 10)
    nvars = true_traj.shape[1]
    os.makedirs(out_dir, exist_ok=True)
    for i in range(nvars):
        plt.figure(figsize=(6, 3))
        plt.plot(t_vals, true_traj[:, i], label="true", linewidth=2)
        plt.plot(t_vals, sim[:, i], label="sindy_sim", linestyle="--", linewidth=1)
        plt.title(f"{name}_var{i}")
        plt.legend()
        p = os.path.join(out_dir, f"{name}_var{i}.png")
        plt.savefig(p, dpi=150, bbox_inches='tight')
        plt.close()

    metrics = {"mse": float(mse), "r2": float(r2)}
    metrics_path = os.path.join(out_dir, f"{name}_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    log(f"SINDy integration metrics saved to {metrics_path} (mse={mse:.6e}, r2={r2:.6f})")
    return {"mse": mse, "r2": r2, "simulated": sim}

def sindy_grid_search_and_select(traj, t_vals, gene_names, out_dir=OUT_DIR,
                                 thresholds=(1e-2, 1e-3, 1e-4, 1e-5),
                                 diff_methods=None,
                                 scales=(True, False),
                                 degree_candidates=(1, 2),
                                 alpha=0.05):
    """
    グリッド探索:
      - thresholds: list of STLSQ thresholds to try
      - diff_methods: list of pysindy differentiation method instances
      - scales: whether to apply StandardScaler before fitting
      - degree_candidates: polynomial library degree candidates
    Returns:
      - best_model (by integration R^2 if available, else by SINDy score)
      - grid_results: list of dict per configuration
    """
    if diff_methods is None:
        diff_methods = [ps.SmoothedFiniteDifference(), ps.FiniteDifference()]

    grid_results = []
    best_model = None
    best_score = -np.inf
    best_meta = None
    best_scaler = None

    # Pre-scale once to reuse
    scaler = StandardScaler()
    traj_scaled = scaler.fit_transform(traj)

    for degree in degree_candidates:
        for diff in diff_methods:
            for threshold in thresholds:
                for scale_flag in scales:
                    cfg = {
                        "degree": degree,
                        "diff_method": type(diff).__name__,
                        "threshold": threshold,
                        "scale": scale_flag
                    }
                    log(f"Grid try: degree={degree}, diff={type(diff).__name__}, threshold={threshold}, scale={scale_flag}")
                    try:
                        optimizer = ps.STLSQ(threshold=threshold, alpha=alpha)
                        poly_lib = ps.PolynomialLibrary(degree=degree, include_interaction=False)
                        model_candidate = ps.SINDy(optimizer=optimizer, feature_library=poly_lib, differentiation_method=diff)
                        X_input = traj_scaled if scale_flag else traj
                        model_candidate.fit(X_input, t=t_vals)
                        stats = {
                            "cfg": cfg,
                            "sindy_r2": None,
                            "integration_r2": None,
                            "n_zero_outputs": None,
                            "coefficients_summary": None,
                            "scaler_mean": scaler.mean_.tolist() if scale_flag else None,
                            "scaler_scale": scaler.scale_.tolist() if scale_flag else None,
                        }
                        try:
                            stats["sindy_r2"] = float(model_candidate.score(X_input, t=t_vals))
                        except Exception:
                            stats["sindy_r2"] = None
                        # collect coefficients summary
                        try:
                            coefs = np.array(model_candidate.coefficients())
                            stats["n_zero_outputs"] = int(np.sum(np.all(np.isclose(coefs, 0.0, atol=1e-9), axis=1)))
                            stats["coefficients_summary"] = {
                                "max_abs": float(np.abs(coefs).max()),
                                "nonzero_count": int(np.sum(~np.isclose(coefs, 0.0, atol=1e-9)))
                            }
                        except Exception:
                            pass

                        # integration validation: try to integrate and compute R^2
                        try:
                            X0 = traj[0:1, :]
                            val = validate_sindy_by_integration(model_candidate, X0, t_vals, traj, out_dir=out_dir, name=f"grid_deg{degree}_{type(diff).__name__}_t{threshold}_s{int(scale_flag)}")
                            if isinstance(val, dict) and "r2" in val:
                                stats["integration_r2"] = float(val["r2"])
                        except Exception as e:
                            log(f"Integration validation failed for cfg {cfg}: {e}")

                        grid_results.append(stats)

                        # selection heuristic: prioritize integration_r2 (if available), else SINDy r2
                        score = stats["integration_r2"] if stats["integration_r2"] is not None else (stats["sindy_r2"] if stats["sindy_r2"] is not None else -np.inf)
                        # penalize huge max_abs coefficients to avoid overfitting models
                        coef_max = stats.get("coefficients_summary", {}).get("max_abs", 0.0) or 0.0
                        penalty = 0.0
                        if coef_max > 10.0:
                            penalty = 1.0  # coarse penalty
                        score = score - penalty

                        if score > best_score:
                            best_score = score
                            best_model = model_candidate
                            best_meta = {"cfg": cfg, "stats": stats}
                            best_scaler = scaler if scale_flag else None

                    except Exception as e:
                        log(f"Grid fit failed for cfg {cfg}: {e}")
                        grid_results.append({"cfg": cfg, "error": str(e)})
    # save grid results
    import json
    grid_path = os.path.join(out_dir, "sindy_grid_results.json")
    try:
        with open(grid_path, "w", encoding="utf-8") as fh:
            json.dump(grid_results, fh, indent=2)
        log(f"Grid results saved to {grid_path}")
    except Exception as e:
        log(f"Failed saving grid results: {e}")

    # save best model if found
    model_save_path = None
    scaler_save_path = None
    cfg_save_path = None
    if best_model is not None:
        model_save_path = os.path.join(out_dir, "sindy_best_model.pkl")
        save_sindy_model(best_model, model_save_path)

        if best_scaler is not None:
            scaler_save_path = os.path.join(out_dir, "sindy_best_scaler.pkl")
            try:
                with open(scaler_save_path, "wb") as fh:
                    pickle.dump(best_scaler, fh)
                log(f"SINDy scaler saved to {scaler_save_path}")
            except Exception as e:
                log(f"Failed to save scaler to {scaler_save_path}: {e}")

        cfg_save_path = os.path.join(out_dir, "sindy_best_cfg.json")
        try:
            with open(cfg_save_path, "w", encoding="utf-8") as fh:
                json.dump(best_meta if best_meta is not None else {}, fh, indent=2, default=str)
            log(f"SINDy config saved to {cfg_save_path}")
        except Exception as e:
            log(f"Failed to save cfg to {cfg_save_path}: {e}")

    return best_model, best_meta, grid_results, model_save_path

# 実行: グリッド探索を行い最良モデルを選択して保存（OUT_DIR に）
model_sindy, selected_meta, grid_results, MODEL_SAVE_PATH = sindy_grid_search_and_select(selected_traj, tvals, adata_train.var_names[:selected_gene_count], out_dir=OUT_DIR)
sindy_diag = selected_meta["stats"] if selected_meta is not None else None

# print diagnostic results and suggestions
log("\n=== SINDy 診断レポート ===")
if sindy_diag is not None:
    # Important diagnostics to show differences vs prior scripts:
    log("Input shape: {}".format(sindy_diag.get('input_shape')))
    ts = sindy_diag.get('time_span')
    # Be robust: time_span may be None or not a sequence
    if isinstance(ts, (list, tuple)) and len(ts) >= 2:
        log("Time span: {} -> {}".format(ts[0], ts[1]))
    else:
        log(f"Time span: {ts}")
    low_var_genes = sindy_diag.get('genes_with_low_variance', [])
    log(f"低分散遺伝子 (解析から除外 or 注意要): {low_var_genes}")
    if 'selected_cfg' in sindy_diag and sindy_diag.get('selected_cfg') is not None:
        sel = sindy_diag['selected_cfg']
        log("選択された SINDy 設定:")
        log(f"  - note: {sel.get('note')}")
        log(f"  - threshold: {sel.get('threshold')}")
        dm = sel.get('diff_method')
        dm_name = type(dm).__name__ if dm is not None else str(dm)
        log(f"  - differentiation method: {dm_name}")
        log(f"  - scale: {sel.get('scale')}")
        stats = sindy_diag.get('selected_stats', {}) or {}
        log(f"  - predicted R^2: {stats.get('r2')}")
        log(f"  - n_zero_outputs: {stats.get('n_zero_outputs')}")
        log("抽出された方程式:")
        try:
            if 'model_sindy' in globals() and model_sindy is not None:
                model_sindy.print()
            else:
                log("  (model_sindy が未定義または None です)")
        except Exception as e:
            log(f"  (モデルの表示に失敗しました): {e}")
    else:
        log("選択モデルなし。全試行の結果要約:")
        models_list = sindy_diag.get('models', []) or []
        if not models_list:
            log("  (models の情報がありません)")
        for m in models_list:
            cfg = m.get('cfg', {})
            stats = m.get('stats', {}) or {}
            note = cfg.get('note') if isinstance(cfg, dict) else str(cfg)
            log(f"  - {note}: r2={stats.get('r2')}, n_zero_out={stats.get('n_zero_outputs')}")
else:
    log("SINDy の診断情報がありません。")

# ------------- 明確な指摘 (ユーザ向け) ---------------
# 原因推定と差分 (previous scripts での "0.000" 出力が示す問題点を明確化して説明)
diagnostic_message = """
SINDy 出力に '0.000' や R^2 が低い/負になるケースについての診断:
1) 入力軌道が平坦 (分散が非常に小さい):
   - SINDy は特徴量の線形結合として微分を説明しようとしますが、入力がほぼ一定だと
     推定される微分がほぼゼロになり、係数もゼロに収束する傾向があります。
   - 差分: スクリプト間で 'variance filtering' の実装が異なります (v8/v10 では明示的なフィルタあり)。
   - 改善案:
     * モード崩壊を防ぐためAutoencoder の学習時に相関維持損失やHuber Lossを導入する（この統合版で実装済み）。
     * SINDy に入力する前に分散の低い遺伝子を除外するか、Zスコアで正規化する（scale を試行）。
2) 微分の推定が不安定:
   - ノイズの多い軌道に対して単純な有限差分はノイズを増幅し、STLSQ の閾値によって多くの係数が切り捨てられます。
   - 差分: 一部の古いバージョンは FiniteDifference を使い、そのまま fit している可能性があります。
   - 改善案:
     * SmoothedFiniteDifference を使う（Savitzky-Golay などでノイズを滑らかにしてから微分）。
     * サンプリング数や時間解像度を上げる (t_continuous のステップを増やす)。
3) SINDy の正則化/閾値設定が強すぎる:
   - STLSQ の threshold が大きいと多くの係数がゼロになります。
   - 差分: v5..v10 の中で threshold のデフォルトや試行回数が異なる。
   - 改善案:
     * threshold を小さくして再試行（自動リトライ実装済み）。
     * ライブラリの次数を上げる/下げるなど feature_library を見直す。
4) 時間間隔 t が不均一 / 欠損を補間せずそのまま使っている:
   - SINDy に与える t が不適切だと score や微分推定に影響します。
   - 改善案:
     * 等間隔の高解像度 t に補間してから SINDy に入力する。
     * traj を平滑化してから微分を取る。
"""

log(diagnostic_message)

# 自動で行った改善の差分を明示
log("=== 自動試行での差分 (attempted configs) ===")
if sindy_diag is not None:
    for i, a in enumerate(sindy_diag.get('attempts', [])):
        log(f"Attempt {i+1}: {a['note']}, threshold={a['threshold']}, diff_method={type(a['diff_method']).__name__}")

# ==========================================
# 簡易的な因果探索 (SINDy係数 + Granger の組合せ)
# ==========================================
def causal_candidates_from_sindy_and_granger(model_sindy, traj, gene_names, target_gene, top_k=5):
    """
    簡易的スコアリング:
      - SINDy の係数 (絶対値)
      - (オプション) Granger の -log10(p)
    """
    results = []
    if model_sindy is None:
        log("SINDy model がないため因果候補解析をスキップします。")
        return results
    try:
        coefs = np.array(model_sindy.coefficients())  # [out_dim, features]
        # For simplicity assume features map 1:1 to genes when using PolynomialLibrary(degree=1)
        # If degree>1 or interactions included, interpreting coefficients is more complex.
        # We'll take absolute weight of linear terms corresponding to genes indices 0..G-1
        linear_weights = None
        # try to extract linear terms by checking library names
        try:
            lib_names = model_sindy.get_feature_names()
            # find indexes for pure terms like 'x0', 'x1', ...
            linear_idxs = [i for i,n in enumerate(lib_names) if n.startswith('x') and ('^' not in n and ':' not in n)]
            linear_weights = np.abs(coefs[:, linear_idxs])
        except Exception:
            linear_weights = np.abs(coefs)[:, :traj.shape[1]]
        # We focus on the row corresponding to target_gene index
        if isinstance(target_gene, str):
            if target_gene in gene_names:
                target_idx = list(gene_names).index(target_gene)
            else:
                log(f"{target_gene} は gene_names に存在しません。")
                return []
        else:
            target_idx = int(target_gene)
        scores = linear_weights[target_idx, :traj.shape[1]]
        # normalize
        scores_norm = scores / (scores.max() + 1e-8)
        for i, g in enumerate(gene_names[:traj.shape[1]]):
            results.append({'gene': g, 'sindy_score': float(scores_norm[i]), 'sindy_coef': float(linear_weights[target_idx, i])})
        results_sorted = sorted(results, key=lambda x: -x['sindy_score'])
        return results_sorted[:top_k]
    except Exception as e:
        log(f"Causal candidate extraction failed: {e}")
        return []

# apply if possible
gene_names = list(adata_train.var_names[:selected_gene_count])
if model_sindy is not None:
    top_causal = causal_candidates_from_sindy_and_granger(model_sindy, selected_traj, gene_names, gene_names[0], top_k=5)
    log("\n=== SINDy に基づく上位因果候補 (簡易スコア) ===")
    for i, entry in enumerate(top_causal):
        log(f"{i+1}. {entry['gene']} | score={entry['sindy_score']:.4f} | coef={entry['sindy_coef']:.4f}")
else:
    log("SINDy モデルが無いため因果候補を提示できません。")

# ==========================================
# 画像保存: 各マーカーの軌道・不確実性・クラスタ内比較
# ==========================================
def save_marker_plots(available_markers, adata_train, mean_pred_x, std_pred_x, t_plot, cluster_labels, out_dir=OUT_DIR):
    """
    Extended plotting to reproduce figures from v4:
      - trajectory (raw), trajectory (z), trajectory_raw_dot, trajectory_norm_dot
      - trajectory_violin (train/test distributions)
      - trajectory_norm (legacy name) saved for compatibility
      - similar_to_<marker> (raw and normalized)
      - cluster trajectory plots (per-marker)
    """
    if not available_markers:
        log("保存するマーカーがありません。")
        return

    present_groups = genes_in_data(adata_train.var_names)
    ordered_present_markers = [gene for _, gene, _ in iter_target_genes_within_data(adata_train.var_names)]
    if available_markers:
        available_markers = [g for g in ordered_present_markers if g in available_markers]
    else:
        available_markers = ordered_present_markers

    log("Marker gene groups present in data:")
    for group_name, genes in present_groups.items():
        log(f"  - {group_name}: {', '.join(genes)}")

    # gene_trajectories: [genes, T]
    gene_trajectories = mean_pred_x.T
    try:
        scaler_g = StandardScaler()
        gene_trajectories_norm = scaler_g.fit_transform(gene_trajectories.T).T
    except Exception:
        gene_trajectories_norm = np.zeros_like(gene_trajectories)
        for gi in range(gene_trajectories.shape[0]):
            g = gene_trajectories[gi]
            gmean = g.mean()
            gstd = g.std() + 1e-12
            gene_trajectories_norm[gi] = (g - gmean) / gstd

    # helper to save a figure safely
    def _save(fig, path):
        try:
            fig.savefig(path, dpi=300, bbox_inches='tight')
        except Exception as e:
            log(f"Failed to save {path}: {e}")
        finally:
            plt.close(fig)

    for marker in available_markers:
        if marker not in adata_train.var_names:
            log(f"{marker} が var_names に存在しないためスキップ")
            continue
        idx = adata_train.var_names.get_loc(marker)

        # ---- 1: Raw scale ribbon + mean (equivalent to trajectory_raw) ----
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(t_plot,
                        mean_pred_x[:, idx] - 2*std_pred_x[:, idx],
                        mean_pred_x[:, idx] + 2*std_pred_x[:, idx],
                        color='red', alpha=0.2, label='Uncertainty (95% CI)')
        ax.plot(t_plot, mean_pred_x[:, idx], color='red', linewidth=2, label='Mean Trajectory')
        ax.scatter(t_train.numpy(), x_train[:, idx].numpy(), color='blue', alpha=0.1, s=10, label='Train Cells')
        if (t_test.numpy() >= 30.0).any():
            test_mask_plot = (t_test.numpy() >= 30.0) & (t_test.numpy() <= 40.0)
            if test_mask_plot.any():
                ax.scatter(t_test[test_mask_plot].numpy(), x_test_true[test_mask_plot, idx], color='green', alpha=0.1, s=10, label='Test Cells')
        ax.set_title(f'Predicted Trajectory: {marker} (Raw Scale)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Expression Level')
        ax.legend(loc='upper right')
        _save(fig, os.path.join(out_dir, f"trajectory_raw_{marker}.png"))

        # ---- 2: Z-score normalized ribbon + mean (equivalent to trajectory_norm) ----
        fig, ax = plt.subplots(figsize=(10, 5))
        marker_mean_val = mean_pred_x[:, idx].mean()
        marker_std_val = mean_pred_x[:, idx].std() + 1e-8
        mean_norm = (mean_pred_x[:, idx] - marker_mean_val) / marker_std_val
        std_norm = std_pred_x[:, idx] / marker_std_val
        ax.fill_between(t_plot, mean_norm - 2*std_norm, mean_norm + 2*std_norm, color='red', alpha=0.2)
        ax.plot(t_plot, mean_norm, color='red', linewidth=2)
        train_norm = (x_train[:, idx].numpy() - marker_mean_val) / marker_std_val
        ax.scatter(t_train.numpy(), train_norm, color='blue', alpha=0.1, s=10)
        if (t_test.numpy() >= 30.0).any():
            test_mask_plot = (t_test.numpy() >= 30.0) & (t_test.numpy() <= 40.0)
            if test_mask_plot.any():
                test_norm = (x_test_true[test_mask_plot, idx] - marker_mean_val) / marker_std_val
                ax.scatter(t_test[test_mask_plot].numpy(), test_norm, color='green', alpha=0.1, s=10)
        ax.set_title(f'Predicted Trajectory: {marker} (Z-score Normalized)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Z-scored Expression')
        _save(fig, os.path.join(out_dir, f"trajectory_norm_{marker}.png"))
        # also save legacy/traditional names
        _save(fig, os.path.join(out_dir, f"traj_z_{marker}.png"))
        _save(fig, os.path.join(out_dir, f"trajectory_norm_{marker}.png"))

        # ---- 3: Raw scatter + mean (dot style) ----
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(t_plot, mean_pred_x[:, idx], color='red', linewidth=2, label='Mean Trajectory')
        ax.fill_between(t_plot,
                        mean_pred_x[:, idx] - 2*std_pred_x[:, idx],
                        mean_pred_x[:, idx] + 2*std_pred_x[:, idx],
                        color='red', alpha=0.15)
        ax.scatter(t_train.numpy(), x_train[:, idx].numpy(), color='blue', alpha=0.1, s=8)
        if (t_test.numpy() >= 30.0).any():
            test_mask_plot = (t_test.numpy() >= 30.0) & (t_test.numpy() <= 40.0)
            if test_mask_plot.any():
                ax.scatter(t_test[test_mask_plot].numpy(), x_test_true[test_mask_plot, idx], color='green', alpha=0.1, s=8)
        ax.set_title(f'Predicted Trajectory: {marker} (Raw Dot)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Expression Level')
        _save(fig, os.path.join(out_dir, f"trajectory_raw_dot_{marker}.png"))

        # ---- 4: Normalized dot plot ----
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(t_plot, mean_norm, color='red', linewidth=2, label='Mean Trajectory (Z)')
        ax.fill_between(t_plot, mean_norm - 2*std_norm, mean_norm + 2*std_norm, color='red', alpha=0.15)
        ax.scatter(t_train.numpy(), train_norm, color='blue', alpha=0.1, s=8)
        if (t_test.numpy() >= 30.0).any():
            if test_mask_plot.any():
                ax.scatter(t_test[test_mask_plot].numpy(), test_norm, color='green', alpha=0.1, s=8)
        ax.set_title(f'Predicted Trajectory: {marker} (Z-score Dot)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Z-scored Expression')
        _save(fig, os.path.join(out_dir, f"trajectory_norm_dot_{marker}.png"))

        # ---- 5: Violin plots of train/test distributions with trajectory ribbon ----
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.fill_between(t_plot,
                        mean_pred_x[:, idx] - 2*std_pred_x[:, idx],
                        mean_pred_x[:, idx] + 2*std_pred_x[:, idx],
                        color='red', alpha=0.2)
        ax.plot(t_plot, mean_pred_x[:, idx], color='red', linewidth=2)
        # Violin for training ages
        train_ages = t_train.numpy()
        train_expr = x_train[:, idx].numpy()
        uniq_train_ages = np.unique(train_ages)
        train_data = [train_expr[train_ages == a] for a in uniq_train_ages]
        if len(train_data) > 0:
            parts = ax.violinplot(train_data, positions=uniq_train_ages, widths=3.0, showmeans=True)
            for pc in parts.get('bodies'):
                pc.set_facecolor('blue')
                pc.set_alpha(0.3)
        # Test violin (if present)
        if (t_test.numpy() >= 30.0).any():
            test_mask_plot = (t_test.numpy() >= 30.0) & (t_test.numpy() <= 40.0)
            if test_mask_plot.any():
                test_ages = t_test[test_mask_plot].numpy()
                test_expr = x_test_true[test_mask_plot, idx]
                uniq_test_ages = np.unique(test_ages)
                test_data = [test_expr[test_ages == a] for a in uniq_test_ages]
                if len(test_data) > 0:
                    parts_t = ax.violinplot(test_data, positions=uniq_test_ages, widths=3.0, showmeans=True)
                    for pc in parts_t.get('bodies'):
                        pc.set_facecolor('green')
                        pc.set_alpha(0.3)
        ax.set_title(f'Decoded Trajectory & Cell Distribution: {marker}')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Expression Level')
        _save(fig, os.path.join(out_dir, f"trajectory_violin_{marker}.png"))

        # ---- 6: Similar genes plots (raw and normalized) ----
        # compute correlations with all genes
        marker_traj = mean_pred_x[:, idx]
        corrs = []
        for gi in range(mean_pred_x.shape[1]):
            if gi == idx:
                corrs.append(-1.0)
                continue
            traj_i = mean_pred_x[:, gi]
            if np.std(traj_i) > 1e-6 and np.std(marker_traj) > 1e-6:
                r = pearsonr(marker_traj, traj_i)[0]
            else:
                r = 0.0
            corrs.append(r)
        corrs = np.array(corrs)
        top_k = 3
        top_idx = np.argsort(corrs)[-top_k:][::-1]

        # Raw similarity plot
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(t_plot, marker_traj - 2*std_pred_x[:, idx], marker_traj + 2*std_pred_x[:, idx], color='black', alpha=0.1)
        ax.plot(t_plot, marker_traj, color='black', linewidth=3, label=f'{marker} (Target)')
        colors = ['blue', 'green', 'orange']
        for j, gi in enumerate(top_idx):
            sim_traj = mean_pred_x[:, gi]
            sim_std = std_pred_x[:, gi]
            ax.fill_between(t_plot, sim_traj - 2*sim_std, sim_traj + 2*sim_std, color=colors[j], alpha=0.1)
            ax.plot(t_plot, sim_traj, color=colors[j], linestyle='--', label=f'{adata_train.var_names[gi]} (r={corrs[gi]:.2f})')
        ax.set_title(f'Trajectories Similar to {marker} (Raw Scale)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Expression Level')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper_left' if False else 'upper right')
        _save(fig, os.path.join(out_dir, f"similar_to_{marker}_raw.png"))

        # Normalized similarity plot
        fig, ax = plt.subplots(figsize=(10, 5))
        # target normalized
        mmean = marker_traj.mean(); mstd = marker_traj.std() + 1e-8
        mt = (marker_traj - mmean) / mstd
        ms = std_pred_x[:, idx] / mstd
        ax.fill_between(t_plot, mt - 2*ms, mt + 2*ms, color='black', alpha=0.1)
        ax.plot(t_plot, mt, color='black', linewidth=3, label=f'{marker} (Target)')
        for j, gi in enumerate(top_idx):
            sim_traj = mean_pred_x[:, gi]
            sim_std = std_pred_x[:, gi]
            smean = sim_traj.mean(); sstd = sim_traj.std() + 1e-8
            st = (sim_traj - smean) / sstd
            ss = sim_std / sstd
            ax.fill_between(t_plot, st - 2*ss, st + 2*ss, color=colors[j], alpha=0.1)
            ax.plot(t_plot, st, color=colors[j], linestyle='--', label=f'{adata_train.var_names[gi]} (r={corrs[gi]:.2f})')
        ax.set_title(f'Trajectories Similar to {marker} (Z-score normalized)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Normalized Expression Level')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper right')
        _save(fig, os.path.join(out_dir, f"similar_to_{marker}_norm.png"))

        # ---- 7: Cluster trajectories (replicate v4 cluster plot) ----
        try:
            c_label = int(cluster_labels[idx]) if cluster_labels is not None else 0
            cluster_genes_idx = np.where(cluster_labels == c_label)[0]
            fig, ax = plt.subplots(figsize=(10, 5))
            for gi in cluster_genes_idx:
                if gi != idx:
                    ax.plot(t_plot, gene_trajectories_norm[gi], color='gray', alpha=0.05, linewidth=1)
            ax.plot(t_plot, gene_trajectories_norm[idx], color='red', linewidth=3, label=f'{marker} (Target)')
            ax.set_title(f'Cluster {c_label} Trajectories (Target: {marker})')
            ax.set_xlabel('Age (Numerical)')
            ax.set_ylabel('Z-scored Expression Level')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            _save(fig, os.path.join(out_dir, f"cluster_{c_label}_traj_{marker}.png"))
        except Exception as e:
            log(f"Cluster plotting (v4 style) failed for {marker}: {e}")

    log(f"Saved marker plots for: {', '.join(available_markers)}")
    log(f"Saved marker plots for: {', '.join(available_markers)}")

marker_groups = genes_in_data(adata_train.var_names)
available_markers = [gene for _, gene, _ in iter_target_genes_within_data(adata_train.var_names)]
if not available_markers:
    available_markers = flatten_target_genes()
if not available_markers:
    # fall back to first 3 genes
    available_markers = list(adata_train.var_names[:3])
save_marker_plots(available_markers, adata_train, mean_pred_x, std_pred_x, t_continuous.numpy(), cluster_labels)

# ==========================================
# 最後に: 実行ログと提案の要約をテキストに保存
# ==========================================
summary_path = os.path.join(OUT_DIR, "summary.txt")
summary_lines = []
summary_lines.extend(summary_header_lines())
summary_lines.append(f"timestamp: {timestamp}")
summary_lines.append(f"run_id: {timestamp}")
summary_lines.append("")
summary_lines.append("Evaluation summary:")
summary_lines.append(f"EMD (Neural ODE): {w_dist_node:.6f}")
summary_lines.append(f"Smoothness: {smoothness_node:.6f}")
summary_lines.append(f"Manifold Continuity: {continuity_node:.6e}")
summary_lines.append("")
summary_lines.append("SINDy diagnostics:")
if sindy_diag:
    try:
        import json
        summary_lines.append(json.dumps(sindy_diag, indent=2, default=str))
    except Exception:
        summary_lines.append(str(sindy_diag))
else:
    summary_lines.append("No SINDy diagnostics collected.")
summary_lines.append("")
summary_lines.append("Marker plot logs:")
summary_lines.append(f"Saved marker plots for: {', '.join(available_markers)}")
summary_lines.append("")
summary_lines.append("Notes & suggestions:")
summary_lines.append(" - If SINDy returns many 0.000 coefficients or very low/negative R^2, try:")
summary_lines.append("    * Increase time resolution (more t points) and smoothing before differentiation.")
summary_lines.append("    * Use SmoothedFiniteDifference in pysindy and reduce STLSQ threshold.")
summary_lines.append("    * Remove genes with near-zero variance from SINDy inputs.")
summary_lines.append("    * Inspect Autoencoder reconstructions to ensure no mode collapse.")
with open(summary_path, "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines) + "\n")
log(f"Saved summary at: {summary_path}")

# End of script
log("All done. 統合スクリプトが完了しました。")

# ---------------------------------------------------------------------
# 追加機能: 平坦性(Flatness)検査、SINDy軌道再現性検証、ablation ヘルパー、簡易 CLI
# - これらは解析ワークフローのデバッグと ablation 評価を容易にするユーティリティです。
# ---------------------------------------------------------------------

def inspect_traj_flatness(traj, gene_names=None, out_dir=OUT_DIR, prefix="flatness"):
    """
    traj: numpy array [T, genes] (mean trajectory)
    gene_names: list of names (optional)
    保存:
      - stats CSV (std, amp)
      - 各遺伝子の autoscale と ±3σ の比較プロット
      - summary.txt への inspect summary 追記

    Notes:
    - If `out_dir` exists but is a file, this function will select an alternate directory
      name by appending `_d`, `_d1`, `_d2`, ... to avoid FileNotFoundError.
    """
    import csv
    traj = np.array(traj)
    T, G = traj.shape
    stds = traj.std(axis=0)
    amps = traj.max(axis=0) - traj.min(axis=0)
    names = gene_names if gene_names is not None else [f"g{i}" for i in range(G)]

    # If out_dir exists but is a file, pick an alternate directory name to avoid errors
    try:
        if os.path.exists(out_dir) and not os.path.isdir(out_dir):
            base_alt = out_dir + "_d"
            alt = base_alt
            cnt = 1
            while os.path.exists(alt):
                alt = f"{base_alt}{cnt}"
                cnt += 1
            log(f"Warning: out_dir '{out_dir}' exists and is not a directory. Switching to '{alt}' for output.")
            out_dir = alt
    except Exception as _:
        pass

    # ensure output directory exists before writing files
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception as _:
        try:
            safe_out = out_dir + "_safe"
            os.makedirs(safe_out, exist_ok=True)
            out_dir = safe_out
            log(f"Warning: failed to create requested out_dir, using fallback '{out_dir}'")
        except Exception:
            raise

    stats_path = os.path.join(out_dir, f"{prefix}_stats.csv")

    with open(stats_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["gene", "std", "amp", "mean"])
        for i, n in enumerate(names):
            writer.writerow([n, float(stds[i]), float(amps[i]), float(traj[:, i].mean())])
    log(f"Flatness stats saved to: {stats_path}")

    summary_lines = []
    summary_lines.append("=== SINDy inspect summary ===")
    summary_lines.append(f"Trajectory shape: {traj.shape}")
    summary_lines.append(f"Mean std: {float(np.mean(stds))}")
    summary_lines.append(f"Mean amp: {float(np.mean(amps))}")
    summary_lines.append(f"Top-5 std genes: {[(names[i], float(stds[i])) for i in np.argsort(stds)[-5:][::-1]]}")
    summary_lines.append(f"Top-5 amp genes: {[(names[i], float(amps[i])) for i in np.argsort(amps)[-5:][::-1]]}")

    # プロット (autoscale vs fixed ±3σ) を保存
    t = np.arange(T)
    for i, n in enumerate(names):
        fig, axs = plt.subplots(1, 2, figsize=(10, 3))
        axs[0].plot(t, traj[:, i], marker="o", linewidth=1)
        axs[0].set_title(f"{n} (autoscale)")
        m = traj[:, i].mean()
        s = traj[:, i].std() + 1e-12
        axs[1].plot(t, traj[:, i], marker="o", linewidth=1)
        axs[1].set_ylim(m - 3*s, m + 3*s)
        axs[1].set_title(f"{n} (±3σ)")
        safe_name = str(n).replace("/", "_").replace(" ", "_")
        p = os.path.join(out_dir, f"{prefix}_compare_{i}_{safe_name}.png")
        try:
            plt.tight_layout()
            plt.savefig(p, dpi=150, bbox_inches='tight')
        except Exception as e:
            log(f"Failed to save flatness plot {p}: {e}")
        finally:
            plt.close()
    log(f"Flatness plots saved to: {out_dir}")

    summary_path = os.path.join(out_dir, "summary.txt")
    append_summary_to_file(summary_path, summary_lines)
    return {"stats_path": stats_path, "summary_path": summary_path, "stds": stds, "amps": amps}

def load_sindy_bundle(bundle_dir):
    """
    Load the best SINDy model together with its scaler and config bundle.
    Returns a dict with keys: model, scaler, cfg, model_path, scaler_path, cfg_path
    """
    model_path = os.path.join(bundle_dir, "sindy_best_model.pkl")
    scaler_path = os.path.join(bundle_dir, "sindy_best_scaler.pkl")
    cfg_path = os.path.join(bundle_dir, "sindy_best_cfg.json")

    bundle = {
        "model": None,
        "scaler": None,
        "cfg": None,
        "model_path": model_path,
        "scaler_path": scaler_path,
        "cfg_path": cfg_path,
    }

    if os.path.exists(model_path):
        bundle["model"] = load_sindy_model(model_path)

    if os.path.exists(scaler_path):
        try:
            with open(scaler_path, "rb") as fh:
                bundle["scaler"] = pickle.load(fh)
            log(f"SINDy scaler loaded from {scaler_path}")
        except Exception as e:
            log(f"Failed to load scaler from {scaler_path}: {e}")

    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as fh:
                bundle["cfg"] = json.load(fh)
            log(f"SINDy cfg loaded from {cfg_path}")
        except Exception as e:
            log(f"Failed to load cfg from {cfg_path}: {e}")

    return bundle


def append_summary_to_file(summary_path, lines):
    """
    Append bundle-aware inspect/validation summary lines to summary.txt.
    """
    try:
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    except Exception:
        pass

    try:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write("\n")
            for line in lines:
                fh.write(str(line) + "\n")
    except Exception as e:
        log(f"Failed to append summary to summary.txt: {e}")


def validate_sindy_by_integration(model_sindy, X0, t_vals, true_traj, out_dir=OUT_DIR, name="sindy_validation", scaler=None, scale_flag=False):
    """
    model_sindy: fitted pysindy model
    X0: initial condition shape [n_vars] OR [1, n_vars]
    t_vals: 1D numpy array
    true_traj: numpy array [T, n_vars]
    scaler: optional sklearn StandardScaler fitted on training data (if model was trained on scaled data)
    scale_flag: if True and scaler is None, this function will fit a scaler on true_traj (WARNING: potential data leakage).
    Returns: dict with mse, r2, simulated (in original unscaled space)
    Saves per-variable comparison plots and metrics JSON in out_dir.
    """
    from scipy.integrate import odeint as sp_odeint
    import json
    from sklearn.preprocessing import StandardScaler

    X0 = np.array(X0).ravel()
    t_vals = np.array(t_vals)
    true_traj = np.array(true_traj)

    used_scaler = None
    if scale_flag:
        if scaler is not None:
            used_scaler = scaler
        else:
            used_scaler = StandardScaler().fit(true_traj)
            log("Warning: validate_sindy_by_integration is fitting a scaler on the true trajectory (possible data leakage).")

    try:
        if used_scaler is not None:
            traj_scaled = used_scaler.transform(true_traj)
            X0_scaled = traj_scaled[0:1, :].ravel()

            def f_scaled(x, t):
                x_row = x.reshape(1, -1)
                dx_scaled = model_sindy.predict(x_row)
                return dx_scaled.ravel()

            sim_scaled = sp_odeint(f_scaled, X0_scaled, t_vals)
            sim = used_scaler.inverse_transform(sim_scaled)
        else:
            def f_raw(x, t):
                x_row = x.reshape(1, -1)
                dx = model_sindy.predict(x_row)
                return dx.ravel()

            sim = sp_odeint(f_raw, X0, t_vals)
    except Exception as e:
        log(f"SINDy integration failed: {e}")
        return {"error": str(e)}

    mse = float(np.mean((sim - true_traj) ** 2))
    ss_res = float(np.sum((true_traj - sim) ** 2))
    ss_tot = float(np.sum((true_traj - np.mean(true_traj, axis=0)) ** 2)) + 1e-12
    r2 = 1 - ss_res / ss_tot

    nvars = true_traj.shape[1]
    os.makedirs(out_dir, exist_ok=True)
    for i in range(nvars):
        plt.figure(figsize=(6, 3))
        plt.plot(t_vals, true_traj[:, i], label="true", linewidth=2)
        plt.plot(t_vals, sim[:, i], label="sindy_sim", linestyle="--", linewidth=1)
        plt.title(f"{name}_var{i}")
        plt.legend()
        p = os.path.join(out_dir, f"{name}_var{i}.png")
        plt.savefig(p, dpi=150, bbox_inches='tight')
        plt.close()

    metrics = {"mse": float(mse), "r2": float(r2)}
    metrics_path = os.path.join(out_dir, f"{name}_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    log(f"SINDy integration metrics saved to {metrics_path} (mse={mse:.6e}, r2={r2:.6f})")
    return {"mse": mse, "r2": r2, "simulated": sim}


def ablation_runner(pipeline_fn, configs, out_base="results_ablation", seed=42):
    """
    pipeline_fn: callable(config, out_dir) -> metrics dict
      - This function should run the pipeline with the given config and save outputs to out_dir.
      - It must return a dict of metrics.
    configs: list of dicts (each an ablation config)
    out_base: base directory to save results
    """
    os.makedirs(out_base, exist_ok=True)
    results = []
    for i, cfg in enumerate(configs):
        name = cfg.get("name", f"run_{i}")
        out_dir = os.path.join(out_base, name)
        os.makedirs(out_dir, exist_ok=True)
        np.random.seed(seed)
        import random
        random.seed(seed)
        try:
            log(f"Ablation run {i+1}/{len(configs)}: {name}")
            metrics = pipeline_fn(cfg, out_dir)
            metrics["config"] = cfg
            metrics["out_dir"] = out_dir
            results.append(metrics)
            # save metrics per run
            import json
            with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
                json.dump(metrics, fh, indent=2)
        except Exception as e:
            log(f"Ablation run {name} failed: {e}")
            results.append({"config": cfg, "error": str(e)})
    # save summary
    import json
    with open(os.path.join(out_base, "summary_ablation.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    log(f"Ablation runs completed. Summary at {os.path.join(out_base, 'summary_ablation.json')}")
    return results


# ---------------------------------------------------------------------
# CLI: 簡易コマンドライン実行サポート
# 例:
#   python train_timeseries_uncertainty_merged.py --inspect
#   python train_timeseries_uncertainty_merged.py --validate
#   python train_timeseries_uncertainty_merged.py --ablation
# ---------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Merged timeseries pipeline utilities")
    parser.add_argument("--inspect", action="store_true", help="Run trajectory flatness inspection and save outputs")
    parser.add_argument("--validate", action="store_true", help="Run SINDy integration validation (requires model_sindy in scope)")
    parser.add_argument("--ablation", action="store_true", help="Placeholder to run ablation (requires user-provided pipeline function)")
    args = parser.parse_args()

    # Attempt to run inspect on current selected_traj if available
    if args.inspect:
        try:
            # selected_traj is defined earlier in the script as subset used for SINDy
            inspect_traj_flatness(selected_traj, gene_names=list(adata_train.var_names[:selected_gene_count]), out_dir=OUT_DIR, prefix="selected_traj_flatness")
        except Exception as e:
            log(f"inspect failed: {e}")

    if args.validate:
        try:
            # Bundle-first validation summary: prefer the saved model/scaler/config bundle.
            model_to_validate = None
            scaler_to_validate = None
            scale_flag_to_validate = False
            cfg_to_validate = None
            bundle_loaded = False
            summary_lines = []

            bundle = None
            if 'load_sindy_bundle' in globals():
                try:
                    bundle = load_sindy_bundle(OUT_DIR)
                except Exception as e:
                    log(f"Failed to load SINDy bundle from OUT_DIR: {e}")

            if bundle is not None and bundle.get("model") is not None:
                model_to_validate = bundle["model"]
                scaler_to_validate = bundle.get("scaler", None)
                cfg_to_validate = bundle.get("cfg", None)
                try:
                    if isinstance(cfg_to_validate, dict):
                        scale_flag_to_validate = bool(cfg_to_validate["stats"]["cfg"]["scale"])
                    else:
                        scale_flag_to_validate = False
                except Exception:
                    scale_flag_to_validate = False
                bundle_loaded = True
                log("=== SINDy validate summary ===")
                log("SINDy bundle loaded successfully.")
                summary_lines.append("=== SINDy validate summary ===")
                summary_lines.append("SINDy bundle loaded successfully.")
                if isinstance(cfg_to_validate, dict):
                    try:
                        cfg_inner = cfg_to_validate.get("stats", {}).get("cfg", {})
                        log(f"Best config: {cfg_inner}")
                        summary_lines.append(f"Best config: {cfg_inner}")
                    except Exception:
                        log(f"Best config: {cfg_to_validate}")
                        summary_lines.append(f"Best config: {cfg_to_validate}")
                log(f"Scaler loaded: {'yes' if scaler_to_validate is not None else 'no'}")
                log(f"Scale flag: {scale_flag_to_validate}")
                summary_lines.append(f"Scaler loaded: {'yes' if scaler_to_validate is not None else 'no'}")
                summary_lines.append(f"Scale flag: {scale_flag_to_validate}")
            else:
                # Fallback: use in-memory model if available
                if 'model_sindy' in globals() and model_sindy is not None:
                    model_to_validate = model_sindy
                    log("Using in-memory model_sindy for validation.")
                else:
                    # try loading best saved model
                    candidate_path = os.path.join(OUT_DIR, "sindy_best_model.pkl")
                    if os.path.exists(candidate_path):
                        model_to_validate = load_sindy_model(candidate_path)
                    else:
                        # try legacy MODEL_SAVE_PATH variable
                        if 'MODEL_SAVE_PATH' in globals() and MODEL_SAVE_PATH is not None and os.path.exists(MODEL_SAVE_PATH):
                            model_to_validate = load_sindy_model(MODEL_SAVE_PATH)

            if model_to_validate is None:
                log("No SINDy model available to validate (in-memory or on-disk).")
                summary_lines.append("No SINDy model available to validate (in-memory or on-disk).")
            else:
                # use first timepoint as initial condition and full selected_traj as true trajectory
                X0 = selected_traj[0:1, :]
                res = validate_sindy_by_integration(
                    model_to_validate,
                    X0,
                    tvals,
                    selected_traj,
                    out_dir=OUT_DIR,
                    name="sindy_validation_selected",
                    scaler=scaler_to_validate,
                    scale_flag=scale_flag_to_validate,
                )
                log("=== SINDy validate summary ===")
                log(f"Validation MSE: {res.get('mse')}")
                log(f"Validation R^2: {res.get('r2')}")
                summary_lines.append("=== SINDy validate summary ===")
                summary_lines.append(f"Validation MSE: {res.get('mse')}")
                summary_lines.append(f"Validation R^2: {res.get('r2')}")
                if not bundle_loaded:
                    log(f"Validation result: {res}")
                summary_path = os.path.join(OUT_DIR, "summary.txt")
                append_summary_to_file(summary_path, summary_lines)
        except Exception as e:
            log(f"validate failed: {e}")

    if args.ablation:
        log("Ablation entrypoint invoked. Please call ablation_runner with a pipeline function from your environment.")
        # Example of constructing configs (user can edit)
        example_configs = [
            {"name": "thresh_1e-2_smoothed_scale", "threshold": 1e-2, "diff": "smoothed", "scale": True},
            {"name": "thresh_1e-4_smoothed_noscale", "threshold": 1e-4, "diff": "smoothed", "scale": False},
        ]
        log(f"Example ablation configs prepared (not executed). To run them programmatically, call ablation_runner(pipeline_fn, configs, out_base='results_ablation')")
