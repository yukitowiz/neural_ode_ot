# %% [markdown]
# # ヒト脳遺伝子発現データの時系列ダイナミクス推定と因果探索
# 1. ハイブリッド表現学習 (Correlation Loss を導入しモード崩壊を防止)
# 2. 潜在空間での最適輸送(OT)
# 3. Bayesian Neural ODE の学習
# 4. 定量的評価 (EMD, Smoothness, Manifold Continuity)
# 5. [生物学的発見] Granger因果性とSINDy係数を用いた、相関を超えた新規遺伝子の探索

# %%
import os
from datetime import datetime
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchdiffeq import odeint
import torchsde
import ot
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance, pearsonr
import pysindy as ps
from statsmodels.tsa.stattools import grangercausalitytests
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# ユーザー設定
# ==========================================
GTEX_ALL_H5AD = "./data/gtex.h5ad"
GTEX_BRAIN_H5AD = "./data/gtex_brain.h5ad"

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = f"./results_causal_{timestamp}"
os.makedirs(OUT_DIR, exist_ok=True)
print(f"結果保存ディレクトリ: {OUT_DIR}")
# ==========================================

# %% [markdown]
# ### 1. データの準備

# %%
def to_tensor(X_mat):
    if scipy.sparse.issparse(X_mat):
        return torch.tensor(X_mat.toarray(), dtype=torch.float32)
    return torch.tensor(X_mat, dtype=torch.float32)

if os.path.exists(GTEX_ALL_H5AD) and os.path.exists(GTEX_BRAIN_H5AD):
    adata_all = ad.read_h5ad(GTEX_ALL_H5AD)
    adata_brain = ad.read_h5ad(GTEX_BRAIN_H5AD)
else:
    print("デモ用データを生成します...")
    n_samples, n_genes = 2000, 100
    lam = np.random.gamma(shape=2.0, scale=2.0, size=(n_samples, n_genes))
    X = np.random.poisson(lam=lam).astype(np.float32)

    tissues_tuple = ('Brain', 'Liver', 'Heart', 'Skin', 'Muscle')
    obs = pd.DataFrame({
        'age_numerical': np.random.uniform(0, 80, n_samples),
        'tissue': np.random.choice(tissues_tuple, n_samples, p=(0.2, 0.2, 0.2, 0.2, 0.2))
    })
    var_df = pd.DataFrame(index=[f"Gene_{i}" for i in range(n_genes)])

    known_markers = list(("BDNF", "CAMK2A", "DCX", "GFAP", "AIF1", "REST", "APE1"))
    for i, m_gene in enumerate(known_markers):
        if i < n_genes: var_df.rename(index={f"Gene_{i}": m_gene}, inplace=True)

    adata_all = ad.AnnData(X=X, obs=obs, var=var_df)
    sc.pp.normalize_total(adata_all, target_sum=1e4)
    sc.pp.log1p(adata_all)
    adata_brain = adata_all[adata_all.obs['tissue'] == 'Brain'].copy()

# 欠損区間のシミュレーション
adata_brain = adata_brain[adata_brain.obs.sort_values('age_numerical').index].copy()
test_mask = (adata_brain.obs['age_numerical'] >= 30.0) & (adata_brain.obs['age_numerical'] <= 40.0)

adata_train = adata_brain[~test_mask].copy()
adata_test = adata_brain[test_mask].copy()

t_train = torch.tensor(adata_train.obs['age_numerical'].values, dtype=torch.float32)
x_train = to_tensor(adata_train.X)
t_test = torch.tensor(adata_test.obs['age_numerical'].values, dtype=torch.float32)
x_test_true = to_tensor(adata_test.X)

# %% [markdown]
# ### 2. ロバスト表現学習 (Correlation Loss を追加した Autoencoder)
# モード崩壊（すべての出力が平均値になる現象）を防ぐため、
# MSEに加えて遺伝子間の相関関係（分散）を維持する損失を導入します。

# %%
def batch_pearson_loss(pred, target):
    # バッチ内の各遺伝子の分散・共分散を計算し、相関を維持させる損失
    pred_mean = pred.mean(dim=1, keepdim=True)
    target_mean = target.mean(dim=1, keepdim=True)
    pred_centered = pred - pred_mean
    target_centered = target - target_mean

    cov = (pred_centered * target_centered).mean(dim=1)
    pred_var = pred_centered.var(dim=1) + 1e-8
    target_var = target_centered.var(dim=1) + 1e-8

    corr = cov / torch.sqrt(pred_var * target_var)
    return 1.0 - corr.mean()

class RobustCellAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + 1, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, hidden_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, input_dim)
        )
    def encode(self, x, t): return self.encoder(torch.cat([x, t], dim=-1))
    def decode(self, z): return self.decoder(z)

x_brn = x_train.unsqueeze(int(0))
t_brn = t_train.unsqueeze(int(0)).unsqueeze(int(-1))
_, _, num_genes = x_brn.shape
hidden_dim = int(64)

model_hybrid = RobustCellAutoencoder(input_dim=num_genes, hidden_dim=hidden_dim)
opt_hybrid_ft = optim.Adam(model_hybrid.parameters(), lr=1e-3)

for epoch in tqdm(range(50), desc="Autoencoder Training"):
    opt_hybrid_ft.zero_grad()
    pred_x = model_hybrid.decode(model_hybrid.encode(x_brn, t_brn))

    # MSEと相関ロスのハイブリッド
    loss_mse = F.mse_loss(pred_x, x_brn)
    loss_corr = batch_pearson_loss(pred_x.squeeze(int(0)), x_brn.squeeze(int(0)))
    loss_total = loss_mse + 0.1 * loss_corr

    loss_total.backward()
    opt_hybrid_ft.step()

model_hybrid.eval()
with torch.no_grad():
    z_train_tensor = model_hybrid.encode(x_brn, t_brn).squeeze(int(0))

# %% [markdown]
# ### 3. 最適輸送(OT)と Bayesian Neural ODE による軌道推論

# %%
num_bins = 5
age_bins = np.digitize(t_train.numpy(), bins=np.histogram_bin_edges(t_train.numpy(), bins=num_bins))
unique_bins = np.unique(age_bins)

Z_binned = [z_train_tensor[age_bins == b].numpy() for b in unique_bins]
t_binned = [t_train[age_bins == b].mean().item() for b in unique_bins]

ot_trajectories_z = [Z_binned[int(0)]]
current_Z = Z_binned[int(0)]

for i in range(len(unique_bins) - 1):
    Z1, Z2 = current_Z, Z_binned[i+1]
    a, b = np.ones(len(Z1))/len(Z1), np.ones(len(Z2))/len(Z2)
    M = cdist(Z1, Z2, metric='sqeuclidean')
    if M.max() > 0: M /= M.max()
    P = ot.sinkhorn(a, b, M, 0.1)
    current_Z = (P / a[:, None]) @ Z2
    ot_trajectories_z.append(current_Z)

ot_trajectories_z = torch.tensor(np.array(ot_trajectories_z), dtype=torch.float32)
t_tensor = torch.tensor(t_binned, dtype=torch.float32)
z0 = ot_trajectories_z[int(0)]

# Neural ODE
class VectorFieldNet(nn.Module):
    def __init__(self, dim, dropout_p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 64), nn.Tanh(), nn.Dropout(p=dropout_p), nn.Linear(64, dim))
    def forward(self, t, z): return self.net(z)

node_vf = VectorFieldNet(hidden_dim)
opt_node = optim.Adam(node_vf.parameters(), lr=1e-3)
for _ in tqdm(range(100), desc="NODE Training"):
    opt_node.zero_grad()
    pred_z = odeint(node_vf, z0, t_tensor, method='rk4')
    loss = F.mse_loss(pred_z, ot_trajectories_z)
    loss.backward()
    opt_node.step()

# 高解像度での連続軌道推論 (100ステップ)
t_continuous = torch.linspace(t_tensor.min().item(), t_tensor.max().item(), steps=100)
node_vf.train()
predictions_z = list()
with torch.no_grad():
    for _ in range(30):
        z0_sampled = z0 + z0.std(dim=0)*0.1*torch.randn_like(z0)
        predictions_z.append(odeint(node_vf, z0_sampled, t_continuous, method='rk4').unsqueeze(int(0)))

pred_z_tensor = torch.cat(predictions_z, dim=0).mean(dim=0)
with torch.no_grad():
    # Shape: [time_steps, cells, genes] -> 細胞平均をとって [time_steps, genes]
    pred_x_mean = model_hybrid.decode(pred_z_tensor).mean(dim=1).numpy()

# 定量評価
test_ages_unique = np.unique(t_test.numpy())
w_dist = wasserstein_distance(pred_x_mean[len(pred_x_mean)//2].flatten(), x_test_true.numpy().flatten())
smoothness = np.linalg.norm(np.diff(pred_x_mean, n=2, axis=0))

# 多様体連続性評価 (Manifold Continuity, scTRAM inspired)
# 予測軌道が完全に平坦(分散0)に崩壊していないかを評価。大きいほど生物学的変化を保持している。
traj_variance = np.var(pred_x_mean, axis=0).mean()

print(f"\n[評価] EMD(補完精度): {w_dist:.4f}, Smoothness(SINDy適性): {smoothness:.4f}")
print(f"[評価] Manifold Continuity (Trajectory Variance): {traj_variance:.4e}")

# %% [markdown]
# ### 4. 厳密な分散フィルタリングと、正負の相関モジュール探索
# 計算アーティファクト(Zスコアでノイズが拡大しr=1.00になる現象)を防ぐため、
# まず分散が極端に小さい(平坦な)遺伝子を除外してからピアソン相関を計算します。

# %%
print("\n=== 相関分析 (モード崩壊遺伝子を除外) ===")
target_gene = "BDNF"

if target_gene in adata_train.var_names:
    target_idx = adata_train.var_names.get_loc(target_gene)
    marker_traj = pred_x_mean[:, target_idx]

    correlations = list()
    valid_genes_mask = list()

    # ノイズ拡大防止のための分散閾値
    variance_threshold = 1e-4

    for i in range(num_genes):
        traj_i = pred_x_mean[:, i]

        # 分散が閾値以下の遺伝子(フラットな軌道)は計算対象から除外
        if i == target_idx or np.var(traj_i) < variance_threshold or np.var(marker_traj) < variance_threshold:
            correlations.append(0.0)
            valid_genes_mask.append(False)
            continue

        corr, _ = pearsonr(marker_traj, traj_i)
        correlations.append(corr)
        valid_genes_mask.append(True)

    correlations = np.array(correlations)

    top_k = int(3)
    pos_indices = np.argsort(correlations)[-top_k:][::-1]
    neg_indices = np.argsort(correlations)[:top_k]

    print(f"\n[{target_gene}] との相関分析:")
    print("  [+] 正の相関 (共発現・可塑性維持候補):")
    for idx in pos_indices:
        if valid_genes_mask[idx]:
            print(f"      - {adata_train.var_names[idx]} (r = {correlations[idx]:.4f})")
    print("  [-] 負の相関 (老化ドライバー・抑制因子候補):")
    for idx in neg_indices:
        if valid_genes_mask[idx]:
            print(f"      - {adata_train.var_names[idx]} (r = {correlations[idx]:.4f})")

# %% [markdown]
# ### 5. 相関を超えた因果探索 (Granger Causality & SINDy)

# %%
if target_gene in adata_train.var_names:
    # 1. SINDy による力学系因果ネットワークの抽出
    poly_library = ps.PolynomialLibrary(degree=1)
    optimizer_sindy = ps.STLSQ(threshold=0.001, alpha=0.01)
    model_sindy = ps.SINDy(optimizer=optimizer_sindy, feature_library=poly_library)

    scaler = StandardScaler()
    pred_x_scaled = scaler.fit_transform(pred_x_mean)

    model_sindy.fit(pred_x_scaled, t=t_continuous.numpy())
    sindy_coefs = model_sindy.coefficients()[target_idx, :]

    # 2. Granger Causality 検定 (Lag=1)
    granger_pvalues = np.ones(num_genes)
    max_lag = int(1)

    for i in tqdm(range(num_genes), desc=f"Granger Causality for {target_gene}"):
        if i == target_idx or not valid_genes_mask[i]: continue
        data_2d = np.vstack([pred_x_scaled[:, target_idx], pred_x_scaled[:, i]]).T
        try:
            res = grangercausalitytests(data_2d, maxlag=[max_lag], verbose=False)
            p_val = res[max_lag][int(0)]['ssr_ftest'][16]
            granger_pvalues[i] = p_val
        except:
            pass

    sindy_importance = np.abs(sindy_coefs[:num_genes])
    granger_score = -np.log10(granger_pvalues + 1e-10)

    s_norm = sindy_importance / (sindy_importance.max() + 1e-8)
    g_norm = granger_score / (granger_score.max() + 1e-8)
    causal_score = s_norm + g_norm

    top_causal_indices = np.argsort(causal_score)[-top_k:][::-1]

    print(f"\n[{target_gene}] の発現変動を直接ドライブしている因果遺伝子トップ {top_k}:")
    for rank, idx in enumerate(top_causal_indices):
        if valid_genes_mask[idx]:
            gene_name = adata_train.var_names[idx]
            s_coef = sindy_coefs[idx]
            g_pval = granger_pvalues[idx]
            direction = "Positive (Activator)" if s_coef > 0 else "Negative (Repressor)"
            print(f"  {rank+1}. {gene_name} | SINDy Coef: {s_coef:+.4f} ({direction}) | Granger p-val: {g_pval:.2e}")

    # 因果関係の可視化 (Bar Chart)
    plt.figure(figsize=(10, 6))
    valid_top = [i for i in top_causal_indices if valid_genes_mask[i]]
    if len(valid_top) > int(0):
        gene_names = [adata_train.var_names[i] for i in valid_top]
        sindy_vals = [sindy_coefs[i] for i in valid_top]
        colors = ['salmon' if val < 0 else 'cornflowerblue' for val in sindy_vals]

        bars = plt.barh(gene_names, sindy_vals, color=colors)
        plt.axvline(0, color='black', linewidth=1)
        plt.title(f"Top Causal Drivers of {target_gene} (SINDy Coefficients)")
        plt.xlabel("Interaction Strength (Negative=Repressor, Positive=Activator)")
        plt.gca().invert_yaxis()
        plt.grid(axis='x', linestyle='--', alpha=0.6)

        filename_causal = f"{OUT_DIR}/causal_drivers_of_{target_gene}.png"
        plt.savefig(filename_causal, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved causal bar chart: {filename_causal}")
else:
    print(f"{target_gene} がデータセットに存在しません。")
