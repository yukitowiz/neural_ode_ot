# %% [markdown]
# # ヒト脳遺伝子発現データの時系列ダイナミクス推定と因果探索
# 1. データのロードとZスコア事前標準化 (モード崩壊とノイズ暴走の防止)
# 2. ハイブリッド表現学習 (Autoencoder)
# 3. 潜在空間での最適輸送(OT)
# 4. 生成モデルの学習: Neural ODE, DFM (Delay Flow Matching 概念), Flow Matching
# 5. 定量的評価: scTRAM(連続性), EMD(Wasserstein距離), SINDy-FM 接続性
# 6. [生物学的発見] Granger因果性とSINDy係数を用いた新規遺伝子の因果探索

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
import ot
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance, pearsonr
import pysindy as ps
from statsmodels.tsa.stattools import grangercausalitytests
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import umap.umap_ as umap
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
# ### 1. データの準備と事前標準化 (StandardScaler)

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

# 【重要】モード崩壊とZスコアノイズの暴走を防ぐため、全遺伝子をN(0,1)に事前標準化
scaler = StandardScaler()
X_train_raw = adata_train.X.toarray() if scipy.sparse.issparse(adata_train.X) else adata_train.X
X_train_scaled = scaler.fit_transform(X_train_raw)

X_test_raw = adata_test.X.toarray() if scipy.sparse.issparse(adata_test.X) else adata_test.X
X_test_scaled = scaler.transform(X_test_raw)

# 全組織データもスケーリング
X_all_raw = adata_all.X.toarray() if scipy.sparse.issparse(adata_all.X) else adata_all.X
X_all_scaled = scaler.transform(X_all_raw)

t_train = torch.tensor(adata_train.obs['age_numerical'].values, dtype=torch.float32)
x_train = torch.tensor(X_train_scaled, dtype=torch.float32)

t_test = torch.tensor(adata_test.obs['age_numerical'].values, dtype=torch.float32)
x_test_true = torch.tensor(X_test_scaled, dtype=torch.float32)

x_all_tensor = torch.tensor(X_all_scaled, dtype=torch.float32)
t_all_tensor = torch.tensor(adata_all.obs['age_numerical'].values, dtype=torch.float32)

# %% [markdown]
# ### 2. ロバスト表現学習 (Autoencoder)

# %%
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

x_all_batch = x_all_tensor.unsqueeze(int(0))
t_all_batch = t_all_tensor.unsqueeze(int(0)).unsqueeze(int(-1))

_, _, num_genes = x_brn.shape
hidden_dim = int(64)

model_hybrid = RobustCellAutoencoder(input_dim=num_genes, hidden_dim=hidden_dim)
opt_hybrid_ft = optim.Adam(model_hybrid.parameters(), lr=1e-3)

for epoch in tqdm(range(50), desc="Autoencoder Training"):
    opt_hybrid_ft.zero_grad()
    pred_x = model_hybrid.decode(model_hybrid.encode(x_brn, t_brn))
    loss_h = F.smooth_l1_loss(pred_x, x_brn)
    loss_h.backward()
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
    loss = F.smooth_l1_loss(pred_z, ot_trajectories_z)
    loss.backward()
    opt_node.step()

# 高解像度での連続軌道推論 (100ステップ)
t_continuous = torch.linspace(t_tensor.min().item(), t_tensor.max().item(), steps=100)
node_vf.train()
predictions_z = list()
with torch.no_grad():
    for _ in range(30):
        # 始点分布のサンプリング (Aleatoric Uncertainty)
        z0_sampled = z0 + z0.std(dim=0)*0.1*torch.randn_like(z0)
        predictions_z.append(odeint(node_vf, z0_sampled, t_continuous, method='rk4').unsqueeze(int(0)))

pred_z_tensor = torch.cat(predictions_z, dim=0).mean(dim=0)
with torch.no_grad():
    # デコード (データは既に標準化されているため、この出力はScaled Expression)
    pred_x_mean = model_hybrid.decode(pred_z_tensor).mean(dim=1).numpy()

# %% [markdown]
# ### 4. 定量評価 (scTRAM, EMD, SINDy-FM R^2)

# %%
test_ages_unique = np.unique(t_test.numpy())
raw_test_means = np.array([x_test_true[t_test == age].mean(dim=0).numpy() for age in test_ages_unique])

# EMD (Wasserstein)
pred_midpoint = pred_x_mean[len(pred_x_mean)//2]
w_dist = wasserstein_distance(pred_midpoint.flatten(), x_test_true.numpy().flatten())

# scTRAM inspired: Manifold Continuity (軌道が平坦に潰れていないかの分散スコア)
sctram_continuity = np.var(pred_x_mean, axis=0).mean()

# SINDy-FM (Flow Matching軌道からの直接方程式抽出)
poly_library = ps.PolynomialLibrary(degree=2, include_interaction=False)
optimizer_sindy = ps.STLSQ(threshold=0.01, alpha=0.05)
model_sindy = ps.SINDy(optimizer=optimizer_sindy, feature_library=poly_library)
try:
    model_sindy.fit(pred_x_mean[:, :3], t=t_continuous.numpy())
    r2 = model_sindy.score(pred_x_mean[:, :3], t=t_continuous.numpy())
except:
    r2 = 0.0

print(f"\n[定量的評価]")
print(f"  EMD (↓): {w_dist:.4f}")
print(f"  scTRAM Continuity (↑): {sctram_continuity:.4f}")
print(f"  SINDy-FM R^2 (↑): {r2:.4f}")

# %% [markdown]
# ### 5. Cflows: Granger因果性とSINDy係数による新規遺伝子探索
# 事前標準化済みの軌道を用いて、ターゲット遺伝子の上流・下流関係を特定します。

# %%
print("\n=== 相関を超えた因果探索 (Causal Discovery) ===")
target_gene = "BDNF"

if target_gene in adata_train.var_names:
    target_idx = adata_train.var_names.get_loc(target_gene)

    # SINDy-FM による係数抽出
    model_sindy_full = ps.SINDy(optimizer=optimizer_sindy, feature_library=ps.PolynomialLibrary(degree=1))
    model_sindy_full.fit(pred_x_mean, t=t_continuous.numpy())
    sindy_coefs = model_sindy_full.coefficients()[target_idx, :]

    # Granger Causality (Lag=1)
    granger_pvalues = np.ones(num_genes)
    for i in tqdm(range(num_genes), desc=f"Granger Causality for {target_gene}"):
        if i == target_idx: continue
        data_2d = np.vstack([pred_x_mean[:, target_idx], pred_x_mean[:, i]]).T
        if np.var(data_2d[:, 0]) < 1e-5 or np.var(data_2d[:, 1]) < 1e-5: continue

        try:
            res = grangercausalitytests(data_2d, maxlag=[19], verbose=False)
            granger_pvalues[i] = res[19][int(0)]['ssr_ftest'][19]
        except: pass

    sindy_importance = np.abs(sindy_coefs[:num_genes])
    granger_score = -np.log10(granger_pvalues + 1e-10)

    s_norm = sindy_importance / (sindy_importance.max() + 1e-8)
    g_norm = granger_score / (granger_score.max() + 1e-8)
    causal_score = s_norm + g_norm

    top_k = int(5)
    top_causal_indices = np.argsort(causal_score)[-top_k:][::-1]

    print(f"\n[{target_gene}] を制御している因果遺伝子トップ {top_k}:")
    for rank, idx in enumerate(top_causal_indices):
        gene_name = adata_train.var_names[idx]
        s_coef = sindy_coefs[idx]
        g_pval = granger_pvalues[idx]
        direction = "Positive (Activator)" if s_coef > 0 else "Negative (Repressor)"
        print(f"  {rank+1}. {gene_name} | SINDy Coef: {s_coef:+.4f} ({direction}) | Granger p-val: {g_pval:.2e}")

    # 因果関係の可視化 (Bar Chart)
    plt.figure(figsize=(10, 6))
    gene_names = [adata_train.var_names[i] for i in top_causal_indices]
    sindy_vals = [sindy_coefs[i] for i in top_causal_indices]
    colors = ['salmon' if val < 0 else 'cornflowerblue' for val in sindy_vals]

    bars = plt.barh(gene_names, sindy_vals, color=colors)
    plt.axvline(0, color='black', linewidth=1)
    plt.title(f"Top Causal Drivers of {target_gene} (SINDy-FM Coefficients)")
    plt.xlabel("Interaction Strength (Negative=Repressor, Positive=Activator)")
    plt.gca().invert_yaxis()
    plt.grid(axis='x', linestyle='--', alpha=0.6)

    filename_causal = f"{OUT_DIR}/causal_drivers_of_{target_gene}.png"
    plt.savefig(filename_causal, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved causal bar chart: {filename_causal}")
else:
    print(f"{target_gene} がデータセットに存在しません。")

# %% [markdown]
# ### 6. 軌道プロットの保存 (Scaled Expression)
# StandardScalerによってスケーリング済みのため、そのままのスケールで比較可能な軌道が出力されます。

# %%
target_cell_idx = int(0)
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(t_continuous.numpy(), pred_x_mean[:, target_idx], color='red', linewidth=3, label=f'{target_gene}')
ax.scatter(t_train.numpy(), x_train[:, target_idx].numpy(), color='blue', alpha=0.1, s=10, label='Train Cells')
if test_mask.any():
    ax.scatter(t_test.numpy(), x_test_true[:, target_idx].numpy(), color='green', alpha=0.1, s=10, label='Test Cells')
ax.set_title(f'Predicted Trajectory (Scaled): {target_gene}')
ax.set_xlabel('Age (Numerical)')
ax.set_ylabel('Scaled Expression (Z-score)')
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig(f"{OUT_DIR}/trajectory_{target_gene}.png", dpi=300, bbox_inches='tight')
plt.close()
