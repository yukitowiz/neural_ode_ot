# %% [markdown]
# # ヒト脳遺伝子発現データの時系列ダイナミクス推定と新規マーカー探索
# 1. データのロードとハイブリッド表現学習 (過分散に強いHuber Lossを使用)
# 2. 潜在空間での最適輸送(OT)
# 3. 生成モデルの学習: Bayesian Neural ODE, CNF, Flow Matching
# 4. 定量的評価: Earth Mover's Distance, Marker Correlation, SINDy R^2
# 5. [生物学的発見] 既知マーカーと「正の相関」「負の相関」を持つ遺伝子群の探索と解釈
# 6. SINDyによる方程式抽出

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

# 結果保存用ディレクトリ
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = f"./results_{timestamp}"
os.makedirs(OUT_DIR, exist_ok=True)
# ==========================================

# %% [markdown]
# ### 1. データの準備 (モック生成またはロード)

# %%
def to_tensor(X_mat):
    if scipy.sparse.issparse(X_mat):
        return torch.tensor(X_mat.toarray(), dtype=torch.float32)
    return torch.tensor(X_mat, dtype=torch.float32)

if os.path.exists(GTEX_ALL_H5AD) and os.path.exists(GTEX_BRAIN_H5AD):
    adata_all = ad.read_h5ad(GTEX_ALL_H5AD)
    adata_brain = ad.read_h5ad(GTEX_BRAIN_H5AD)
else:
    print("デモ用のモックデータを生成します...")
    n_samples, n_genes = 2000, 500
    lam = np.random.gamma(shape=2.0, scale=2.0, size=(n_samples, n_genes))
    X = np.random.poisson(lam=lam).astype(np.float32)

    tissues_tuple = ('Brain', 'Liver', 'Heart', 'Skin', 'Muscle')
    obs = pd.DataFrame({
        'age_numerical': np.random.uniform(0, 80, n_samples),
        'tissue': np.random.choice(tissues_tuple, n_samples, p=(0.2, 0.2, 0.2, 0.2, 0.2))
    })
    var_df = pd.DataFrame(index=[f"Gene_{i}" for i in range(n_genes)])
    # 神経可塑性マーカー(BDNF等)と炎症/抑制マーカー(GFAP等)を混在させる
    mock_markers = list(("BDNF", "CAMK2A", "DCX", "GFAP", "AIF1", "REST", "APE1"))
    for i, m_gene in enumerate(mock_markers):
        if i < n_genes: var_df.rename(index={f"Gene_{i}": m_gene}, inplace=True)

    adata_all = ad.AnnData(X=X, obs=obs, var=var_df)
    sc.pp.normalize_total(adata_all, target_sum=1e4)
    sc.pp.log1p(adata_all)
    adata_brain = adata_all[adata_all.obs['tissue'] == 'Brain'].copy()

adata_brain = adata_brain[adata_brain.obs.sort_values('age_numerical').index].copy()
test_mask = (adata_brain.obs['age_numerical'] >= 30.0) & (adata_brain.obs['age_numerical'] <= 40.0)

adata_train = adata_brain[~test_mask].copy()
adata_test = adata_brain[test_mask].copy()

t_train = torch.tensor(adata_train.obs['age_numerical'].values, dtype=torch.float32)
x_train = to_tensor(adata_train.X)
t_test = torch.tensor(adata_test.obs['age_numerical'].values, dtype=torch.float32)
x_test_true = to_tensor(adata_test.X)

# %% [markdown]
# ### 2. ロバスト表現学習 (Autoencoder with Huber Loss)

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
# ### 3. 最適輸送(OT)による潜在空間上の軌道構築

# %%
num_bins = 5
age_bins = np.digitize(t_train.numpy(), bins=np.histogram_bin_edges(t_train.numpy(), bins=num_bins))
unique_bins = np.unique(age_bins)

Z_binned = [z_train_tensor[age_bins == b].numpy() for b in unique_bins]
t_binned = [t_train[age_bins == b].mean().item() for b in unique_bins]

reg = 0.1
ot_trajectories_z = list()
current_Z = Z_binned[int(0)]
ot_trajectories_z.append(current_Z)

for i in range(len(unique_bins) - 1):
    Z1, Z2 = current_Z, Z_binned[i+1]
    a, b = np.ones(len(Z1))/len(Z1), np.ones(len(Z2))/len(Z2)
    M = cdist(Z1, Z2, metric='sqeuclidean')
    if M.max() > 0: M /= M.max()
    P = ot.sinkhorn(a, b, M, reg)
    Z1_mapped = (P / a[:, None]) @ Z2
    ot_trajectories_z.append(Z1_mapped)
    current_Z = Z1_mapped

ot_trajectories_z = torch.tensor(np.array(ot_trajectories_z), dtype=torch.float32)
t_tensor = torch.tensor(t_binned, dtype=torch.float32)

z0 = ot_trajectories_z[int(0)]

# %% [markdown]
# ### 4. 生成モデルの学習 (Bayesian Neural ODE)

# %%
class VectorFieldNet(nn.Module):
    def __init__(self, dim, dropout_p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 64), nn.Tanh(), nn.Dropout(p=dropout_p), nn.Linear(64, dim))
    def forward(self, t, z): return self.net(z)

node_vf = VectorFieldNet(hidden_dim)
opt_node = optim.Adam(node_vf.parameters(), lr=1e-3)
for _ in tqdm(range(150), desc="NODE Training"):
    opt_node.zero_grad()
    pred_z = odeint(node_vf, z0, t_tensor, method='rk4')
    loss = F.smooth_l1_loss(pred_z, ot_trajectories_z)
    loss.backward()
    opt_node.step()

n_samples = 30
t_continuous = torch.linspace(t_tensor.min().item(), t_tensor.max().item(), steps=50)

node_vf.train()
predictions_z = list()
with torch.no_grad():
    for _ in range(n_samples):
        # 始点の確率分布化 (Aleatoric Uncertainty)
        z0_sampled = z0 + z0.std(dim=0)*0.1*torch.randn_like(z0)
        pred_z_sample = odeint(node_vf, z0_sampled, t_continuous, method='rk4')
        predictions_z.append(pred_z_sample.unsqueeze(int(0)))

pred_z_tensor = torch.cat(predictions_z, dim=0)
with torch.no_grad():
    # keep the sample dimension: shape -> [n_samples, time_steps, cells, hidden_dim]
    pred_x_node_samples = model_hybrid.decode(pred_z_tensor)  # shape -> [n_samples, time_steps, cells, genes]
    # mean over samples to get an aggregate trajectory: [time_steps, cells, genes]
    pred_x_node = pred_x_node_samples.mean(dim=0).numpy()

mean_pred_x = pred_x_node_samples.mean(dim=(0, 2)).numpy()
std_pred_x = pred_x_node_samples.std(dim=(0, 2)).numpy()

# %% [markdown]
# ### 5. 定量的・生物学的評価

# %%
test_ages_unique = np.unique(t_test.numpy())
raw_test_means = np.array([x_test_true[t_test == age].mean(dim=0).numpy() for age in test_ages_unique])

def evaluate_wasserstein(pred_x_traj, target_x_dist):
    pred_midpoint = pred_x_traj[len(pred_x_traj)//2]
    return wasserstein_distance(pred_midpoint.flatten(), target_x_dist.numpy().flatten())

def evaluate_smoothness(traj):
    traj_mean = traj.mean(axis=1)
    d2x = np.diff(traj_mean, n=2, axis=0)
    return np.linalg.norm(d2x)

target_markers = list(("BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"))
marker_idx = [adata_train.var_names.get_loc(g) for g in target_markers if g in adata_train.var_names]

w_dist_node = evaluate_wasserstein(pred_x_node, x_test_true)
smoothness_node = evaluate_smoothness(pred_x_node)

print(f"\nNeural ODE -> EMD: {w_dist_node:.4f} | Smoothness: {smoothness_node:.4f}")

# %% [markdown]
# ### 6. 【生物学的発見】軌道相関に基づく 正・負の制御モジュールの探索
# ターゲット遺伝子と「正の相関(共発現)」および「負の相関(拮抗・抑制)」を持つ遺伝子群を抽出します。
# 負の相関を持つ遺伝子は、可塑性の低下を引き起こす老化・炎症のドライバー(REST等)の候補となります。

# %%
available_genes = [g for g in target_markers if g in adata_train.var_names]
if len(available_genes) == int(0):
    available_genes = list((adata_train.var_names[int(0)],))

print("\n=== 軌道の相関分析による共発現・抑制モジュールの探索 ===")

for marker in available_genes:
    marker_idx = adata_train.var_names.get_loc(marker)
    marker_traj = mean_pred_x[:, marker_idx]

    correlations = list()
    for i in range(num_genes):
        if i == marker_idx:
            correlations.append(0.0)
            continue
        traj_i = mean_pred_x[:, i]
        if np.std(traj_i) > 1e-6 and np.std(marker_traj) > 1e-6:
            corr, _ = pearsonr(marker_traj, traj_i)
        else:
            corr = 0.0
        correlations.append(corr)

    correlations = np.array(correlations)

    top_k = int(3)
    # 正の相関 (Positive Correlates: 共発現モジュール)
    pos_indices = np.argsort(correlations)[-top_k:][::-1]
    # 負の相関 (Negative Correlates: 拮抗・抑制モジュール)
    neg_indices = np.argsort(correlations)[:top_k]

    print(f"\n[{marker}] との相関分析:")
    print("  [+] 正の相関 (共発現・可塑性維持候補):")
    for idx in pos_indices:
        print(f"      - {adata_train.var_names[idx]} (r = {correlations[idx]:.4f})")
    print("  [-] 負の相関 (老化ドライバー・抑制因子候補):")
    for idx in neg_indices:
        print(f"      - {adata_train.var_names[idx]} (r = {correlations[idx]:.4f})")

    # --- Z-score軌道の対比プロット ---
    fig, ax = plt.subplots(figsize=(10, 5))

    marker_mean_val = np.mean(marker_traj)
    marker_std_val = np.std(marker_traj) + 1e-8
    marker_traj_norm = (marker_traj - marker_mean_val) / marker_std_val

    ax.plot(t_continuous.numpy(), marker_traj_norm, color='black', linewidth=4, label=f'{marker} (Target)')

    # 正の相関遺伝子を青系でプロット
    blues = list(('blue', 'cornflowerblue', 'cyan'))
    for i, idx in enumerate(pos_indices):
        sim_traj = mean_pred_x[:, idx]
        sim_traj_norm = (sim_traj - np.mean(sim_traj)) / (np.std(sim_traj) + 1e-8)
        ax.plot(t_continuous.numpy(), sim_traj_norm, color=blues[i], linestyle='-',
                 label=f'{adata_train.var_names[idx]} (Pos, r={correlations[idx]:.2f})')

    # 負の相関遺伝子を赤系でプロット
    reds = list(('red', 'salmon', 'lightcoral'))
    for i, idx in enumerate(neg_indices):
        neg_traj = mean_pred_x[:, idx]
        neg_traj_norm = (neg_traj - np.mean(neg_traj)) / (np.std(neg_traj) + 1e-8)
        ax.plot(t_continuous.numpy(), neg_traj_norm, color=reds[i], linestyle='--',
                 label=f'{adata_train.var_names[idx]} (Neg, r={correlations[idx]:.2f})')

    ax.set_title(f'Trajectory Correlation with {marker} (Z-score normalized)')
    ax.set_xlabel('Age (Numerical)')
    ax.set_ylabel('Normalized Expression Level')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.6)

    filename_corr = f"{OUT_DIR}/correlation_with_{marker}.png"
    plt.savefig(filename_corr, dpi=300, bbox_inches='tight')
    plt.close()

# %% [markdown]
# ### 7. SINDy による支配方程式の抽出
# %%
print("\n=== SINDy への接続性評価と支配方程式の抽出 ===")
poly_library = ps.PolynomialLibrary(degree=2, include_interaction=False)
optimizer_sindy = ps.STLSQ(threshold=0.01, alpha=0.05)

# 上位3遺伝子でSINDyをフィッティング
target_genes_idx = np.arange(min(3, num_genes))
model_sindy = ps.SINDy(optimizer=optimizer_sindy, feature_library=poly_library)
traj_mean_node = pred_x_node.mean(axis=1)

try:
    model_sindy.fit(traj_mean_node[:, :3], t=t_continuous.numpy())
    r2 = model_sindy.score(traj_mean_node[:, :3], t=t_continuous.numpy())
    print(f"Neural ODE -> SINDy Fit R^2 Score: {r2:.4f}")
    model_sindy.print()
except Exception as e:
    print(f"SINDy Fit Failed: {e}")
