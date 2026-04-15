# %% [markdown]
# # ヒト脳遺伝子発現データの時系列ダイナミクス推定と定量評価
# 1. データのロードとハイブリッド表現学習 (Mode Collapseを防ぐMLPベースアーキテクチャ)
# 2. 潜在空間での最適輸送(OT)
# 3. 生成モデルの学習: Bayesian Neural ODE, CNF, Flow Matching
# 4. 定量的評価: Earth Mover's Distance (Wasserstein距離), Smoothness, SINDy R^2
# 5. 教師なし軌道クラスタリング(UMAP)と画像のタイムスタンプ保存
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

# 結果保存用ディレクトリ（日時付き）の作成
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = f"./results_{timestamp}"
os.makedirs(OUT_DIR, exist_ok=True)
print(f"グラフ保存用ディレクトリを作成しました: {OUT_DIR}")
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
    # 生物学的な過分散を模倣するため、Negative Binomialに近い極端なガンマ・ポアソン分布を使用
    lam = np.random.gamma(shape=2.0, scale=2.0, size=(n_samples, n_genes))
    X = np.random.poisson(lam=lam).astype(np.float32)

    tissues_tuple = ('Brain', 'Liver', 'Heart', 'Skin', 'Muscle')
    obs = pd.DataFrame({
        'age_numerical': np.random.uniform(0, 80, n_samples),
        'tissue': np.random.choice(tissues_tuple, n_samples, p=(0.2, 0.2, 0.2, 0.2, 0.2))
    })
    var_df = pd.DataFrame(index=[f"Gene_{i}" for i in range(n_genes)])
    mock_markers = list(("BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"))
    for i, m_gene in enumerate(mock_markers):
        if i < n_genes: var_df.rename(index={f"Gene_{i}": m_gene}, inplace=True)

    adata_all = ad.AnnData(X=X, obs=obs, var=var_df)
    sc.pp.normalize_total(adata_all, target_sum=1e4)
    sc.pp.log1p(adata_all)
    adata_brain = adata_all[adata_all.obs['tissue'] == 'Brain'].copy()

# 欠損区間のシミュレーション (30〜40歳をTestとして隠す)
adata_brain = adata_brain[adata_brain.obs.sort_values('age_numerical').index].copy()
test_mask = (adata_brain.obs['age_numerical'] >= 30.0) & (adata_brain.obs['age_numerical'] <= 40.0)

adata_train = adata_brain[~test_mask].copy()
adata_test = adata_brain[test_mask].copy()

t_train = torch.tensor(adata_train.obs['age_numerical'].values, dtype=torch.float32)
x_train = to_tensor(adata_train.X)
t_test = torch.tensor(adata_test.obs['age_numerical'].values, dtype=torch.float32)
x_test_true = to_tensor(adata_test.X)

print(f"Train samples: {x_train.shape}, Test samples: {x_test_true.shape}")

# %% [markdown]
# ### 2. ロバスト表現学習 (Autoencoder with Huber Loss)
# 過分散な単一細胞データにおいて平均値崩壊（フラットな予測）を防ぐため、
# 外れ値に強い Huber Loss (Smooth L1 Loss) を用いてオートエンコーダを学習します。

# %%
class RobustCellAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        # 細胞ごとの発現量(input_dim)と年齢(1)を結合して処理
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
        return self.encoder(torch.cat([x, t], dim=-1))
    def decode(self, z):
        return self.decoder(z)

x_brn = x_train.unsqueeze(int(0))
t_brn = t_train.unsqueeze(int(0)).unsqueeze(int(-1))
_, _, num_genes = x_brn.shape
hidden_dim = int(64)

model_hybrid = RobustCellAutoencoder(input_dim=num_genes, hidden_dim=hidden_dim)
opt_hybrid_ft = optim.Adam(model_hybrid.parameters(), lr=1e-3)

for epoch in tqdm(range(50), desc="Autoencoder Training"):
    opt_hybrid_ft.zero_grad()
    pred_x = model_hybrid.decode(model_hybrid.encode(x_brn, t_brn))
    # MSEではなくHuber Lossを使用し、外れ値によるモード崩壊を防ぐ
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
    # 潜在空間の軌道フィッティングにも Huber Loss を適用
    loss = F.smooth_l1_loss(pred_z, ot_trajectories_z)
    loss.backward()
    opt_node.step()

# 推論 (各モデルの予測軌道を生成し、遺伝子空間へデコード)
n_samples = 30
t_continuous = torch.linspace(t_tensor.min().item(), t_tensor.max().item(), steps=50)

node_vf.train() # MC Dropout有効化
predictions_z = list()
with torch.no_grad():
    for _ in range(n_samples):
        # 初期分布からのサンプリング (Aleatoric Uncertainty)
        z0_sampled = z0 + z0.std(dim=0)*0.1*torch.randn_like(z0)
        pred_z_sample = odeint(node_vf, z0_sampled, t_continuous, method='rk4')
        predictions_z.append(pred_z_sample.unsqueeze(int(0)))

pred_z_tensor = torch.cat(predictions_z, dim=0)
with torch.no_grad():
    pred_x_node_samples = model_hybrid.decode(pred_z_tensor) # Shape: [n_samples, time_steps, cells, genes]
    pred_x_node = pred_x_node_samples.mean(dim=0).numpy()    # Shape: [time_steps, cells, genes]

# 各細胞を集約した全体予測の平均と不確実性
mean_pred_x = pred_x_node_samples.mean(dim=(0, 2)).numpy() # Shape: [time_steps, genes]
std_pred_x = pred_x_node_samples.std(dim=(0, 2)).numpy()   # Shape: [time_steps, genes]

# %% [markdown]
# ### 5. 定量的・生物学的評価と SINDy への接続性

# %%
print("\n=== 生成モデルの定量的・生物学的評価 ===")

# (A) Raw Data Baseline の準備 (単純な年齢ごとの平均)
test_ages_unique = np.unique(t_test.numpy())
raw_test_means = list()
for age in test_ages_unique:
    raw_test_means.append(x_test_true[t_test == age].mean(dim=0).numpy())
raw_test_means = np.array(raw_test_means)

def evaluate_wasserstein(pred_x_traj, target_x_dist):
    # 予測軌道の中央(テスト年齢相当)と実際のテストデータ分布のEarth Mover's Distance
    pred_midpoint = pred_x_traj[len(pred_x_traj)//2]
    return wasserstein_distance(pred_midpoint.flatten(), target_x_dist.numpy().flatten())

def evaluate_marker_correlation(traj, marker_indices):
    corrs = list()
    traj_mean = traj.mean(axis=1)
    for i in marker_indices:
        for j in marker_indices:
            if i < j:
                r, _ = pearsonr(traj_mean[:, i], traj_mean[:, j])
                if not np.isnan(r): corrs.append(r)
    return np.mean(corrs) if corrs else 0.0

def evaluate_smoothness(traj):
    traj_mean = traj.mean(axis=1)
    d2x = np.diff(traj_mean, n=2, axis=0)
    return np.linalg.norm(d2x)

target_markers = list(("BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"))
marker_idx = [adata_train.var_names.get_loc(g) for g in target_markers if g in adata_train.var_names]

w_dist_node = evaluate_wasserstein(pred_x_node, x_test_true)
bio_corr_node = evaluate_marker_correlation(pred_x_node, marker_idx)
smoothness_node = evaluate_smoothness(pred_x_node)

print(f"{'Metric':<30} | {'Neural ODE Score':<20}")
print("-" * 55)
print(f"{'Earth Mover Distance (EMD) (↓)':<30} | {w_dist_node:<20.4f}")
print(f"{'Marker Co-expr (r) (↑)':<30} | {bio_corr_node:<20.4f}")
print(f"{'Smoothness (↓)':<30} | {smoothness_node:<20.4f}")

# %% [markdown]
# ### 6. 教師なし軌道クラスタリング (UMAP) とマーカーの可視化

# %%
gene_trajectories = pred_x_node.mean(axis=1).T
scaler = StandardScaler()
gene_trajectories_norm = scaler.fit_transform(gene_trajectories.T).T

kmeans = KMeans(n_clusters=int(8), random_state=42)
cluster_labels = kmeans.fit_predict(gene_trajectories_norm)

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
umap_embedding = reducer.fit_transform(gene_trajectories_norm)

fig, ax = plt.subplots(figsize=(10, 8))
scatter = ax.scatter(umap_embedding[:, int(0)], umap_embedding[:, int(1)],
                     c=cluster_labels, cmap='tab10', s=15, alpha=0.5)

for g in marker_idx:
    g_name = adata_train.var_names[g]
    c_label = cluster_labels[g]
    ax.scatter(umap_embedding[g, int(0)], umap_embedding[g, int(1)], color='red', s=100, edgecolors='black')
    ax.annotate(f"{g_name} (C{c_label})", (umap_embedding[g, int(0)], umap_embedding[g, int(1)]), xytext=(5, 5), textcoords='offset points')

ax.set_title("UMAP of Gene Trajectories (Unsupervised Dynamics Clustering)")
plt.colorbar(scatter, ax=ax, label="Cluster Label")
umap_path = f"{OUT_DIR}/umap_gene_clusters.png"
plt.savefig(umap_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"\nSaved UMAP plot: {umap_path}")

# %% [markdown]
# ### 7. 予測軌道と不確実性の可視化 (画像保存)
# 過去の画像評価（モード崩壊の回避、Zスコアアーティファクトの解消、不確実性の適切な評価）に
# 基づき、各マーカー遺伝子の動態および所属クラスタの軌道を日時フォルダに出力します。

# %%
available_markers = [g for g in target_markers if g in adata_train.var_names]
if not available_markers:
    available_markers = list(adata_train.var_names[:3])

t_plot = t_continuous.numpy()
test_mask_plot = (t_test.numpy() >= 30.0) & (t_test.numpy() <= 40.0)

for marker in available_markers:
    gene_idx = adata_train.var_names.get_loc(marker)

    # --- 1. Raw Scale Plot ---
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(t_plot,
                    mean_pred_x[:, gene_idx] - 2*std_pred_x[:, gene_idx],
                    mean_pred_x[:, gene_idx] + 2*std_pred_x[:, gene_idx],
                    color='red', alpha=0.2, label='Uncertainty (95% CI)')
    ax.plot(t_plot, mean_pred_x[:, gene_idx], color='red', linewidth=2, label='Mean Trajectory')
    ax.scatter(t_train.numpy(), x_train[:, gene_idx].numpy(), color='blue', alpha=0.1, s=10, label='Train Cells')
    if test_mask_plot.any():
        ax.scatter(t_test[test_mask_plot].numpy(), x_test_true[test_mask_plot, gene_idx].numpy(), color='green', alpha=0.1, s=10, label='Test Cells')
    ax.set_title(f'Predicted Trajectory: {marker} (Raw Scale)')
    ax.legend(loc='upper right')
    plt.savefig(f"{OUT_DIR}/trajectory_raw_{marker}.png", dpi=300, bbox_inches='tight')
    plt.close()

    # --- 2. Z-score Normalized Plot ---
    fig, ax = plt.subplots(figsize=(10, 5))
    marker_mean_val = np.mean(mean_pred_x[:, gene_idx])
    marker_std_val = np.std(mean_pred_x[:, gene_idx]) + 1e-8
    mean_norm = (mean_pred_x[:, gene_idx] - marker_mean_val) / marker_std_val
    std_norm = std_pred_x[:, gene_idx] / marker_std_val

    ax.fill_between(t_plot, mean_norm - 2*std_norm, mean_norm + 2*std_norm, color='red', alpha=0.2)
    ax.plot(t_plot, mean_norm, color='red', linewidth=2)

    train_norm = (x_train[:, gene_idx].numpy() - marker_mean_val) / marker_std_val
    ax.scatter(t_train.numpy(), train_norm, color='blue', alpha=0.1, s=10)
    if test_mask_plot.any():
        test_norm = (x_test_true[test_mask_plot, gene_idx].numpy() - marker_mean_val) / marker_std_val
        ax.scatter(t_test[test_mask_plot].numpy(), test_norm, color='green', alpha=0.1, s=10)

    ax.set_title(f'Predicted Trajectory: {marker} (Z-score Normalized)')
    plt.savefig(f"{OUT_DIR}/trajectory_norm_{marker}.png", dpi=300, bbox_inches='tight')
    plt.close()

    # --- 3. Cluster Trajectories Plot ---
    c_label = cluster_labels[gene_idx]
    # np.where returns a tuple; take the first element to get the array of indices
    cluster_genes_idx = np.where(cluster_labels == c_label)[0]
    fig, ax = plt.subplots(figsize=(10, 5))
    for c_idx in cluster_genes_idx:
        # compare integers (or scalars), not arrays
        if c_idx != gene_idx:
            ax.plot(t_plot, gene_trajectories_norm[c_idx], color='gray', alpha=0.05, linewidth=1)
    ax.plot(t_plot, gene_trajectories_norm[gene_idx], color='red', linewidth=3, label=f'{marker} (Target)')
    ax.set_title(f'Cluster {c_label} Trajectories (Target: {marker})')
    plt.savefig(f"{OUT_DIR}/cluster_{c_label}_traj_{marker}.png", dpi=300, bbox_inches='tight')
    plt.close()

print(f"軌道および不確実性の描画画像を {OUT_DIR} に保存しました。")

# %% [markdown]
# ### 8. SINDy への接続性評価 (R^2 Score) と方程式抽出
# モデルが生成した平滑化軌道に対してSINDyをフィッティングし、表現力(R^2)を確認します。

# %%
print("\n=== SINDy への接続性評価 (R^2 Score) と支配方程式の抽出 ===")
poly_library = ps.PolynomialLibrary(degree=2, include_interaction=False)
optimizer_sindy = ps.STLSQ(threshold=0.01, alpha=0.05)

model_sindy = ps.SINDy(optimizer=optimizer_sindy, feature_library=poly_library)
traj_mean_node = pred_x_node.mean(axis=1)

try:
    model_sindy.fit(traj_mean_node[:, :3], t=t_continuous.numpy())
    r2 = model_sindy.score(traj_mean_node[:, :3], t=t_continuous.numpy())
    print(f"Neural ODE -> SINDy Fit R^2 Score: {r2:.4f}")
    model_sindy.print()
except Exception as e:
    print(f"SINDy Fit Failed: {e}")
