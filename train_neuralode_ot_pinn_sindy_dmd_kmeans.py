# %% [markdown]
# # Neural ODEを用いた脳老化・可塑性トランスクリプトームの統合解析
# 
# **概要:**
# 本スクリプトは、統合された単一細胞/バルクRNA-seqデータ (`.h5ad`) を読み込み、
# Neural ODE (Physics-Informed) を用いて連続的な老化軌跡を学習します。
# 
# **主な機能:**
# 1. **BrainAgingDataset:** `h5ad` からの効率的なデータ読み込みと前処理。
# 2. **Latent Neural ODE:** SINDy (Sparse Identification of Nonlinear Dynamics) 正則化を用いたダイナミクス学習。
# 3. **Overfitting対策:** Jacobian正則化とSinkhorn損失によるロバスト性の向上。
# 4. **包括的解析:** 全遺伝子のトレンド分類とヒートマップ可視化。

# %%
import os
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchdiffeq import odeint_adjoint as odeint
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from pydmd import DMD
import matplotlib.pyplot as plt
import seaborn as sns

# Check for geomloss (Optimal Transport)
try:
    from geomloss import SamplesLoss
    HAS_GEOMLOSS = True
    print("GeomLoss found: Using Sinkhorn Divergence for loss.")
except ImportError:
    HAS_GEOMLOSS = False
    print("GeomLoss not found: Using MSE for loss.")

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Computation Device: {DEVICE}")

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# %% [markdown]
# ## 1. データセット定義 (BrainAgingDataset)
# 
# 指定されたインターフェースに従い、`.h5ad`ファイルを読み込んで前処理を行うクラス。

# %%
# class BrainAgingDataset(Dataset):
#     def __init__(self, h5ad_path, n_genes=2000, age_col='age_uniform'):
#         """
#         Args:
#             h5ad_path (str): 統合されたAnndataファイルへのパス
#             n_genes (int): 高変動遺伝子(HVG)の数（データが未処理の場合に使用）
#             age_col (str): 年齢情報が含まれるobsのカラム名
#         """
#         super().__init__()
        
#         # 1. Load Data
#         if not os.path.exists(h5ad_path):
#             print(f"Warning: {h5ad_path} not found. Generating mock data for demonstration.")
#             self.adata = self._generate_mock_data()
#         else:
#             print(f"Loading dataset: {h5ad_path}...")
#             self.adata = sc.read_h5ad(h5ad_path)

#         # 2. Preprocessing (Gene Selection)
#         # すでに処理済みのデータでなければHVGを選択
#         if self.adata.n_vars > n_genes:
#             print(f"Selecting top {n_genes} highly variable genes...")
#             sc.pp.highly_variable_genes(self.adata, n_top_genes=n_genes, subset=True)
        
#         # 3. Extract Expression Matrix
#         if hasattr(self.adata.X, 'toarray'):
#             self.expr = self.adata.X.toarray() # Sparse -> Dense
#         else:
#             self.expr = self.adata.X
            
#         # 4. Normalize Expression (Z-score)
#         # Neural Netの学習安定化のため、各遺伝子を平均0, 分散1に正規化
#         self.scaler = StandardScaler()
#         self.expr = self.scaler.fit_transform(self.expr)
#         self.expr_tensor = torch.FloatTensor(self.expr).to(DEVICE)
        
#         # 5. Extract and Normalize Age
#         if age_col in self.adata.obs.columns:
#             age_raw = self.adata.obs[age_col].values.astype(float)
#         else:
#             print(f"Warning: '{age_col}' not found using mock age.")
#             age_raw = np.linspace(0, 80, self.adata.n_obs)
            
#         # Remove NaNs if any
#         valid_mask = ~np.isnan(age_raw)
#         if np.sum(~valid_mask) > 0:
#             print(f"Removing {np.sum(~valid_mask)} samples with missing age.")
#             self.expr_tensor = self.expr_tensor[valid_mask]
#             age_raw = age_raw[valid_mask]
#             self.adata = self.adata[valid_mask]

#         self.age_raw = age_raw
#         self.time_scaler = MinMaxScaler()
#         self.t_norm = self.time_scaler.fit_transform(age_raw.reshape(-1, 1)).flatten()
#         self.t_tensor = torch.FloatTensor(self.t_norm).to(DEVICE)
        
#         print(f"Dataset Ready: {self.expr_tensor.shape} cells x {self.expr_tensor.shape} genes")

#     def _generate_mock_data(self):
#         """デモ用のダミーデータを生成"""
#         n_obs = 1000
#         n_vars = 2000
#         data = np.random.randn(n_obs, n_vars) # Gaussian noise
#         # Add some time-dependent signal
#         t = np.linspace(0, 80, n_obs)
#         data[:, 0] = np.sin(t / 10) # Gene A oscillates
#         data[:, 1] = np.exp(-t / 20) # Gene B decays
#         adata = ad.AnnData(X=data.astype(np.float32))
#         adata.obs['age_uniform'] = t
#         return adata

#     def __len__(self):
#         return len(self.expr_tensor)
    
#     def __getitem__(self, idx):
#         # Returns: (Expression Vector, Normalized Time)
#         return self.expr_tensor[idx], self.t_tensor[idx]

class BrainAgingDataset(Dataset):
    def __init__(self, adata_path, n_genes=None):
        print(f"Loading {adata_path}...")
        adata = sc.read_h5ad(adata_path)
        
        # --- 前処理: 高変動遺伝子の抽出 ---
        if n_genes:
            print(f"Selecting top {n_genes} highly variable genes...")
            sc.pp.highly_variable_genes(adata, n_top_genes=n_genes, subset=True)
        self.gene_names = np.array(adata.var_names)
        
        # --- データの抽出 (密行列化) ---
        if hasattr(adata.X, "toarray"):
            X = adata.X.toarray()
        else:
            X = adata.X
            
        # --- 発現データの標準化 (Z-score) ---
        self.scaler_x = StandardScaler()
        self.data = self.scaler_x.fit_transform(X).astype(np.float32)
        
        # --- 時間データの正規化 (0-80歳 -> 0.0-1.0) ---
        # Neural ODEは時間が大きすぎると計算が不安定になるため0-1に収める
        ages = adata.obs['age_numerical'].values.reshape(-1, 1)
        self.scaler_t = MinMaxScaler(feature_range=(0, 1))
        self.times = self.scaler_t.fit_transform(ages).flatten().astype(np.float32)
        self.raw_ages = ages.flatten()

        # 解析用に細胞タイプ情報なども保持
        self.cell_types = adata.obs['dataset'].values # BrainSpan / GTEx

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            'expression': torch.tensor(self.data[idx]),
            'time': torch.tensor(self.times[idx]),
            'index': idx
        }

# %% [markdown]
# ## 2. モデル定義: Physics-Informed Neural ODE
# 
# **LatentODE**: 遺伝子発現空間を低次元の潜在空間へ圧縮し、そのダイナミクスをODEで学習します。
# **SINDy**: 潜在空間の微分 $dz/dt$ をスパースな基底関数で近似可能にする制約を加えます。

# %%
class SINDyLibrary(nn.Module):
    """SINDyのための基底関数ライブラリ Theta(z)"""
    def forward(self, z):
        # [1, z, z^2, sin(z), cos(z)]
        return torch.cat([
            torch.ones_like(z), z, z**2, torch.sin(z), torch.cos(z)
        ], dim=1)

class ODEFunc(nn.Module):
    def __init__(self, latent_dim, hidden_dim=64):
        super().__init__()
        # 時間 t を入力に含める (Non-autonomous dynamics)
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),
            nn.Tanh(), # Tanh is better for smooth ODE dynamics
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim)
        )
        
    def forward(self, t, z):
        t_vec = torch.ones(z.shape[0], 1).to(z.device) * t
        z_aug = torch.cat([z, t_vec], dim=1)
        return self.net(z_aug)

class LatentODE(nn.Module):
    def __init__(self, input_dim, latent_dim=16):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        
        # Dynamics
        self.ode_func = ODEFunc(latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim)
        )
        
        # SINDy params
        self.sindy_lib = SINDyLibrary()
        self.sindy_coeffs = nn.Parameter(torch.randn(5 * latent_dim, latent_dim) * 0.01)

    def forward(self, x, t_span):
        # 1. Encode to latent initial state estimate
        z0 = self.encoder(x)
        
        # 2. ODE Integration
        # t_span must be sorted unique time points
        z_t = odeint(self.ode_func, z0, t_span) #
        
        # 3. Decode trajectory
        # For efficiency, we usually decode only specific points, 
        # but here we define the general flow.
        # In training loop, we will match z_t to observed times.
        return z_t

# %% [markdown]
# ## 3. 学習プロセス (Regularization & Optimization)

# %%
def hutchinson_jacobian_reg(ode_func, z, t):
    """Jacobian Regularization to prevent overfitting (wiggly trajectories)."""
    v = torch.randn_like(z).to(z.device)
    z.requires_grad_(True)
    f = ode_func(t, z)
    vjp = torch.autograd.grad(f, z, grad_outputs=v, create_graph=True)[0]
    return torch.mean(torch.sum(vjp**2, dim=1))

def train_model(model, dataloader, epochs=100):
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # Loss functions
    recon_criterion = nn.MSELoss()
    if HAS_GEOMLOSS:
        sinkhorn = SamplesLoss(loss="sinkhorn", p=2, blur=0.05)
    
    print("Starting training...")
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, batch in enumerate(dataloader):
            x_batch = batch['expression'].to(DEVICE)
            t_batch = batch['time'].to(DEVICE)
            optimizer.zero_grad()
            
            # --- 1. Forward Pass (Trajectory Generation) ---
            # データセット内の最小・最大時間で積分
            # (実際にはBatch内の時間をソートして積分し、各サンプルの時刻の値を拾う)
            t_sorted, t_indices = torch.sort(torch.unique(t_batch))
            
            # 初期値 z0 の推定（ここでは簡易的にEncoder出力を使用）
            z0 = model.encoder(x_batch)
            
            # 積分: z0 からスタートして、バッチ内のユニークな時刻すべてを経由
            # z_traj shape:
            z_traj = odeint(model.ode_func, z0, t_sorted)
            
            # 各サンプルについて、観測された時刻 t_batch に対応する z を抽出
            # 簡易実装: 最も近い時刻のポイントを使用 (実用上は補間が望ましい)
            z_pred = []
            for i, t in enumerate(t_batch):
                # find index of t in t_sorted
                idx = (t_sorted == t).nonzero(as_tuple=True)
                if len(idx) > 0:
                    z_pred.append(z_traj[idx, i, :])
                else:
                    # Fallback (should not happen if t_unique covers all)
                    z_pred.append(z_traj[0, i, :])
            z_pred = torch.stack(z_pred).squeeze()
            
            # --- 2. Loss Calculation ---
            # A. Reconstruction Loss (Autoencoder)
            x_recon = model.decoder(z_pred)
            loss_recon = recon_criterion(x_recon, x_batch)
            
            # B. Optimal Transport Loss (Distribution Matching)
            # 潜在空間での分布の滑らかさを担保
            loss_ot = 0
            if HAS_GEOMLOSS:
                # 始点分布と終点分布の距離などを制約可能だが、
                # ここでは再構成の分布マッチングとして使用
                loss_ot = sinkhorn(z0, z_pred)
            
            # C. Jacobian Regularization (Smoothness)
            t_rand = torch.rand(1).item()
            loss_jac = hutchinson_jacobian_reg(model.ode_func, z_pred, t_rand)
            
            # D. SINDy Loss (Interpretability)
            dz_dt_net = model.ode_func(t_rand, z_pred)
            theta = model.sindy_lib(z_pred)
            dz_dt_sindy = torch.matmul(theta, model.sindy_coeffs)
            loss_sindy = torch.mean((dz_dt_net - dz_dt_sindy)**2)
            loss_sparsity = torch.mean(torch.abs(model.sindy_coeffs))
            
            # Total Loss
            loss = loss_recon + 0.1 * loss_ot + 0.1 * loss_jac + 0.1 * loss_sindy + 0.01 * loss_sparsity
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Loss {total_loss/len(dataloader):.4f}")
            
    return model

# %% [markdown]
# ## 4. 結果の解析と可視化 (Comprehensive Gene Analysis)

# %%
def analyze_gene_patterns(model, dataset, n_clusters=6):
    """全遺伝子の軌跡を予測し、クラスタリングして主要パターンを可視化"""
    model.eval()
    t_grid = torch.linspace(0, 1, 50).to(DEVICE)
    
    # 全データの平均的な初期状態から軌跡生成
    with torch.no_grad():
        all_x = dataset.data
        z0_mean = model.encoder(all_x).mean(0, keepdim=True) # [1, latent]
        
        # Integrate
        z_traj = odeint(model.ode_func, z0_mean, t_grid).squeeze(1) #
        x_traj = model.decoder(z_traj).cpu().numpy().T #
    
    # Clustering
    print("Clustering gene trajectories...")
    # Normalize for shape comparison
    scaler = MinMaxScaler()
    x_traj_norm = scaler.fit_transform(x_traj.T).T
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(x_traj_norm)
    
    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    t_axis = np.linspace(0, 80, 50) # Assuming 80 years max
    
    for i in range(n_clusters):
        cluster_genes = x_traj_norm[labels == i]
        mean_trend = cluster_genes.mean(axis=0)
        std_trend = cluster_genes.std(axis=0)
        
        axes[i].plot(t_axis, mean_trend, lw=2, label=f'Cluster {i}')
        axes[i].fill_between(t_axis, mean_trend - std_trend, mean_trend + std_trend, alpha=0.2)
        axes[i].set_title(f"Pattern {i} (n={len(cluster_genes)})")
        axes[i].set_xlabel("Age (Years)")
        axes[i].grid(True, alpha=0.3)
        
    plt.tight_layout()
    plt.show()
    
    # Global Heatmap
    sort_idx = np.argsort(labels)
    plt.figure(figsize=(10, 8))
    sns.heatmap(x_traj_norm[sort_idx], cmap='viridis', xticklabels=False, yticklabels=False)
    plt.title("Global Gene Expression Landscape")
    plt.xlabel("Age (0 -> 80)")
    plt.ylabel("Genes (Clustered)")
    plt.show()

# %% [markdown]
# ## 5. Main Execution

# %%
def main():
    # --- 指定されたデータ読み込み部分 ---
    #.h5adファイルパスを指定 (存在しない場合はモックデータが生成されます)
    h5ad_file = "brain_aging_integrated.h5ad"
    
    dataset = BrainAgingDataset(h5ad_file)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True)
    
    # モデル構築
    input_dim = dataset.data.shape[1]
    model = LatentODE(input_dim=input_dim, latent_dim=16).to(DEVICE)
    
    # 学習
    model = train_model(model, dataloader, epochs=50)
    
    # 包括的解析
    print("\nRunning comprehensive analysis...")
    analyze_gene_patterns(model, dataset)
    
    # SINDy係数の確認 (GRNの示唆)
    print("\nInferred Latent Interactions (SINDy):")
    print(model.sindy_coeffs.detach().cpu().numpy()[:5]) # Show first few

if __name__ == "__main__":
    main()
