# %% [markdown]
# # Neural ODE, SINDy, & DMD による老化トランスクリプトーム解析 (v6: Full Suite)
# 
# ## 概要
# 1. **Latent Neural ODE (VAE)**: 遺伝子発現の低次元ダイナミクスを学習。
# 2. **DMD (Dynamic Mode Decomposition)**: 老化の固有モード（減衰・発散・振動）を解析。【復活】
# 3. **SINDy**: 潜在空間の支配方程式（非線形ダイナミクス）を推定。
# 4. **UMAP + Leiden**: 遺伝子軌道のクラスタリング。
# 5. **GO Enrichment**: 生物学的解釈。
# 
# ## 実行に必要なライブラリ
# `pip install scanpy torch torchdiffeq seaborn gseapy scikit-learn matplotlib tqdm pysindy`

# %%
import os
import sys
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchdiffeq import odeint

# Sklearn & Scipy
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
import scipy.sparse as sp

# SINDy
try:
    import pysindy as ps
    HAS_PYSINDY = True
except ImportError:
    HAS_PYSINDY = False
    print("PySINDy not found. Using custom STLSQ implementation.")

# GO解析
try:
    import gseapy as gp
    HAS_GSEAPY = True
except ImportError:
    HAS_GSEAPY = False
    print("gseapy not found. GO enrichment will be skipped.")

# 設定
plt.style.use('seaborn-v0_8-whitegrid')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# %% [markdown]
# ## 1. データ読み込み (Read-Only Safety)

# %%
def create_dummy_data_in_memory(n_samples=500, n_genes=2000):
    """メモリ上でダミーデータを生成 (ファイル保存なし)"""
    print("Generating dummy data in memory (NO FILE WRITE)...")
    X = np.random.randn(n_samples, n_genes)
    ages = np.random.uniform(0, 80, n_samples)
    
    # 年齢パターン注入
    # 1. Decay (Plasticity)
    X[:, :200] += -np.tanh((ages[:, None]-20)/10) * 2.0
    # 2. Growth (Inflammation)
    X[:, 200:400] += np.tanh((ages[:, None]-50)/15) * 2.0
    # 3. Transient Peak
    X[:, 400:600] += np.exp(-((ages[:, None]-40)**2)/100) * 3.0
    
    adata = sc.AnnData(X=X)
    adata.obs['age'] = ages
    adata.var_names = [f"Gene_{i}" for i in range(n_genes)]
    
    # 主要遺伝子名のダミー割り当て
    targets = ["BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"]
    for i, t in enumerate(targets):
        adata.var_names.values[i] = t
        
    return adata

def load_data_readonly(h5ad_path="brain_aging_integrated.h5ad", n_genes=None):
    if os.path.exists(h5ad_path):
        print(f"Loading dataset from: {h5ad_path}")
        adata = sc.read_h5ad(h5ad_path)
    else:
        print(f"File '{h5ad_path}' not found. Using in-memory dummy data.")
        adata = create_dummy_data_in_memory()
    
    if n_genes is not None and n_genes < adata.n_vars:
        print(f"Selecting top {n_genes} highly variable genes...")
        sc.pp.highly_variable_genes(adata, n_top_genes=n_genes, subset=True)
        adata = adata[:, adata.var['highly_variable']]
        
    return adata

class BrainAgingDataset(Dataset):
    def __init__(self, h5ad_path, n_genes=None):
        self.adata = load_data_readonly(h5ad_path, n_genes)
        self.gene_names = np.array(self.adata.var_names)
        
        if sp.issparse(self.adata.X):
            X = self.adata.X.toarray()
        else:
            X = self.adata.X
            
        self.scaler_x = StandardScaler()
        self.data = self.scaler_x.fit_transform(X).astype(np.float32)
        
        if 'age' in self.adata.obs:
            ages = self.adata.obs['age_numerical'].values
        else:
            ages = np.random.uniform(0, 80, len(X))

        self.raw_ages = ages
        self.scaler_t = MinMaxScaler()
        self.time = self.scaler_t.fit_transform(ages.reshape(-1, 1)).flatten().astype(np.float32)
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.time[idx]

# %% [markdown]
# ## 2. Neural ODE Model

# %%
class ODEFunc(nn.Module):
    def __init__(self, latent_dim, hidden_dim=64):
        super(ODEFunc, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim)
        )
        
    def forward(self, t, z):
        t_vec = torch.ones(z.shape[0], 1).to(z.device) * t
        zt = torch.cat([z, t_vec], dim=1)
        return self.net(zt)

class VAEEncoder(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dim=256):
        super(VAEEncoder, self).__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h = self.shared(x)
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

class VAEDecoder(nn.Module):
    def __init__(self, latent_dim, output_dim, hidden_dim=256):
        super(VAEDecoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, z):
        return self.net(z)

class TranscriptomeODE(nn.Module):
    def __init__(self, input_dim, latent_dim=16):
        super(TranscriptomeODE, self).__init__()
        self.encoder = VAEEncoder(input_dim, latent_dim)
        self.ode_func = ODEFunc(latent_dim)
        self.decoder = VAEDecoder(latent_dim, input_dim)
        self.latent_dim = latent_dim
        
    def forward(self, x, t):
        mu, logvar = self.encoder(x)
        z_t = self.encoder.reparameterize(mu, logvar)
        x_recon = self.decoder(z_t)
        return x_recon, mu, logvar, z_t

    def predict_trajectory(self, z0, t_grid):
        z_traj = odeint(self.ode_func, z0, t_grid, method='rk4')
        T, B, L = z_traj.shape
        x_traj = self.decoder(z_traj.reshape(T*B, L))
        x_traj = x_traj.reshape(T, B, -1)
        return z_traj, x_traj

# %% [markdown]
# ## 3. 学習ループ (OT + Kinetic Reg)

# %%
def train(dataset, epochs=100, batch_size=128, latent_dim=16):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = TranscriptomeODE(dataset.data.shape[1], latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_history = []
    
    print(f"Training Start: Epochs={epochs}, Latent={latent_dim}")
    
    for epoch in range(epochs):
        epoch_loss = 0
        for x_batch, t_batch in dataloader:
            x_batch = x_batch.to(device)
            t_batch = t_batch.to(device)
            
            optimizer.zero_grad()
            x_recon, mu, logvar, z_t = model(x_batch, t_batch)
            
            recon_loss = nn.MSELoss()(x_recon, x_batch)
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x_batch.size(0)
            
            # --- Optimal Transport & Kinetic Regularization ---
            sort_idx = torch.argsort(t_batch)
            z_sorted = z_t[sort_idx]
            t_sorted = t_batch[sort_idx]
            
            mid = len(t_sorted) // 2
            ot_loss = torch.tensor(0.).to(device)
            kinetic_loss = torch.tensor(0.).to(device)
            
            if mid > 1:
                z_src, t_src = z_sorted[:mid], t_sorted[:mid]
                z_tgt, t_tgt = z_sorted[mid:], t_sorted[mid:]
                
                t_start, t_end = t_src.mean(), t_tgt.mean()
                
                if t_end > t_start + 1e-4:
                    t_span = torch.tensor([t_start, t_end]).to(device)
                    z_src_mean = z_src.mean(dim=0, keepdim=True)
                    z_pred = odeint(model.ode_func, z_src_mean, t_span)[-1]
                    
                    ot_loss = torch.sum((z_pred - z_tgt.mean(dim=0))**2)
                    dzdt = model.ode_func(t_start, z_src)
                    kinetic_loss = torch.mean(dzdt.pow(2))
            
            loss = recon_loss + 0.01 * kl_loss + 1.0 * ot_loss + 0.1 * kinetic_loss
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(dataloader)
        loss_history.append(avg_loss)
        
        # if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")
            
    return model, loss_history

# %% [markdown]
# ## 4. DMD (Dynamic Mode Decomposition)の実装
# 
# 潜在軌道を線形近似し、老化の「減衰・発散・振動モード」を抽出します。

# %%
def compute_dmd(latent_trajectory, dt):
    """
    latent_trajectory: [Time, LatentDim] のnumpy配列
    dt: 時間刻み
    """
    X = latent_trajectory.T # [Latent, Time]
    X1 = X[:, :-1]
    X2 = X[:, 1:]
    
    # SVD
    U, S, Vh = np.linalg.svd(X1, full_matrices=False)
    # ランクカット（必要に応じて）
    r = min(X1.shape)
    
    # 近似線形作用素 A_tilde (低次元空間での遷移)
    S_inv = np.diag(1.0 / S)
    A_tilde = U.T @ X2 @ Vh.T @ S_inv
    
    # 固有値分解
    eigvals, eigvecs = np.linalg.eig(A_tilde)
    
    # 離散時間固有値 -> 連続時間固有値への変換
    # lambda_c = log(lambda_d) / dt
    omega = np.log(eigvals.astype(complex)) / dt
    
    return omega, eigvecs

def analyze_dynamics_dmd(z_traj_np, dt):
    print("\n--- DMD Analysis: Eigenvalues of Aging ---")
    omega, _ = compute_dmd(z_traj_np, dt)
    
    plt.figure(figsize=(6, 6))
    plt.scatter(omega.real, omega.imag, c='red', alpha=0.7, edgecolors='k')
    plt.axvline(0, color='k', linestyle='--', alpha=0.3)
    plt.axhline(0, color='k', linestyle='--', alpha=0.3)
    
    plt.title("DMD Spectrum (Aging Stability)")
    plt.xlabel("Growth/Decay Rate (Real Part)\n<0: Decay, >0: Expansion")
    plt.ylabel("Frequency (Imaginary Part)")
    plt.grid(True, linestyle=':', alpha=0.6)
    
    # 注釈
    decay_modes = np.sum(omega.real < -0.1)
    unstable_modes = np.sum(omega.real > 0.1)
    plt.text(0.05, 0.95, f"Decay Modes: {decay_modes}\nUnstable Modes: {unstable_modes}", 
             transform=plt.gca().transAxes, verticalalignment='top', 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.savefig("dmd_spectrum.png")
    plt.show()

# %% [markdown]
# ## 5. SINDy (Sparse Identification)

# %%
def custom_sindy(Z, dt, threshold=0.01):
    dZ = np.gradient(Z, dt, axis=0)
    n_t, n_vars = Z.shape
    Theta = np.hstack([np.ones((n_t, 1)), Z, Z**2])
    feature_names = ['1'] + [f'z{i}' for i in range(n_vars)] + [f'z{i}^2' for i in range(n_vars)]
    
    Xi = np.linalg.lstsq(Theta, dZ, rcond=None)[0]
    
    for _ in range(10):
        small_inds = np.abs(Xi) < threshold
        Xi[small_inds] = 0
        for j in range(n_vars):
            big_inds = ~small_inds[:, j]
            if np.sum(big_inds) > 0:
                Xi[big_inds, j] = np.linalg.lstsq(Theta[:, big_inds], dZ[:, j], rcond=None)[0]
    return Xi, feature_names

def analyze_dynamics_sindy(z_traj, dt):
    print("\n--- SINDy: Discovering Governing Equations ---")
    z_traj_np = z_traj.squeeze(1).cpu().numpy()
    
    if HAS_PYSINDY:
        feature_library = ps.PolynomialLibrary(degree=2)
        optimizer = ps.STLSQ(threshold=0.01)
        model_sindy = ps.SINDy(feature_library=feature_library, optimizer=optimizer)
        model_sindy.fit(z_traj_np, t=dt)
        model_sindy.print()
    else:
        Xi, feats = custom_sindy(z_traj_np, dt, threshold=0.02)
        for i in range(min(5, Xi.shape[1])):
            eq = f"dz{i}/dt = "
            terms = [f"{coef:.3f} {feats[j]}" for j, coef in enumerate(Xi[:, i]) if abs(coef) > 0.001]
            print(eq + (" + ".join(terms) if terms else "0"))

# %% [markdown]
# ## 6. UMAP/Leiden Clustering & GO

# %%
def perform_gene_clustering_and_go(x_traj_np, gene_names, resolution=0.5):
    print("\n--- Gene Trajectory Clustering (UMAP + Leiden) ---")
    adata_genes = sc.AnnData(X=x_traj_np.T)
    adata_genes.obs_names = gene_names
    
    sc.pp.pca(adata_genes)
    sc.pp.neighbors(adata_genes, n_neighbors=15)
    sc.tl.umap(adata_genes)
    sc.tl.leiden(adata_genes, resolution=resolution)
    
    # UMAP Plot
    plt.figure(figsize=(8, 6))
    sc.pl.umap(adata_genes, color='leiden', title="Gene Trajectory Manifold", show=False)
    plt.savefig("gene_umap.png", bbox_inches='tight')
    plt.show()
    
    clusters = adata_genes.obs['leiden'].unique()
    n_cols = 3
    n_rows = (len(clusters) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    if len(clusters) == 1: axes = [axes]
    else: axes = axes.flatten()
    
    summary_data = []

    for i, cluster_id in enumerate(sorted(clusters)):
        gene_indices = np.where(adata_genes.obs['leiden'] == cluster_id)[0]
        cluster_genes = gene_names[gene_indices]
        mean_traj = x_traj_np[:, gene_indices].mean(axis=1)
        
        if i < len(axes):
            ax = axes[i]
            ax.plot(mean_traj, 'r-', linewidth=2)
            ax.set_title(f"Cluster {cluster_id} (n={len(gene_indices)})")
        
        # GO Analysis
        top_terms = "N/A"
        if HAS_GSEAPY and len(cluster_genes) > 5:
            try:
                enr = gp.enrichr(gene_list=cluster_genes.tolist(),
                                 gene_sets='GO_Biological_Process_2021',
                                 organism='Human',
                                 outdir=None)
                if not enr.results.empty:
                    top_terms = "; ".join(enr.results.sort_values("Adjusted P-value").head(3)["Term"].values)
            except: pass
        
        summary_data.append({"Cluster": cluster_id, "N": len(cluster_genes), "GO": top_terms})

    plt.tight_layout()
    plt.savefig("cluster_trends.png")
    plt.show()
    
    print("\n--- Summary ---")
    print(pd.DataFrame(summary_data))

# %% [markdown]
# ## 7. Main Execution

# %%
def main():
    H5AD_FILE = "brain_aging_integrated.h5ad"
    
    # 1. Load (Read-Only)
    dataset = BrainAgingDataset(H5AD_FILE)
    
    # 2. Train
    model, loss_hist = train(dataset, epochs=10, batch_size=64, latent_dim=10)
    
    # 3. Trajectory Inference
    model.eval()
    with torch.no_grad():
        young_mask = dataset.time < 0.2
        if young_mask.sum() == 0: young_mask[:] = True
        x_young = torch.tensor(dataset.data[young_mask]).to(device)
        mu_young, _ = model.encoder(x_young)
        z0 = mu_young.mean(dim=0, keepdim=True)
        
        t_grid = torch.linspace(0, 1, 100).to(device)
        z_traj, x_traj = model.predict_trajectory(z0, t_grid)
        
        x_traj_np = x_traj.squeeze(1).cpu().numpy() # [Time, Genes]
        z_traj_np = z_traj.squeeze(1).cpu().numpy() # [Time, Latent]
    
    # 4. Dynamics Analysis (DMD & SINDy)
    dt = 1.0 / 100
    analyze_dynamics_dmd(z_traj_np, dt)  # 【復活】 DMD解析
    analyze_dynamics_sindy(z_traj, dt)
    
    # 5. Clustering & GO
    perform_gene_clustering_and_go(x_traj_np, dataset.gene_names, resolution=0.5)

if __name__ == "__main__":
    main()
