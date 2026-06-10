# %% [markdown]
# # Neural ODE & Optimal Transport による老化トランスクリプトーム解析 (v3: K-Means追加)
# 
# ## 概要
# BrainSpan/GTExデータを統合し、Neural ODE (VAE形式) で老化ダイナミクスをモデリングします。
# さらに、学習された遺伝子軌道に対して **K-Means クラスタリング** を適用し、老化パターンの分類を行います。
# 
# ## 主な機能
# 1. **Latent Neural ODE**: 高次元遺伝子発現を低次元潜在空間へ圧縮し、過学習を抑制。
# 2. **PINN / Kinetic Regularization**: 生物学的に滑らかな軌道を強制。
# 3. **Dynamic Mode Decomposition (DMD)**: 老化の「減衰モード」「振動モード」を抽出。
# 4. **K-Means Clustering**: 遺伝子を「単調増加」「単調減少」「一時的ピーク」などのパターンに分類。

# %%
import os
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
from sklearn.cluster import KMeans
import scipy.sparse as sp

# 設定
plt.style.use('seaborn-v0_8-whitegrid')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# %% [markdown]
# ## 1. データ読み込み (安全設計)

# %%
def load_data(h5ad_path="brain_aging_integrated.h5ad", n_genes=None):
    if not os.path.exists(h5ad_path):
        raise FileNotFoundError(f"指定されたファイルが見つかりません: {h5ad_path}\n"
                                f"データがない場合は、別途データ変換スクリプトを実行してください。")
    
    print(f"Loading dataset from: {h5ad_path}")
    adata = sc.read_h5ad(h5ad_path)
    
    # 遺伝子フィルタリング
    if n_genes is not None and n_genes < adata.n_vars:
        print(f"Selecting top {n_genes} highly variable genes...")
        sc.pp.highly_variable_genes(adata, n_top_genes=n_genes, subset=True)
        adata = adata[:, adata.var['highly_variable']]
        
    return adata

# %% [markdown]
# ## 2. Dataset Class

# %%
class BrainAgingDataset(Dataset):
    def __init__(self, adata_path, n_genes=None):
        adata = load_data(adata_path, n_genes)
        
        self.gene_names = np.array(adata.var_names)
        
        # --- データの抽出 ---
        if sp.issparse(adata.X):
            X = adata.X.toarray()
        else:
            X = adata.X
            
        # --- 発現データの標準化 (Z-score) ---
        self.scaler_x = StandardScaler()
        self.data = self.scaler_x.fit_transform(X).astype(np.float32)
        
        # --- 時間データの正規化 (0-Max歳 -> 0.0-1.0) ---
        if 'age' in adata.obs:
            ages = adata.obs['age'].values.astype(np.float32)
        else:
            print("Warning: 'age' column not found. Using dummy ages.")
            ages = np.random.uniform(0, 80, len(X)).astype(np.float32)

        self.raw_ages = ages
        self.scaler_t = MinMaxScaler()
        self.time = self.scaler_t.fit_transform(ages.reshape(-1, 1)).flatten()
        
        self.n_samples = len(self.data)
        
    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return self.data[idx], self.time[idx]

# %% [markdown]
# ## 3. Optimal Transport & Regularization

# %%
def sinkhorn_loss(x, y, epsilon=0.1, n_iters=5):
    C = torch.cdist(x, y, p=2) ** 2
    K = torch.exp(-C / epsilon)
    
    u = torch.ones(x.size(0), device=x.device)
    v = torch.ones(y.size(0), device=y.device)
    
    for _ in range(n_iters):
        u = 1.0 / (K @ v + 1e-8)
        v = 1.0 / (K.T @ u + 1e-8)
        
    P = torch.diag(u) @ K @ torch.diag(v)
    cost = torch.sum(P * C)
    return cost

# %% [markdown]
# ## 4. Models: VAE-Neural ODE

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
        z_t = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z_t)
        return x_recon, mu, logvar, z_t

    def predict_trajectory(self, z0, t_grid):
        z_traj = odeint(self.ode_func, z0, t_grid, method='rk4')
        T, B, L = z_traj.shape
        x_traj = self.decoder(z_traj.reshape(T*B, L))
        x_traj = x_traj.reshape(T, B, -1)
        return z_traj, x_traj

# %% [markdown]
# ## 5. DMD (Dynamic Mode Decomposition)

# %%
def compute_dmd(latent_trajectory, dt):
    X = latent_trajectory.T
    X1 = X[:, :-1]
    X2 = X[:, 1:]
    
    U, S, Vh = np.linalg.svd(X1, full_matrices=False)
    S_inv = np.diag(1.0 / S)
    A_tilde = U.T @ X2 @ Vh.T @ S_inv
    
    eigvals, eigvecs = np.linalg.eig(A_tilde)
    omega = np.log(eigvals.astype(complex)) / dt
    return omega, eigvecs

# %% [markdown]
# ## 6. Training Loop

# %%
def train(dataset, epochs=100, batch_size=128, latent_dim=16):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = TranscriptomeODE(dataset.data.shape[1], latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    loss_history = []
    
    print("Starting training...")
    for epoch in range(epochs):
        epoch_loss = 0
        
        for x_batch, t_batch in dataloader:
            x_batch = x_batch.to(device)
            t_batch = t_batch.to(device)
            
            optimizer.zero_grad()
            
            x_recon, mu, logvar, z_t = model(x_batch, t_batch)
            
            recon_loss = nn.MSELoss()(x_recon, x_batch)
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x_batch.size(0)
            
            # --- Dynamics & OT ---
            sort_idx = torch.argsort(t_batch)
            z_sorted = z_t[sort_idx]
            t_sorted = t_batch[sort_idx]
            
            mid = len(t_sorted) // 2
            if mid > 1:
                z_src = z_sorted[:mid]
                t_src = t_sorted[:mid]
                z_tgt = z_sorted[mid:]
                t_tgt = t_sorted[mid:]
                
                t_start = t_src.mean()
                t_end = t_tgt.mean()
                
                if t_end > t_start + 1e-4:
                    t_span = torch.tensor([t_start, t_end]).to(device)
                    z_src_mean = z_src.mean(dim=0, keepdim=True)
                    z_pred_traj = odeint(model.ode_func, z_src_mean, t_span)
                    z_pred_tgt = z_pred_traj[-1]
                    
                    ot_loss = torch.sum((z_pred_tgt - z_tgt.mean(dim=0))**2)
                    
                    dzdt = model.ode_func(t_start, z_src)
                    kinetic_loss = torch.mean(dzdt.pow(2))
                else:
                    ot_loss = torch.tensor(0.).to(device)
                    kinetic_loss = torch.tensor(0.).to(device)
            else:
                ot_loss = torch.tensor(0.).to(device)
                kinetic_loss = torch.tensor(0.).to(device)
            
            loss = recon_loss + 0.01 * kl_loss + 1.0 * ot_loss + 0.1 * kinetic_loss
            
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(dataloader)
        loss_history.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")
            
    return model, loss_history

# %% [markdown]
# ## 7. Visualization & Analysis (Updated with K-Means)

# %%
def visualize_analysis(model, dataset, loss_history, n_clusters=6):
    model.eval()
    
    # --- 1. Loss Plot ---
    plt.figure(figsize=(8, 4))
    plt.plot(loss_history)
    plt.title("Training Loss")
    plt.show()
    
    # --- 2. Trajectory Simulation (All Genes) ---
    young_mask = dataset.time < 0.1
    if np.sum(young_mask) == 0: young_mask = np.ones_like(young_mask, dtype=bool)
    
    x_young = torch.tensor(dataset.data[young_mask]).to(device)
    with torch.no_grad():
        mu_young, _ = model.encoder(x_young)
        z0 = mu_young.mean(dim=0, keepdim=True)
        
        t_grid = torch.linspace(0, 1, 50).to(device)
        z_traj, x_traj = model.predict_trajectory(z0, t_grid)
        
        # [Time, 1, Genes] -> [Time, Genes]
        x_traj_np = x_traj.squeeze(1).cpu().numpy() 
        t_grid_np = t_grid.cpu().numpy() * dataset.raw_ages.max()

    # --- 3. K-Means Clustering of Gene Trajectories ---
    print(f"Performing K-Means clustering (k={n_clusters})...")
    
    # Transpose to [Genes, Time] for clustering
    # 各遺伝子の時間変化パターンをクラスタリング
    gene_trajectories = x_traj_np.T 
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(gene_trajectories)
    
    # クラスタごとのプロット
    cols = 3
    rows = (n_clusters + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes = axes.flatten()
    
    cluster_summary = []
    
    for i in range(n_clusters):
        # このクラスタに属する遺伝子のインデックス
        indices = np.where(cluster_labels == i)[0]
        cluster_data = gene_trajectories[indices]
        
        # 平均軌道 (Centroid)
        centroid = np.mean(cluster_data, axis=0)
        
        # Plot
        ax = axes[i]
        # 背景に個々の遺伝子を薄くプロット（重いので最大50本）
        n_sample = min(50, len(indices))
        sample_indices = np.random.choice(len(indices), n_sample, replace=False)
        for idx in sample_indices:
            ax.plot(t_grid_np, cluster_data[idx], color='gray', alpha=0.1)
            
        # 平均軌道を強調
        ax.plot(t_grid_np, centroid, color='red', linewidth=2.5, label='Centroid')
        
        ax.set_title(f"Cluster {i} (n={len(indices)})")
        ax.set_xlabel("Age")
        ax.set_ylabel("Expr (Z-score)")
        ax.legend()
        
        # 上位遺伝子の名前を保存 (GO解析用)
        # ここでは単純に最初の数個を表示
        top_genes = dataset.gene_names[indices][:5]
        cluster_summary.append({
            "Cluster": i,
            "Count": len(indices),
            "Example Genes": ", ".join(top_genes),
            "Trend": "Up" if centroid[-1] > centroid[0] + 0.5 else ("Down" if centroid[-1] < centroid[0] - 0.5 else "Stable/Mixed")
        })

    plt.tight_layout()
    plt.show()
    
    # クラスタサマリの表示
    df_summary = pd.DataFrame(cluster_summary)
    print("\nCluster Summary:")
    print(df_summary)
    
    # --- 4. DMD Spectrum ---
    dt = 1.0 / len(t_grid)
    z_traj_np = z_traj.squeeze(1).cpu().numpy()
    omega, _ = compute_dmd(z_traj_np, dt)
    
    plt.figure(figsize=(6, 6))
    plt.scatter(omega.real, omega.imag, c='blue', alpha=0.6)
    plt.axvline(0, color='k', linestyle='--', alpha=0.3)
    plt.axhline(0, color='k', linestyle='--', alpha=0.3)
    plt.xlabel("Growth/Decay Rate (Real)")
    plt.ylabel("Frequency (Imag)")
    plt.title("DMD Spectrum")
    plt.grid(True)
    plt.show()

# %% [markdown]
# ## 8. Main Execution

# %%
if __name__ == "__main__":
    H5AD_FILE = "brain_aging_integrated.h5ad"
    
    if os.path.exists(H5AD_FILE):
        dataset = BrainAgingDataset(H5AD_FILE, n_genes=3000)
        
        print("Training VAE-Neural ODE...")
        model, loss_hist = train(dataset, epochs=100, batch_size=64, latent_dim=16)
        
        # 可視化 (K-Means k=6)
        visualize_analysis(model, dataset, loss_hist, n_clusters=6)
        
    else:
        print("Error: Dataset file not found.")
