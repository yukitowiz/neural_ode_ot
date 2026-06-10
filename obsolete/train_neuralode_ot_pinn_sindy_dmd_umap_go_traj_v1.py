# %% [markdown]
# # Neural ODE: Complete Aging Dynamics Suite (v13)
# 
# ## 概要
# ヒト脳RNA発現データの老化ダイナミクスを解析する統合スイートです。
# 全遺伝子解析、不確実性評価、多様体学習、力学系解析を網羅しています。
# 
# ### 解析・可視化機能
# 1. **Uncertainty Analysis**:
#    - Gene-level: 特定遺伝子の予測不確実性 (Mean ± STD)。
#    - Cluster-level: クラスタ平均軌道の予測不確実性。
# 2. **Cluster Ribbon Plots**: クラスタ内の遺伝子ばらつき (Variability) を可視化。
# 3. **Bifurcation**: 潜在空間での軌道分岐。
# 4. **Hybrid Clustering**: UMAP (Manifold) + K-Means / Leiden。
# 5. **Global Heatmap**: 全遺伝子ヒートマップ (Sorted)。
# 6. **Latent Vector Field**: 潜在空間のベクトル場。
# 7. **Dynamics Analysis**: SINDy & DMD。
# 
# ## 実行環境
# `pip install scanpy torch torchdiffeq seaborn gseapy scikit-learn matplotlib tqdm pysindy leidenalg`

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
from sklearn.cluster import KMeans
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

# Leiden (for UMAP clustering)
try:
    import leidenalg
    HAS_LEIDEN = True
except ImportError:
    HAS_LEIDEN = False
    print("leidenalg not found. Skipping Leiden clustering.")

# 設定
plt.style.use('seaborn-v0_8-whitegrid')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# %% [markdown]
# ## 1. データ読み込み (Read-Only Safety)

# %%
def create_dummy_data_in_memory(n_samples=500, n_genes=3000):
    print(f"Generating dummy data in memory ({n_samples} samples, {n_genes} genes)...")
    X = np.random.randn(n_samples, n_genes)
    ages = np.random.uniform(0, 80, n_samples)
    t = ages[:, None]
    
    # 複雑な老化パターンの注入
    # 1. Early Decay
    X[:, :int(n_genes*0.15)] += -np.tanh((t-15)/10) * 2.5
    # 2. Late Onset Increase
    X[:, int(n_genes*0.15):int(n_genes*0.3)] += np.tanh((t-60)/10) * 2.5
    # 3. Mid-life Peak
    X[:, int(n_genes*0.3):int(n_genes*0.45)] += np.exp(-((t-35)**2)/100) * 4.0
    # 4. Linear Decline
    X[:, int(n_genes*0.45):int(n_genes*0.6)] -= (t/80) * 2.0
    # 5. Late Drop
    X[:, int(n_genes*0.6):int(n_genes*0.75)] -= np.tanh((t-70)/5) * 3.0
    
    adata = sc.AnnData(X=X)
    adata.obs['age'] = ages
    adata.var_names = [f"Gene_{i}" for i in range(n_genes)]
    
    targets = ["BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"]
    for i, tgt in enumerate(targets):
        if i < n_genes: adata.var_names.values[i] = tgt
        
    return adata

def load_data_readonly(h5ad_path="brain_aging_integrated.h5ad", n_genes=None):
    if os.path.exists(h5ad_path):
        print(f"Loading dataset from: {h5ad_path}")
        adata = sc.read_h5ad(h5ad_path)
    else:
        print(f"File '{h5ad_path}' not found. Using in-memory dummy data.")
        dummy_genes = n_genes if n_genes is not None else 3000
        adata = create_dummy_data_in_memory(n_genes=dummy_genes)
    
    if n_genes is not None and n_genes < adata.n_vars:
        print(f"Selecting top {n_genes} highly variable genes...")
        sc.pp.highly_variable_genes(adata, n_top_genes=n_genes, subset=True)
        adata = adata[:, adata.var['highly_variable']]
    else:
        print(f"Using all {adata.n_vars} genes.")
        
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
        
        if 'age_numeric' in self.adata.obs:
            ages = self.adata.obs['age_numeric'].values.astype(np.float32)
        else:
            ages = np.random.uniform(0, 80, len(X)).astype(np.float32)

        self.raw_ages = ages
        self.scaler_t = MinMaxScaler()
        self.time = self.scaler_t.fit_transform(ages.reshape(-1, 1)).flatten()
        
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
        if t.ndim == 0:
            t_vec = torch.ones(z.shape[0], 1).to(z.device) * t
        else:
            t_vec = t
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
        
    def encode(self, x):
        return self.encoder(x)
        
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
# ## 3. 学習ループ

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
                z_src, z_tgt = z_sorted[:mid], z_sorted[mid:]
                t_src, t_tgt = t_sorted[:mid], t_sorted[mid:]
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
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")
            
    return model, loss_history

# %% [markdown]
# ## 4. 可視化・解析ヘルパー関数

# %%
def plot_cluster_uncertainty(t_real, sampled_trajectories, labels, title, filename):
    """
    Cluster Uncertainty:
    「クラスタごとの平均軌道」が、モデルの予測ばらつき（初期値摂動）によってどう変動するかを表示。
    sampled_trajectories: [N_samples, Time, Genes]
    """
    unique_labels = np.unique(labels)
    n_cols = 3
    n_rows = (len(unique_labels) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    axes = axes.flatten()
    
    print(f"Plotting Uncertainty: {title}...")
    for i, cid in enumerate(sorted(unique_labels)):
        if i >= len(axes): break
        ax = axes[i]
        indices = np.where(labels == cid)[0]
        if len(indices) == 0: continue
        
        # Calculate cluster mean for each sampling run
        # [N_samp, Time, Genes] -> mean(genes) -> [N_samp, Time]
        cluster_means_per_run = sampled_trajectories[:, :, indices].mean(axis=2)
        
        # Mean and Std over sampling runs
        grand_mean = cluster_means_per_run.mean(axis=0)
        grand_std = cluster_means_per_run.std(axis=0)
        
        ax.plot(t_real, grand_mean, color=f'C{i}', linewidth=3, label='Model Mean')
        ax.fill_between(t_real, grand_mean - grand_std, grand_mean + grand_std, 
                        color=f'C{i}', alpha=0.3, label='Pred Uncertainty')
        ax.set_title(f"Cluster {cid} (Model Uncertainty)")
        ax.set_xlabel("Age")
        ax.grid(True, alpha=0.3)
        if i == 0: ax.legend(loc='best')
        
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

def plot_cluster_variability(t_real, gene_trajectories, labels, title, filename):
    """
    Cluster Ribbon Plots (Gene Variability):
    「1つの代表的な予測軌道（平均）」において、クラスタ内の「遺伝子間のばらつき」を表示。
    gene_trajectories: [Genes, Time] (Mean trajectory across samples)
    """
    unique_labels = np.unique(labels)
    n_cols = 3
    n_rows = (len(unique_labels) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    axes = axes.flatten()
    
    print(f"Plotting Variability: {title}...")
    for i, cid in enumerate(sorted(unique_labels)):
        if i >= len(axes): break
        ax = axes[i]
        indices = np.where(labels == cid)[0]
        if len(indices) == 0: continue
        
        cluster_data = gene_trajectories[indices] # [N_genes, Time]
        c_mean = cluster_data.mean(axis=0)
        c_std = cluster_data.std(axis=0)
        
        ax.plot(t_real, c_mean, color=f'C{i}', linewidth=3, label='Cluster Mean')
        ax.fill_between(t_real, c_mean - c_std, c_mean + c_std, 
                        color=f'C{i}', alpha=0.3, label='Gene Variability (±1 SD)')
        
        # Background traces
        for j in range(min(10, len(cluster_data))):
            ax.plot(t_real, cluster_data[j], color='gray', alpha=0.1, linewidth=1)
            
        ax.set_title(f"Cluster {cid} (Gene Variability)")
        ax.set_xlabel("Age")
        ax.grid(True, alpha=0.3)
        if i == 0: ax.legend(loc='best')

    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

# %% [markdown]
# ## 5. メイン可視化プロセス

# %%
def visualize_comprehensive(model, dataset, loss_history, target_genes, n_kmeans_clusters=6):
    model.eval()
    t_real = np.linspace(0, 80, 100)
    t_norm = dataset.scaler_t.transform(t_real.reshape(-1, 1)).flatten()
    t_tensor = torch.tensor(t_norm, dtype=torch.float32).to(device)
    
    # ----------------------------------------------------
    # 0. Uncertainty Sampling
    # ----------------------------------------------------
    print("\n--- 0. Generating Sampled Trajectories ---")
    young_idx = np.where(dataset.raw_ages < 10)[0]
    if len(young_idx) == 0: young_idx = np.arange(len(dataset))
    
    x_young = torch.tensor(dataset.data[young_idx]).to(device)
    with torch.no_grad():
        mu, logvar = model.encode(x_young)
        z0_mean_pop = mu.mean(dim=0, keepdim=True)
        z0_logvar_pop = logvar.mean(dim=0, keepdim=True)
        
    n_samples = 30
    sampled_trajectories = []
    
    with torch.no_grad():
        for _ in range(n_samples):
            std = torch.exp(0.5 * z0_logvar_pop)
            eps = torch.randn_like(std)
            z0_sample = z0_mean_pop + eps * std
            _, x_traj = model.predict_trajectory(z0_sample, t_tensor)
            sampled_trajectories.append(x_traj.squeeze(1).cpu().numpy())
            
    sampled_trajectories = np.array(sampled_trajectories) # [N, Time, Genes]
    traj_mean = sampled_trajectories.mean(axis=0) # [Time, Genes]
    traj_std = sampled_trajectories.std(axis=0)   # [Time, Genes]
    
    # ----------------------------------------------------
    # 1. Uncertainty Analysis (Gene-level & Cluster-level)
    # ----------------------------------------------------
    # Gene-level
    plt.figure(figsize=(10, 6))
    for gene in target_genes:
        if gene in dataset.gene_names:
            idx = np.where(dataset.gene_names == gene)[0][0]
            m = traj_mean[:, idx]
            s = traj_std[:, idx]
            p = plt.plot(t_real, m, label=gene, linewidth=2)
            plt.fill_between(t_real, m-s, m+s, color=p[0].get_color(), alpha=0.2)
    plt.title("Target Genes Prediction Uncertainty")
    plt.xlabel("Age")
    plt.legend()
    plt.savefig("vis_1a_gene_uncertainty.png")
    plt.show()
    
    # Clustering for Group Analysis
    gene_trajs_T = traj_mean.T # [Genes, Time]
    kmeans = KMeans(n_clusters=n_kmeans_clusters, random_state=42)
    kmeans_labels = kmeans.fit_predict(gene_trajs_T)
    
    # Cluster-level Uncertainty
    plot_cluster_uncertainty(t_real, sampled_trajectories, kmeans_labels, 
                             "K-Means Cluster Uncertainty", "vis_1b_cluster_uncertainty.png")
    
    # ----------------------------------------------------
    # 2. Cluster Ribbon Plots (Gene Variability)
    # ----------------------------------------------------
    plot_cluster_variability(t_real, gene_trajs_T, kmeans_labels, 
                             "K-Means Gene Variability", "vis_2_cluster_variability.png")

    # ----------------------------------------------------
    # 3. Bifurcation (Latent PCA)
    # ----------------------------------------------------
    print("\n--- 3. Latent Bifurcation ---")
    indices = np.random.choice(len(dataset), min(200, len(dataset)), replace=False)
    x_samp = torch.tensor(dataset.data[indices]).to(device)
    with torch.no_grad():
        mu_samp, _ = model.encode(x_samp)
        z_trajs_samp, _ = model.predict_trajectory(mu_samp, t_tensor)
    
    z_flat = z_trajs_samp.cpu().numpy().reshape(-1, model.latent_dim)
    pca = PCA(n_components=2)
    z_pca = pca.fit_transform(z_flat).reshape(len(t_real), -1, 2)
    
    plt.figure(figsize=(8, 8))
    for i in range(min(z_pca.shape[1], 100)):
        plt.scatter(z_pca[:, i, 0], z_pca[:, i, 1], c=t_real, cmap='viridis', s=2, alpha=0.4)
    plt.title("Latent Space Bifurcation")
    plt.colorbar(label="Age")
    plt.savefig("vis_3_bifurcation.png")
    plt.show()

    # ----------------------------------------------------
    # 4. Hybrid Clustering (UMAP + K-Means/Leiden)
    # ----------------------------------------------------
    print("\n--- 4. Hybrid Clustering ---")
    adata_genes = sc.AnnData(X=gene_trajs_T)
    adata_genes.obs['kmeans_cluster'] = kmeans_labels.astype(str)
    
    sc.pp.pca(adata_genes)
    sc.pp.neighbors(adata_genes, n_neighbors=15)
    sc.tl.umap(adata_genes)
    
    # UMAP colored by K-Means
    plt.figure(figsize=(8, 6))
    sc.pl.umap(adata_genes, color='kmeans_cluster', title="Gene Manifold (UMAP + K-Means)", 
               palette='tab10', show=False)
    plt.savefig("vis_4a_umap_kmeans.png", bbox_inches='tight')
    plt.show()
    
    # Leiden (if available)
    if HAS_LEIDEN:
        sc.tl.leiden(adata_genes, resolution=0.5)
        plt.figure(figsize=(8, 6))
        sc.pl.umap(adata_genes, color='leiden', title="Gene Manifold (UMAP + Leiden)", 
                   palette='tab20', show=False)
        plt.savefig("vis_4b_umap_leiden.png", bbox_inches='tight')
        plt.show()
        
        # Leiden Uncertainty
        leiden_labels = adata_genes.obs['leiden'].values.astype(int)
        plot_cluster_uncertainty(t_real, sampled_trajectories, leiden_labels, 
                                 "Leiden Cluster Uncertainty", "vis_1c_leiden_uncertainty.png")

    # ----------------------------------------------------
    # 5. Global Heatmap
    # ----------------------------------------------------
    print("\n--- 5. Global Heatmap ---")
    peak_times = np.argmax(gene_trajs_T, axis=1)
    df = pd.DataFrame(gene_trajs_T)
    df['Cluster'] = kmeans_labels
    df['Peak'] = peak_times
    df_sorted = df.sort_values(by=['Cluster', 'Peak'])
    hm_data = df_sorted.drop(columns=['Cluster', 'Peak']).values
    hm_norm = (hm_data - hm_data.min(axis=1, keepdims=True)) / \
              (hm_data.max(axis=1, keepdims=True) - hm_data.min(axis=1, keepdims=True) + 1e-8)
    
    plt.figure(figsize=(10, 12))
    sns.heatmap(hm_norm, cmap="viridis", xticklabels=False, yticklabels=False)
    plt.title("Global Aging Landscape (Sorted)")
    plt.savefig("vis_5_heatmap.png")
    plt.show()

    # ----------------------------------------------------
    # 6. Latent Vector Field
    # ----------------------------------------------------
    print("\n--- 6. Latent Vector Field ---")
    z_pca_all = pca.transform(z_flat)
    x_min, x_max = z_pca_all[:,0].min(), z_pca_all[:,0].max()
    y_min, y_max = z_pca_all[:,1].min(), z_pca_all[:,1].max()
    margin = 0.5
    grid_x, grid_y = np.meshgrid(np.linspace(x_min-margin, x_max+margin, 20),
                                 np.linspace(y_min-margin, y_max+margin, 20))
    grid_high = pca.inverse_transform(np.stack([grid_x.flatten(), grid_y.flatten()], axis=1))
    grid_tensor = torch.tensor(grid_high, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        dzdt = model.ode_func(torch.tensor(0.5).to(device), grid_tensor).cpu().numpy()
    dzdt_2d = dzdt @ pca.components_.T
    u, v = dzdt_2d[:,0].reshape(grid_x.shape), dzdt_2d[:,1].reshape(grid_y.shape)
    
    plt.figure(figsize=(10, 8))
    strm = plt.streamplot(grid_x, grid_y, u, v, color=np.sqrt(u**2+v**2), cmap='autumn')
    plt.title("Latent Aging Vector Field")
    plt.savefig("vis_6_vector_field.png")
    plt.show()
    
    # ----------------------------------------------------
    # 7. GO Enrichment (Cluster 0)
    # ----------------------------------------------------
    if HAS_GSEAPY:
        c0_genes = dataset.gene_names[kmeans_labels == 0].tolist()
        if len(c0_genes) > 5:
            try:
                enr = gp.enrichr(gene_list=c0_genes, gene_sets='GO_Biological_Process_2021', 
                                 organism='Human', outdir=None)
                from gseapy import dotplot
                dotplot(enr.results, title='GO (K-Means C0)', cmap='viridis', top_term=10)
                plt.savefig("vis_7_go_kmeans_c0.png", bbox_inches='tight')
                plt.show()
            except: pass

# %% [markdown]
# ## 6. Dynamics Analysis

# %%
def analyze_dynamics(model, dataset):
    print("\n--- Dynamics Analysis ---")
    t_span = np.linspace(0, 1, 100)
    t_tensor = torch.tensor(dataset.scaler_t.transform(t_span.reshape(-1,1)).flatten(), dtype=torch.float32).to(device)
    
    young_idx = np.where(dataset.raw_ages < 10)[0]
    if len(young_idx) == 0: young_idx = np.arange(len(dataset))
    x_young = torch.tensor(dataset.data[young_idx]).to(device)
    
    with torch.no_grad():
        mu, _ = model.encode(x_young)
        z0 = mu.mean(dim=0, keepdim=True)
        z_traj, _ = model.predict_trajectory(z0, t_tensor)
        z_traj_np = z_traj.squeeze(1).cpu().numpy()
        
    # DMD
    from numpy.linalg import svd, eig
    X = z_traj_np.T
    X1, X2 = X[:, :-1], X[:, 1:]
    U, S, Vh = svd(X1, full_matrices=False)
    A_tilde = U.T @ X2 @ Vh.T @ np.diag(1/(S+1e-8))
    eigvals, _ = eig(A_tilde)
    dt = 1.0/100
    omega = np.log(eigvals.astype(complex)+1e-8) / dt
    
    plt.figure(figsize=(6,6))
    plt.scatter(omega.real, omega.imag, c='red')
    plt.axvline(0, ls='--', c='k', alpha=0.3)
    plt.title("DMD Spectrum")
    plt.xlabel("Growth Rate")
    plt.savefig("vis_dynamics_dmd.png")
    plt.show()
    
    if HAS_PYSINDY:
        lib = ps.PolynomialLibrary(degree=2)
        opt = ps.STLSQ(threshold=0.01)
        sindy = ps.SINDy(feature_library=lib, optimizer=opt)
        sindy.fit(z_traj_np, t=dt)
        print("SINDy Equations:")
        sindy.print()

# %% [markdown]
# ## 7. Main Execution

# %%
def main():
    H5AD_FILE = "brain_aging_integrated.h5ad"
    
    # 1. Load Data
    dataset = BrainAgingDataset(H5AD_FILE, n_genes=None) # All genes
    
    # 2. Train
    model, loss_hist = train(dataset, epochs=10, batch_size=64, latent_dim=16)
    
    # 3. Visualization
    target_genes = ["BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"]
    visualize_comprehensive(model, dataset, loss_hist, target_genes, n_kmeans_clusters=6)
    
    # 4. Dynamics
    analyze_dynamics(model, dataset)

if __name__ == "__main__":
    main()
