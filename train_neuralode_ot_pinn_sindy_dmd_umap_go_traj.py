# %% [markdown]
# # Physics-Informed Neural ODE: Ultimate Suite (v20)
# 
# ## 概要
# 物理法則に基づく損失関数 (SINDy, Jacobian, OT) を導入し、
# 不確実性と多様性を明確に区別した包括的な可視化を行います。
# **v20修正**: ユーザー指定の変数名 (`age_numerical`, `n_cols`) を尊重し、データセット構造を維持しました。
# 
# ## 実装機能
# 1. **Physics-Informed Loss**:
#    - Reconstruction Loss (MSE)
#    - Optimal Transport Loss (Sinkhorn)
#    - SINDy Loss (Equation Discovery)
#    - Jacobian Regularization (Smoothness)
# 2. **Uncertainty Analysis**:
#    - Gene-level / Cluster-level (K-Means, UMAP/Leiden)
# 3. **Cluster Ribbon Plots (Variability)**:
#    - K-Means / UMAP/Leiden
# 4. **Standard Visualizations**:
#    - Bifurcation, Global Heatmap, Latent Vector Field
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
import torch.autograd as autograd
from torch.utils.data import Dataset, DataLoader
from torchdiffeq import odeint

# Sklearn & Scipy
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import scipy.sparse as sp

# Leiden (for UMAP clustering)
try:
    import leidenalg
    HAS_LEIDEN = True
    print("leidenalg found. Leiden clustering enabled.")
except ImportError:
    HAS_LEIDEN = False
    print("Warning: 'leidenalg' not found. Leiden clustering plots will be skipped.")

# PySINDy (For Post-hoc Analysis)
try:
    import pysindy as ps
    HAS_PYSINDY = True
except ImportError:
    HAS_PYSINDY = False

# GeomLoss (Optional)
try:
    import geomloss
    HAS_GEOMLOSS = True
except ImportError:
    HAS_GEOMLOSS = False
    print("geomloss not found. Using simple Sinkhorn implementation.")

# GO解析
try:
    import gseapy as gp
    HAS_GSEAPY = True
except ImportError:
    HAS_GSEAPY = False

# 設定
plt.style.use('seaborn-v0_8-whitegrid')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# %% [markdown]
# ## 1. データ読み込み (Read-Only)

# %%
def create_dummy_data_in_memory(n_samples=500, n_genes=3000):
    print(f"Generating dummy data ({n_samples} samples, {n_genes} genes)...")
    X = np.random.randn(n_samples, n_genes)
    ages = np.random.uniform(0, 80, n_samples)
    t = ages[:, None]
    
    # Dynamics Injection
    X[:, :300] += -np.tanh((t-15)/10) * 2.5 # Decay
    X[:, 300:600] += np.tanh((t-60)/10) * 2.5 # Growth
    X[:, 600:900] += np.exp(-((t-35)**2)/100) * 4.0 # Peak
    X[:, 900:1200] -= (t/80) * 2.0 # Linear
    
    adata = sc.AnnData(X=X)
    # ユーザー指定: 'age_numerical' カラムを使用
    adata.obs['age_numerical'] = ages 
    adata.var_names = [f"Gene_{i}" for i in range(n_genes)]
    
    targets = ["BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"]
    for i, tgt in enumerate(targets):
        if i < n_genes: adata.var_names.values[i] = tgt
    return adata

def load_data_readonly(h5ad_path="brain_aging_integrated.h5ad", n_genes=None):
    if os.path.exists(h5ad_path):
        print(f"Loading: {h5ad_path}")
        adata = sc.read_h5ad(h5ad_path)
    else:
        print("Using dummy data.")
        adata = create_dummy_data_in_memory()
    
    if n_genes is not None and n_genes < adata.n_vars:
        print(f"Selecting top {n_genes} genes...")
        sc.pp.highly_variable_genes(adata, n_top_genes=n_genes, subset=True)
        adata = adata[:, adata.var['highly_variable']]
    else:
        print(f"Using all {adata.n_vars} genes.")
    return adata

class BrainAgingDataset(Dataset):
    def __init__(self, h5ad_path, n_genes=None):
        self.adata = load_data_readonly(h5ad_path, n_genes)
        self.gene_names = np.array(self.adata.var_names)
        
        if sp.issparse(self.adata.X): X = self.adata.X.toarray()
        else: X = self.adata.X
            
        self.scaler_x = StandardScaler()
        self.data = self.scaler_x.fit_transform(X).astype(np.float32)
        
        # ユーザー指定: 'age_numerical' を優先使用
        if 'age_numerical' in self.adata.obs:
            ages = self.adata.obs['age_numerical'].values.astype(np.float32)
        elif 'age' in self.adata.obs:
            print("Warning: 'age_numerical' not found, using 'age'.")
            ages = self.adata.obs['age'].values.astype(np.float32)
        else:
            print("Warning: Age column not found. Using dummy ages.")
            ages = np.random.uniform(0, 80, len(X)).astype(np.float32)

        self.raw_ages = ages
        self.scaler_t = MinMaxScaler()
        self.time = self.scaler_t.fit_transform(ages.reshape(-1, 1)).flatten()
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.time[idx]

# %% [markdown]
# ## 2. Physics-Informed Neural ODE Models

# %%
class SINDyLibrary(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.library_dim = 1 + 2 * latent_dim 
    def forward(self, z):
        batch_size = z.shape[0]
        ones = torch.ones(batch_size, 1).to(z.device)
        theta = torch.cat([ones, z, z**2], dim=1)
        return theta

class ODEFunc(nn.Module):
    def __init__(self, latent_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim)
        )
    def forward(self, t, z):
        # FIX: Robust handling for scalar/float t
        if isinstance(t, (float, int)):
            t = torch.tensor(t).to(z.device)
            
        if t.ndim == 0: 
            t_vec = torch.ones(z.shape[0], 1).to(z.device) * t
        elif t.ndim == 1 and t.shape[0] == 1:
            t_vec = torch.ones(z.shape[0], 1).to(z.device) * t[0]
        else: 
            t_vec = t.view(-1, 1) # Ensure [Batch, 1]
            
        zt = torch.cat([z, t_vec], dim=1)
        return self.net(zt)

class InitialValueEncoder(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dim=256):
        super().__init__()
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
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim)
        )
    def forward(self, z): return self.net(z)

class PhysicsInformedODE(nn.Module):
    def __init__(self, input_dim, latent_dim=16):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = InitialValueEncoder(input_dim, latent_dim)
        self.ode_func = ODEFunc(latent_dim)
        self.decoder = VAEDecoder(latent_dim, input_dim)
        self.sindy_lib = SINDyLibrary(latent_dim)
        self.sindy_coeffs = nn.Parameter(torch.randn(self.sindy_lib.library_dim, latent_dim) * 0.01)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z0 = self.encoder.reparameterize(mu, logvar)
        return z0, mu, logvar

    def predict_trajectory(self, z0, t_grid):
        z_traj = odeint(self.ode_func, z0, t_grid, method='rk4')
        T, B, L = z_traj.shape
        x_traj = self.decoder(z_traj.reshape(T*B, L))
        x_traj = x_traj.reshape(T, B, -1)
        return z_traj, x_traj

# %% [markdown]
# ## 3. Loss Functions

# %%
def sinkhorn_loss_simple(x, y, epsilon=0.1, n_iters=5):
    C = torch.cdist(x, y, p=2) ** 2
    K = torch.exp(-C / epsilon)
    u = torch.ones(x.size(0), device=x.device)
    v = torch.ones(y.size(0), device=y.device)
    for _ in range(n_iters):
        u = 1.0 / (K @ v + 1e-8)
        v = 1.0 / (K.T @ u + 1e-8)
    P = torch.diag(u) @ K @ torch.diag(v)
    return torch.sum(P * C)

def hutchinson_jacobian_reg(ode_func, z, t):
    z.requires_grad_(True)
    f = ode_func(t, z)
    v = torch.randn_like(z).to(z.device)
    v = v / (torch.norm(v, dim=1, keepdim=True) + 1e-8)
    vjp = autograd.grad(f, z, grad_outputs=v, create_graph=True, retain_graph=True)[0]
    return torch.mean(torch.norm(vjp, dim=1)**2)

# %% [markdown]
# ## 4. Physics-Informed Training Loop

# %%
def train(dataset, epochs=100, batch_size=64, latent_dim=16):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = PhysicsInformedODE(dataset.data.shape[1], latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    recon_criterion = nn.MSELoss()
    loss_history = []
    
    print(f"Training Start: Epochs={epochs}, Latent={latent_dim}")
    
    for epoch in tqdm(range(epochs)):
        epoch_loss = 0
        for x_batch, t_batch in dataloader:
            x_batch = x_batch.to(device)
            t_batch = t_batch.to(device)
            optimizer.zero_grad()
            
            # --- 1. Forward Pass ---
            z0, mu, logvar = model(x_batch)
            
            t_unique = torch.unique(t_batch)
            if len(t_unique) == 0: continue
            
            t_integ = torch.cat([torch.tensor([0.0]).to(device), t_unique])
            t_integ, _ = torch.sort(t_integ)
            t_integ = torch.unique(t_integ)
            
            z_traj_all = odeint(model.ode_func, z0, t_integ, method='rk4')
            
            z_pred_list = []
            for i, t_val in enumerate(t_batch):
                diff = torch.abs(t_integ - t_val)
                idx = torch.argmin(diff)
                z_pred_list.append(z_traj_all[idx, i, :])
            z_pred = torch.stack(z_pred_list)
            
            # --- 2. Loss Calculation ---
            # A. Reconstruction Loss
            x_recon = model.decoder(z_pred)
            loss_recon = recon_criterion(x_recon, x_batch)
            
            # B. Optimal Transport Loss
            loss_ot = 0
            if HAS_GEOMLOSS:
                loss_func = geomloss.SamplesLoss(loss="sinkhorn", p=2, blur=0.05)
                loss_ot = loss_func(z0, z_pred)
            else:
                loss_ot = sinkhorn_loss_simple(z0, z_pred)
            
            # C. Jacobian Regularization
            t_rand = torch.rand(1).to(device) # Ensure tensor
            loss_jac = hutchinson_jacobian_reg(model.ode_func, z_pred, t_rand)
            
            # D. SINDy Loss
            z_in = z_pred.detach().requires_grad_(True)
            dz_dt_net = model.ode_func(t_rand, z_in)
            theta = model.sindy_lib(z_in)
            dz_dt_sindy = torch.matmul(theta, model.sindy_coeffs)
            loss_sindy = torch.mean((dz_dt_net - dz_dt_sindy)**2)
            loss_sparsity = torch.mean(torch.abs(model.sindy_coeffs))
            
            # Total Loss (User Coefficients)
            loss = loss_recon + 0.1 * loss_ot + 0.1 * loss_jac + 0.1 * loss_sindy + 0.01 * loss_sparsity
            # loss = loss_recon + 0.1 * loss_ot + 0.1 * loss_jac

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(dataloader)
        loss_history.append(avg_loss)
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")
            
    return model, loss_history

# %% [markdown]
# ## 5. 可視化関数群 (n_cols 対応)

# %%
def plot_cluster_uncertainty(t_real, sampled_trajectories, labels, cluster_type, filename, n_cols=3):
    """
    Cluster Uncertainty (Model Confidence)
    n_cols: ユーザー指定の列数 (デフォルト3)
    """
    unique_labels = np.unique(labels)
    n_rows = (len(unique_labels) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = axes.flatten()
    
    print(f"Plotting {cluster_type} Uncertainty (cols={n_cols})...")
    for i, cid in enumerate(sorted(unique_labels)):
        if i >= len(axes): break
        ax = axes[i]
        indices = np.where(labels == cid)[0]
        if len(indices) == 0: continue
        
        # [N_sim, Time, Genes] -> Mean(Genes) -> [N_sim, Time]
        cluster_means_per_run = sampled_trajectories[:, :, indices].mean(axis=2)
        grand_mean = cluster_means_per_run.mean(axis=0)
        grand_std = cluster_means_per_run.std(axis=0)
        
        ax.plot(t_real, grand_mean, color=f'C{i}', linewidth=3, label='Model Mean')
        ax.fill_between(t_real, grand_mean - grand_std, grand_mean + grand_std, 
                        color=f'C{i}', alpha=0.3, label='Uncertainty (±1 SD)')
        ax.set_title(f"Cluster {cid} (Model Confidence)")
        ax.grid(True, alpha=0.3)
        if i==0: ax.legend()
    plt.suptitle(f"{cluster_type} Uncertainty", y=1.02)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

def plot_cluster_variability(t_real, mean_gene_trajectories, labels, cluster_type, filename, n_cols=3):
    """
    Cluster Variability (Biological Heterogeneity)
    n_cols: ユーザー指定の列数
    """
    unique_labels = np.unique(labels)
    n_rows = (len(unique_labels) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = axes.flatten()
    
    print(f"Plotting {cluster_type} Variability (cols={n_cols})...")
    for i, cid in enumerate(sorted(unique_labels)):
        if i >= len(axes): break
        ax = axes[i]
        indices = np.where(labels == cid)[0]
        if len(indices) == 0: continue
        
        cluster_data = mean_gene_trajectories[indices]
        c_mean = cluster_data.mean(axis=0)
        c_std = cluster_data.std(axis=0)
        
        ax.plot(t_real, c_mean, color=f'C{i}', linewidth=3, label='Cluster Mean')
        ax.fill_between(t_real, c_mean - c_std, c_mean + c_std, 
                        color=f'C{i}', alpha=0.3, label='Variability (±1 SD)')
        for j in range(min(10, len(cluster_data))):
            ax.plot(t_real, cluster_data[j], color='gray', alpha=0.1)
            
        ax.set_title(f"Cluster {cid} (Gene Variability)")
        ax.grid(True, alpha=0.3)
        if i==0: ax.legend()
    plt.suptitle(f"{cluster_type} Variability", y=1.02)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

def run_go_enrichment(gene_names, labels, filename_prefix):
    if not HAS_GSEAPY: return
    unique_labels = np.unique(labels)
    print("\n--- GO Enrichment ---")
    for cid in sorted(unique_labels):
        cluster_genes = gene_names[labels == cid].tolist()
        if len(cluster_genes) < 5: continue
        try:
            enr = gp.enrichr(gene_list=cluster_genes, gene_sets='GO_Biological_Process_2021',
                             organism='Human', outdir=None)
            res = enr.results
            if not res.empty:
                res_f = res[res['Adjusted P-value'] < 0.05].sort_values('Adjusted P-value')
                if not res_f.empty:
                    from gseapy import dotplot
                    dotplot(res_f, title=f'GO Cluster {cid}', cmap='viridis', top_term=10)
                    plt.savefig(f"{filename_prefix}_c{cid}.png", bbox_inches='tight')
                    plt.close()
        except: pass

# %% [markdown]
# ## 6. 統合可視化実行

# %%
def visualize_comprehensive(model, dataset, loss_history, target_genes, n_kmeans_clusters=24, n_cols=3):
    model.eval()
    t_real = np.linspace(0, 80, 100)
    t_norm = dataset.scaler_t.transform(t_real.reshape(-1, 1)).flatten()
    t_tensor = torch.tensor(t_norm, dtype=torch.float32).to(device)
    
    # --- 0. Uncertainty Sampling ---
    print("\n--- Sampling Trajectories ---")
    young_idx = np.where(dataset.raw_ages < 10)[0]
    if len(young_idx) == 0: young_idx = np.arange(len(dataset))
    x_young = torch.tensor(dataset.data[young_idx]).to(device)
    
    with torch.no_grad():
        mu_pop, logvar_pop = model.encoder(x_young)
        z0_mean = mu_pop.mean(dim=0, keepdim=True)
        z0_logvar = logvar_pop.mean(dim=0, keepdim=True)
    
    n_samples = 30
    sampled_trajectories = []
    for _ in range(n_samples):
        with torch.no_grad():
            std = torch.exp(0.5 * z0_logvar)
            eps = torch.randn_like(std)
            z0 = z0_mean + eps * std
            _, x_traj = model.predict_trajectory(z0, t_tensor)
            sampled_trajectories.append(x_traj.squeeze(1).cpu().numpy())
    
    sampled_trajectories = np.array(sampled_trajectories) # [N, Time, Genes]
    traj_mean = sampled_trajectories.mean(axis=0) # [Time, Genes]
    traj_std = sampled_trajectories.std(axis=0)
    
    # --- 1. Gene-level Uncertainty ---
    plt.figure(figsize=(10, 6))
    for gene in target_genes:
        if gene in dataset.gene_names:
            idx = np.where(dataset.gene_names == gene)[0][0]
            m, s = traj_mean[:, idx], traj_std[:, idx]
            p = plt.plot(t_real, m, label=gene, linewidth=2)
            plt.fill_between(t_real, m-s, m+s, color=p[0].get_color(), alpha=0.2)
    plt.title("Target Gene Uncertainty")
    plt.legend()
    plt.savefig("vis_1_gene_uncertainty.png")
    plt.show()
    
    # --- Clustering ---
    gene_trajs_T = traj_mean.T # [Genes, Time]
    kmeans = KMeans(n_clusters=n_kmeans_clusters, random_state=42)
    kmeans_labels = kmeans.fit_predict(gene_trajs_T)
    
    leiden_labels = None
    if HAS_LEIDEN:
        adata_genes = sc.AnnData(X=gene_trajs_T)
        sc.pp.pca(adata_genes)
        sc.pp.neighbors(adata_genes, n_neighbors=15)
        sc.tl.umap(adata_genes) # UMAP calculation
        
        # Leiden Clustering
        sc.tl.leiden(adata_genes, resolution=0.5)
        leiden_labels = adata_genes.obs['leiden'].values.astype(int)
        
        # Plot UMAP colored by K-Means
        plt.figure(figsize=(8, 6))
        adata_genes.obs['kmeans'] = kmeans_labels.astype(str)
        sc.pl.umap(adata_genes, color='kmeans', title="Gene Manifold UMAP (K-Means)", 
                   palette='tab20', show=False)
        plt.savefig("vis_umap_kmeans.png", bbox_inches='tight')
        plt.show()
        
        # Plot UMAP colored by Leiden
        plt.figure(figsize=(8, 6))
        sc.pl.umap(adata_genes, color='leiden', title="Gene Manifold UMAP (Leiden)", 
                   palette='tab20', show=False)
        plt.savefig("vis_umap_leiden.png", bbox_inches='tight')
        plt.show()
    
    # --- 2. Cluster Visualization (Uncertainty & Variability) ---
    plot_cluster_uncertainty(t_real, sampled_trajectories, kmeans_labels, "K-Means", "vis_2a_kmeans_unc.png", n_cols=n_cols)
    plot_cluster_variability(t_real, gene_trajs_T, kmeans_labels, "K-Means", "vis_2b_kmeans_var.png", n_cols=n_cols)
    
    if leiden_labels is not None:
        plot_cluster_uncertainty(t_real, sampled_trajectories, leiden_labels, "Leiden", "vis_2c_leiden_unc.png", n_cols=n_cols)
        plot_cluster_variability(t_real, gene_trajs_T, leiden_labels, "Leiden", "vis_2d_leiden_var.png", n_cols=n_cols)

    # --- 3. GO Enrichment ---
    run_go_enrichment(dataset.gene_names, kmeans_labels, "go_kmeans")
    if leiden_labels is not None:
        run_go_enrichment(dataset.gene_names, leiden_labels, "go_leiden")

    # --- 4. Bifurcation ---
    with torch.no_grad():
        z_traj_mean = odeint(model.ode_func, z0_mean, t_tensor, method='rk4').squeeze(1).cpu().numpy()
        
    pca = PCA(n_components=2)
    z_pca = pca.fit_transform(z_traj_mean)
    
    plt.figure(figsize=(8,8))
    plt.scatter(z_pca[:,0], z_pca[:,1], c=t_real, cmap='viridis')
    plt.title("Latent Bifurcation (Mean Trajectory)")
    plt.colorbar(label="Age")
    plt.savefig("vis_3_bifurcation.png")
    plt.show()
    
    # --- 5. Global Heatmap (Improved) ---
    print("\n--- Generating Global Heatmap ---")
    peak_times = np.argmax(gene_trajs_T, axis=1)
    df = pd.DataFrame(gene_trajs_T)
    df['Cluster'] = kmeans_labels
    df['Peak'] = peak_times
    df_sorted = df.sort_values(['Cluster', 'Peak'])
    hm_data = df_sorted.drop(columns=['Cluster', 'Peak']).values
    
    # Normalize for heatmap (0-1)
    hm_norm = (hm_data - hm_data.min(axis=1, keepdims=True)) / \
              (hm_data.max(axis=1, keepdims=True) - hm_data.min(axis=1, keepdims=True) + 1e-8)
    
    plt.figure(figsize=(10, 12))
    sns.heatmap(hm_norm, cmap="viridis", xticklabels=False, yticklabels=False, cbar_kws={'label': 'Normalized Expression'})
    
    cluster_counts = df_sorted['Cluster'].value_counts(sort=False).sort_index()
    cum_counts = np.cumsum(cluster_counts.values)
    for y in cum_counts[:-1]:
        plt.axhline(y, color='white', linewidth=1)
        
    plt.title("Global Aging Landscape (Sorted by Cluster & Peak Time)")
    plt.xlabel("Age (0 -> 80)")
    plt.ylabel("Genes (Grouped by Cluster)")
    plt.savefig("vis_4_heatmap.png")
    plt.show()
    
    # --- 6. Vector Field ---
    z_pca_all = pca.transform(z_traj_mean)
    x_min, x_max = z_pca_all[:,0].min(), z_pca_all[:,0].max()
    y_min, y_max = z_pca_all[:,1].min(), z_pca_all[:,1].max()
    grid_x, grid_y = np.meshgrid(np.linspace(x_min, x_max, 20), np.linspace(y_min, y_max, 20))
    grid_high = pca.inverse_transform(np.stack([grid_x.flatten(), grid_y.flatten()], axis=1))
    grid_tensor = torch.tensor(grid_high, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        dzdt = model.ode_func(torch.tensor(0.5).to(device), grid_tensor).cpu().numpy()
    dzdt_2d = dzdt @ pca.components_.T
    u, v = dzdt_2d[:,0].reshape(grid_x.shape), dzdt_2d[:,1].reshape(grid_y.shape)

    plt.figure(figsize=(10, 8))
    strm = plt.streamplot(grid_x, grid_y, u, v, color=np.sqrt(u**2+v**2), cmap='autumn')

    plt.title("Latent Vector Field")
    plt.savefig("vis_5_vector_field.png")
    plt.show()

# %% [markdown]
# ## 7. Post-hoc Analysis

# %%
def analyze_dynamics_posthoc(model, dataset):
    print("\n--- SINDy Analysis ---")
    t_tensor = torch.tensor(dataset.scaler_t.transform(np.linspace(0, 80, 100).reshape(-1,1)).flatten(), dtype=torch.float32).to(device)
    
    young_idx = np.where(dataset.raw_ages < 10)[0]
    if len(young_idx) == 0: young_idx = np.arange(len(dataset))
    x_young = torch.tensor(dataset.data[young_idx]).to(device)
    
    with torch.no_grad():
        mu, _ = model.encoder(x_young)
        z0 = mu.mean(dim=0, keepdim=True)
        z_traj, _ = model.predict_trajectory(z0, t_tensor)
        z_traj_np = z_traj.squeeze(1).cpu().numpy()

    if HAS_PYSINDY:
        lib = ps.PolynomialLibrary(degree=2)
        opt = ps.STLSQ(threshold=0.01)
        sindy = ps.SINDy(feature_library=lib, optimizer=opt)
        sindy.fit(z_traj_np, t=0.01)
        sindy.print()

# %% [markdown]
# ## 8. Main

# %%
def main():
    H5AD_FILE = "brain_aging_integrated.h5ad"
    dataset = BrainAgingDataset(H5AD_FILE, n_genes=None)
    model, loss_hist = train(dataset, epochs=100, batch_size=64, latent_dim=16)
    
    target_genes = ["BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"]
    visualize_comprehensive(model, dataset, loss_hist, target_genes, n_kmeans_clusters=24, n_cols=6)
    analyze_dynamics_posthoc(model, dataset)

if __name__ == "__main__":
    main()
