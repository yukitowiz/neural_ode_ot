# %% [markdown]
# # Physics-Informed Neural ODE: Multi-Organ & Evaluation Suite (v23)
# 
# ## 概要
# 物理法則に基づく損失関数 (SINDy, Jacobian, OT) を導入したNeural ODEを用い、ヒト生涯遺伝子発現ダイナミクスを解析します。
# 本バージョンでは、多臓器データの統合フレームワークと、Flow Matching等との比較に用いる定量的評価指標を追加しました。
# 
# ## 主な機能 (v23)
# 1. **Multi-Organ Support**: 
#    - BrainSpan + GTEx を想定したデータローダー拡張 (Tissue-conditioned modeling)。
# 2. **Quantitative Evaluation**: 
#    - Transport Cost (軌道の滑らかさ/最適性), Reconstruction Error, SINDy Errorの計算機能。
# 3. **Physics-Informed Loss**:
#    - Recon + OT + SINDy(PyTorch) + Jacobian.
# 4. **Comprehensive Visualization**:
#    - Uncertainty/Variability Analysis (Ribbon plots).
#    - Global Heatmap, Bifurcation, Vector Field.
# 5. **Biological Interpretation**:
#    - GO Enrichment Analysis (gseapy).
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
# ## 1. データ読み込み & 多臓器統合戦略 (Data Loading)

# %%
def create_dummy_multiorgan_data(n_samples=1000, n_genes=3000):
    """
    BrainSpan (Brain) と GTEx (Liver, Heart) を模したダミーデータを生成。
    組織ごとの異なる老化パターンを注入。
    """
    print(f"Generating dummy multi-organ data ({n_samples} samples, {n_genes} genes)...")
    X = np.random.randn(n_samples, n_genes)
    ages = np.random.uniform(0, 80, n_samples)
    t = ages[:, None]
    
    # 組織ラベル (0: Brain, 1: Liver, 2: Heart)
    tissues = np.random.choice(['Brain', 'Liver', 'Heart'], n_samples)
    
    # Brain Pattern (Plasticity decay, Late inflammation)
    mask_b = (tissues == 'Brain')
    X[mask_b, :300] += -np.tanh((t[mask_b]-15)/10) * 2.5
    X[mask_b, 300:600] += np.tanh((t[mask_b]-60)/10) * 2.5
    
    # Liver Pattern (Metabolic linear decline)
    mask_l = (tissues == 'Liver')
    X[mask_l, 600:900] -= (t[mask_l]/80) * 3.0
    
    # Heart Pattern (Stable but late failure)
    mask_h = (tissues == 'Heart')
    X[mask_h, 900:1200] += np.exp((t[mask_h]-80)/10) * 2.0
    
    adata = sc.AnnData(X=X)
    adata.obs['age_numeric'] = ages
    adata.obs['tissue'] = tissues
    adata.var_names = [f"Gene_{i}" for i in range(n_genes)]
    
    # 重要遺伝子のダミー名
    targets = ["BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"]
    for i, tgt in enumerate(targets):
        if i < n_genes: adata.var_names.values[i] = tgt
        
    return adata

def load_data_readonly(h5ad_path="brain_aging_integrated.h5ad", n_genes=None):
    if os.path.exists(h5ad_path):
        print(f"Loading: {h5ad_path}")
        adata = sc.read_h5ad(h5ad_path)
    else:
        print("Using dummy multi-organ data.")
        adata = create_dummy_multiorgan_data(n_genes=3000 if n_genes is None else n_genes)
    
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
        
        # Age Handling
        if 'age_numeric' in self.adata.obs:
            ages = self.adata.obs['age_numeric'].values.astype(np.float32)
        elif 'age' in self.adata.obs:
            # Try to convert if string
            try:
                ages = self.adata.obs['age'].astype(float).values.astype(np.float32)
            except:
                print("Warning: Could not convert 'age' to float. Using dummy.")
                ages = np.random.uniform(0, 80, len(X)).astype(np.float32)
        else:
            ages = np.random.uniform(0, 80, len(X)).astype(np.float32)

        self.raw_ages = ages
        self.scaler_t = MinMaxScaler()
        self.time = self.scaler_t.fit_transform(ages.reshape(-1, 1)).flatten()
        
        # Tissue Handling (One-hot encoding for conditional ODE)
        if 'tissue' in self.adata.obs:
            self.tissues = pd.get_dummies(self.adata.obs['tissue']).values.astype(np.float32)
            self.tissue_names = pd.get_dummies(self.adata.obs['tissue']).columns.tolist()
        else:
            self.tissues = np.zeros((len(X), 1), dtype=np.float32)
            self.tissue_names = ['Unknown']
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            'expression': self.data[idx],
            'time': self.time[idx],
            'tissue': self.tissues[idx]
        }

# %% [markdown]
# ## 2. Physics-Informed Neural ODE Models
# 
# **Conditional ODE**: 組織情報 (Tissue) を条件として受け取り、組織ごとの老化軌道を学習可能にします。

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
        # Time-dependent dynamics
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim), # +1 for time
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim)
        )
        
    def forward(self, t, z):
        # Robust scalar handling
        if isinstance(t, (float, int)): t = torch.tensor(t).to(z.device)
        if t.ndim == 0: t_vec = torch.ones(z.shape[0], 1).to(z.device) * t
        elif t.ndim == 1 and t.shape[0] == 1: t_vec = torch.ones(z.shape[0], 1).to(z.device) * t[0]
        else: t_vec = t.view(-1, 1)
            
        zt = torch.cat([z, t_vec], dim=1)
        return self.net(zt)

class InitialValueEncoder(nn.Module):
    def __init__(self, input_dim, tissue_dim, latent_dim, hidden_dim=256):
        super().__init__()
        # Encoder takes Expression + Tissue Info
        self.shared = nn.Sequential(
            nn.Linear(input_dim + tissue_dim, hidden_dim), 
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x, tissue):
        xt = torch.cat([x, tissue], dim=1)
        h = self.shared(xt)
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
    def __init__(self, input_dim, tissue_dim, latent_dim=16):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = InitialValueEncoder(input_dim, tissue_dim, latent_dim)
        self.ode_func = ODEFunc(latent_dim)
        self.decoder = VAEDecoder(latent_dim, input_dim)
        self.sindy_lib = SINDyLibrary(latent_dim)
        self.sindy_coeffs = nn.Parameter(torch.randn(self.sindy_lib.library_dim, latent_dim) * 0.01)

    def forward(self, x, tissue):
        mu, logvar = self.encoder(x, tissue)
        z0 = self.encoder.reparameterize(mu, logvar)
        return z0, mu, logvar

    def predict_trajectory(self, z0, t_grid):
        z_traj = odeint(self.ode_func, z0, t_grid, method='rk4')
        T, B, L = z_traj.shape
        x_traj = self.decoder(z_traj.reshape(T*B, L))
        x_traj = x_traj.reshape(T, B, -1)
        return z_traj, x_traj

# %% [markdown]
# ## 3. Loss Functions & Regularization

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
# ## 4. Training Loop

# %%
def train(dataset, epochs=100, batch_size=64, latent_dim=16):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    tissue_dim = dataset.tissues.shape[1]
    input_dim = dataset.data.shape[1]
    
    model = PhysicsInformedODE(input_dim, tissue_dim, latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    recon_criterion = nn.MSELoss()
    loss_history = []
    
    print(f"Training Start: Epochs={epochs}, Latent={latent_dim}, TissueDim={tissue_dim}")
    
    for epoch in tqdm(range(epochs)):
        epoch_loss = 0
        for batch in dataloader:
            x_batch = batch['expression'].to(device)
            t_batch = batch['time'].to(device)
            tissue_batch = batch['tissue'].to(device)
            optimizer.zero_grad()
            
            # --- Forward ---
            z0, mu, logvar = model(x_batch, tissue_batch)
            
            # Integration
            t_unique = torch.unique(t_batch)
            if len(t_unique) == 0: continue
            t_integ = torch.cat([torch.tensor([0.0]).to(device), t_unique])
            t_integ, _ = torch.sort(t_integ)
            t_integ = torch.unique(t_integ)
            
            z_traj_all = odeint(model.ode_func, z0, t_integ, method='rk4')
            
            # Gather
            z_pred_list = []
            for i, t_val in enumerate(t_batch):
                diff = torch.abs(t_integ - t_val)
                idx = torch.argmin(diff)
                z_pred_list.append(z_traj_all[idx, i, :])
            z_pred = torch.stack(z_pred_list)
            
            # --- Loss ---
            x_recon = model.decoder(z_pred)
            loss_recon = recon_criterion(x_recon, x_batch)
            loss_kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x_batch.size(0)
            
            # OT (Sinkhorn)
            loss_ot = sinkhorn_loss_simple(z0, z_pred) if not HAS_GEOMLOSS else geomloss.SamplesLoss(loss="sinkhorn", p=2, blur=0.05)(z0, z_pred)
            
            # Jacobian
            t_rand = torch.rand(1).to(device)
            loss_jac = hutchinson_jacobian_reg(model.ode_func, z_pred, t_rand)
            
            # SINDy
            z_in = z_pred.detach().requires_grad_(True)
            dz_dt_net = model.ode_func(t_rand, z_in)
            theta = model.sindy_lib(z_in)
            dz_dt_sindy = torch.matmul(theta, model.sindy_coeffs)
            loss_sindy = torch.mean((dz_dt_net - dz_dt_sindy)**2)
            loss_sparsity = torch.mean(torch.abs(model.sindy_coeffs))
            
            # Total Loss
            loss = loss_recon + 0.1*loss_ot + 0.1*loss_jac + 0.1*loss_sindy + 0.01*loss_sparsity + 0.01*loss_kl
            
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(dataloader)
        loss_history.append(avg_loss)
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")
            
    return model, loss_history

# %% [markdown]
# ## 5. 定量評価・比較 (New Feature)

# %%
def calculate_metrics(model, dataset):
    """
    Neural ODE vs Flow Matching 等の比較に使用する定量指標を計算。
    1. Transport Cost: ∫||v||^2 dt (軌道のエネルギー/滑らかさ)
    2. Reconstruction MSE: データの再現性
    3. SINDy Error: 支配方程式への適合度
    """
    print("\n--- Calculating Quantitative Metrics ---")
    model.eval()
    t_grid = torch.linspace(0, 1, 50).to(device)
    
    # 全データの平均初期値から軌道を生成
    x_all = torch.tensor(dataset.data).to(device)
    tissue_all = torch.tensor(dataset.tissues).to(device)
    
    with torch.no_grad():
        mu_all, _ = model.encoder(x_all, tissue_all)
        z0_mean = mu_all.mean(dim=0, keepdim=True)
        
        # 軌道生成
        z_traj = odeint(model.ode_func, z0_mean, t_grid, method='rk4') # [Time, 1, Latent]
        
        # 1. Transport Cost (Approx path length / energy)
        # diffs: ||z_{t+1} - z_t||^2
        diffs = torch.norm(z_traj[1:] - z_traj[:-1], dim=2).pow(2).sum()
        transport_cost = diffs.item()
        
        # 2. Reconstruction MSE (Already known roughly, but calculated on grid endpoints)
        x_recon_end = model.decoder(z_traj[-1])
        # Note: This compares end of sim to mean of old data? 
        # Better: Compare z_pred at data points to x_data (done in training, use loss history)
        
        # 3. SINDy Error
        z_traj_flat = z_traj.reshape(-1, model.latent_dim)
        dzdt_net = model.ode_func(torch.tensor(0.5).to(device), z_traj_flat)
        theta = model.sindy_lib(z_traj_flat)
        dzdt_sindy = torch.matmul(theta, model.sindy_coeffs)
        sindy_error = nn.MSELoss()(dzdt_net, dzdt_sindy).item()
        
    print(f"Transport Cost (Path Energy): {transport_cost:.4f} (Lower is better/smoother)")
    print(f"SINDy Error (Interpretability): {sindy_error:.4f} (Lower is better)")
    
    return transport_cost, sindy_error

# %% [markdown]
# ## 6. 可視化 (Uncertainty & Variability)

# %%
def plot_ribbon_plots(t_real, sampled_trajectories, mean_gene_trajectories, labels, cluster_type, filename, n_cols):
    unique_labels = np.unique(labels)
    n_rows = (len(unique_labels) + n_cols - 1) // n_cols
    
    # 1. Uncertainty (Model Confidence)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = axes.flatten()
    print(f"Plotting {cluster_type} Uncertainty...")
    for i, cid in enumerate(sorted(unique_labels)):
        if i >= len(axes): break
        ax = axes[i]
        indices = np.where(labels == cid)[0]
        if len(indices) == 0: continue
        
        # Mean across genes -> Mean/Std across samples
        c_mean_run = sampled_trajectories[:, :, indices].mean(axis=2)
        mean, std = c_mean_run.mean(axis=0), c_mean_run.std(axis=0)
        
        ax.plot(t_real, mean, color=f'C{i}', linewidth=3)
        ax.fill_between(t_real, mean-std, mean+std, color=f'C{i}', alpha=0.3, label='Uncertainty')
        ax.set_title(f"Cluster {cid} (Confidence)")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{filename}_unc.png")
    plt.close()
    
    # 2. Variability (Gene Spread)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = axes.flatten()
    print(f"Plotting {cluster_type} Variability...")
    for i, cid in enumerate(sorted(unique_labels)):
        if i >= len(axes): break
        ax = axes[i]
        indices = np.where(labels == cid)[0]
        if len(indices) == 0: continue
        
        c_data = mean_gene_trajectories[indices]
        mean, std = c_data.mean(axis=0), c_data.std(axis=0)
        
        ax.plot(t_real, mean, color=f'C{i}', linewidth=3)
        ax.fill_between(t_real, mean-std, mean+std, color=f'C{i}', alpha=0.3, label='Variability')
        # Background
        for j in range(min(10, len(c_data))):
            ax.plot(t_real, c_data[j], color='gray', alpha=0.1)
        ax.set_title(f"Cluster {cid} (Spread)")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{filename}_var.png")
    plt.close()

def run_go(gene_names, labels, filename_prefix):
    if not HAS_GSEAPY: return
    unique = np.unique(labels)
    print("Running GO Enrichment...")
    for cid in sorted(unique):
        genes = gene_names[labels == cid].tolist()
        if len(genes) < 5: continue
        try:
            enr = gp.enrichr(gene_list=genes, gene_sets='GO_Biological_Process_2021', organism='Human', outdir=None)
            res = enr.results.sort_values('Adjusted P-value')
            if not res.empty and res.iloc[0]['Adjusted P-value'] < 0.05:
                from gseapy import dotplot
                dotplot(res.head(10), title=f'GO Cluster {cid}', cmap='viridis')
                plt.savefig(f"{filename_prefix}_c{cid}.png", bbox_inches='tight')
                plt.close()
        except: pass

# %% [markdown]
# ## 7. 統合可視化実行

# %%
def visualize_comprehensive(model, dataset, target_genes, n_kmeans_clusters=24, n_cols=4):
    model.eval()
    t_real = np.linspace(0, 80, 100)
    t_norm = dataset.scaler_t.transform(t_real.reshape(-1, 1)).flatten()
    t_tensor = torch.tensor(t_norm, dtype=torch.float32).to(device)
    
    # Prepare inputs for sampling (Use mean tissue)
    tissue_mean = torch.tensor(dataset.tissues.mean(axis=0, keepdims=True)).to(device)
    young_idx = np.where(dataset.raw_ages < 10)[0]
    if len(young_idx) == 0: young_idx = np.arange(len(dataset))
    x_young = torch.tensor(dataset.data[young_idx]).to(device)
    # Expand tissue to batch
    tissue_batch = tissue_mean.repeat(x_young.size(0), 1)
    
    # 0. Sampling
    print("Sampling trajectories...")
    with torch.no_grad():
        mu_pop, logvar_pop = model.encoder(x_young, tissue_batch)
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
    
    # 1. Clustering
    print("Clustering...")
    gene_trajs_T = traj_mean.T
    kmeans = KMeans(n_clusters=n_kmeans_clusters, random_state=42)
    kmeans_labels = kmeans.fit_predict(gene_trajs_T)
    
    # 2. Plots (Ribbons)
    plot_ribbon_plots(t_real, sampled_trajectories, gene_trajs_T, kmeans_labels, "K-Means", "vis_kmeans", n_cols)
    
    # 3. Global Heatmap
    print("Generating Heatmap...")
    df = pd.DataFrame(gene_trajs_T)
    df['Cluster'] = kmeans_labels
    df['Peak'] = np.argmax(gene_trajs_T, axis=1)
    hm_data = df.sort_values(['Cluster', 'Peak']).drop(columns=['Cluster', 'Peak']).values
    hm_norm = (hm_data - hm_data.min(axis=1, keepdims=True)) / (hm_data.max(axis=1, keepdims=True) - hm_data.min(axis=1, keepdims=True) + 1e-8)
    plt.figure(figsize=(10, 12))
    sns.heatmap(hm_norm, cmap="viridis", xticklabels=False, yticklabels=False)
    plt.title("Global Aging Landscape")
    plt.savefig("vis_heatmap.png")
    plt.close()
    
    # 4. GO
    run_go_enrichment(dataset.gene_names, kmeans_labels, "go_kmeans")

# %% [markdown]
# ## 8. Main

# %%
def main():
    H5AD_FILE = "brain_aging_integrated.h5ad"
    dataset = BrainAgingDataset(H5AD_FILE, n_genes=None)
    model, loss_hist = train(dataset, epochs=50, batch_size=64, latent_dim=16)
    
    target_genes = ["BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"]
    visualize_comprehensive(model, dataset, loss_hist, target_genes, n_kmeans_clusters=24)
    calculate_metrics(model, dataset)

if __name__ == "__main__":
    main()
