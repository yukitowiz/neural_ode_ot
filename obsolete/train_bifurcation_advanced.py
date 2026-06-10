import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
from torchdiffeq import odeint
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import gseapy as gp

# ==========================================
# 1. Dataset & Preprocessing (Same as train script)
# ==========================================
class BrainAgingDataset(Dataset):
    def __init__(self, adata_path, n_genes=2000):
        print(f"Loading {adata_path}...")
        adata = sc.read_h5ad(adata_path)
        
        n_genes_available = adata.shape[1]
        n_genes_to_use = min(n_genes, n_genes_available)
        print(f"Original genes: {n_genes_available}, Genes to use: {n_genes_to_use}")

        # 前処理: 高変動遺伝子の抽出
        if n_genes_to_use < n_genes_available:
            print(f"Selecting top {n_genes_to_use} highly variable genes...")
            sc.pp.highly_variable_genes(adata, n_top_genes=n_genes_to_use, subset=True)
        else:
            print("Using all available genes.")

        self.gene_names = np.array(adata.var_names)
        
        if hasattr(adata.X, "toarray"):
            X = adata.X.toarray()
        else:
            X = adata.X
            
        self.scaler_x = StandardScaler()
        self.data = self.scaler_x.fit_transform(X).astype(np.float32)
        
        # 時間データの正規化 (0-80歳 -> 0.0-1.0)
        ages = adata.obs['age_numerical'].values.reshape(-1, 1)
        self.scaler_t = MinMaxScaler(feature_range=(0, 1))
        self.times = self.scaler_t.fit_transform(ages).flatten().astype(np.float32)
        self.raw_ages = ages.flatten()
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            'expression': torch.tensor(self.data[idx]),
            'time': torch.tensor(self.times[idx]),
            'index': idx
        }

# ==========================================
# 2. Neural ODE Model (Same as train script)
# ==========================================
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

    def forward(self, t, x):
        batch_size = x.shape
        t_vec = torch.ones(batch_size, 1).to(x.device) * t
        xt = torch.cat([x, t_vec], dim=1)
        return self.net(xt)

class LatentODE(nn.Module):
    def __init__(self, input_dim, latent_dim=16, hidden_dim=128):
        super(LatentODE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2) 
        )
        self.ode_func = ODEFunc(latent_dim, hidden_dim=64)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        self.latent_dim = latent_dim

    def reparameterize(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def forward(self, x, t_norm):
        mean, logvar = self.encoder(x)
        z0 = self.reparameterize(mean, logvar)
        
        t_max = t_norm.max()
        if t_max == 0: t_max = torch.tensor(1.0).to(x.device)
        
        t_grid = torch.linspace(0, t_max.item(), steps=20).to(x.device)
        
        z_seq = odeint(self.ode_func, z0, t_grid, method='dopri5', rtol=1e-3, atol=1e-3)
        
        # 簡易補間
        z_out =
        for i in range(x.size(0)):
            target_t = t_norm[i]
            idx = (t_grid <= target_t).sum() - 1
            if idx < 0: idx = 0
            if idx >= len(t_grid) - 1: idx = len(t_grid) - 2
            
            t0, t1 = t_grid[idx], t_grid[idx+1]
            z_t0, z_t1 = z_seq[idx, i], z_seq[idx+1, i]
            alpha = (target_t - t0) / (t1 - t0 + 1e-6)
            z_interpolated = z_t0 + alpha * (z_t1 - z_t0)
            z_out.append(z_interpolated)
            
        z_out = torch.stack(z_out)
        x_recon = self.decoder(z_out)
        return x_recon, mean, logvar, z_seq

# ==========================================
# 3. Main Analysis Function
# ==========================================
def analyze_advanced():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Load Data & Train Model (Simplified for demo)
    dataset = BrainAgingDataset("brain_aging_integrated.h5ad", n_genes=2000)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True)
    input_dim = dataset.data.shape[1]
    
    model = LatentODE(input_dim=input_dim, latent_dim=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    mse_loss = nn.MSELoss()
    
    print("Training Model (Simplified)...")
    # 簡易学習ループ (実際には保存済みの重みをロードすることを推奨)
    epochs = 500 # デモ用短縮
    for epoch in range(epochs):
        model.train()
        for batch in dataloader:
            x = batch['expression'].to(device)
            t = batch['time'].to(device)
            optimizer.zero_grad()
            x_recon, mean, logvar, z_seq = model(x, t)
            recon_loss = mse_loss(x_recon, x)
            kld_loss = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp()) / x.size(0)
            velocity = z_seq[1:] - z_seq[:-1]
            kinetic_loss = torch.mean(velocity ** 2)
            loss = recon_loss + 0.001 * kld_loss + 1.0 * kinetic_loss
            loss.backward()
            optimizer.step()
        if (epoch+1) % 100 == 0:
            print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

    model.eval()
    
    # === Q1: 不確実性（Uncertainty）の可視化 ===
    print("\n--- Q1: Uncertainty Visualization ---")
    
    # 若いサンプルから初期状態を推定
    young_indices = np.where(dataset.raw_ages < 10)
    if len(young_indices) > 0:
        x_young = torch.tensor(dataset.data[young_indices]).to(device)
        with torch.no_grad():
            mu, logvar = model.encoder(x_young)
            # 平均的な初期状態の分布パラメータ
            z0_mean_pop = mu.mean(dim=0, keepdim=True)
            z0_logvar_pop = logvar.mean(dim=0, keepdim=True)
    else:
        z0_mean_pop = torch.zeros(1, model.latent_dim).to(device)
        z0_logvar_pop = torch.zeros(1, model.latent_dim).to(device)

    # モンテカルロサンプリング (N=50)
    n_samples = 50
    t_span_real = np.linspace(0, 80, 100)
    t_span_norm = dataset.scaler_t.transform(t_span_real.reshape(-1, 1)).flatten()
    t_span_tensor = torch.tensor(t_span_norm, dtype=torch.float32).to(device)
    
    sampled_trajectories =
    with torch.no_grad():
        for _ in range(n_samples):
            # 潜在空間からサンプリング
            z0_sample = model.reparameterize(z0_mean_pop, z0_logvar_pop)
            z_traj = odeint(model.ode_func, z0_sample, t_span_tensor, method='dopri5')
            z_traj = z_traj.squeeze(1)
            x_traj = model.decoder(z_traj).cpu().numpy()
            sampled_trajectories.append(x_traj)
            
    sampled_trajectories = np.array(sampled_trajectories) # (N_samples, Time, Genes)
    
    # 平均と標準偏差を計算
    traj_mean = sampled_trajectories.mean(axis=0)
    traj_std = sampled_trajectories.std(axis=0)
    
    # プロット (ターゲット遺伝子のみ)
    target_genes =
    plt.figure(figsize=(12, 8))
    for gene in target_genes:
        if gene in dataset.gene_names:
            idx = np.where(dataset.gene_names == gene)
            mean_line = traj_mean[:, idx]
            std_line = traj_std[:, idx]
            
            p = plt.plot(t_span_real, mean_line, label=f'{gene}', linewidth=2)
            plt.fill_between(t_span_real, mean_line - std_line, mean_line + std_line, color=p.get_color(), alpha=0.2)
            
    plt.xlabel("Age (Years)")
    plt.ylabel("Expression (Z-score)")
    plt.title("Aging Trajectory with Uncertainty (Mean +/- 1 STD)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("trajectory_uncertainty.png")
    print("Saved 'trajectory_uncertainty.png'")

    # === Q2: 分岐（Bifurcation）の可視化 ===
    print("\n--- Q2: Latent Space Bifurcation Visualization ---")
    
    # 全サンプルの潜在軌跡を計算するのは重いので、代表点としてサンプリングした軌跡を使用
    # あるいは、異なる初期値（異なる細胞タイプなど）からの軌跡をシミュレーション
    
    # 潜在空間の軌跡 (Time, Latent) -> (Time * N_samples, Latent)
    # ここでは先ほどのモンテカルロサンプリングの結果（z_traj）を再利用したいが、
    # 視覚化のために改めて、異なる初期値を持つ複数の軌跡を生成する
    
    # データの分布全体からランダムに初期値を選ぶ
    indices = np.random.choice(len(dataset), 50, replace=False)
    x_samples = torch.tensor(dataset.data[indices]).to(device)
    
    with torch.no_grad():
        mu, _ = model.encoder(x_samples) # (50, Latent)
        # 各初期値から軌跡生成
        z_trajs = odeint(model.ode_func, mu, t_span_tensor, method='dopri5') 
        # z_trajs shape: (Time=100, Batch=50, Latent=16)
        
    # PCAで2次元に圧縮
    z_flat = z_trajs.reshape(-1, model.latent_dim).cpu().numpy()
    pca = PCA(n_components=2)
    z_pca = pca.fit_transform(z_flat)
    
    z_pca_reshaped = z_pca.reshape(100, 50, 2)
    
    plt.figure(figsize=(10, 8))
    for i in range(50):
        # 各軌跡をプロット。時間は色で表現
        plt.scatter(z_pca_reshaped[:, i, 0], z_pca_reshaped[:, i, 1], c=t_span_real, cmap='viridis', s=2, alpha=0.5)
        
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Latent Space Trajectories (Color=Age)")
    plt.colorbar(label="Age (Years)")
    plt.grid(True, alpha=0.3)
    plt.savefig("latent_bifurcation_pca.png")
    print("Saved 'latent_bifurcation_pca.png'")

    # === Q3: 共発現遺伝子のクラスタリングとGO解析 ===
    print("\n--- Q3: Gene Clustering & GO Enrichment ---")
    
    # 全遺伝子(HVG)の予測軌跡 (Mean trajectory) を使用
    # traj_mean: (Time=100, Genes) -> 転置して (Genes, Time)
    gene_trajectories = traj_mean.T 
    
    # K-Means クラスタリング (例: 6クラスタ)
    n_clusters = 6
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(gene_trajectories)
    
    # クラスタごとの平均軌跡をプロット
    plt.figure(figsize=(15, 10))
    for i in range(n_clusters):
        cluster_genes = gene_trajectories[labels == i]
        cluster_mean = cluster_genes.mean(axis=0)
        
        plt.subplot(2, 3, i+1)
        plt.plot(t_span_real, cluster_mean, linewidth=3, label='Cluster Mean')
        # いくつかの個別の遺伝子も薄く表示
        for j in range(min(10, len(cluster_genes))):
            plt.plot(t_span_real, cluster_genes[j], alpha=0.3, color='gray')
            
        plt.title(f"Cluster {i} (n={len(cluster_genes)})")
        plt.xlabel("Age")
        plt.ylabel("Expr (Z)")
        plt.grid(True, alpha=0.3)
        
    plt.tight_layout()
    plt.savefig("gene_clusters.png")
    print("Saved 'gene_clusters.png'")
    
    # GO Enrichment Analysis (Cluster 0 を例に)
    # インターネット接続が必要
    try:
        print("Performing GO Enrichment for Cluster 0...")
        cluster0_indices = np.where(labels == 0)
        cluster0_gene_names = dataset.gene_names[cluster0_indices].tolist()
        
        enr = gp.enrichr(gene_list=cluster0_gene_names,
                         gene_sets='GO_Biological_Process_2021',
                         organism='Human', 
                         outdir=None)
        
        # 上位5つのパスウェイを表示
        print(enr.results.head(5)])
        
        # ドットプロットの保存
        from gseapy import dotplot
        dotplot(enr.results, title='GO Enrichment (Cluster 0)', cmap='viridis', top_term=10)
        plt.savefig("cluster0_go_enrichment.png")
        print("Saved 'cluster0_go_enrichment.png'")
        
    except Exception as e:
        print(f"GO Analysis failed (possibly no internet or empty cluster): {e}")

if __name__ == "__main__":
    analyze_advanced()
