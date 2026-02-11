import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchdiffeq import odeint
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from tslearn.clustering import TimeSeriesKMeans
import gseapy as gp

EPOCHS = 30

# ==========================================
# 1. Dataset & Preprocessing
# ==========================================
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

# ==========================================
# 2. Neural ODE Model (Latent VAE Architecture)
# ==========================================
class ODEFunc(nn.Module):
    def __init__(self, latent_dim, hidden_dim=64):
        super(ODEFunc, self).__init__()
        # 非自律系: 入力に時間 t を含めることで分岐(サドル点)を表現しやすくする
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),
            nn.Tanh(), # 滑らかなダイナミクスのためTanh推奨
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, t, x):
        batch_size = x.shape[0]
        t_vec = torch.ones(batch_size, 1).to(x.device) * t
        xt = torch.cat([x, t_vec], dim=1)
        return self.net(xt)

class LatentODE(nn.Module):
    def __init__(self, input_dim, latent_dim=16, hidden_dim=128):
        super(LatentODE, self).__init__()
        # Encoder: 観測データ x_t から 初期潜在状態 z_0 を推論
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2) # mean, logvar
        )
        
        self.ode_func = ODEFunc(latent_dim, hidden_dim=64)
        
        # Decoder: 潜在状態 z_t から 発現データ x_t を復元
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        self.latent_dim = latent_dim

    def encode(self, x):
        h = self.encoder(x)
        mean, logvar = torch.chunk(h, 2, dim=1)
        return mean, logvar

    def reparameterize(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def forward(self, x, t_norm):
        # 1. Encode: x(t) -> z(0)
        # どんな年齢の細胞も「生まれた瞬間の潜在状態」にマッピングする
        mean, logvar = self.encode(x)
        z0 = self.reparameterize(mean, logvar)
        
        # 2. Integrate: t=0 -> t=t_norm (観測時刻)
        # バッチ内の各サンプルでターゲット時刻が異なるため、
        # 簡易的に0から1まで積分し、各サンプルの時刻の値を拾うアプローチをとるか、
        # ここでは単純化のため「バッチ内の最大時刻まで積分して補間」するロジックを使う
        
        # t_norm は (Batch,) なので、最大値まで積分
        t_max = t_norm.max()
        if t_max == 0: t_max = torch.tensor(1.0).to(x.device) # avoid error
        
        # 積分ポイント (0,..., t_max)
        t_grid = torch.linspace(0, t_max.item(), steps=20).to(x.device)
        
        # ODE Solver
        z_seq = odeint(self.ode_func, z0, t_grid, method='dopri5', rtol=1e-3, atol=1e-3)
        # z_seq shape: (Time_steps, Batch, Latent)
        
        # 各サンプルの t_norm に最も近いタイムステップの z を取得（簡易実装）
        # 本密な実装では adjoint method で個別に解くが、計算コスト削減のため近似
        # 線形補間で z(t_norm) を取得
        z_out = []
        for i in range(x.size(0)):
            target_t = t_norm[i]
            # t_grid内で target_t がどこにあるか
            idx = (t_grid <= target_t).sum() - 1
            if idx < 0: idx = 0
            if idx >= len(t_grid) - 1: idx = len(t_grid) - 2
            
            # Linear interpolation
            t0, t1 = t_grid[idx], t_grid[idx+1]
            z_t0, z_t1 = z_seq[idx, i], z_seq[idx+1, i]
            alpha = (target_t - t0) / (t1 - t0 + 1e-6)
            z_interpolated = z_t0 + alpha * (z_t1 - z_t0)
            z_out.append(z_interpolated)
            
        z_out = torch.stack(z_out) # (Batch, Latent)
        
        # 3. Decode
        x_recon = self.decoder(z_out)
        
        return x_recon, mean, logvar, z_seq

# ==========================================
# 3. Main Training Function
# ==========================================
def train_brain_ode():
    # 設定
    enable_kinetic_loss = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # データ読み込み
    dataset = BrainAgingDataset("brain_aging_integrated.h5ad")
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True)
    
    # モデル
    model = LatentODE(input_dim=dataset.data.shape[1], latent_dim=16).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    mse_loss = nn.MSELoss()
    
    epochs = EPOCHS
    print("Starting Training...")
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch in dataloader:
            x = batch['expression'].to(device)
            t = batch['time'].to(device)
            
            optimizer.zero_grad()
            
            # Forward
            x_recon, mean, logvar, z_seq = model(x, t)
            
            # Loss 1: Reconstruction
            recon_loss = mse_loss(x_recon, x)
            
            # Loss 2: KL Divergence (Standard Normal Prior)
            # 潜在空間を滑らかにする
            kld_loss = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp()) / x.size(0)
            
            # Loss 3: Kinetic Regularization (Energy Efficiency)
            # z_seq: (Time, Batch, Latent)
            # 軌跡があまりに激しく動くのを防ぐ（突き抜け防止）
            velocity = z_seq[1:] - z_seq[:-1]
            kinetic_loss = torch.mean(velocity ** 2)
            
            # Total Loss
            # KLの重みは小さくして、再構成を優先しつつ正則化する
            # loss = recon_loss + 0.001 * kld_loss + 1.0 * kinetic_loss
            # kinetic_coef = 1.0
            kinetic_coef = 0.1
            loss = recon_loss + 0.005 * kld_loss
            if enable_kinetic_loss:
                loss = recon_loss + 0.005 * kld_loss + kinetic_coef * kinetic_loss

            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        # if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

    # ==========================================
    # 4. Analysis & Visualization (Trajectory)
    # ==========================================
    print("Generating aging trajectories...")
    model.eval()
    
    # ターゲット遺伝子のインデックスを取得
    target_genes = ["BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"]
        
    # 0歳〜80歳のシミュレーション用時間軸
    t_span_real = np.linspace(0, 80, 100)
    t_span_norm = dataset.scaler_t.transform(t_span_real.reshape(-1, 1)).flatten()
    t_span_tensor = torch.tensor(t_span_norm, dtype=torch.float32).to(device)
    
    # 代表的な初期値 z0 の推定
    # 若年層(0-10歳)のデータの平均的な潜在表現をスタート地点とする
    # 【修正箇所】young_indices の判定ロジック修正
    young_idx_tuple = np.where(dataset.scaler_t.inverse_transform(dataset.times.reshape(-1, 1)) < 10)
    
    # young_indices の長さで判定
    if len(young_idx_tuple) > 0:
        young_indices = young_idx_tuple[0]
        x_young = torch.tensor(dataset.data[young_indices]).to(device)
        print(f"Found x_young.shape={x_young.shape} young samples for initial state estimation.")
        
        with torch.no_grad():
            mu, _ = model.encode(x_young)
            z0_mean = mu.mean(dim=0, keepdim=True)
    else:
        print("Warning: No young samples (<10 years) found. Using zero initialization.")
        z0_mean = torch.zeros(1, 16).to(device)

    # 軌跡の生成
    with torch.no_grad():
        # z0 から 0->1 (0歳->80歳) まで積分
        z_traj = odeint(model.ode_func, z0_mean, t_span_tensor, method='dopri5')
        # (Time, 1, Latent) -> (Time, Latent)
        z_traj = z_traj.squeeze(1)
        
        # Decode to gene expression
        x_traj = model.decoder(z_traj).cpu().numpy()

    # スケールを元に戻す (Z-score -> Raw scale logic if needed, but plotting Z-score is fine)
    # ここではZ-scoreのままプロットしてトレンドを見る
    
    plt.figure(figsize=(12, 8))
    
    for gene in target_genes:
        if gene in dataset.gene_names:
            idx = np.where(dataset.gene_names == gene)
            # 予測軌跡
            plt.plot(t_span_real.ravel(), x_traj[:, idx].ravel(), label=f'{gene} (Predicted)', linewidth=2.5)

            # 実データ点（重いのでサンプリングしてプロット）
            real_idx = np.where(dataset.gene_names == gene)
            real_vals = dataset.data[:, real_idx].flatten()
            real_ages = dataset.scaler_t.inverse_transform(dataset.times.reshape(-1, 1)).flatten()

            # ランダムに500点表示
            sample_mask = np.random.choice(len(real_vals), min(500, len(real_vals)), replace=False)
            plt.scatter(real_ages[sample_mask], real_vals[sample_mask], alpha=0.2, s=10)

    plt.xlabel("Age (Years)")
    plt.ylabel("Expression (Z-score)")
    plt.title("Latent ODE Inferred Brain Aging Trajectory")
    plt.legend()
    plt.grid(True, alpha=0.3)
    if enable_kinetic_loss:
        suffix_kinetic = f"_kinetic_{kinetic_coef:.2f}".replace(".", "_")
    else:
        suffix_kinetic = ""
    figure_name = f"latent_ode_trajectory_epochs{EPOCHS}{suffix_kinetic}.png"
    plt.savefig(figure_name)
    print(f"Saved '{figure_name}'")

    # === Q1: 不確実性（Uncertainty）の可視化 ===
    print("\n--- Q1: Uncertainty Visualization ---")
    
    # 若いサンプルから初期状態を推定
    young_indices = np.where(dataset.raw_ages < 10)
    if len(young_indices) > 0:
        x_young = torch.tensor(dataset.data[young_indices]).to(device)
        with torch.no_grad():
            mu, logvar = model.encode(x_young)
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
    
    sampled_trajectories = []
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
    plt.figure(figsize=(12, 8))
    for gene in target_genes:
        if gene in dataset.gene_names:
            idx = np.where(dataset.gene_names == gene)
            mean_line = traj_mean[:, idx].ravel()
            std_line = traj_std[:, idx].ravel()
            
            p = plt.plot(t_span_real.ravel(), mean_line, label=f'{gene}', linewidth=2)
            plt.fill_between(t_span_real.ravel(), mean_line - std_line, mean_line + std_line, color=p[0].get_color(), alpha=0.2)

            # 実データ点（重いのでサンプリングしてプロット）
            real_idx = np.where(dataset.gene_names == gene)
            real_vals = dataset.data[:, real_idx].flatten()
            real_ages = dataset.scaler_t.inverse_transform(dataset.times.reshape(-1, 1)).flatten()
            
            # ランダムに500点表示
            sample_mask = np.random.choice(len(real_vals), min(500, len(real_vals)), replace=False)
            plt.scatter(real_ages[sample_mask], real_vals[sample_mask], alpha=0.2, s=10)

    plt.xlabel("Age (Years)")
    plt.ylabel("Expression (Z-score)")
    plt.title("Aging Trajectory with Uncertainty (Mean +/- 1 STD)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    trajectory_fig_name = f"trajectory_uncertainty_epochs{EPOCHS}{suffix_kinetic}.png"
    plt.savefig(trajectory_fig_name)
    print(f"Saved '{trajectory_fig_name}'")

    # === Q2: 分岐（Bifurcation）の可視化 ===
    print("\n--- Q2: Latent Space Bifurcation Visualization ---")
    
    # 全サンプルの潜在軌跡を計算するのは重いので、代表点としてサンプリングした軌跡を使用
    # あるいは、異なる初期値（異なる細胞タイプなど）からの軌跡をシミュレーション
    
    # 潜在空間の軌跡 (Time, Latent) -> (Time * N_samples, Latent)
    # ここでは先ほどのモンテカルロサンプリングの結果（z_traj）を再利用したいが、
    # 視覚化のために改めて、異なる初期値を持つ複数の軌跡を生成する
    
    # データの分布全体からランダムに初期値を選ぶ
    num_sampling = 200
    indices = np.random.choice(len(dataset), num_sampling, replace=False)
    x_samples = torch.tensor(dataset.data[indices]).to(device)
    
    with torch.no_grad():
        mu, _ = model.encode(x_samples) # (num_sampling, Latent)
        # 各初期値から軌跡生成
        z_trajs = odeint(model.ode_func, mu, t_span_tensor, method='dopri5') 
        # z_trajs shape: (Time=100, Batch=num_sampling, Latent=16)
        
    # PCAで2次元に圧縮
    z_flat = z_trajs.reshape(-1, model.latent_dim).cpu().numpy()
    pca = PCA(n_components=2)
    z_pca = pca.fit_transform(z_flat)
    
    z_pca_reshaped = z_pca.reshape(100, num_sampling, 2)
    
    plt.figure(figsize=(10, 8))
    for i in range(num_sampling):
        # 各軌跡をプロット。時間は色で表現
        plt.scatter(z_pca_reshaped[:, i, 0], z_pca_reshaped[:, i, 1], c=t_span_real.ravel(), cmap='viridis', s=2, alpha=0.5)
        
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Latent Space Trajectories (Color=Age)")
    plt.colorbar(label="Age (Years)")
    plt.grid(True, alpha=0.3)
    latent_bifurcation_fig_name = f"latent_bifurcation_pca_epochs{EPOCHS}{suffix_kinetic}.png"
    plt.savefig(latent_bifurcation_fig_name)
    print(f"Saved '{latent_bifurcation_fig_name}'")

    # === Q3: 共発現遺伝子のクラスタリングとGO解析 ===
    print("\n--- Q3: Gene Clustering & GO Enrichment ---")
    
    # 全遺伝子(HVG)の予測軌跡 (Mean trajectory) を使用
    # traj_mean: (Time=100, Genes) -> 転置して (Genes, Time)
    gene_trajectories = traj_mean.T 
    
    # K-Means クラスタリング (例: 6クラスタ)
    n_clusters = 12
    # kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans = TimeSeriesKMeans(n_clusters=n_clusters, metric="euclidean", random_state=42)
    labels = kmeans.fit_predict(gene_trajectories)
    
    # クラスタごとの平均軌跡をプロット
    plt.figure(figsize=(15, 10))
    for i in range(n_clusters):
        cluster_genes = gene_trajectories[labels == i]
        cluster_mean = cluster_genes.mean(axis=0).ravel()
        n_cols = 4
        n_rows = (n_clusters + n_cols - 1) // n_cols
        plt.subplot(n_rows, n_cols, i+1)
        plt.plot(t_span_real.ravel(), cluster_mean, linewidth=3, label='Cluster Mean')
        # いくつかの個別の遺伝子も薄く表示
        for j in range(min(10, len(cluster_genes))):
            plt.plot(t_span_real.ravel(), cluster_genes[j].ravel(), alpha=0.3, color='gray')
            
        plt.title(f"Cluster {i} (n={len(cluster_genes)})")
        plt.xlabel("Age")
        plt.ylabel("Expr (Z)")
        plt.grid(True, alpha=0.3)
        
    plt.tight_layout()
    gene_clusters_fig_name = f"gene_clusters_epochs{EPOCHS}{suffix_kinetic}.png"
    plt.savefig(gene_clusters_fig_name)
    print(f"Saved '{gene_clusters_fig_name}'")
    
    # GO Enrichment Analysis (Cluster 0 を例に)
    # インターネット接続が必要
    for n_cluster in range(n_clusters):
        print(f"Performing GO Enrichment for Cluster {n_cluster}...")
        cluster_indices = np.where(labels == n_cluster)
        cluster_gene_names = dataset.gene_names[cluster_indices].tolist()
        
        enr = gp.enrichr(gene_list=cluster_gene_names,
                        gene_sets='GO_Biological_Process_2021',
                        organism='Human', 
                        cutoff=0.1,
                        outdir=None)
        
        # 上位パスウェイを表示
        print(enr.results.head(30))
        
        # ドットプロットの保存
        from gseapy import dotplot
        top_term = 20
        try:
            dotplot(enr.results, title=f'GO Enrichment (Cluster {n_cluster})', cmap='viridis', top_term=top_term)
            cluster_go_enrichment_fig_name = f"cluster{n_cluster}_go_enrichment_epochs{EPOCHS}{suffix_kinetic}_top{top_term}.png"
            plt.savefig(cluster_go_enrichment_fig_name, bbox_inches="tight")
            print(f"Saved '{cluster_go_enrichment_fig_name}'")
        except Exception as e:
            print(f"GO Analysis failed (possibly no internet or empty cluster): {e}")

if __name__ == "__main__":
    train_brain_ode()
