# %% [markdown]
# # 統合的計算生物学によるヒト寿命全域トランスクリプトームの再構築
# 
# **目的:** BrainSpan (発達) と GTEx (老化) を統合し、Neural ODEと最適輸送を用いて
# 胎児期から老年期に至る連続的な遺伝子発現軌跡を推定する。
# 
# **主な機能:**
# 1. **Data Harmonization:** 異なるデータソース・年齢単位の統一。
# 2. **Physics-Informed Neural ODE:** SINDy正則化による解釈可能なダイナミクス学習。
# 3. **Overfitting Control:** Jacobian Regularization と Sinkhorn Loss による滑らかな軌跡生成。
# 4. **Biological Analysis:** DMDによる老化モード解析とGRN推論。

# %%
import os
import re
import time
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
from pydmd import DMD
import matplotlib.pyplot as plt
import seaborn as sns

# Optional: GeomLoss for Sinkhorn (Optimal Transport)
# pip install geomloss
try:
    from geomloss import SamplesLoss
    HAS_GEOMLOSS = True
except ImportError:
    HAS_GEOMLOSS = False
    print("Warning: geomloss not found. Using MSE instead of Sinkhorn.")

# デバイス設定
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Computation Device: {DEVICE}")

# 再現性
torch.manual_seed(42)
np.random.seed(42)

# %% [markdown]
# ## 1. データ統合モジュール (BioDataIngestor)
# 
# BrainSpanとGTExのデータを読み込み、年齢を統一的な「生物学的年齢（Years）」に変換して統合する。

# %%
class BioDataIngestor:
    """
    BrainSpanとGTExのデータを統合し、統一フォーマット(AnnData)に変換するクラス。
    """
    def __init__(self, output_dir="./data_processed"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _parse_brainspan_age(self, age_str):
        """
        BrainSpanの年齢表記を '受胎後年数' に変換
        - pcw (post-conception weeks): (weeks - 40) / 52  (誕生=0)
        - mos (months): months / 12
        - yrs (years): years
        """
        if pd.isna(age_str): return np.nan
        age_str = str(age_str).lower().strip()
        
        try:
            # 数値を抽出
            val = float(re.findall(r"[\d\.]+", age_str))
            
            if 'pcw' in age_str:
                # 妊娠期間を考慮して年単位に（マイナス値＝胎児）
                return (val - 40) / 52.0
            elif 'mos' in age_str:
                return val / 12.0
            elif 'yrs' in age_str:
                return val
            else:
                return np.nan
        except:
            return np.nan

    def _parse_gtex_age(self, age_range):
        """
        GTExの年齢層 (例: '20-29') を中央値に変換
        """
        if pd.isna(age_range): return np.nan
        try:
            age_str = str(age_range)
            if '-' in age_str:
                start, end = map(float, age_str.split('-'))
                return (start + end) / 2.0
            else:
                return float(age_str)
        except:
            return np.nan

    def ingest_brainspan(self, expr_path, meta_path):
        """
        BrainSpanデータの読み込み (Placeholder logic for demonstration)
        """
        print(f"Loading BrainSpan from {expr_path}...")
        # 実データがある場合の処理（コメントアウト）
        # expr = pd.read_csv(expr_path, index_col=0)
        # meta = pd.read_csv(meta_path)
        # meta['age_uniform'] = meta['age'].apply(self._parse_brainspan_age)
        
        # --- モックデータの生成 (動作確認用) ---
        n_samples = 200
        n_genes = 500
        # 発達期: -0.5歳(胎児) から 40歳
        ages = np.linspace(-0.7, 40, n_samples)
        # 発現: 急激な変化（発達）の後に安定化するパターンを模倣
        expr = np.sin(ages * 0.5) * np.exp(-0.1 * (ages + 1)) + np.random.normal(0, 0.1, (n_samples, n_genes))
        
        adata = ad.AnnData(X=expr.astype(np.float32))
        adata.obs['age_uniform'] = ages
        adata.obs['dataset'] = 'BrainSpan'
        adata.obs['tissue'] = 'Brain'
        return adata

    def ingest_gtex(self, expr_path, meta_path):
        """
        GTExデータの読み込み (Placeholder)
        """
        print(f"Loading GTEx from {expr_path}...")
        
        # --- モックデータの生成 ---
        n_samples = 300
        n_genes = 500
        # 老化期: 20歳 から 80歳
        ages = np.linspace(20, 80, n_samples)
        # 発現: 緩やかな線形変化や分散の増大（Heterogeneity）を模倣
        base_expr = -0.01 * ages  # 徐々に低下
        noise = np.random.normal(0, 0.05 + 0.002 * ages, (n_samples, n_genes)) # 加齢とともにノイズ増大
        expr = base_expr[:, None] + noise
        
        adata = ad.AnnData(X=expr.astype(np.float32))
        adata.obs['age_uniform'] = ages
        adata.obs['dataset'] = 'GTEx'
        adata.obs['tissue'] = 'Brain_Cortex' # 統合のため脳組織を想定
        return adata

    def harmonize(self, adata_list):
        """
        複数のAnnDataを結合し、共通遺伝子でフィルタリング
        """
        print("Harmonizing datasets...")
        adata_combined = ad.concat(adata_list, join='inner', label="batch")
        
        # 年齢順にソート
        idx = np.argsort(adata_combined.obs['age_uniform'].values)
        adata_combined = adata_combined[idx].copy()
        
        print(f"Combined data shape: {adata_combined.shape}")
        return adata_combined

# %% [markdown]
# ## 2. モデル定義: Physics-Informed Neural ODE (PINN)
# 
# **重要**: SINDyライブラリを内蔵し、潜在ダイナミクス $dz/dt$ がスパースな基底関数の和で書けるよう制約する。

# %%
class SINDyLibrary(nn.Module):
    """
    潜在変数 z から、ダイナミクスの候補項 Theta(z) を生成する。
    [1, z, z^2, sin(z), cos(z)]
    """
    def forward(self, z):
        # z: [batch, latent_dim]
        # shape: [batch, latent_dim * 5]
        return torch.cat([
            torch.ones_like(z), 
            z, 
            z**2, 
            torch.sin(z), 
            torch.cos(z)
        ], dim=1)

class ODEFunc(nn.Module):
    def __init__(self, latent_dim, hidden_dim=64):
        super().__init__()
        # 時間 t も入力することで非自律系に対応（外部環境変化など）
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),
            nn.Tanh(), # Tanhは滑らかでODEに適している
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim)
        )
    
    def forward(self, t, z):
        # バッチ対応: tを拡張
        t_vec = torch.ones(z.shape, 1).to(z.device) * t
        z_aug = torch.cat([z, t_vec], dim=1)
        return self.net(z_aug)

class AgingNODE(nn.Module):
    def __init__(self, input_dim, latent_dim=10):
        super().__init__()
        self.latent_dim = latent_dim
        
        # Encoder (Gene space -> Latent space)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, latent_dim) 
        )
        
        # Dynamics
        self.ode_func = ODEFunc(latent_dim)
        
        # Decoder (Latent space -> Gene space)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )
        
        # SINDy Coefficients (Learnable Matrix Xi)
        # Library size = 5 terms * latent_dim
        self.sindy_lib = SINDyLibrary()
        self.sindy_coeffs = nn.Parameter(torch.randn(5 * latent_dim, latent_dim) * 0.01)

    def forward(self, x, t_points):
        # 1. Encode data to latent space z_obs
        z_obs = self.encoder(x)
        
        # 2. Reconstruct (Autoencoder loss)
        x_recon = self.decoder(z_obs)
        
        # 3. ODE Integration (Trajectory Inference)
        # Start from the mean initial state of the batch (simplification)
        # In a full model, we might integrate from t=0 for everyone
        z0 = z_obs # Using first sample as start for demo
        z_traj = odeint(self.ode_func, z0, t_points) #
        
        return x_recon, z_obs, z_traj

# %% [markdown]
# ## 3. 学習ループと損失関数
# 
# **過学習対策:**
# 1. **Jacobian Regularization**: ベクトル場の変化率を抑える。
# 2. **SINDy Loss**: 物理的解釈可能性を強制。
# 3. **Sinkhorn Loss**: 分布間のマッチング（GeomLoss使用）。

# %%
def hutchinson_jacobian_reg(ode_func, z, t, epsilon=1e-2):
    """
    Hutchinson Trace Estimatorによるヤコビアン正則化。
    ベクトル場の滑らかさを強制し、過学習（Wiggly lines）を防ぐ。
    """
    batch_size = z.shape
    # ランダムベクトル v
    v = torch.randn_like(z).to(z.device)
    z.requires_grad_(True)
    
    # f(z)
    f = ode_func(t, z)
    
    # v^T * J
    vjp = torch.autograd.grad(f, z, grad_outputs=v, create_graph=True)
    
    # Trace estimate ~ E
    reg = torch.mean(torch.sum(vjp**2, dim=1))
    return reg

def train_model(model, adata, epochs=200):
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # データをTensor化
    X = torch.FloatTensor(adata.X).to(DEVICE)
    # 時間を 0-1 に正規化
    t_raw = adata.obs['age_uniform'].values
    t_norm = (t_raw - t_raw.min()) / (t_raw.max() - t_raw.min())
    t_tensor = torch.FloatTensor(t_norm).to(DEVICE)
    
    # Sinkhorn Loss
    if HAS_GEOMLOSS:
        sinkhorn = SamplesLoss(loss="sinkhorn", p=2, blur=0.05)
    else:
        sinkhorn = nn.MSELoss()

    loss_history = []
    
    print("Starting training...")
    model.train()
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Forward pass
        # 時間でソートされたユニークな時点を取得
        t_unique, inverse_indices = torch.unique(t_tensor, return_inverse=True)
        
        # 1. Encode
        z_obs = model.encoder(X)
        
        # 2. ODE Integration from t=0 to t=1
        # t=0 (胎児期) の潜在状態を推定（全データの平均的な開始点として）
        # 実際にはより洗練された初期化が必要だが、ここでは簡易的に
        # データセットの最も若いサンプルのzを用いる
        z0 = z_obs[torch.argmin(t_tensor)].unsqueeze(0) 
        z_traj = odeint(model.ode_func, z0, t_unique) # Shape:
        z_traj = z_traj.squeeze(1)
        
        # マッチングした時刻の予測潜在変数
        z_pred = z_traj[inverse_indices]
        
        # --- Losses ---
        # A. Reconstruction Loss (Gene Space)
        x_pred = model.decoder(z_pred)
        recon_loss = nn.MSELoss()(x_pred, X)
        
        # B. Optimal Transport / Distribution Matching (Latent Space)
        # 観測された分布(z_obs)と、ODEで発展した分布(z_pred)を近づける
        if HAS_GEOMLOSS:
            dist_loss = sinkhorn(z_obs, z_pred)
        else:
            dist_loss = nn.MSELoss()(z_obs, z_pred)
            
        # C. Jacobian Regularization (Smoothness)
        # ランダムな時刻でサンプリング
        t_rand = torch.rand(1).item()
        jac_reg = hutchinson_jacobian_reg(model.ode_func, z_obs, t_rand)
        
        # D. SINDy Loss (Interpretability & Sparsity)
        # dz/dt ~ Theta(z) * Xi
        with torch.enable_grad():
            dz_dt_net = model.ode_func(t_rand, z_obs)
        theta = model.sindy_lib(z_obs)
        dz_dt_sindy = torch.matmul(theta, model.sindy_coeffs)
        sindy_fit_loss = nn.MSELoss()(dz_dt_net, dz_dt_sindy)
        sindy_sparse_loss = torch.mean(torch.abs(model.sindy_coeffs)) # L1
        
        # Total Loss
        loss = (
            1.0 * recon_loss + 
            1.0 * dist_loss + 
            0.1 * jac_reg + 
            0.1 * sindy_fit_loss + 
            0.01 * sindy_sparse_loss
        )
        
        loss.backward()
        optimizer.step()
        
        loss_history.append(loss.item())
        if epoch % 20 == 0:
            print(f"Epoch {epoch}: Loss={loss.item():.4f} (Jac={jac_reg.item():.4f}, OT={dist_loss.item():.4f})")
            
    return model, loss_history, t_unique, z_traj

# %% [markdown]
# ## 4. 解析と可視化 (DMD & SINDy)
# 
# 学習済みモデルから、老化のダイナミクスを抽出する。

# %%
def analyze_results(model, t_traj, z_traj, feature_names):
    """
    1. 軌跡の可視化
    2. DMDによる老化モード解析
    3. SINDy係数によるGRN示唆
    """
    z_traj_np = z_traj.detach().cpu().numpy()
    t_traj_np = t_traj.detach().cpu().numpy()
    
    # --- 1. Trajectory Plot ---
    plt.figure(figsize=(10, 5))
    plt.plot(t_traj_np, z_traj_np)
    plt.title("Latent Aging Trajectories (Smooth Dynamics)")
    plt.xlabel("Normalized Age (0=Birth, 1=Old)")
    plt.ylabel("Latent Expression")
    plt.grid(True, alpha=0.3)
    plt.show()
    
    # --- 2. Dynamic Mode Decomposition (DMD) ---
    # 潜在軌跡に対してDMDを適用
    # Shape:
    dmd = DMD(svd_rank=0)
    dmd.fit(z_traj_np.T)
    
    print("\n--- DMD Analysis ---")
    for eig in dmd.eigs:
        mode_type = "Stable" if np.abs(eig) <= 1.0 else "Unstable/Growing"
        print(f"Eigenvalue: {eig:.4f} (|{np.abs(eig):.4f}|) -> {mode_type}")
        
    # Plot Eigenvalues
    plt.figure(figsize=(5, 5))
    theta = np.linspace(0, 2*np.pi, 100)
    plt.plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.5)
    plt.scatter(dmd.eigs.real, dmd.eigs.imag, c='red', s=50)
    plt.title("DMD Spectrum: Aging Modes")
    plt.xlabel("Real"); plt.ylabel("Imaginary")
    plt.axis('equal')
    plt.grid(True)
    plt.show()
    
    # --- 3. SINDy Coefficients (Latent GRN) ---
    coeffs = model.sindy_coeffs.detach().cpu().numpy()
    plt.figure(figsize=(8, 6))
    sns.heatmap(coeffs, cmap="coolwarm", center=0)
    plt.title("SINDy Coefficients (Sparse Latent Interactions)")
    plt.xlabel("Latent Variables")
    plt.ylabel("Library Functions (1, z, z^2, sin, cos)")
    plt.show()

# %% [markdown]
# ## Main Execution Flow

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

# %%
def main():
    print("=== Starting Human Aging Transcriptome Analysis Pipeline ===")
    
    # # 1. Data Ingestion
    # ingestor = BioDataIngestor()
    # # 実際のファイルパスがある場合はここを指定
    # adata_bs = ingestor.ingest_brainspan("brainspan_expr.csv", "brainspan_meta.csv")
    # adata_gtex = ingestor.ingest_gtex("gtex_expr.gct", "gtex_pheno.txt")
    
    # # 統合
    # adata = ingestor.harmonize([adata_bs, adata_gtex])
    
    adata = BrainAgingDataset(adata_path="./brain_aging_integrated.h5ad")

    # Preprocessing (Standard Scaling)
    scaler = StandardScaler()
    adata.X = scaler.fit_transform(adata.X)
    
    # 2. Model Init
    input_dim = adata.n_vars
    model = AgingNODE(input_dim=input_dim, latent_dim=8).to(DEVICE)
    
    # 3. Training
    start_time = time.time()
    model, history, t_grid, z_traj = train_model(model, adata, epochs=150)
    print(f"Training finished in {time.time() - start_time:.2f} seconds.")
    
    # 4. Analysis
    analyze_results(model, t_grid, z_traj, adata.var_names)
    
    print("Analysis Complete. Check plots for smooth trajectories and stability analysis.")

if __name__ == "__main__":
    main()
