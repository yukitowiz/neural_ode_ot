# %% [markdown]
# # 1. データ統合モジュール (Data Ingestion)
#
# 異なるデータソースを統一フォーマット(.h5ad)に変換する。
# - **Tabula Muris Senis:** マウス多臓器老化 (Age: 1m - 30m)
# - **BrainSpan:** ヒト脳発達・老化 (Age: 8pcw - 40yrs)
# - **BrainScope:** ヒト成体脳シングルセル (Age: Adult)

# %%
import os
import re
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from typing import Optional, Literal

class BioDataIngestor:
    """
    多様なデータセットを統一的なAnnData形式に変換・保存するクラス。
    """
    def __init__(self, output_dir="./data"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _parse_brainspan_age(self, age_str):
        """
        BrainSpanの年齢表記 (pcw, mos, yrs) を '受胎後年数 (Years)' に統一変換する。
        - pcw (post-conception weeks): (weeks - 38) / 52  (誕生を0とする場合)
        - mos (months): months / 12
        - yrs (years): years
        ここでは生物学的年齢の連続性を保つため、誕生を0.0とした実数で表現する。
        """
        if pd.isna(age_str):
            return np.nan
        
        age_str = str(age_str).lower().strip()
        
        if 'pcw' in age_str:
            # 8 pcw (受胎後8週) -> 誕生(約38-40週)まではマイナス値として扱うか、
            # 単純に受胎後年数にするか。ここでは誕生=0とし、胎児期はマイナスで表現する。
            # 40週を満期とする。
            weeks = float(re.findall(r"[\d\.]+", age_str))
            return (weeks - 40) / 52.0
        elif 'mos' in age_str:
            months = float(re.findall(r"[\d\.]+", age_str))
            return months / 12.0
        elif 'yrs' in age_str:
            years = float(re.findall(r"[\d\.]+", age_str))
            return years
        else:
            return np.nan

    def convert_brainspan(self, expression_csv, columns_metadata_csv, rows_metadata_csv):
        """
        BrainSpan (CSV) -> AnnData (.h5ad)
        """
        print("Processing BrainSpan data...")
        
        # 1. Load Metadata
        cols = pd.read_csv(columns_metadata_csv) # Samples
        rows = pd.read_csv(rows_metadata_csv)    # Genes
        
        # 2. Load Expression Matrix (Genes x Samples in CSV usually, check orientation)
        # BrainSpan matrix usually has Genes as rows, Samples as cols.
        # AnnData expects X to be (n_obs, n_vars) i.e. (Samples, Genes).
        expr = pd.read_csv(expression_csv, header=None, index_col=0)
        expr = expr.T # Transpose to (Samples, Genes)
        
        # 3. Create AnnData
        adata = ad.AnnData(X=expr.values, obs=cols, var=rows)
        
        # 4. Standardize Age
        adata.obs['age_raw'] = adata.obs['age']
        adata.obs['age_uniform'] = adata.obs['age'].apply(self._parse_brainspan_age)
        
        # 5. Standardize other columns
        adata.obs.rename(columns={'structure_name': 'tissue', 'gender': 'sex'}, inplace=True)
        adata.var.rename(columns={'gene_symbol': 'gene_name'}, inplace=True)
        adata.var_names = adata.var['gene_name']
        adata.var_names_make_unique()
        
        save_path = os.path.join(self.output_dir, "brainspan.h5ad")
        adata.write(save_path)
        print(f"Saved BrainSpan data to {save_path}")
        return adata

    def convert_tabula_muris_senis(self, h5ad_path):
        """
        Tabula Muris Senis (.h5ad) -> Standardized AnnData
        既存のh5adを読み込み、カラム名や年齢フォーマットを統一する。
        """
        print("Processing Tabula Muris Senis data...")
        adata = sc.read_h5ad(h5ad_path)
        
        # Age standardization (e.g., "3m" -> 0.25 years, "24m" -> 2.0 years)
        # Mouse to Human conversion could be applied here if needed (approx 1 mouse month ~ 2.6 human years?)
        # For now, keep unit as 'months' but convert to float.
        def parse_mouse_age(x):
            try:
                return float(str(x).replace('m', '').strip())
            except:
                return np.nan

        adata.obs['age_raw'] = adata.obs['age']
        adata.obs['age_uniform'] = adata.obs['age'].apply(parse_mouse_age)
        
        # Rename essential columns if necessary
        # TMS typically has 'tissue', 'cell_ontology_class'
        rename_map = {}
        if 'cell_ontology_class' in adata.obs.columns:
            rename_map['cell_ontology_class'] = 'cell_type'
        
        adata.obs.rename(columns=rename_map, inplace=True)
        
        save_path = os.path.join(self.output_dir, "tabula_muris_senis_std.h5ad")
        adata.write(save_path)
        print(f"Saved TMS data to {save_path}")
        return adata

    def convert_brainscope(self, mtx_dir):
        """
        BrainScope (10x mtx/tsv) -> Standardized AnnData
        Assuming standard 10x output format: matrix.mtx, barcodes.tsv, features.tsv
        """
        print("Processing BrainScope data...")
        adata = sc.read_10x_mtx(mtx_dir, var_names='gene_symbols', cache=True)
        
        # Load metadata if available (often separate file)
        # Here we assume a 'meta.tsv' exists in the same dir for demonstration
        meta_path = os.path.join(mtx_dir, "metadata.tsv")
        if os.path.exists(meta_path):
            meta = pd.read_csv(meta_path, sep='\t', index_col=0)
            adata.obs = adata.obs.join(meta)
            
        save_path = os.path.join(self.output_dir, "brainscope.h5ad")
        adata.write(save_path)
        print(f"Saved BrainScope data to {save_path}")
        return adata

# Example Usage (Commented out)
# ingestor = BioDataIngestor()
# ingestor.convert_brainspan('expression_matrix.csv', 'columns_metadata.csv', 'rows_metadata.csv')
# ingestor.convert_tabula_muris_senis('raw_tms.h5ad')

# %% [markdown]
# ## 2. 解析パイプライン (Neural ODE & Regularization)
#
# 以下のコードは、前処理済みの `AnnData` を入力とし、
# Neural ODE, Optimal Transport, PINN (SINDy), DMD を統合した解析を行う。

# %%
import time
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchdiffeq import odeint_adjoint as odeint
from geomloss import SamplesLoss  # pip install geomloss
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from pydmd import DMD
import matplotlib.pyplot as plt
import seaborn as sns

# デバイス設定
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Computation Device: {DEVICE}")

# 再現性のためのシード固定
torch.manual_seed(42)
np.random.seed(42)

# %%
class AgingTranscriptomeDataset(Dataset):
    def __init__(self, h5ad_path, tissue=None, n_genes=2000, age_col='age_uniform'):
        """
        Args:
            h5ad_path (str):.h5adファイルへのパス
            tissue (str): 解析対象の組織（例: 'Brain_Myeloid', 'Liver'）。Noneの場合は全データ。
            n_genes (int): 高変動遺伝子(HVG)の数。
            age_col (str): 数値化された年齢カラム名
        """
        super().__init__()
        
        print(f"Loading dataset: {h5ad_path}...")
        self.adata = sc.read_h5ad(h5ad_path)
        
        # 組織によるフィルタリング
        if tissue:
            if 'tissue' in self.adata.obs.columns:
                print(f"Filtering for tissue: {tissue}")
                self.adata = self.adata[self.adata.obs['tissue'] == tissue].copy()
            else:
                print(f"Warning: 'tissue' column not found. Using all data.")
            
        # 基本的な前処理
        # 細胞数が少ない場合のエラー回避
        if self.adata.n_obs > 0:
            sc.pp.filter_genes(self.adata, min_cells=3)
        
        # 正規化と対数変換（未実施の場合）
        if 'log1p' not in self.adata.uns:
            sc.pp.normalize_total(self.adata, target_sum=1e4)
            sc.pp.log1p(self.adata)
            
        # HVGの選択
        sc.pp.highly_variable_genes(self.adata, n_top_genes=n_genes, subset=True)
        print(f"Selected {self.adata.n_vars} highly variable genes.")
        
        # 発現行列の抽出と標準化
        if hasattr(self.adata.X, 'toarray'):
            self.expr = self.adata.X.toarray()
        else:
            self.expr = self.adata.X
            
        # Z-score正規化
        self.scaler = StandardScaler()
        self.expr = self.scaler.fit_transform(self.expr)
        
        # 年齢情報の抽出と正規化
        self.age_raw = self.adata.obs[age_col].values.reshape(-1, 1)
        
        # 欠損値の除去（年齢がないサンプルは除外）
        valid_idx = ~np.isnan(self.age_raw.flatten())
        self.expr = self.expr[valid_idx]
        self.age_raw = self.age_raw[valid_idx]
        
        self.time_scaler = MinMaxScaler()
        self.t_norm = self.time_scaler.fit_transform(self.age_raw)
        
        # Tensor化
        self.expr = torch.FloatTensor(self.expr).to(DEVICE)
        self.t_norm = torch.FloatTensor(self.t_norm).flatten().to(DEVICE)
        
    def __len__(self):
        return len(self.expr)
    
    def __getitem__(self, idx):
        return self.expr[idx], self.t_norm[idx]

# %% [markdown]
# ## 3. Physics-Informed Latent Neural ODE モデル
#
# モデル構成要素:
# 1. **Encoder:** 遺伝子発現空間 -> 潜在空間の初期状態分布 $p(z_0|x)$
# 2. **ODEFunc (Vector Field):** 時間発展 $dz/dt = f(z, t)$ を記述するNN。
# 3. **SINDy Library:** スパース正則化のためのシンボリック関数ライブラリ $\Theta(z)$。
# 4. **Decoder:** 潜在状態 $z_t$ -> 遺伝子発現の再構成 $\hat{x}$

# %%
class SINDyLibrary(nn.Module):
    """
    SINDyのための候補関数ライブラリ Theta(z) を計算する。
    多項式項と三角関数項を含めることで、成長・減衰だけでなく周期性（概日リズム等）もカバーする。
    """
    def forward(self, z):
        # z: [batch, latent_dim]
        # Library: [z, z^2, sin(z), cos(z)]
        # これにより、線形、二次非線形、振動成分を表現可能にする
        return torch.cat([z, z**2, torch.sin(z), torch.cos(z)], dim=1)

class ODEFunc(nn.Module):
    def __init__(self, latent_dim, hidden_dim=64):
        super().__init__()
        # 時間 t を入力に含めることで非自律系（外部環境変化のある系）に対応
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),
            nn.Tanh(), # ReLUよりも滑らかなTanhがODEには適している（高階微分の連続性）
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim)
        )
        
    def forward(self, t, z):
        # バッチサイズに合わせて時間 t を拡張
        t_vec = torch.ones(z.shape, 1).to(z.device) * t
        z_aug = torch.cat([z, t_vec], dim=1)
        return self.net(z_aug)

class LatentPINN_ODE(nn.Module):
    def __init__(self, input_dim, latent_dim=16, hidden_dim=64):
        super().__init__()
        self.latent_dim = latent_dim
        
        # Encoder (Amortized Variational Inference)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim * 2) # 平均と対数分散を出力
        )
        
        # Dynamics
        self.ode_func = ODEFunc(latent_dim, hidden_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim)
        )
        
        # SINDy係数行列 (学習可能なパラメータ Xi)
        # Library size = 4 * latent_dim (z, z^2, sin, cos の4種類)
        library_dim = 4 * latent_dim
        # 初期値は小さく設定し、学習によりスパースな構造を獲得させる
        self.sindy_coeffs = nn.Parameter(torch.randn(library_dim, latent_dim) * 0.01)
        self.sindy_lib = SINDyLibrary()

    def reparameterize(self, mu, logvar):
        """Reparameterization Trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, t_span):
        # 1. 初期時刻 t=0 における潜在状態の推定
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        z0 = self.reparameterize(mu, logvar)
        
        # 2. ODE積分
        # t_span は [0, t_target] またはバッチ内の全ユニーク時刻
        z_t = odeint(self.ode_func, z0, t_span, method='dopri5')
        
        # z_t shape: [time, batch, latent] -> [batch, time, latent] に変換
        z_t = z_t.permute(1, 0, 2)
        
        # 3. デコード (潜在軌跡から遺伝子発現軌跡へ)
        x_recon = self.decoder(z_t)
        
        return x_recon, z_t, mu, logvar
    
# %% [markdown]
# ## 4. 複合損失関数の実装
#
# 過学習を防ぐための「3つの矢」：
# 1. **Sinkhorn Loss:** 点対点ではなく分布対分布のマッチング（`geomloss`使用）。
# 2. **Jacobian Regularization:** ベクトル場の平滑化。Hutchinson Trace Estimatorで高速化。
# 3. **SINDy Loss:** 物理的/数理的解釈可能性の強制。

# %%
# Sinkhorn Divergence (Optimal Transport Loss) の初期化
ot_solver = SamplesLoss(loss="sinkhorn", p=2, blur=0.05)

def hutchinson_jacobian_loss(ode_func, z, t):
    """
    Hutchinson Trace Estimatorを用いたヤコビアン正則化項の計算。
    """
    # ランダムベクトル v ~ N(0, 1)
    v = torch.randn_like(z).to(z.device)
    z.requires_grad_(True)
    
    # f(z, t) の計算
    f_z = ode_func(t, z)
    
    # Vector-Jacobian Product (vjp) の計算 (自動微分を利用)
    vjp = torch.autograd.grad(
        f_z, z, v, create_graph=True, retain_graph=True
    )
    
    # ノルムの二乗平均
    return torch.mean(torch.sum(vjp ** 2, dim=1))

def compute_loss(model, x_true, x_pred, z_t, t_points, mu, logvar, coeffs_l1_lambda=1e-3):
    """
    x_true: 観測データ
    x_pred: 予測データ (t_pointsに対応する点)
    """
    
    # 1. Reconstruction Loss (Optimal Transport)
    # 実際には、Ageに対応する予測を抽出して比較する処理が必要
    # ここでは簡易的に最終時刻同士の分布マッチングとする(実実装ではより厳密な時刻合わせが必要)
    recon_loss = ot_solver(x_pred[:, -1, :], x_true)
    
    # 2. KL Divergence (VAE Regularization)
    kld_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    
    # 3. Jacobian Regularization (Smoothness)
    t_rand = torch.rand(1).item()
    z_sample = z_t[:, z_t.shape//2, :] 
    jac_loss = hutchinson_jacobian_loss(model.ode_func, z_sample, t_rand)
    
    # 4. SINDy Loss (Physics-Informed)
    dz_dt_nn = model.ode_func(t_rand, z_sample)
    theta = model.sindy_lib(z_sample)
    dz_dt_sindy = torch.matmul(theta, model.sindy_coeffs)
    sindy_fit_loss = torch.mean((dz_dt_nn - dz_dt_sindy) ** 2)
    
    # 5. SINDy Sparsity (L1 Norm on Xi)
    sindy_sparsity_loss = torch.mean(torch.abs(model.sindy_coeffs))
    
    # 重み付け和
    total_loss = (
        1.0 * recon_loss + 
        0.01 * kld_loss + 
        0.1 * jac_loss + 
        0.1 * sindy_fit_loss + 
        coeffs_l1_lambda * sindy_sparsity_loss
    )
    
    return total_loss, {
        "OT": recon_loss.item(),
        "KLD": kld_loss.item(),
        "Jac": jac_loss.item(),
        "SINDy_Fit": sindy_fit_loss.item(),
        "Sparsity": sindy_sparsity_loss.item()
    }

# %% [markdown]
# ## 5. DMDによる老化モード解析 (Post-hoc Analysis)
#
# 学習済みモデルから潜在軌跡を抽出し、pydmdを用いて動的モード分解を行う。
# 固有値 |λ| < 1 は減衰（機能喪失）、|λ| > 1 は発散（炎症・暴走）を示唆する。

# %%
def analyze_organ_aging_modes(model, dataset, organ_name):
    """
    臓器ごとの潜在軌跡に対してDMDを適用し、主要な固有値を可視化する。
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=500, shuffle=False)
    
    # データの取得（一部）
    x_batch, t_batch = next(iter(loader))
    
    with torch.no_grad():
        # 潜在空間へのエンコード
        mu, _ = model.encoder(x_batch).chunk(2, dim=1)
        
        # 全年齢スパン  での軌跡生成
        t_span = torch.linspace(0, 1, 50).to(DEVICE)
        z_traj = odeint(model.ode_func, mu, t_span).cpu().numpy()
        
    # DMDのためのデータ整形 (Shape: Time x Samples x Features -> Features x Time (flattened samples?))
    # ここでは集団平均軌跡に対してDMDを適用するアプローチをとる
    z_mean_traj = np.mean(z_traj, axis=1).T  # Shape:
    
    # DMDの適用
    dmd = DMD(svd_rank=0) # ランクは自動決定
    dmd.fit(z_mean_traj)
    
    # 結果の可視化
    plt.figure(figsize=(6, 6))
    theta = np.linspace(0, 2*np.pi, 100)
    plt.plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.5, label='Unit Circle')
    plt.scatter(dmd.eigs.real, dmd.eigs.imag, c='red', s=50, label='Aging Modes')
    plt.title(f"Aging Spectrum: {organ_name}\nInside=Decay, Outside=Growth")
    plt.xlabel("Real Part")
    plt.ylabel("Imaginary Part")
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()
    
    return dmd
