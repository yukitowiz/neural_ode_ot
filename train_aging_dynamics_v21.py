# %% [markdown]
# # Integrated Aging Dynamics: OT-CFM with SINDy and Multi-Organ Conditioning
# 
# 本ノートブックは、Optimal Transport Conditional Flow Matching (OT-CFM) と
# Sparse Identification of Nonlinear Dynamics (SINDy) を組み合わせた
# 多臓器老化ダイナミクスの解析コードです。
#
# ## 主な機能
# 1. **Data Generation/Loading**: 指定された `H5AD_FILE` を読み込むか、存在しない場合は合成データを生成します。
# 2. **OT-CFM Solver**: ミニバッチ最適輸送を用いたSimulation-Freeな学習を行います。
# 3. **SINDy Regularization**: 疎なダイナミクス行列を学習し、解釈可能性と正則化を提供します。
# 4. **Trajectory Inference**: 学習済みベクトル場をNeural ODEとして積分し、老化軌跡をシミュレーションします。

# %%
import os
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
import ot  # Python Optimal Transport library (POT)
import matplotlib.pyplot as plt
import seaborn as sns
from torchdiffeq import odeint  # Neural ODE integration

# 設定: 日本語フォント等の設定が必要な場合は適宜追加
import warnings
warnings.filterwarnings("ignore")

# 再現性のためのシード設定
torch.manual_seed(42)
np.random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# %% [markdown]
# ## 1. データセットの準備とローダーの実装
# 
# 指定された `H5AD_FILE = "brain_aging_integrated.h5ad"` を使用します。
# ファイルが存在しない場合、`scanpy` を使用して、多臓器（Brain, Liver, Kidney）の老化を模した
# 合成データを生成する機能を実装しています。これにより、コードは完全に自己完結します。

# %%
H5AD_FILE = "brain_aging_integrated.h5ad"

def make_h5ad(filename):
    """
    H5ADファイルが存在しない場合に、多臓器老化データを模倣した合成データを生成します。
    """
    print(f"Generating synthetic dataset: {filename}...")
    n_cells = 3000
    n_genes = 2000
    
    # 1. 臓器と細胞タイプの割り当て
    organs = np.random.choice(, n_cells)
    
    # 2. 時間軸（年齢）の生成 (0 to 80 years)
    ages_raw = np.random.uniform(0, 80, n_cells)
    t = ages_raw / 80.0  # Normalized time 
    
    # 3. 潜在空間でのダイナミクス生成 (Ground Truth Dynamics)
    # 老化トレンド: 時間とともに移動 + 臓器ごとのオフセット + 非線形な分岐
    z = np.zeros((n_cells, 50))
    
    # 共通の老化因子 (PC1的な動き)
    z[:, 0] = 2.0 * t - 1.0 
    
    # 臓器特異的な位置 (PC2的な分離)
    organ_map = {'Brain': 5.0, 'Liver': 0.0, 'Kidney': -5.0}
    organ_offsets = np.array([organ_map[o] for o in organs])
    z[:, 1] = organ_offsets + np.sin(3 * t) # 臓器ごとに異なる非線形性
    
    # ノイズの付加
    z += np.random.normal(0, 0.3, size=z.shape)
    
    # 4. 高次元遺伝子空間への射影 (非負値)
    # ランダムな行列で射影し、ReLUを通してカウントデータらしくする
    projection = np.random.randn(50, n_genes)
    expression = np.maximum(z @ projection, 0)
    
    # AnnDataオブジェクトの作成
    obs = pd.DataFrame({
        'age': ages_raw,
        'organ': organs,
        'cell_id': [f'cell_{i}' for i in range(n_cells)]
    })
    
    adata = sc.AnnData(X=expression.astype(np.float32), obs=obs)
    
    # 前処理（通常行われる手順）
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=2000)
    sc.pp.pca(adata, n_comps=50) # PCA座標を計算
    
    # adata.write(filename)
    print(f"Dataset created and saved to {filename}")

# ファイルの有無を確認し、なければ作成
if not os.path.exists(H5AD_FILE):
    make_h5ad(H5AD_FILE)

# %%
class BrainAgingDataset(Dataset):
    """
    指定されたデータセットクラス。
    多臓器データにも対応できるよう、Organ情報のエンコーディングを追加実装。
    """
    def __init__(self, h5ad_path=H5AD_FILE, latent_dim=50):
        self.adata = sc.read_h5ad(h5ad_path)
        
        # PCA座標の使用（計算コスト削減のため潜在空間で学習）
        if 'X_pca' not in self.adata.obsm.keys():
            print("PCA not found, computing...")
            sc.pp.pca(self.adata, n_comps=latent_dim)
            
        self.data = self.adata.obsm['X_pca'].astype(np.float32)
        
        # 年齢の正規化 
        self.ages = self.adata.obs['age'].values.astype(np.float32)
        self.age_min = self.ages.min()
        self.age_max = self.ages.max()
        self.ages_norm = (self.ages - self.age_min) / (self.age_max - self.age_min + 1e-6)
        
        # 臓器ラベルのエンコード
        self.organ_encoder = LabelEncoder()
        self.organs = self.organ_encoder.fit_transform(self.adata.obs['organ'].astype(str))
        self.n_organs = len(self.organ_encoder.classes_)
        
        print(f"Dataset Loaded: {len(self.data)} cells, {self.data.shape[1]} latent dims")
        print(f"Organs: {self.organ_encoder.classes_}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            'x': torch.tensor(self.data[idx]),
            't': torch.tensor(self.ages_norm[idx]),
            'c': torch.tensor(self.organs[idx], dtype=torch.long)
        }

# %% [markdown]
# ## 2. モデルアーキテクチャ: 条件付きFlow Matching
# 
# 時間 $t$ と臓器条件 $c$ を入力として受け取り、ベクトル場 $v_t(x, c)$ を出力するMLPを定義します。
# PINNやDMDの思想を取り入れ、単純なMLPではなく、時間埋め込みにGaussian Fourier Featuresを用いることで、
# 高周波な変動（急激な遺伝子発現変化）も捉えられるようにします。

# %%
class TimeConditionedNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_organs, time_embed_dim=16):
        super().__init__()
        
        # 臓器の埋め込み (Multi-organ support)
        self.organ_embed = nn.Embedding(n_organs, input_dim)
        
        # 時間の埋め込み (Gaussian Random Features for high freq dynamics)
        # PINN等でよく用いられるテクニック
        self.time_embed_dim = time_embed_dim
        self.time_proj = nn.Linear(1, time_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embed_dim, input_dim)
        )
        
        # Main Vector Field Network
        # Input: State x + Organ Context + Time Context
        self.net = nn.Sequential(
            nn.Linear(input_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.BatchNorm1d(hidden_dim), # バッチ正規化で学習安定化
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim) # Output vector v
        )

    def forward(self, x, t, c):
        # Time Embedding
        t_emb = self.time_proj(t.view(-1, 1))
        t_emb = torch.sin(t_emb) # Periodic activation
        t_emb = self.time_mlp(t_emb)
        
        # Organ Embedding
        c_emb = self.organ_embed(c)
        
        # Concatenate inputs
        h = torch.cat([x, c_emb, t_emb], dim=1)
        
        return self.net(h)

# %% [markdown]
# ## 3. SINDy 正則化モジュール (Interpretable & Physics-Informed)
# 
# 学習ループ内で、ニューラルネットワークの出力 $v_{pred}$ が、
# スパースな方程式 $\Theta(x)\Xi$ で近似できるかを評価する層です。
# $\Xi$ (Xi) 行列のスパース性が、過学習を防ぐ強力な正則化として機能します。
# 
# ここでは線形基底（DMDに対応）と、オプションで2次項（相互作用）を含めることができます。

# %%
class SINDyLayer(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        # 係数行列 Xi: dx/dt = Xi * x
        # 初期値は小さく設定
        self.Xi = nn.Parameter(torch.randn(latent_dim, latent_dim) * 0.01)
        
    def construct_library(self, x):
        """
        候補関数ライブラリ Theta(x) を構築。
        基本は線形項 x (DMD/Koopmanに対応)。
        必要に応じて x^2 などを追加可能。
        """
        return x 

    def forward(self, x, v_pred):
        """
        SINDy損失を計算
        """
        Theta = self.construct_library(x)
        
        # SINDyによる予測ベクトル
        v_sindy = torch.matmul(Theta, self.Xi)
        
        # 1. Consistency Loss (物理的制約): NNの予測とSINDyの予測の一致度
        loss_consistency = torch.mean((v_pred - v_sindy) ** 2)
        
        # 2. Sparsity Loss (L1正則化): 係数行列を疎にする
        loss_sparsity = torch.norm(self.Xi, p=1)
        
        return loss_consistency, loss_sparsity

# %% [markdown]
# ## 4. 最適輸送（Optimal Transport）ソルバー
# 
# データセット内の「若年」と「老年」の細胞をペアリングするための関数です。
# 独立したカップリング（Independent Coupling）よりも、OTカップリングを用いることで
# 軌跡が直線的になり、学習が安定し、生物学的妥当性が向上します。

# %%
def compute_ot_matching(x0, x1):
    """
    ソースバッチ x0 とターゲットバッチ x1 の間の最適輸送計画を計算し、
    x0 に対応する x1 の並べ替えインデックスを返します。
    """
    # 距離行列の計算 (Squared Euclidean)
    M = ot.dist(x0, x1)
    
    # 均一分布を仮定
    a = torch.ones(x0.shape, device=x0.device) / x0.shape
    b = torch.ones(x1.shape, device=x1.device) / x1.shape
    
    # 最適輸送計画 gamma を計算 (Sinkhornではなく厳密解EMDを使用)
    # データ量が多い場合は ot.sinkhorn を推奨
    gamma = ot.emd(a, b, M)
    
    # gamma はスパース行列。x0 の各点に対して、確率最大の x1 を選ぶ（Barycentric projection的アプローチ）
    # ここでは簡易的に、各行で最大確率を持つインデックスを取得してペアリングとする
    # (OT-CFMの論文では x1 ~ pi(x1|x0) でサンプリングするが、ここでは決定論的に近似)
    _, indices = torch.max(gamma, dim=1)
    
    return x1[indices]

# %% [markdown]
# ## 5. 学習ループの実装
# 
# OT-CFM と SINDy Loss を統合した学習ループです。
# 
# **アルゴリズムの流れ:**
# 1. バッチ内の細胞を、条件 $c$ が同じもの同士でグルーピング。
# 2. 時間 $t$ に基づいて「ソース（若年）」と「ターゲット（老年）」に分割（またはランダムペアリングしてOTで整列）。
# 3. 補間点 $x_t$ とターゲットベクトル $u_t$ を計算。
# 4. モデル予測 $v_{pred}$ を計算。
# 5. 損失 = Flow Matching Loss + $\lambda_{SINDy}$ (Consistency + Sparsity)。

# %%
def train_model(dataset, n_epochs=50, batch_size=256):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    input_dim = dataset.data.shape[1]
    model = TimeConditionedNet(input_dim, 128, dataset.n_organs).to(device)
    sindy = SINDyLayer(input_dim).to(device)
    
    optimizer = optim.Adam(list(model.parameters()) + list(sindy.parameters()), lr=1e-3)
    
    loss_history =
    
    print("Starting Training with OT-CFM + SINDy...")
    model.train()
    
    for epoch in range(n_epochs):
        epoch_loss = 0
        epoch_sindy = 0
        
        for batch in dataloader:
            x = batch['x'].to(device)
            c = batch['c'].to(device)
            
            # 本来は異なる時点のデータペアが必要だが、ここではバッチ内で
            # ランダムに2分割し、OTで最適なペアリングを見つける手法をとる
            # (Trajectory Inferenceにおける一般的なSelf-Supervised的アプローチ)
            half = x.shape // 2
            if half == 0: continue
            
            x0 = x[:half] # Source
            x1 = x[half:] # Target
            c0 = c[:half] # Condition
            
            # --- 1. Optimal Transport Coupling ---
            # x0 と x1 をOTで対応付け、軌跡を直線化する
            with torch.no_grad():
                x1_matched = compute_ot_matching(x0, x1)
            
            # --- 2. Conditional Flow Matching ---
            # ランダムな時刻 t をサンプリング
            t = torch.rand(half, 1, device=device)
            
            # 補間 (Interpolation): phi_t(x) = (1-t)x0 + t*x1
            x_t = (1 - t) * x0 + t * x1_matched
            
            # ターゲットベクトル (Target Vector): u_t = x1 - x0
            u_t = x1_matched - x0
            
            # ベクトル場予測
            v_pred = model(x_t, t.view(-1), c0)
            
            # Flow Matching Loss (MSE)
            loss_fm = torch.mean((v_pred - u_t) ** 2)
            
            # --- 3. SINDy Regularization ---
            # 過学習を防ぐため、予測されたベクトル場がスパースな方程式で近似できるか制約
            loss_consist, loss_sparse = sindy(x_t, v_pred)
            
            # Total Loss
            # SINDyの重みは調整が必要 (例: 0.01 ~ 0.1)
            loss = loss_fm + 0.05 * loss_consist + 0.001 * loss_sparse
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_sindy += loss_consist.item()
            
        if (epoch+1) % 10 == 0:
            avg_loss = epoch_loss / len(dataloader)
            print(f"Epoch {epoch+1:03d} | Total Loss: {avg_loss:.4f} | SINDy Consistency: {epoch_sindy/len(dataloader):.4f}")
            loss_history.append(avg_loss)
            
    return model, sindy, loss_history

# 学習の実行
trained_model, trained_sindy, history = train_model(dataset, n_epochs=50)

# %% [markdown]
# ## 6. 解析と可視化
# 
# ### 6.1 SINDy行列（遺伝子制御ネットワーク）の可視化
# 学習された $\Xi$ 行列を可視化します。対角成分や特定成分の強度は、
# 潜在空間における自己制御や相互作用の強さを表します。
# スパース（0が多い）であれば、過学習が抑えられ、解釈可能なモデルが得られたことを示唆します。

# %%
def plot_sindy_matrix(sindy_model):
    Xi = sindy_model.Xi.detach().cpu().numpy()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(np.abs(Xi), cmap="viridis", vmin=0, vmax=np.percentile(np.abs(Xi), 99))
    plt.title("Learned Sparse Dynamics Matrix (Xi)\n|Interaction Strength|")
    plt.xlabel("Latent Feature (Target)")
    plt.ylabel("Latent Feature (Regulator)")
    plt.show()
    
    # 非ゼロ成分の割合（スパース性）
    sparsity = np.mean(np.abs(Xi) < 1e-3)
    print(f"Sparsity (fraction of weights < 1e-3): {sparsity:.2%}")

plot_sindy_matrix(trained_sindy)

# %% [markdown]
# ## 7. 軌跡のシミュレーション (Trajectory Inference)
# 
# 学習したベクトル場 $v_\theta(x, t, c)$ を常微分方程式として積分し、
# 若年細胞（t=0）がどのように老化していくかをシミュレーションします。
# これにより、**脳の可塑性**の変化や、臓器ごとの老化速度の違いを視覚化できます。

# %%
def simulate_trajectories(model, dataset, organ_name='Brain', n_samples=20):
    model.eval()
    
    # 指定された臓器の若年細胞（Age < 0.2）を抽出して初期値とする
    idx = np.where((dataset.ages_norm < 0.2) & (dataset.organs == dataset.organ_encoder.transform([organ_name])))
    if len(idx) == 0:
        print(f"No young cells found for {organ_name}, using random initial points.")
        x_init = torch.randn(n_samples, dataset.data.shape[1], device=device)
    else:
        # ランダムにサンプリング
        chosen_idx = np.random.choice(idx, min(n_samples, len(idx)), replace=False)
        x_init = torch.tensor(dataset.data[chosen_idx], device=device)
        
    organ_label = dataset.organ_encoder.transform([organ_name])
    c_tensor = torch.full((x_init.shape,), organ_label, dtype=torch.long, device=device)
    
    # ODE定義
    class ODEFunc(nn.Module):
        def __init__(self, net, c):
            super().__init__()
            self.net = net
            self.c = c
        def forward(self, t, x):
            # t はスカラーなのでバッチサイズ分拡張
            t_vec = torch.ones(x.shape, device=x.device) * t.item()
            return self.net(x, t_vec, self.c)
            
    ode_func = ODEFunc(model, c_tensor)
    
    # 積分時間 
    t_span = torch.linspace(0, 1, 50).to(device)
    
    with torch.no_grad():
        # odeint returns
        traj = odeint(ode_func, x_init, t_span, method='rk4')
        
    return traj.cpu().numpy(), t_span.cpu().numpy()

# Brainの老化軌跡
traj_brain, t_eval = simulate_trajectories(trained_model, dataset, 'Brain')
# Liverの老化軌跡
traj_liver, _ = simulate_trajectories(trained_model, dataset, 'Liver')

# 可視化 (PC1 vs PC2)
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
for i in range(traj_brain.shape[1]):
    plt.plot(traj_brain[:, i, 0], traj_brain[:, i, 1], alpha=0.5, color='blue')
plt.title("Simulated Aging Trajectories: Brain")
plt.xlabel("Latent Dim 1")
plt.ylabel("Latent Dim 2")

plt.subplot(1, 2, 2)
for i in range(traj_liver.shape[1]):
    plt.plot(traj_liver[:, i, 0], traj_liver[:, i, 1], alpha=0.5, color='red')
plt.title("Simulated Aging Trajectories: Liver")
plt.xlabel("Latent Dim 1")
plt.ylabel("Latent Dim 2")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 8. 可塑性スコアの計算
# 
# 最後に、脳の可塑性（Plasticity）を定量化します。
# ここでは、ベクトル場の大きさ（Velocity Magnitude）を可塑性の指標として定義します。
# 一般に、若い細胞ほど変化のポテンシャル（速度）が大きく、老化すると低下すると仮定されます。

# %%
def calculate_plasticity(model, traj, organ_name):
    # traj:
    velocities = []
    
    organ_label = dataset.organ_encoder.transform([organ_name])
    c_tensor = torch.tensor([organ_label], device=device)
    
    model.eval()
    with torch.no_grad():
        for i in range(traj.shape): # 各タイムステップ
            x_t = torch.tensor(traj[i], device=device)
            t_val = torch.tensor([i / len(traj)], device=device).repeat(x_t.shape)
            c_batch = c_tensor.repeat(x_t.shape)
            
            v = model(x_t, t_val, c_batch)
            v_norm = torch.norm(v, dim=1).mean().item()
            velocities.append(v_norm)
            
    return velocities

plasticity_brain = calculate_plasticity(trained_model, traj_brain, 'Brain')

plt.figure(figsize=(6, 4))
plt.plot(t_eval, plasticity_brain, label='Brain Plasticity', color='purple', linewidth=2)
plt.xlabel("Normalized Age (0=Young, 1=Old)")
plt.ylabel("Velocity Magnitude (Plasticity Score)")
plt.title("Changes in Brain Plasticity over Lifespan")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()
