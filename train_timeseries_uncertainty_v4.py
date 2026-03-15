# %% [markdown]
# # ヒト脳遺伝子発現データの時系列ダイナミクス推定パイプライン (Part 1)
# 全組織(Multi-tissue)および脳(Brain-only)データのロード、AnnData化と保存、
# OTによるアライメント、Neural ODEによる連続ダイナミクス学習、SINDyによる方程式抽出を実行します。

# %%
import os
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchdiffeq import odeint
import ot
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr
import pysindy as ps
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import umap.umap_ as umap
from tqdm.auto import tqdm
import warnings
warnings.filterwarnings('ignore')
np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# ユーザー設定
# ==========================================
GTEX_ALL_H5AD = "./data/gtex.h5ad" 
GTEX_BRAIN_H5AD = "./data/gtex_brain.h5ad"

GTEX_EXPR_FILE = "./data/gtex_data/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz"
GTEX_META_FILE = "./data/gtex_data/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt"
GTEX_PHENO_FILE = "./data/gtex_data/GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt"
# ==========================================

# %% [markdown]
# ### 1. データの読み込みとハイブリッド分割 (GTEx)
# 保存済みのデータがない場合、指定の関数を用いて全組織データをロードし、Brainを抽出します。

# %%
def load_gtex(gtex_expr_path, sample_meta_path, subject_meta_path):
    """
    GTExデータを読み込み、組織・年齢・性別を統合したAnnDataを作成する。
    """
    print("Loading GTEx data...")
    
    # 1. 発現データの読み込み (GCT形式)
    # index_col=1 ('Description' = Gene Symbol) を使用
    df = pd.read_csv(gtex_expr_path, sep="\t", skiprows=2, index_col=1)
    df = df.drop(columns=["Name"])  # Ensembl ID列を削除
    expr = df.T  # 転置 (Samples x Genes)
    
    # 2. メタデータの読み込み (Sample=組織情報, Subject=個人属性)
    print("Loading metadata...")
    # サンプル属性 (SAMPIDキー)
    sample_meta = pd.read_csv(sample_meta_path, sep="\t", index_col="SAMPID")
    # サブジェクト属性 (SUBJIDキー)
    subject_meta = pd.read_csv(subject_meta_path, sep="\t", index_col="SUBJID")

    # 3. obs（サンプル属性）の構築
    sample_ids = expr.index
    obs = pd.DataFrame(index=sample_ids)
    
    # サンプルIDからSubject IDを抽出 (例: GTEX-1117F)
    obs["subject_id"] = ["-".join(x.split("-")[:2]) for x in sample_ids]
    
    # --- 組織情報のマッピング (SampleAttributesより) ---
    # 発現データのIDがメタデータに存在する場合のみマッピング
    obs["tissue"] = obs.index.map(sample_meta)
    obs["tissue_detail"] = obs.index.map(sample_meta)
    
    # --- 個人属性のマッピング (SubjectPhenotypesより) ---
    obs["age_range"] = obs["subject_id"].map(subject_meta["AGE"])
    obs["sex"] = obs["subject_id"].map(subject_meta).map({1: 'Male', 2: 'Female'})

    # 年齢の数値化 (中央値)
    def parse_age(age_str):
        try:
            start, end = map(int, str(age_str).split('-'))
            return (start + end) / 2.0
        except: return np.nan
    obs["age_numerical"] = obs["age_range"].apply(parse_age)

    # 4. AnnDataの作成
    adata = ad.AnnData(
        X=expr.values.astype(np.float32), 
        obs=obs, 
        var=pd.DataFrame(index=expr.columns)
    )
    
    # 重複遺伝子名の処理
    adata.var_names_make_unique(join='-')

    print(f"Loaded AnnData with {adata.n_obs} samples and {adata.n_vars} genes.")
    return adata

def filter_adata_by_tissue(adata, target_tissues, use_detail=False, copy=True):
    """
    AnnDataオブジェクトから特定の組織を抽出する
    """
    # 検索対象のカラムを選択
    obs_col = "tissue_detail" if use_detail else "tissue"
    
    if obs_col not in adata.obs.columns:
        raise KeyError(f"adata.obs に '{obs_col}' 列が見つかりません。")

    # ターゲットをリスト形式に統一
    if isinstance(target_tissues, str):
        target_tissues = [target_tissues]

    # フィルタリングの実行
    adata_sub = adata[adata.obs[obs_col].isin(target_tissues)]
    
    if adata_sub.n_obs == 0:
        print(f"Warning: 指定された組織 '{target_tissues}' はデータ内に存在しません。")
        return None

    if copy:
        adata_sub = adata_sub.copy()
        
    print(f"Filtered: {adata_sub.n_obs} samples remain ({', '.join(target_tissues)}).")
    return adata_sub

# 実行ブロック
if os.path.exists(GTEX_ALL_H5AD) and os.path.exists(GTEX_BRAIN_H5AD):
    print(f"保存済みのAnnDataを読み込みます:\n - {GTEX_ALL_H5AD}\n - {GTEX_BRAIN_H5AD}")
    adata_all = ad.read_h5ad(GTEX_ALL_H5AD)
    adata_brain = ad.read_h5ad(GTEX_BRAIN_H5AD)
else:
    print("生データからAnnDataを構築します...")
    try:
        adata_raw = load_gtex(GTEX_EXPR_FILE, GTEX_META_FILE, GTEX_PHENO_FILE)
        
        # 欠損値(年齢不明など)の除去
        adata_raw = adata_raw[~adata_raw.obs['age_numerical'].isna()].copy()
        
        # 前処理 (TPMデータなので対数変換と高分散遺伝子抽出)
        sc.pp.log1p(adata_raw)
        sc.pp.highly_variable_genes(adata_raw, n_top_genes=2000)
        adata_all = adata_raw[:, adata_raw.var.highly_variable].copy()
        
        # Brainの抽出
        adata_brain = filter_adata_by_tissue(adata_all, "Brain", use_detail=False, copy=True)
        
        # 保存
        os.makedirs(os.path.dirname(GTEX_ALL_H5AD), exist_ok=True)
        adata_all.write_h5ad(GTEX_ALL_H5AD)
        if adata_brain is not None:
            adata_brain.write_h5ad(GTEX_BRAIN_H5AD)
            
        print("データの構築と保存が完了しました。")
    except Exception as e:
        print(f"エラーが発生しました: {e}")
        adata_all, adata_brain = None, None

print(f"全組織(Multi-tissue)データ: {adata_all.shape}")
print(f"脳限定(Brain-only)データ: {adata_brain.shape}")

def to_tensor(X_mat):
    if scipy.sparse.issparse(X_mat):
        return torch.tensor(X_mat.toarray(), dtype=torch.float32)
    return torch.tensor(X_mat, dtype=torch.float32)

# %% [markdown]
# ### 2. 欠損区間のシミュレーション (Brainデータの中間年齢を隠す)

# %%
adata_brain = adata_brain[adata_brain.obs.sort_values('age_numerical').index].copy()
test_mask = (adata_brain.obs['age_numerical'] >= 30.0) & (adata_brain.obs['age_numerical'] <= 40.0)

adata_train = adata_brain[~test_mask].copy()
adata_test = adata_brain[test_mask].copy()

t_train = torch.tensor(adata_train.obs['age_numerical'].values, dtype=torch.float32)
x_train = to_tensor(adata_train.X)
t_test = torch.tensor(adata_test.obs['age_numerical'].values, dtype=torch.float32)
x_test_true = adata_test.X if not scipy.sparse.issparse(adata_test.X) else adata_test.X.toarray()

# %% [markdown]
# ### 3. 基盤モデル (Autoencoder) の学習と潜在表現(Latent Space)への圧縮
# Transformerを用いて、全組織データでPre-trainし、脳データでFine-tuningを行います。
# その後、`encode` メソッドによりデータを低次元潜在空間に圧縮します。

# %%
class TimeAwareAutoencoder(nn.Module):
    """ 年齢(Time)をPositional Encodingとして組み込み、潜在表現を抽出可能なAutoencoder """
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.encoder_linear = nn.Linear(input_dim, hidden_dim)
        self.time_embed = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.decoder = nn.Linear(hidden_dim, input_dim)

    def encode(self, x, t):
        # 潜在表現 (z) を出力
        return self.transformer(self.encoder_linear(x) + self.time_embed(t))
        
    def decode(self, z):
        # 元の遺伝子発現空間 (x) へ復元
        return self.decoder(z)

    def forward(self, x, t):
        return self.decode(self.encode(x, t))

print("\n=== 基盤モデル(Autoencoder)のハイブリッド学習 ===")

# バッチ次元を追加
x_all = to_tensor(adata_all.X).unsqueeze(int(0))
t_all = torch.tensor(adata_all.obs['age_numerical'].values, dtype=torch.float32).unsqueeze(int(0)).unsqueeze(int(-1))
x_brn = x_train.unsqueeze(int(0)) 
t_brn = t_train.unsqueeze(int(0)).unsqueeze(int(-1))

_, _, num_genes = x_brn.shape
hidden_dim = int(64)

# モデルA: 脳のみでスクラッチ学習 (Brain-only Scratch) 
model_scratch = TimeAwareAutoencoder(input_dim=num_genes)
opt_scratch = optim.Adam(model_scratch.parameters(), lr=1e-3)

# モデルB: 全組織で事前学習 -> 脳でファインチューニング (Multi-tissue Pretrain)
model_hybrid = TimeAwareAutoencoder(input_dim=num_genes)
opt_hybrid_pre = optim.Adam(model_hybrid.parameters(), lr=1e-3)

n_epochs_pre = 500
n_epochs_ft = 500
# Phase 1: Pre-training on All Tissues
pbar_phase1 = tqdm(range(n_epochs_pre), desc="Phase 1 (Pre-training)")
for epoch in pbar_phase1:
    opt_hybrid_pre.zero_grad()
    loss = F.mse_loss(model_hybrid(x_all, t_all), x_all)
    loss.backward()
    opt_hybrid_pre.step()
    pbar_phase1.set_postfix(loss=f"{loss.item():.4f}")

opt_hybrid_ft = optim.Adam(model_hybrid.parameters(), lr=1e-4) # Fine-tuningは低学習率

# Phase 2: Training & Fine-tuning on Brain Data
pbar_phase2 = tqdm(range(n_epochs_ft), desc="Phase 2 (Fine-tuning vs Scratch)")
for epoch in pbar_phase2:
    opt_scratch.zero_grad()
    loss_s = F.mse_loss(model_scratch(x_brn, t_brn), x_brn)
    loss_s.backward()
    opt_scratch.step()
    
    opt_hybrid_ft.zero_grad()
    loss_h = F.mse_loss(model_hybrid(x_brn, t_brn), x_brn)
    loss_h.backward()
    opt_hybrid_ft.step()
    
    pbar_phase2.set_postfix(scratch_loss=f"{loss_s.item():.4f}", hybrid_loss=f"{loss_h.item():.4f}")
    
print(f"\nFinal Brain-only Scratch Loss:    {loss_s.item():.4f}")
print(f"Final Hybrid (Multi-tissue PT) Loss: {loss_h.item():.4f}")
print("-> 全組織データを事前学習することで表現力が向上・安定する傾向にあります。")

# 学習済みのエンコーダを用いて、Trainデータを潜在空間(z_train)に変換
model_hybrid.eval()
with torch.no_grad():
    z_train_tensor = model_hybrid.encode(x_brn, t_brn).squeeze(int(0))

print(f"潜在空間の形状 (z_train): {z_train_tensor.shape}")

# %% [markdown]
# ### 4. 潜在空間上での最適輸送(OT)を用いた軌道構築
# 複雑な遺伝子空間ではなく、次元圧縮された堅牢な潜在空間 (z_train) 上で
# Sinkhornアルゴリズムを実行し、時間ビン間の遷移(Coupling)を計算します。

# %%
num_bins = 5
age_bins = np.digitize(t_train.numpy(), bins=np.histogram_bin_edges(t_train.numpy(), bins=num_bins))
unique_bins = np.unique(age_bins)

Z_binned = list()
t_binned = list()
for b in unique_bins:
    Z_binned.append(z_train_tensor[age_bins == b].numpy())
    t_binned.append(t_train[age_bins == b].mean().item())

reg = 0.1
ot_trajectories_z = list()
idx_zero = int(0)
first_bin_Z = Z_binned[idx_zero]
ot_trajectories_z.append(first_bin_Z)
current_Z = first_bin_Z

print("\n最適輸送(OT)による潜在細胞遷移行列の計算を開始...")
for i in tqdm(range(len(unique_bins) - 1), desc="Computing OT Couplings"):
    Z1 = current_Z
    Z2 = Z_binned[i+1]
    
    n_cells_1 = len(Z1)
    n_cells_2 = len(Z2)
    a = np.ones(n_cells_1) / n_cells_1
    b = np.ones(n_cells_2) / n_cells_2
    
    M = cdist(Z1, Z2, metric='sqeuclidean')
    if M.max() > 0:
        M /= M.max()
    
    P = ot.sinkhorn(a, b, M, reg)
    Z1_mapped = (P / a[:, None]) @ Z2
    ot_trajectories_z.append(Z1_mapped)
    current_Z = Z1_mapped
    
ot_trajectories_z = torch.tensor(np.array(ot_trajectories_z), dtype=torch.float32)
t_tensor = torch.tensor(t_binned, dtype=torch.float32)

# Neural ODE の初期状態（t=0）
z0 = ot_trajectories_z[idx_zero]

# %% [markdown]
# ### 5. 潜在空間上での Bayesian Neural ODE による軌道補完
# 潜在空間のダイナミクスをNeural ODEで学習し、不確実性を推定します。

# %%
class BayesianNODE(nn.Module):
    def __init__(self, input_dim, dropout_p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.Tanh(),
            nn.Dropout(p=dropout_p),
            nn.Linear(64, input_dim)
        )
    def forward(self, t, z):
        return self.net(z)

# 潜在空間の次元(hidden_dim)でNODEを初期化
bayes_node = BayesianNODE(input_dim=hidden_dim)
optimizer_b = optim.Adam(bayes_node.parameters(), lr=1e-3)

print("\nBayesian Neural ODE の学習を開始 (Latent Space)...")
bayes_node.train()
pbar_node = tqdm(range(500), desc="NODE Training")
for epoch in pbar_node:
    optimizer_b.zero_grad()
    pred_z = odeint(bayes_node, z0, t_tensor, method='rk4')
    loss = nn.MSELoss()(pred_z, ot_trajectories_z)
    loss.backward()
    optimizer_b.step()
    pbar_node.set_postfix(loss=f"{loss.item():.4f}")

# 推論 (MC Dropout)
n_samples = 100
t_continuous = torch.linspace(t_tensor.min().item(), t_tensor.max().item(), steps=100)

target_cell_idx = int(0)
z0_single = z0[target_cell_idx:target_cell_idx+1]

predictions_z = list()
with torch.no_grad():
    for _ in range(n_samples):
        # 潜在空間上での予測
        pred_z_sample = odeint(bayes_node, z0_single, t_continuous, method='rk4').squeeze(int(1))
        # デコーダで元の遺伝子空間(x)に復元
        pred_x_sample = model_hybrid.decode(pred_z_sample)
        predictions_z.append(pred_x_sample.unsqueeze(int(0)))
        
predictions_x = torch.cat(predictions_z, dim=0) # [n_samples, time_steps, genes]
mean_pred_x = predictions_x.mean(dim=0).numpy()
std_pred_x = predictions_x.std(dim=0).numpy()

# 潜在空間上のOT軌道も元の空間へデコードしておく
with torch.no_grad():
    ot_trajectories_x = model_hybrid.decode(ot_trajectories_z)

# ===== 重要な可塑性マーカー・細胞種マーカー遺伝子のプロット =====
print("\nマーカー遺伝子の予測軌道をプロットし、保存します...")
target_markers = list(("BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"))
available_genes = list()

# データ内に指定の遺伝子名が存在するか確認
for g in target_markers:
    if g in adata_train.var_names:
        available_genes.append(g)

# もし1つも見つからなければ、フォールバックとして先頭の遺伝子を使用
if len(available_genes) == 0:
    print("指定されたマーカー遺伝子が見つからないため、データ内の先頭3遺伝子をプロットします。")
    for i in range(3):
        available_genes.append(adata_train.var_names[i])

# 見つかった遺伝子それぞれについてプロットを生成
for gene_name in available_genes:
    gene_idx = adata_train.var_names.get_loc(gene_name)
    
    plt.figure(figsize=(10, 5))
    
    # 不確実性(95%信頼区間)のチューブ描画
    plt.fill_between(t_continuous.numpy(), 
                     mean_pred_x[:, gene_idx] - 2*std_pred_x[:, gene_idx],
                     mean_pred_x[:, gene_idx] + 2*std_pred_x[:, gene_idx], 
                     color='red', alpha=0.2, label='Uncertainty (95% CI)')
                     
    plt.plot(t_continuous.numpy(), mean_pred_x[:, gene_idx], color='red', label='Mean Trajectory')

    # OTで計算しデコードした正解の軌道点
    plt.scatter(t_tensor.numpy(), ot_trajectories_x[:, target_cell_idx, gene_idx].numpy(), 
                color='blue', label='Train (OT Mapped & Decoded)')

    # 欠損区間(テストデータ)の表示
    test_mask_plot = (t_test.numpy() >= 30.0) & (t_test.numpy() <= 40.0)
    if test_mask_plot.any():
        plt.scatter(t_test[test_mask_plot].numpy(), x_test_true[test_mask_plot, gene_idx], 
                    color='green', alpha=0.4, label='Missing Gap (Test)')

    plt.title(f'Decoded Trajectory & Uncertainty: {gene_name} (Cell {target_cell_idx})')
    plt.xlabel('Age (Numerical)')
    plt.ylabel('Expression Level')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # 画像ファイルとして保存
    filename = f'trajectory_{gene_name}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved plot: {filename}")

for gene_name in available_genes:
    gene_idx = adata_train.var_names.get_loc(gene_name)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # 1. 不確実性(95%信頼区間)のチューブ描画
    ax.fill_between(t_continuous.numpy(), 
                     mean_pred_x[:, gene_idx] - 2*std_pred_x[:, gene_idx],
                     mean_pred_x[:, gene_idx] + 2*std_pred_x[:, gene_idx], 
                     color='red', alpha=0.2, label='Uncertainty (95% CI)')
                     
    ax.plot(t_continuous.numpy(), mean_pred_x[:, gene_idx], color='red', label='Mean Trajectory')

    # 2. Trainデータ全細胞のバイオリンプロット
    train_ages = t_train.numpy()
    train_expr = x_train[:, gene_idx].numpy()
    unique_train_ages = np.unique(train_ages)
    
    train_data_list = list()
    for age in unique_train_ages:
        train_data_list.append(train_expr[train_ages == age])
        
    if len(train_data_list) > int(0):
        # 年代ごとの細胞集団をバイオリンプロットで可視化
        parts = ax.violinplot(train_data_list, positions=unique_train_ages, widths=4.0, showmeans=True)
        for pc in parts.get('bodies'):
            pc.set_facecolor('blue')
            pc.set_alpha(0.3)
        parts.get('cmeans').set_color('blue')
        parts.get('cbars').set_color('blue')
        parts.get('cmaxes').set_color('blue')
        parts.get('cmins').set_color('blue')

    # 3. Testデータ全細胞のバイオリンプロット (欠損区間)
    test_mask_plot = (t_test.numpy() >= 30.0) & (t_test.numpy() <= 40.0)
    if test_mask_plot.any():
        test_ages = t_test[test_mask_plot].numpy()
        test_expr = x_test_true[test_mask_plot, gene_idx]
        unique_test_ages = np.unique(test_ages)
        
        test_data_list = list()
        for age in unique_test_ages:
            test_data_list.append(test_expr[test_ages == age])
            
        if len(test_data_list) > int(0):
            parts_test = ax.violinplot(test_data_list, positions=unique_test_ages, widths=4.0, showmeans=True)
            for pc in parts_test.get('bodies'):
                pc.set_facecolor('green')
                pc.set_alpha(0.3)
            parts_test.get('cmeans').set_color('green')
            parts_test.get('cbars').set_color('green')
            parts_test.get('cmaxes').set_color('green')
            parts_test.get('cmins').set_color('green')

    # 凡例用のダミープロット
    ax.plot(list(), list(), color='blue', linewidth=5, alpha=0.3, label='Train Distribution (All Cells)')
    if test_mask_plot.any():
        ax.plot(list(), list(), color='green', linewidth=5, alpha=0.3, label='Test Distribution (Missing Gap)')

    ax.set_title(f'Decoded Trajectory & Cell Distribution: {gene_name}')
    ax.set_xlabel('Age (Numerical)')
    ax.set_ylabel('Expression Level')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.6)
    
    filename = f'trajectory_violin_{gene_name}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved plot: {filename}")

# # %% [markdown]
# # ### 6. デコードされた軌道への SINDy による支配方程式の抽出
# # 滑らかに補完・デコードされた元の遺伝子空間の軌道を用いて、
# # 解釈可能な非線形方程式を抽出します。

# # %%
# poly_library = ps.PolynomialLibrary(degree=2, include_interaction=False)
# optimizer_sindy = ps.STLSQ(threshold=0.01, alpha=0.05)

# # SINDy適用のため、上位いくつかの遺伝子をターゲットにする
# target_genes_idx = np.arange(min(3, num_genes)) 

# # 互換性のため feature_names 引数は省略し、デフォルトの変数名(x0, x1,...)でSINDyを初期化します
# model_sindy = ps.SINDy(optimizer=optimizer_sindy, feature_library=poly_library)

# # 潜在空間の初期値の平均を求める
# z0_mean = z0.mean(dim=0, keepdim=True)
# # 潜在空間でNODEを解き、デコーダを通して遺伝子空間に戻す
# with torch.no_grad():
#     pred_z_mean = odeint(bayes_node, z0_mean, t_tensor, method='rk4').squeeze(int(1))
#     pred_x_mean_np = model_hybrid.decode(pred_z_mean).numpy()[:, target_genes_idx]

# model_sindy.fit(pred_x_mean_np, t=t_tensor.numpy())
# print("\nSINDy - 抽出された可塑性マーカー候補の支配方程式:")
# model_sindy.print()

# %% [markdown]
# ### 6. 既知の重要遺伝子と変化の傾向が似ている遺伝子の探索
# ピアソン相関を用いて、指定した可塑性マーカー（BDNF等）と軌道が似ている上位遺伝子を抽出し、
# 比較がしやすいようにZスコアで正規化してプロットします。

# %%
target_markers = list(("BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"))
available_markers = list()
for g in target_markers:
    if g in adata_train.var_names:
        available_markers.append(g)

if len(available_markers) > 0:
    print("\n=== 重要遺伝子と類似した軌道を持つ遺伝子の探索 ===")
    
    for marker in available_markers:
        marker_idx = adata_train.var_names.get_loc(marker)
        marker_traj = mean_pred_x[:, marker_idx]
        
        # 全遺伝子とのピアソン相関係数を計算
        correlations = list()
        for i in range(num_genes):
            if i == marker_idx:
                correlations.append(-1.0) # 自分自身は除外
                continue
            
            traj_i = mean_pred_x[:, i]
            # 標準偏差が極端に小さい場合のエラーを回避
            if np.std(traj_i) > 1e-6 and np.std(marker_traj) > 1e-6:
                corr, _ = pearsonr(marker_traj, traj_i)
            else:
                corr = 0.0
            correlations.append(corr)
            
        correlations = np.array(correlations)
        
        # 相関が高いトップ3の遺伝子を取得
        top_k = 3
        top_indices = np.argsort(correlations)[-top_k:][::-1]
        
        print(f"\n[{marker}] と軌道が似ている上位{top_k}遺伝子:")
        for rank, idx in enumerate(top_indices):
            print(f"  {rank+1}. {adata_train.var_names[idx]} (Pearson r = {correlations[idx]:.4f})")
            
        # --- 軌道の比較プロット ---
        plt.figure(figsize=(10, 5))
        
        # ターゲット遺伝子の軌道 (Z-score正規化)
        marker_traj_norm = (marker_traj - np.mean(marker_traj)) / (np.std(marker_traj) + 1e-8)
        plt.plot(t_continuous.numpy(), marker_traj_norm, color='black', linewidth=3, label=f'{marker} (Target)')
        
        # 類似遺伝子の軌道 (Z-score正規化)
        colors = list(('blue', 'green', 'orange'))
        for i, idx in enumerate(top_indices):
            similar_gene = adata_train.var_names[idx]
            sim_traj = mean_pred_x[:, idx]
            sim_traj_norm = (sim_traj - np.mean(sim_traj)) / (np.std(sim_traj) + 1e-8)
            
            plt.plot(t_continuous.numpy(), sim_traj_norm, color=colors[i], linestyle='--', 
                     label=f'{similar_gene} (r={correlations[idx]:.2f})')
                     
        plt.title(f'Trajectories Similar to {marker} (Z-score normalized)')
        plt.xlabel('Age (Numerical)')
        plt.ylabel('Normalized Expression Level')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, linestyle='--', alpha=0.6)
        
        filename = f'similar_to_{marker}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved plot: {filename}")

for gene_name in available_genes:
    gene_idx = adata_train.var_names.get_loc(gene_name)
    
    # ---------------------------------------------------------
    # 単体プロット 1: Raw Scale (生の発現量)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # 不確実性(95%信頼区間)のチューブ
    ax.fill_between(t_continuous.numpy(), 
                     mean_pred_x[:, gene_idx] - 2*std_pred_x[:, gene_idx],
                     mean_pred_x[:, gene_idx] + 2*std_pred_x[:, gene_idx], 
                     color='red', alpha=0.2, label='Uncertainty (95% CI)')
    ax.plot(t_continuous.numpy(), mean_pred_x[:, gene_idx], color='red', linewidth=2, label='Mean Trajectory')
    ax.set_ybound(0, 10)
    ax.set_title(f'Predicted Trajectory & Uncertainty: {gene_name} (Raw Scale)')
    ax.set_xlabel('Age (Numerical)')
    ax.set_ylabel('Expression Level (Raw)')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.6)
    
    filename_raw = f'trajectory_raw_{gene_name}.png'
    plt.savefig(filename_raw, dpi=300, bbox_inches='tight')
    plt.close()

    # ---------------------------------------------------------
    # 単体プロット 2: Normalized Scale (Z-score)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    
    marker_mean_val = np.mean(mean_pred_x[:, gene_idx])
    marker_std_val = np.std(mean_pred_x[:, gene_idx]) + 1e-8
    
    mean_norm = (mean_pred_x[:, gene_idx] - marker_mean_val) / marker_std_val
    std_norm = std_pred_x[:, gene_idx] / marker_std_val

    ax.fill_between(t_continuous.numpy(), 
                     mean_norm - 2*std_norm,
                     mean_norm + 2*std_norm, 
                     color='red', alpha=0.2, label='Uncertainty (95% CI)')
    ax.plot(t_continuous.numpy(), mean_norm, color='red', linewidth=2, label='Mean Trajectory')
    ax.set_ybound(-5, 5)

    ax.set_title(f'Predicted Trajectory & Uncertainty: {gene_name} (Z-score Normalized)')
    ax.set_xlabel('Age (Numerical)')
    ax.set_ylabel('Normalized Expression Level')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.6)
    
    filename_norm = f'trajectory_norm_{gene_name}.png'
    plt.savefig(filename_norm, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved plots: {filename_raw} & {filename_norm}")

for gene_name in available_genes:
    gene_idx = adata_train.var_names.get_loc(gene_name)
    
    # ---------------------------------------------------------
    # 単体プロット 1: Raw Scale (生の発現量)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # 不確実性(95%信頼区間)のチューブ
    ax.fill_between(t_continuous.numpy(), 
                     mean_pred_x[:, gene_idx] - 2*std_pred_x[:, gene_idx],
                     mean_pred_x[:, gene_idx] + 2*std_pred_x[:, gene_idx], 
                     color='red', alpha=0.2, label='Uncertainty (95% CI)')
    ax.plot(t_continuous.numpy(), mean_pred_x[:, gene_idx], color='red', linewidth=2, label='Mean Trajectory')

    # 背景に生データの散布図をプロット
    ax.scatter(t_train.numpy(), x_train[:, gene_idx].numpy(), color='blue', alpha=0.1, s=10, label='Train Cells')
    test_mask_plot = (t_test.numpy() >= 30.0) & (t_test.numpy() <= 40.0)
    if test_mask_plot.any():
        ax.scatter(t_test[test_mask_plot].numpy(), x_test_true[test_mask_plot, gene_idx], color='green', alpha=0.1, s=10, label='Test Cells')

    ax.set_title(f'Predicted Trajectory & Uncertainty: {gene_name} (Raw Scale)')
    ax.set_xlabel('Age (Numerical)')
    ax.set_ylabel('Expression Level (Raw)')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.6)
    
    filename_raw = f'trajectory_raw_dot_{gene_name}.png'
    plt.savefig(filename_raw, dpi=300, bbox_inches='tight')
    plt.close()

    # ---------------------------------------------------------
    # 単体プロット 2: Normalized Scale (Z-score)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    
    marker_mean_val = np.mean(mean_pred_x[:, gene_idx])
    marker_std_val = np.std(mean_pred_x[:, gene_idx]) + 1e-8
    
    mean_norm = (mean_pred_x[:, gene_idx] - marker_mean_val) / marker_std_val
    std_norm = std_pred_x[:, gene_idx] / marker_std_val

    ax.fill_between(t_continuous.numpy(), 
                     mean_norm - 2*std_norm,
                     mean_norm + 2*std_norm, 
                     color='red', alpha=0.2, label='Uncertainty (95% CI)')
    ax.plot(t_continuous.numpy(), mean_norm, color='red', linewidth=2, label='Mean Trajectory')

    # 生データも同じ係数でZ-score化して散布図でプロット
    train_norm = (x_train[:, gene_idx].numpy() - marker_mean_val) / marker_std_val
    ax.scatter(t_train.numpy(), train_norm, color='blue', alpha=0.1, s=10, label='Train Cells')
    if test_mask_plot.any():
        test_norm = (x_test_true[test_mask_plot, gene_idx] - marker_mean_val) / marker_std_val
        ax.scatter(t_test[test_mask_plot].numpy(), test_norm, color='green', alpha=0.1, s=10, label='Test Cells')

    ax.set_title(f'Predicted Trajectory & Uncertainty: {gene_name} (Z-score Normalized)')
    ax.set_xlabel('Age (Numerical)')
    ax.set_ylabel('Normalized Expression Level')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.6)
    
    filename_norm = f'trajectory_norm_dot_{gene_name}.png'
    plt.savefig(filename_norm, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved plots: {filename_raw} & {filename_norm}")

# ピアソン相関を用いて、指定した可塑性マーカー（BDNF等）と軌道が似ている上位遺伝子を抽出し、
# 「正規化なし (Raw Scale)」と「Zスコア正規化あり」の両方で不確実性のチューブを含めてプロットします。

# %%
target_markers = list(("BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"))
available_markers = list()
for g in target_markers:
    if g in adata_train.var_names:
        available_markers.append(g)

if len(available_markers) > int(0):
    print("\n=== 重要遺伝子と類似した軌道を持つ遺伝子の探索 ===")
    
    for marker in available_markers:
        marker_idx = adata_train.var_names.get_loc(marker)
        marker_traj = mean_pred_x[:, marker_idx]
        marker_std = std_pred_x[:, marker_idx]
        
        # 全遺伝子とのピアソン相関係数を計算
        correlations = list()
        for i in range(num_genes):
            if i == marker_idx:
                correlations.append(-1.0) 
                continue
            
            traj_i = mean_pred_x[:, i]
            if np.std(traj_i) > 1e-6 and np.std(marker_traj) > 1e-6:
                corr, _ = pearsonr(marker_traj, traj_i)
            else:
                corr = 0.0
            correlations.append(corr)
            
        correlations = np.array(correlations)
        
        top_k = int(3)
        top_indices = np.argsort(correlations)[-top_k:][::-1]
        
        print(f"\n[{marker}] と軌道が似ている上位{top_k}遺伝子:")
        for rank, idx in enumerate(top_indices):
            print(f"  {rank+1}. {adata_train.var_names[idx]} (Pearson r = {correlations[idx]:.4f})")
            
        colors = list(('blue', 'green', 'orange'))
        
        # ---------------------------------------------------------
        # 1. 正規化なし (Raw Scale) のプロット
        # 発現量の絶対値そのままのスケール。スケールが違うと波形の比較が困難になる場合があります。
        # ---------------------------------------------------------
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Target遺伝子の平均軌道と95%信頼区間
        ax.fill_between(t_continuous.numpy(), 
                        marker_traj - 2*marker_std,
                        marker_traj + 2*marker_std,
                        color='black', alpha=0.1)
        ax.plot(t_continuous.numpy(), marker_traj, color='black', linewidth=3, label=f'{marker} (Target)')
        
        # 類似遺伝子の平均軌道と95%信頼区間
        for i, idx in enumerate(top_indices):
            similar_gene = adata_train.var_names[idx]
            sim_traj = mean_pred_x[:, idx]
            sim_std = std_pred_x[:, idx]
            
            ax.fill_between(t_continuous.numpy(),
                            sim_traj - 2*sim_std,
                            sim_traj + 2*sim_std,
                            color=colors[i], alpha=0.1)
            ax.plot(t_continuous.numpy(), sim_traj, color=colors[i], linestyle='--', 
                     label=f'{similar_gene} (r={correlations[idx]:.2f})')
            ax.set_ybound(0, 10)

        ax.set_title(f'Trajectories Similar to {marker} (Raw Scale)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Expression Level')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, linestyle='--', alpha=0.6)
        
        filename_raw = f'similar_to_{marker}_raw.png'
        plt.savefig(filename_raw, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved raw plot: {filename_raw}")

        # ---------------------------------------------------------
        # 2. 正規化あり (Z-score normalized) のプロット
        # 各遺伝子の平均を0、分散を1に変換。ダイナミクス(変化の形)だけを同スケールで比較できます。
        # ---------------------------------------------------------
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Z-score用の定数計算
        marker_mean_val = np.mean(marker_traj)
        marker_std_val = np.std(marker_traj) + 1e-8
        
        marker_traj_norm = (marker_traj - marker_mean_val) / marker_std_val
        marker_std_norm = marker_std / marker_std_val # 不確実性の幅も同じ係数でスケーリング
        
        # Target遺伝子のZ-score軌道と95%信頼区間
        ax.fill_between(t_continuous.numpy(), 
                        marker_traj_norm - 2*marker_std_norm,
                        marker_traj_norm + 2*marker_std_norm,
                        color='black', alpha=0.1)
        ax.plot(t_continuous.numpy(), marker_traj_norm, color='black', linewidth=3, label=f'{marker} (Target)')
        
        # 類似遺伝子のZ-score軌道と95%信頼区間
        for i, idx in enumerate(top_indices):
            similar_gene = adata_train.var_names[idx]
            sim_traj = mean_pred_x[:, idx]
            sim_std = std_pred_x[:, idx]
            
            sim_mean_val = np.mean(sim_traj)
            sim_std_val = np.std(sim_traj) + 1e-8
            
            sim_traj_norm = (sim_traj - sim_mean_val) / sim_std_val
            sim_std_norm = sim_std / sim_std_val
            
            ax.fill_between(t_continuous.numpy(),
                            sim_traj_norm - 2*sim_std_norm,
                            sim_traj_norm + 2*sim_std_norm,
                            color=colors[i], alpha=0.1)
            ax.plot(t_continuous.numpy(), sim_traj_norm, color=colors[i], linestyle='--', 
                     label=f'{similar_gene} (r={correlations[idx]:.2f})')
            ax.set_ybound(-5, 5)

        ax.set_title(f'Trajectories Similar to {marker} (Z-score normalized)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Normalized Expression Level')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, linestyle='--', alpha=0.6)
        
        filename_norm = f'similar_to_{marker}_norm.png'
        plt.savefig(filename_norm, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved normalized plot: {filename_norm}")

# %% [markdown]
# ### 6. 教師なし軌道クラスタリング (UMAP + KMeans) によるマーカー探索
# 予測されたすべての遺伝子の軌道形状(ダイナミクス)をクラスタリングし、
# 事前知識(BDNF等のターゲット遺伝子)がどの集団に属しているかを可視化します。

# %%
print("\n=== 遺伝子軌道の教師なしクラスタリングとマーカー探索 ===")

# 1. 遺伝子軌道のZスコア正規化 (各遺伝子ごとに平均0, 分散1)
# time_steps を特徴量とみなすため転置: [num_genes, time_steps]
gene_trajectories = mean_pred_x.T
scaler = StandardScaler()
gene_trajectories_norm = scaler.fit_transform(gene_trajectories.T).T 

# 2. KMeansクラスタリング
n_clusters = int(8)
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
cluster_labels = kmeans.fit_predict(gene_trajectories_norm)

# 3. UMAPによる次元圧縮と可視化
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
umap_embedding = reducer.fit_transform(gene_trajectories_norm)

fig, ax = plt.subplots(figsize=(10, 8))
scatter = ax.scatter(umap_embedding[:, int(0)], umap_embedding[:, int(1)], 
                     c=cluster_labels, cmap='tab10', s=15, alpha=0.5)

# ターゲット遺伝子の探索とアノテーション
target_markers = list(("BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"))
found_targets = list()

for g in target_markers:
    if g in adata_train.var_names:
        found_targets.append(g)
        
if len(found_targets) == int(0):
    for i in range(3):
        found_targets.append(adata_train.var_names[i])

# UMAP上にターゲットを赤色で強調プロット
for g in found_targets:
    idx = adata_train.var_names.get_loc(g)
    c_label = cluster_labels[idx]
    ax.scatter(umap_embedding[idx, int(0)], umap_embedding[idx, int(1)], 
               color='red', s=100, edgecolors='black', zorder=5)
    ax.annotate(f"{g} (C{c_label})", 
                (umap_embedding[idx, int(0)], umap_embedding[idx, int(1)]), 
                xytext=(5, 5), textcoords='offset points', fontsize=12, fontweight='bold')

ax.set_title("UMAP of Gene Trajectories (Clustered by Dynamics)")
ax.set_xlabel("UMAP 1")
ax.set_ylabel("UMAP 2")
plt.colorbar(scatter, ax=ax, label="Cluster Label")
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('umap_gene_clusters.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved UMAP plot: umap_gene_clusters.png")

# 4. ターゲット遺伝子が属するクラスタの軌道推移を一括プロット
for g in found_targets:
    idx = adata_train.var_names.get_loc(g)
    c_label = cluster_labels[idx]
    
    cluster_genes_idx = np.where(cluster_labels == c_label)[int(0)]
    print(f"[{g}] はクラスタ {c_label} に属しています (クラスタ内遺伝子数: {len(cluster_genes_idx)})")
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # 背景として同じクラスタの全遺伝子をグレーで描画
    for c_idx in cluster_genes_idx:
        if c_idx!= idx:
            ax.plot(t_continuous.numpy(), gene_trajectories_norm[c_idx], color='gray', alpha=0.05, linewidth=1)
    
    # ターゲット遺伝子を赤色で強調
    ax.plot(t_continuous.numpy(), gene_trajectories_norm[idx], color='red', linewidth=3, label=f'{g} (Target)')
    
    ax.set_title(f'Cluster {c_label} Trajectories (Target: {g})')
    ax.set_xlabel('Age (Numerical)')
    ax.set_ylabel('Z-scored Expression Level')
    
    # 凡例用にグレーのダミーを追加
    ax.plot(list(), list(), color='gray', alpha=0.5, linewidth=1, label=f'Other Cluster {c_label} Genes')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.6)
    
    filename_cluster = f'cluster_{c_label}_traj_{g}.png'
    plt.savefig(filename_cluster, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved cluster plot: {filename_cluster}")

# %% [markdown]
# ### 7. デコードされた軌道への SINDy による支配方程式の抽出

# %%
poly_library = ps.PolynomialLibrary(degree=2, include_interaction=False)
optimizer_sindy = ps.STLSQ(threshold=0.01, alpha=0.05)

# 上位3つの遺伝子をターゲットにする
target_genes_idx = np.arange(min(3, num_genes)) 
model_sindy = ps.SINDy(optimizer=optimizer_sindy, feature_library=poly_library)

z0_mean = z0.mean(dim=0, keepdim=True)
with torch.no_grad():
    pred_z_mean = odeint(bayes_node, z0_mean, t_tensor, method='rk4').squeeze(int(1))
    pred_x_mean_np = model_hybrid.decode(pred_z_mean).numpy()[:, target_genes_idx]

model_sindy.fit(pred_x_mean_np, t=t_tensor.numpy())
print("\nSINDy - 抽出された可塑性マーカー候補の支配方程式:")
model_sindy.print()
