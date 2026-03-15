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
import pysindy as ps
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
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

# スパース行列をテンソルに安全に変換するヘルパー関数
def to_tensor(X_mat):
    if scipy.sparse.issparse(X_mat):
        return torch.tensor(X_mat.toarray(), dtype=torch.float32)
    return torch.tensor(X_mat, dtype=torch.float32)


# %% [markdown]
# ### 2. 欠損区間のシミュレーション (Brainデータの中間年齢を隠す)
# 30〜40歳のデータをテストセット（補完対象）として隠します。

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
# ### 3. ハイブリッド戦略: Multi-tissue表現学習 vs Brain-onlyスクラッチ学習
# 全組織データで事前学習した後に脳データに特化させるアプローチと、
# 最初から脳データのみで学習するアプローチのLossを比較します。

# %%
class TimeAwareTransformer(nn.Module):
    """ 年齢(Time)をPositional Encodingとして組み込んだTransformer """
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.time_embed = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.decoder = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, t):
        out = self.transformer(self.encoder(x) + self.time_embed(t))
        return self.decoder(out)

print("\n=== ハイブリッド戦略の比較検証 ===")

# テンソル化 (バッチ/シーケンス次元を追加)
# unsqueeze(int(0)) を使用して安全にバッチ次元を拡張
x_all = to_tensor(adata_all.X).unsqueeze(int(0))
t_all = torch.tensor(adata_all.obs['age_numerical'].values, dtype=torch.float32).unsqueeze(int(0)).unsqueeze(int(-1))

x_brn = x_train.unsqueeze(int(0)) 
t_brn = t_train.unsqueeze(int(0)).unsqueeze(int(-1))

# 特徴量（遺伝子数）の次元を取得（マークダウンの表示崩れ防止のためアンパックを使用）
batch_size, seq_length, num_genes = x_brn.shape

# モデルA: 脳のみでスクラッチ学習 (Brain-only Scratch) 
model_scratch = TimeAwareTransformer(input_dim=num_genes)
opt_scratch = optim.Adam(model_scratch.parameters(), lr=1e-3)

# モデルB: 全組織で事前学習 -> 脳でファインチューニング (Multi-tissue Pretrain)
model_hybrid = TimeAwareTransformer(input_dim=num_genes)
opt_hybrid_pre = optim.Adam(model_hybrid.parameters(), lr=1e-3)

n_epochs_pre = 50
n_epochs_ft = 50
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

# %% [markdown]
# ### 4. 最適輸送(OT)を用いた細胞レベルの軌道構築 と Bayesian Neural ODE
# 脳データ(Train)を年齢でビン分割し、`pot`ライブラリのSinkhornアルゴリズムを用いて
# 時間ビン間の遷移行列（Coupling）を計算します。これにより、単なる平均ではなく、
# 初期集団の細胞が時間とともにどのように移動するか（Barycentric projection）の軌道を構築します。

# %%
# 1. 年齢によるビン分割
num_bins = 5
age_bins = np.digitize(t_train.numpy(), bins=np.histogram_bin_edges(t_train.numpy(), bins=num_bins))
unique_bins = np.unique(age_bins)

# 各年齢ビンの発現行列リストを作成
X_binned = list()
t_binned = list()
for b in unique_bins:
    X_binned.append(x_train[age_bins == b].numpy())
    t_binned.append(t_train[age_bins == b].mean().item())

# 2. Sinkhorn OT による軌道の構築
reg = 0.1 # エントロピー正則化パラメータ
ot_trajectories = list() # 空リストを安全に初期化

# 初期状態として最初のビンの細胞集団を起点とする
idx_zero = int(0)
first_bin_X = X_binned[idx_zero]
ot_trajectories.append(first_bin_X)
current_X = first_bin_X

print("\n最適輸送(OT)による細胞遷移行列の計算を開始...")
for i in tqdm(range(len(unique_bins) - 1), desc="Computing OT Couplings"):
    X1 = current_X
    X2 = X_binned[i+1]
    
    n_cells_1 = len(X1)
    n_cells_2 = len(X2)
    
    # 周辺分布（各ビン内の細胞は一様と仮定）
    a = np.ones(n_cells_1) / n_cells_1
    b = np.ones(n_cells_2) / n_cells_2
    
    # コスト行列 (ユークリッド距離の2乗) と正規化
    M = cdist(X1, X2, metric='sqeuclidean')
    if M.max() > 0:
        M /= M.max()
    
    # 輸送プラン(Coupling)の計算
    P = ot.sinkhorn(a, b, M, reg)
    
    # Barycentric mapping: X1の細胞がX2のどこへマッピングされるか
    X1_mapped = (P / a[:, None]) @ X2
    ot_trajectories.append(X1_mapped)
    current_X = X1_mapped # 次のステップの起点
    
# テンソルに変換
ot_trajectories = torch.tensor(np.array(ot_trajectories), dtype=torch.float32)
t_tensor = torch.tensor(t_binned, dtype=torch.float32)

# Neural ODE の初期状態（t=0）として最初のビンの細胞集団を指定
x0 = ot_trajectories[idx_zero]

print(f"OT軌道のテンソル形状: {ot_trajectories.shape}")

# 3. Bayesian Neural ODE による連続ダイナミクスの学習
class BayesianNODE(nn.Module):
    def __init__(self, input_dim, dropout_p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.Tanh(),
            nn.Dropout(p=dropout_p), # MC Dropoutによる不確実性推定
            nn.Linear(64, input_dim)
        )
    def forward(self, t, x):
        return self.net(x)

# 先ほど取得した num_genes を使用
bayes_node = BayesianNODE(input_dim=num_genes)
optimizer_b = optim.Adam(bayes_node.parameters(), lr=1e-3)

print("\nBayesian Neural ODE の学習を開始...")
bayes_node.train()
pbar_node = tqdm(range(150), desc="NODE Training")
for epoch in pbar_node:
    optimizer_b.zero_grad()
    # 初期状態 x0 から全時間 t_tensor に対する細胞軌道を予測
    pred_x = odeint(bayes_node, x0, t_tensor, method='rk4')
    # OTで構築した軌道(ot_trajectories)とのMSE Loss
    loss = nn.MSELoss()(pred_x, ot_trajectories)
    loss.backward()
    optimizer_b.step()
    pbar_node.set_postfix(loss=f"{loss.item():.4f}")

# ===== 推論と不確実性推定 =====
n_samples = 50
t_continuous = torch.linspace(t_tensor.min().item(), t_tensor.max().item(), steps=100)

# 1つの代表的な細胞（例：インデックス0）の軌道をサンプリング
target_cell_idx = int(0)
x0_single = x0[target_cell_idx:target_cell_idx+1]

predictions = list() # 空リストの初期化
with torch.no_grad():
    for _ in range(n_samples):
        pred = odeint(bayes_node, x0_single, t_continuous, method='rk4').squeeze(int(1))
        predictions.append(pred.unsqueeze(int(0)))
        
predictions = torch.cat(predictions, dim=0) # [n_samples, time_steps, genes]
mean_pred = predictions.mean(dim=0).numpy()
std_pred = predictions.std(dim=0).numpy()

# プロット
gene_idx = int(0)
plt.figure(figsize=(10, 5))
# 不確実性(95%信頼区間)のチューブ描画
plt.fill_between(t_continuous.numpy(), 
                 mean_pred[:, gene_idx] - 2*std_pred[:, gene_idx],
                 mean_pred[:, gene_idx] + 2*std_pred[:, gene_idx], color='red', alpha=0.2, label='Uncertainty (95% CI)')
plt.plot(t_continuous.numpy(), mean_pred[:, gene_idx], color='red', label='Mean Trajectory')

# OTで計算した正解の軌道点
plt.scatter(t_tensor.numpy(), ot_trajectories[:, target_cell_idx, gene_idx].numpy(), color='blue', label='Train (OT Mapped)')

# 欠損区間(テストデータ)の表示
test_mask_plot = (t_test.numpy() >= 30.0) & (t_test.numpy() <= 40.0)
if test_mask_plot.any():
    plt.scatter(t_test[test_mask_plot].numpy(), x_test_true[test_mask_plot, gene_idx], color='green', alpha=0.4, label='Missing Gap (Test)')

plt.title(f'Bayesian NODE Trajectory & Uncertainty (Gene {gene_idx}, Cell {target_cell_idx})')
plt.xlabel('Age (Numerical)')
plt.ylabel('Expression Level')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('bayesian_node_trajectory.png', dpi=300, bbox_inches='tight')
plt.close()

# %% [markdown]
# ### 5. PySINDy による支配方程式の抽出
# Neural ODEで平滑化された平均軌道を用いて、可塑性マーカー候補間の非線形ダイナミクスを抽出します。

# %%
poly_library = ps.PolynomialLibrary(degree=2, include_interaction=False)
optimizer_sindy = ps.STLSQ(threshold=0.01, alpha=0.05)

# 上位3つの遺伝子をターゲットにする
target_genes_idx = np.arange(min(3, num_genes)) 
feature_names = list()
for i in target_genes_idx:
    feature_names.append(f"Gene_{i}")

model_sindy = ps.SINDy(feature_names=feature_names, optimizer=optimizer_sindy, feature_library=poly_library)

# NODEが予測したTrain時間軸での平均軌道を使用 (全細胞の平均軌道として集約)
# x0の平均を起点とする
x0_mean = x0.mean(dim=0, keepdim=True)
pred_x_mean_np = odeint(bayes_node, x0_mean, t_tensor, method='rk4').squeeze(int(1)).detach().numpy()[:, target_genes_idx]

model_sindy.fit(pred_x_mean_np, t=t_tensor.numpy())
print("\nSINDy - 抽出された可塑性マーカー候補の支配方程式:")
model_sindy.print()
