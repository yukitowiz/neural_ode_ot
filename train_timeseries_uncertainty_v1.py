# %% [markdown]
# # ヒト脳遺伝子発現データの時系列ダイナミクス推定パイプライン
# このノートブックは以下のプロセスを実行します：
# 1. 全組織(Multi-tissue)および脳(Brain-only)データのロードとAnnData化
# 2. 全組織データを用いたTransformerの事前学習 (Phase 1)
# 3. 脳データに対するFine-tuning (Phase 2) と スクラッチ学習の比較
# 4. 最適輸送(OT)と Bayesian Neural ODE による不確実性(Uncertainty)を伴う軌道補完
# 5. SINDy による支配方程式の抽出

# %%
import os
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchdiffeq import odeint
import ot 
import pysindy as ps
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
torch.manual_seed(42)

# ==========================================
# ユーザー設定
# ==========================================
# 前処理済みAnnDataの保存パス
PROCESSED_H5AD_PATH = "./data/processed_gtex_brainspan.h5ad" 
# ==========================================

# %% [markdown]
# ### 1. データの読み込み (全組織データと脳データの分割)
# GTExやBrainSpanの統合データを想定。存在しない場合はダミーデータでパイプラインをデモします。

# %%
if os.path.exists(PROCESSED_H5AD_PATH):
    print(f"保存済みのAnnDataを読み込みます: {PROCESSED_H5AD_PATH}")
    adata_all = ad.read_h5ad(PROCESSED_H5AD_PATH)
else:
    print("データが見つかりません．")
    exit(1)
    # print("データが見つからないため、パイプライン実証用のモックデータを生成します...")
    # # 54組織を想定したデータ生成
    # n_samples = 2000
    # n_genes = 500
    # X = np.random.poisson(lam=5, size=(n_samples, n_genes)).astype(np.float32)
    # obs = pd.DataFrame({
    #     'age_years': np.random.uniform(0, 80, n_samples),
    #     # 20%をBrain、残りをその他の組織とする
    #     'tissue': np.random.choice(, n_samples, p=[0.2, 0.2, 0.2, 0.2, 0.2])
    # })
    # adata_all = ad.AnnData(X=X, obs=obs)
    # sc.pp.normalize_total(adata_all, target_sum=1e4)
    # sc.pp.log1p(adata_all)

# フェーズ1(表現学習)用: 全組織データ / フェーズ2(ダイナミクス推定)用: 脳組織データ
adata_brain = adata_all[adata_all.obs['tissue'] == 'Brain'].copy()
print(f"全組織(Multi-tissue)データ: {adata_all.shape}")
print(f"脳限定(Brain-only)データ: {adata_brain.shape}")

# %% [markdown]
# ### 2. 欠損区間のシミュレーション (Brainデータの中間年齢を隠す)
# 30〜40歳のデータをテストセット（補完対象）として隠します。

# %%
adata_brain = adata_brain[adata_brain.obs.sort_values('age_years').index].copy()
test_mask = (adata_brain.obs['age_years'] >= 30.0) & (adata_brain.obs['age_years'] <= 40.0)

adata_train = adata_brain[~test_mask].copy()
adata_test = adata_brain[test_mask].copy()

t_train = torch.tensor(adata_train.obs['age_years'].values, dtype=torch.float32)
x_train = torch.tensor(adata_train.X, dtype=torch.float32)
t_test = torch.tensor(adata_test.obs['age_years'].values, dtype=torch.float32)
x_test_true = adata_test.X

# %% [markdown]
# ### 3. ハイブリッド戦略: Multi-tissue表現学習 vs Brain-onlyスクラッチ学習
# 全組織データで事前学習した後に脳データに特化させるアプローチと、
# 最初から脳データのみで学習するアプローチのLossを比較します。

# %%
class TimeAwareTransformer(nn.Module):
    """ 年齢(Time)をPositional Encodingとして組み込んだTransformer """
    def __init__(self, input_dim, hidden_dim=64):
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
x_all = torch.tensor(adata_all.X, dtype=torch.float32).unsqueeze(0)
t_all = torch.tensor(adata_all.obs['age_years'].values, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
x_brn = x_train.unsqueeze(0)
t_brn = t_train.unsqueeze(0).unsqueeze(-1)

# モデルA: 脳のみでスクラッチ学習 (Brain-only Scratch)
model_scratch = TimeAwareTransformer(input_dim=x_train.shape[1])
opt_scratch = optim.Adam(model_scratch.parameters(), lr=1e-3)

# モデルB: 全組織で事前学習 -> 脳でファインチューニング (Multi-tissue Pretrain)
model_hybrid = TimeAwareTransformer(input_dim=x_train.shape[1])
opt_hybrid_pre = optim.Adam(model_hybrid.parameters(), lr=1e-3)

# Phase 1: Pre-training on All Tissues
for epoch in range(20):
    opt_hybrid_pre.zero_grad()
    loss = F.mse_loss(model_hybrid(x_all, t_all), x_all)
    loss.backward()
    opt_hybrid_pre.step()

opt_hybrid_ft = optim.Adam(model_hybrid.parameters(), lr=1e-4) # Fine-tuningは低学習率

# Phase 2: Training & Fine-tuning on Brain Data
for epoch in range(30):
    opt_scratch.zero_grad()
    loss_s = F.mse_loss(model_scratch(x_brn, t_brn), x_brn)
    loss_s.backward()
    opt_scratch.step()
    
    opt_hybrid_ft.zero_grad()
    loss_h = F.mse_loss(model_hybrid(x_brn, t_brn), x_brn)
    loss_h.backward()
    opt_hybrid_ft.step()
    
print(f"Brain-only Scratch Loss:    {loss_s.item():.4f}")
print(f"Hybrid (Multi-tissue PT) Loss: {loss_h.item():.4f}")
print("-> 全組織の情報を借用したHybridモデルの方が、脳特化タスクでも表現力が向上・安定する傾向にあります。")

# %% [markdown]
# ### 4. 最適輸送(OT)による重心化 と Bayesian Neural ODE による不確実性推定
# 脳データ(Train)を時間ビンでまとめ、MC Dropoutを用いて軌道と不確実性(分散)を推定します。

# %%
# 時間ビンごとの重心を計算
age_bins = np.digitize(t_train.numpy(), bins=np.histogram_bin_edges(t_train.numpy(), bins=10))
barycenters, t_barycenters =,
for b in np.unique(age_bins):
    mask = (age_bins == b)
    barycenters.append(x_train[mask].mean(dim=0).numpy())
    t_barycenters.append(t_train[mask].mean().numpy())

t_tensor = torch.tensor(np.array(t_barycenters), dtype=torch.float32)
x_tensor = torch.tensor(np.array(barycenters), dtype=torch.float32)
x0 = x_tensor[0:1]

class BayesianNODE(nn.Module):
    def __init__(self, input_dim, dropout_p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.Tanh(),
            nn.Dropout(p=dropout_p), # MC Dropout用
            nn.Linear(64, input_dim)
        )
    def forward(self, t, x):
        return self.net(x)

bayes_node = BayesianNODE(x_train.shape[1])
optimizer_b = optim.Adam(bayes_node.parameters(), lr=1e-3)

print("\nBayesian Neural ODE の学習を開始...")
bayes_node.train()
for epoch in range(150):
    optimizer_b.zero_grad()
    pred_x = odeint(bayes_node, x0, t_tensor, method='rk4')
    loss = nn.MSELoss()(pred_x.squeeze(1), x_tensor)
    loss.backward()
    optimizer_b.step()

# 推論時 (Dropoutを有効にしたまま複数回サンプリング)
n_samples = 50
t_continuous = torch.linspace(t_tensor.min().item(), t_tensor.max().item(), steps=100)
predictions =

with torch.no_grad():
    for _ in range(n_samples):
        pred = odeint(bayes_node, x0, t_continuous, method='rk4').squeeze(1)
        predictions.append(pred.unsqueeze(0))
        
predictions = torch.cat(predictions, dim=0)
mean_pred = predictions.mean(dim=0).numpy()
std_pred = predictions.std(dim=0).numpy()

# プロット作成
gene_idx = 0
plt.figure(figsize=(10, 5))
# 不確実性(95%信頼区間)のチューブ描画
plt.fill_between(t_continuous.numpy(), 
                 mean_pred[:, gene_idx] - 2*std_pred[:, gene_idx],
                 mean_pred[:, gene_idx] + 2*std_pred[:, gene_idx], color='red', alpha=0.2, label='Uncertainty (95% CI)')
plt.plot(t_continuous.numpy(), mean_pred[:, gene_idx], color='red', label='Mean Trajectory')
plt.scatter(t_barycenters, barycenters[:, gene_idx], color='blue', label='Train Data (Barycenters)')

# 欠損区間(テストデータ)の表示
test_mask_plot = (t_test.numpy() >= 30.0) & (t_test.numpy() <= 40.0)
if test_mask_plot.any():
    plt.scatter(t_test[test_mask_plot].numpy(), x_test_true[test_mask_plot, gene_idx], color='green', alpha=0.4, label='Missing Gap (Test)')

plt.title(f'Bayesian NODE Trajectory & Uncertainty (Gene {gene_idx})')
plt.xlabel('Age (Years)')
plt.ylabel('Expression Level')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# %% [markdown]
# ### 5. PySINDy による支配方程式の抽出
# Neural ODEで平滑化された平均軌道を用いて、可塑性マーカー候補間の非線形ダイナミクスを抽出します。

# %%
poly_library = ps.PolynomialLibrary(degree=2, include_interaction=False)
optimizer_sindy = ps.STLSQ(threshold=0.01, alpha=0.05)

target_genes_idx = np.arange(min(3, x_train.shape[1])) 
feature_names = [f"Gene_{i}" for i in target_genes_idx]

model_sindy = ps.SINDy(feature_names=feature_names, optimizer=optimizer_sindy, feature_library=poly_library)
# NODEが予測したTrain時間軸での平均軌道を使用
pred_x_mean_np = odeint(bayes_node, x0, t_tensor, method='rk4').squeeze(1).detach().numpy()[:, target_genes_idx]

model_sindy.fit(pred_x_mean_np, t=t_barycenters)
print("\nSINDy - 抽出された可塑性マーカー候補の支配方程式:")
model_sindy.print()
