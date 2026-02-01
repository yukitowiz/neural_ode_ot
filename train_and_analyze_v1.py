import torch
import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from aging_ode import AgingNODE, mmd_loss

# --- 1. データ読み込みとセットアップ ---
adata = sc.read_h5ad("brain_aging_integrated.h5ad")

# 解析対象の遺伝子（可塑性・老化マーカー）が含まれているか確認
target_genes = ["BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"]
target_indices = [adata.var_names.get_loc(g) for g in target_genes if g in adata.var_names]

# データをPyTorchのTensorに変換 (GPUがあれば使う)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X = torch.tensor(adata.X, dtype=torch.float32).to(device)
ages = torch.tensor(adata.obs["age_numerical"].values, dtype=torch.float32).to(device)

# 年齢でソートしておく（バッチ作成のため）
sorted_indices = torch.argsort(ages)
X = X[sorted_indices]
ages = ages[sorted_indices]

# --- 2. 学習設定 ---
model = AgingNODE(input_dim=X.shape[1], latent_dim=10).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
epochs = 10000 # フィージビリティ確認用なので短め

# --- 3. 学習ループ ---
print("Training Neural ODE...")
loss_history = []

for epoch in range(epochs):
    optimizer.zero_grad()
    
    # 【重要】サンプリング戦略: "Start"の年齢と"Target"の年齢のペアを作る
    # 例: 20歳のデータ(src)から出発して、50歳(tgt)の状態を予測させる
    
    # ランダムにバッチを取得
    idx = torch.randperm(len(X))[:256] 
    batch_X = X[idx]
    batch_t = ages[idx]
    
    # データを時間順に2つのグループに分ける（t_start群 -> t_end群）
    # 簡易的にバッチ内の最小年齢と最大年齢を使用
    t_start = batch_t.min()
    t_end = batch_t.max()
    
    if t_end - t_start < 5.0: # 年齢差が小さすぎる場合はスキップ
        continue
        
    # t_startに近いサンプル(src)と、t_endに近いサンプル(target)を抽出
    mask_start = (batch_t - t_start).abs() < 5.0
    mask_end = (batch_t - t_end).abs() < 5.0
    
    if mask_start.sum() < 5 or mask_end.sum() < 5:
        continue
        
    X_start = batch_X[mask_start]
    X_target_real = batch_X[mask_end] # これが「正解」の分布
    
    # Neural ODEで t_start -> t_end へ予測
    # t_span = [t_start, t_end]
    t_span = torch.stack([t_start, t_end])
    
    # modelは (x_recon, z_t) を返す。x_reconの2番目([:, 1, :])がt_endの予測
    x_pred_trajectory, _ = model(X_start, t_span)
    X_target_pred = x_pred_trajectory[:, 1, :] 
    
    # 損失計算: 予測分布と実分布のMMD距離 + 自己再構成誤差
    loss_mmd = mmd_loss(X_target_pred, X_target_real)
    loss_recon = torch.nn.functional.mse_loss(x_pred_trajectory[:, 0, :], X_start) # t_startでの復元誤差
    
    total_loss = loss_mmd + 0.1 * loss_recon
    
    total_loss.backward()
    optimizer.step()
    
    loss_history.append(total_loss.item())
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {total_loss.item():.4f}")

# --- 4. 結果の可視化: 仮想的な老化軌跡のシミュレーション ---
print("Simulating trajectory...")

# 例えば「20歳」の平均的な細胞を1つ作り、それを「80歳」まで飛ばしてみる
with torch.no_grad():
    # 20歳付近のデータを抽出
    mask_20 = (ages - 20.0).abs() < 2.0
    x_20 = X[mask_20].mean(dim=0, keepdim=True) # 20歳の平均プロファイル
    
    # 0歳から80歳までの軌跡を計算
    t_span_eval = torch.linspace(0, 80, 100).to(device)
    trajectory, _ = model(x_20, t_span_eval) # shape: (1, 100, n_genes)
    trajectory = trajectory.cpu().numpy()

# プロット
plt.figure(figsize=(10, 6))
t_eval = t_span_eval.cpu().numpy()

# 関心のある遺伝子のインデックスを取得してプロット
for gene_name in target_genes:
    if gene_name in adata.var_names:
        idx = adata.var_names.get_loc(gene_name)
        # 正規化されているので、トレンドを見やすくするためにスケーリングしても良い
        expr = trajectory[:, :, idx].ravel()
        plt.plot(t_eval, expr, label=f"{gene_name} (Predicted)", linewidth=2)
        
        # 実データも散布図として重ねる（重いのでサンプリング）
        real_expr = X[:, idx].cpu().numpy()
        real_age = ages.cpu().numpy()
        plt.scatter(real_age, real_expr, alpha=0.1, s=10, label=None)

plt.xlabel("Age (Years)")
plt.ylabel("Expression Level (Normalized)")
plt.title("In Silico Aging Trajectory: Neural Plasticity Markers")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(f"aging_trajectory_simulation_epoch{epoch}.png")
print(f"Analysis complete. Check 'aging_trajectory_simulation_epoch{epoch}.png'")
