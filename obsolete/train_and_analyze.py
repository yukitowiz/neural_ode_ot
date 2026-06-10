import torch
import torch.nn as nn
import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from torchdiffeq import odeint

# ==========================================
# 1. モデル定義 (AgingNODE)
# ==========================================
class ODEFunc(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super(ODEFunc, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, t, z):
        batch_size = z.shape
        t_vec = torch.ones(batch_size[0], 1).to(z.device) * t
        zt = torch.cat([z, t_vec], dim=1)
        return self.net(zt)

class AgingNODE(nn.Module):
    def __init__(self, input_dim, latent_dim=10):
        super(AgingNODE, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        # ODE Dynamics
        self.ode_func = ODEFunc(latent_dim)
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def forward(self, x, t_span):
        # Encode
        z0 = self.encoder(x)
        # Integrate (t_start -> t_end)
        z_t = odeint(self.ode_func, z0, t_span, method='rk4', rtol=1e-3, atol=1e-3)
        # Decode (Time, Batch, Latent) -> (Time, Batch, Genes)
        z_t = z_t.permute(1, 0, 2)
        x_recon = self.decoder(z_t)
        return x_recon

def mmd_loss(x, y):
    """Maximum Mean Discrepancy Loss (Gaussian Kernel)"""
    def gaussian_kernel(a, b):
        dim = a.shape[1]
        dist = torch.cdist(a, b, p=2).pow(2)
        return torch.exp(-dist / dim)
    xx = gaussian_kernel(x, x).mean()
    yy = gaussian_kernel(y, y).mean()
    xy = gaussian_kernel(x, y).mean()
    return xx + yy - 2 * xy

# ==========================================
# 2. メイン実行パイプライン
# ==========================================
def main():
    enable_plot = True

    # --- データ読み込み ---
    print("Loading data...")
    adata = sc.read_h5ad("brain_aging_integrated.h5ad")

    # --- 【修正】前処理とバッチ補正 ---
    print("Preprocessing: Batch Correction (ComBat) & Scaling...")
    
    # 1. スパース行列なら密行列に変換 (ComBatのため)
    if hasattr(adata.X, "toarray"):
        adata.X = adata.X.toarray()

    # 2. バッチ補正 (BrainSpanとGTExの技術差を埋める)
    # key='dataset' は prepare_data.py で作成したラベル列
    # 注意: ComBatはデータセット内の分散を調整し、平均を揃えます
    try:
        sc.pp.combat(adata, key='dataset', covariates=['age_numerical'])
        print("ComBat batch correction applied.")
    except Exception as e:
        print(f"Warning: ComBat failed ({e}). Proceeding without it, but results may be poor.")

    if enable_plot:
        # PCAとUMAPの計算
        sc.tl.pca(adata, svd_solver='arpack')
        sc.pp.neighbors(adata, n_neighbors=10, n_pcs=40)
        sc.tl.umap(adata)

        # 可視化：データセットごとの分布と、年齢（BrainSpanのみ）の分布を確認
        sc.pl.umap(adata, color=["dataset", "age_numerical"], save="_integration_check_combat.png")

    # 3. スケーリング (Z-score化)
    # Neural ODEの学習を安定させるため、平均0, 分散1に揃えます
    # max_value=10 で外れ値をクリップします
    sc.pp.scale(adata, max_value=10)
    print("Data scaled (Z-score).")

    if enable_plot:
        # PCAとUMAPの計算
        sc.tl.pca(adata, svd_solver='arpack')
        sc.pp.neighbors(adata, n_neighbors=10, n_pcs=40)
        sc.tl.umap(adata)

        # 可視化：データセットごとの分布と、年齢（BrainSpanのみ）の分布を確認
        sc.pl.umap(adata, color=["dataset", "age_numerical"], save="_integration_check_combat_zscore.png")

    # --- 解析対象遺伝子の設定 ---
    target_genes = ["BDNF", "CAMK2A", "DCX", "GFAP", "AIF1"]
    valid_genes = [g for g in target_genes if g in adata.var_names]
    target_indices = [adata.var_names.get_loc(g) for g in valid_genes]
    print(f"Target genes found: {valid_genes}")

    # --- Tensor変換 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    X = torch.tensor(adata.X, dtype=torch.float32).to(device)
    ages = torch.tensor(adata.obs["age_numerical"].values, dtype=torch.float32).to(device)

    # 年齢順にソート (バッチ作成のため)
    sorted_indices = torch.argsort(ages)
    X = X[sorted_indices]
    ages = ages[sorted_indices]

    # --- モデル初期化 ---
    model = AgingNODE(input_dim=X.shape[1], latent_dim=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    epochs = 2000 # ComBat後は収束が早いので回数は減らしてOK

    # --- 学習ループ ---
    print(f"Starting training for {epochs} epochs...")
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # バッチサンプリング (年齢の離れたペアを作る)
        batch_size = 256
        idx = torch.randperm(len(X))[:batch_size]
        batch_X = X[idx]
        batch_t = ages[idx]

        t_start = batch_t.min()
        t_end = batch_t.max()
        
        # 年齢差が小さすぎるペアは学習効果が薄いのでスキップ
        if t_end - t_start < 5.0:
            continue
            
        # Start群(若い方) と Target群(老いた方) を抽出
        mask_start = (batch_t - t_start).abs() < 5.0
        mask_end = (batch_t - t_end).abs() < 5.0
        
        if mask_start.sum() < 5 or mask_end.sum() < 5:
            continue

        X_start = batch_X[mask_start]
        X_target = batch_X[mask_end]

        # Neural ODEで予測 (Start -> End)
        t_span = torch.stack([t_start, t_end])
        pred_seq = model(X_start, t_span)
        
        # pred_seq: -> pred_seq[:, 1, :] が t_end の予測
        X_pred_end = pred_seq[:, 1, :]
        X_recon_start = pred_seq[:, 0, :]

        # Loss: MMD(予測分布 vs 実分布) + MSE(自己復元)
        loss_mmd_val = mmd_loss(X_pred_end, X_target)
        loss_recon_val = torch.nn.functional.mse_loss(X_recon_start, X_start)
        velocity = pred_seq[1:] - pred_seq[:-1]
        kinetic_loss = torch.mean(velocity ** 2)
        loss = loss_mmd_val + 0.1 * loss_recon_val + 0.1 * kinetic_loss
        
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

    # --- 結果の可視化 ---
    print("Generating plots...")
    model.eval()
    
    # 0歳〜80歳の軌跡をシミュレーション
    with torch.no_grad():
        # 20歳付近の平均細胞を「種」として使う
        seed_mask = (ages - 20.0).abs() < 2.0
        if seed_mask.sum() > 0:
            x_seed = X[seed_mask].mean(dim=0, keepdim=True)
        else:
            x_seed = X.mean(dim=0, keepdim=True) # なければ全平均
            
        t_eval = torch.linspace(0, 80, 100).to(device)
        trajectory = model(x_seed, t_eval) # (1, 100, Genes)
        trajectory = trajectory.squeeze(0).cpu().numpy()
        t_eval_np = t_eval.cpu().numpy()

    # プロット作成
    plt.figure(figsize=(12, 8))
    
    for i, gene_idx in enumerate(target_indices):
        gene_name = valid_genes[i]
        
        # 予測軌跡 (線)
        expr_traj = trajectory[:, gene_idx]
        plt.plot(t_eval_np, expr_traj, label=f"{gene_name}", linewidth=2.5)
        
        # 実データ (点) - 重いのでサンプリングして表示
        real_expr = X[:, gene_idx].cpu().numpy()
        real_age = ages.cpu().numpy()
        # 500点だけプロット
        sample_idx = np.random.choice(len(real_expr), min(len(real_expr), 500), replace=False)
        plt.scatter(real_age[sample_idx], real_expr[sample_idx], alpha=0.15, s=15)

    plt.xlabel("Age (Years)")
    plt.ylabel("Corrected Expression (Z-score)")
    plt.title("Neural ODE Aging Trajectory (Batch Corrected)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig("aging_trajectory_corrected_kinetic.png")
    print("Done! Plot saved to 'aging_trajectory_corrected_kinetic.png'")

if __name__ == "__main__":
    main()
