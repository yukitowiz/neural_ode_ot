import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import scanpy as sc
import anndata
from torch.utils.data import Dataset, DataLoader
from torchdiffeq import odeint
from sklearn.preprocessing import StandardScaler
from geomloss import SamplesLoss # pip install geomloss
import scipy.stats as stats

# --- 1. Dataset Class ---
class TimeSeriesSingleCellDataset(Dataset):
    """
    シングルセル時系列データを管理し、検証用に特定の時間点をマスク（除外）する機能を持つデータセット。
    """
    def __init__(self, adata, time_key='days', gene_key=None, hold_out_time=None, normalize=True):
        self.adata = adata
        self.time_key = time_key
        
        # データの抽出
        if gene_key is not None:
            raw_data = adata[:, gene_key].X
        else:
            raw_data = adata.X

        # 疎行列対応
        if hasattr(raw_data, "toarray"):
            raw_data = raw_data.toarray()
            
        self.data = raw_data.astype(np.float32)
        self.times = adata.obs[time_key].values.astype(np.float32)
        
        # 前処理: 標準化
        if normalize:
            self.scaler = StandardScaler()
            self.data = self.scaler.fit_transform(self.data)
        else:
            self.scaler = None

        # マスク処理
        self.indices = np.arange(len(self.data))
        
        if hold_out_time is not None:
            if not isinstance(hold_out_time, list):
                hold_out_time = [hold_out_time]
            
            self.train_mask = ~np.isin(self.times, hold_out_time)
            self.val_mask = np.isin(self.times, hold_out_time)
            
            print(f"--- Data Split Report ---")
            print(f"Held-out time points: {hold_out_time}")
            print(f"Training samples: {sum(self.train_mask)}")
            print(f"Validation samples (Hidden): {sum(self.val_mask)}")
        else:
            self.train_mask = np.ones(len(self.data), dtype=bool)
            self.val_mask = np.zeros(len(self.data), dtype=bool)

        self.train_indices = self.indices[self.train_mask]

    def __len__(self):
        return len(self.train_indices)

    def __getitem__(self, idx):
        real_idx = self.train_indices[idx]
        return {
            'expression': torch.tensor(self.data[real_idx], dtype=torch.float32),
            'time': torch.tensor(self.times[real_idx], dtype=torch.float32),
            'index': real_idx
        }

    def get_validation_data(self):
        if sum(self.val_mask) == 0:
            return None, None
        val_expr = torch.tensor(self.data[self.val_mask], dtype=torch.float32)
        val_times = torch.tensor(self.times[self.val_mask], dtype=torch.float32)
        return val_expr, val_times

    def get_all_data(self):
        return torch.tensor(self.data, dtype=torch.float32), torch.tensor(self.times, dtype=torch.float32)

# --- 2. Neural ODE Models ---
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
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, t, x):
        # 修正箇所: バッチサイズを取得して t_vec を作成
        batch_size = x.shape[0] # x.shape は (Batch, Dim)
        t_vec = torch.ones(batch_size, 1).to(x.device) * t
        xt = torch.cat([x, t_vec], dim=1)
        return self.net(xt)

class LatentODE(nn.Module):
    def __init__(self, input_dim, latent_dim=20, hidden_dim=128):
        super(LatentODE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2) 
        )
        self.ode_func = ODEFunc(latent_dim, hidden_dim=hidden_dim)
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

    def forward(self, x, t_target):
        # 1. Encode to z_0 (Note: We assume encoder infers initial state z0 from observation x)
        mean, logvar = self.encode(x)
        z_t0 = self.reparameterize(mean, logvar)
        
        # 2. Integrate from t=t_target to other points
        # t_target must start with the time corresponding to z_t0 (usually 0.0)
        z_t_seq = odeint(self.ode_func, z_t0, t_target, method='dopri5', rtol=1e-3, atol=1e-3)
        
        # 3. Decode
        T, B, L = z_t_seq.shape
        z_flat = z_t_seq.view(T * B, L)
        x_rec_flat = self.decoder(z_flat)
        pred_x = x_rec_flat.view(T, B, -1)
        
        return pred_x, mean, logvar

# --- 3. Validation Functions ---
def validate_interpolation(model, dataset, held_out_time, device):
    print(f"\n--- Validation 1: Interpolation (t={held_out_time}) ---")
    model.eval()
    
    # t=0 (始点) のデータを取得
    all_data, all_times = dataset.get_all_data()
    start_time = all_times.min().item()
    start_indices = (all_times == start_time)
    x_start = all_data[start_indices].to(device)
    
    # 隠しておいた正解データ (t=held_out_time)
    x_val_true, t_val_true = dataset.get_validation_data()
    if x_val_true is None: return
    x_val_true = x_val_true.to(device)
    
    # 予測: t=start -> t=held_out
    t_target = torch.tensor([start_time, held_out_time]).float().to(device)
    
    with torch.no_grad():
        pred_seq, _, _ = model(x_start, t_target)
        x_val_pred = pred_seq[1] # Target time
    
    # 指標計算
    sinkhorn = SamplesLoss(loss="sinkhorn", p=2, blur=0.05)
    w_dist = sinkhorn(x_val_pred, x_val_true).item()
    
    pred_mean = x_val_pred.mean(dim=0).cpu().numpy()
    true_mean = x_val_true.mean(dim=0).cpu().numpy()
    pearson_r, _ = stats.pearsonr(pred_mean, true_mean)
    
    print(f"Wasserstein Dist: {w_dist:.4f}")
    print(f"Gene Trend Corr : {pearson_r:.4f}")

def validate_trajectory_smoothness(model, seed_data, t_start, t_end, device, steps=20):
    print(f"\n--- Validation 2: Trajectory Smoothness ---")
    model.eval()
    x_seed = seed_data[:50].to(device) if len(seed_data) > 50 else seed_data.to(device)
    t_eval = torch.linspace(t_start, t_end, steps=steps).to(device)
    
    with torch.no_grad():
        pred_seq, _, _ = model(x_seed, t_eval)
    
    # 総変動 (Total Variation)
    diffs = pred_seq[1:] - pred_seq[:-1]
    path_lengths = torch.sum(torch.norm(diffs, dim=2), dim=0).mean().item()
    print(f"Avg Path Length : {path_lengths:.4f}")

def validate_perturbation_response(model, control_data, treated_data_true, device):
    """
    検証シナリオ3: 摂動応答予測 (t=0 -> t=End)
    Control細胞をODEで時間発展させ、Treated状態(t=End)の分布と一致するか検証する。
    """
    print(f"\n--- Validation 3: Perturbation Response (Control -> Treated) ---")
    model.eval()
    
    control_data = control_data.to(device)
    treated_data_true = treated_data_true.to(device)
    
    # t=0 から t=end (ここではデータの最大時間と仮定して 2.0) へ輸送
    # 注意: 合成データは t=0, 1, 2 なので、Endは2.0に設定
    t_target = torch.tensor([0.0, 2.0]).to(device)
    
    with torch.no_grad():
        # Controlデータを始点として、t=2.0の状態を予測
        pred_treated_all, _, _ = model(control_data, t_target)
        pred_treated = pred_treated_all[1] # t=2.0 の予測値
        
    # 指標: MMD (Maximum Mean Discrepancy)
    mmd_loss = SamplesLoss(loss="energy") 
    mmd_val = mmd_loss(pred_treated, treated_data_true).item()
    
    # ベースライン: 何もしない (ControlとTreatedの距離)
    baseline_mmd = mmd_loss(control_data, treated_data_true).item()
    
    improvement = baseline_mmd - mmd_val
    
    print(f"Baseline MMD (No mapping): {baseline_mmd:.4f}")
    print(f"Model MMD (Prediction)   : {mmd_val:.4f}")
    print(f"Improvement              : {improvement:.4f}")

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def visualize_results(model, dataset, device):
    """
    学習結果を可視化する関数
    1. PCAによる軌跡の表示 (Trajectory Plot)
    2. 特定の遺伝子の時間変化 (Gene Trend Plot)
    """
    print("\nGenerating Visualizations...")
    model.eval()
    
    # --- データ取得 ---
    # 全データを取得（t=0, 1, 2 すべて含む）
    all_data, all_times = dataset.get_all_data()
    X_real = all_data.numpy()
    T_real = all_times.numpy()
    
    # --- モデルによる予測軌跡の生成 ---
    # t=0 (Control) の細胞をいくつかピックアップして始点とする
    idx_start = (T_real == 0.0)
    x_start = all_data[idx_start][:50].to(device) # 50細胞分だけ描画
    
    # t=0 から t=2.0 まで、細かいステップで予測して「線」を描く
    t_span = torch.linspace(0, 2.0, 50).to(device)
    
    with torch.no_grad():
        # output shape: (Time, Batch, Genes)
        pred_seq, _, _ = model(x_start, t_span)
        pred_seq_np = pred_seq.cpu().numpy()
        
    # --- 1. PCA Trajectory Plot (軌跡の可視化) ---
    # 実測値と予測値を合わせてPCA空間を作る（軸を統一するため）
    # 予測値の形状を (Time*Batch, Genes) に平坦化
    X_pred_flat = pred_seq_np.reshape(-1, pred_seq_np.shape[-1])
    
    # PCAをfit
    pca = PCA(n_components=2)
    pca.fit(np.vstack([X_real, X_pred_flat]))
    
    # 実測データを投影
    real_pca = pca.transform(X_real)
    
    plt.figure(figsize=(10, 6))
    
    # 実測データの散布図（時間で色分け）
    # t=1.0 は学習に使っていない（Hidden）データだが、ここに表示することで
    # 「予測軌跡が隠されたt=1.0を通っているか」を確認できる
    scatter = plt.scatter(real_pca[:, 0], real_pca[:, 1], c=T_real, cmap='viridis', alpha=0.3, label='Real Data')
    plt.colorbar(scatter, label='Time (0=Control, 2=Treated)')
    
    # 予測軌跡の描画（赤い線）
    # 各細胞について、t=0 -> t=2 の動きを線で引く
    for i in range(len(x_start)):
        # i番目の細胞の時系列 (Time, Genes)
        single_cell_trace = pred_seq_np[:, i, :]
        trace_pca = pca.transform(single_cell_trace)
        
        plt.plot(trace_pca[:, 0], trace_pca[:, 1], color='red', alpha=0.1, linewidth=1)
        # 始点を丸、終点を星でマーク
        plt.plot(trace_pca, trace_pca, 'ro', markersize=3) 
        plt.plot(trace_pca[-1, 0], trace_pca[-1, 1], 'r*', markersize=6)

    plt.title("Neural ODE Predicted Trajectories (Red Lines)\nvs Real Data Distribution (Colored Dots)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(True, alpha=0.3)
    plt.savefig("trajectory_pca.png")
    print("Saved: trajectory_pca.png")

    # --- 2. Gene Trend Plot (遺伝子発現トレンド) ---
    # 特定の遺伝子（例: Gene 0）の動きを見る
    gene_idx = 0
    
    plt.figure(figsize=(8, 5))
    
    # 実測値の箱ひげ図 (各タイムポイントごと)
    unique_times = np.unique(T_real)
    # リスト内包表記の修正
    data_to_plot = [
        X_real[T_real == t, gene_idx]
        for t in unique_times
    ]    
    plt.boxplot(data_to_plot, positions=unique_times, widths=0.2, 
                patch_artist=True, boxprops=dict(facecolor="lightblue", alpha=0.5))
    
    # 予測値の平均推移（赤い線）
    # (Time, Batch, Genes) -> 平均 -> (Time, Genes)
    pred_mean = pred_seq_np.mean(axis=1)
    t_span_np = t_span.cpu().numpy()
    
    plt.plot(t_span_np, pred_mean[:, gene_idx], 'r-', linewidth=3, label='Neural ODE Prediction (Mean)')
    
    plt.title(f"Temporal Expression Dynamics of Gene {gene_idx}")
    plt.xlabel("Time")
    plt.ylabel("Expression Level")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("gene_trend.png")
    print("Saved: gene_trend.png")

# --- 4. Main Pipeline ---
def main_validation_pipeline(adata_path=None, hold_out_time=1.0, epochs=50):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. データ準備 (Synthetic Data Generation)
    if adata_path:
        adata = sc.read_h5ad(adata_path)
    else:
        print("Generating synthetic single-cell data (Control -> Transition -> Treated)...")
        n_cells = 1000
        n_genes = 50
        # t=0 (Control)
        d0 = np.random.randn(n_cells//3, n_genes) 
        # t=1 (Intermediate - Hidden)
        d1 = np.random.randn(n_cells//3, n_genes) + 1.0 
        # t=2 (Treated)
        d2 = np.random.randn(n_cells//3, n_genes) + 2.0 
        
        X = np.vstack([d0, d1, d2])
        times = np.concatenate([np.zeros(len(d0)), np.ones(len(d1)), np.ones(len(d2))*2.0])
        
        adata = anndata.AnnData(X=X)
        adata.obs['days'] = times
    
    dataset = TimeSeriesSingleCellDataset(adata, time_key='days', hold_out_time=hold_out_time)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    # 2. モデル構築
    input_dim = dataset.data.shape[1]
    model = LatentODE(input_dim=input_dim, latent_dim=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    mse_loss = nn.MSELoss()
    
    # 3. 学習ループ
    print("\nStarting Training Loop...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch in dataloader:
            x_batch = batch['expression'].to(device)
            t_batch = batch['time'].to(device)
            
            optimizer.zero_grad()
            
            # バッチ内のユニークな時間を取得して、時間ごとに処理
            # これにより「t=0 (潜在) -> t=target」の積分を行う
            unique_times = torch.unique(t_batch)
            
            batch_loss = 0
            for t in unique_times:
                # その時刻の細胞のみ抽出
                mask = (t_batch == t)
                x_sub = x_batch[mask]
                
                if len(x_sub) == 0: continue
                
                # 積分時間: t=0 (z0の基準時間) から t (観測時間) まで
                # Encoderは x_sub から z0 (t=0時点の潜在状態) を推論すると仮定する
                # tが0の場合、odeintは動かないため特例処理が必要だが、
                # 実装上 t_target= となると odeint は初期値をそのまま返すのでOK
                if t == 0:
                    t_target = torch.tensor([0.0]).float().to(device) # t=0のみ
                else:
                    t_target = torch.tensor([0.0, t]).float().to(device)
                
                # Forward
                pred_seq, mean, logvar = model(x_sub, t_target)
                
                # pred_seq は [z(0), z(t)] のデコード結果。
                # 最後の要素が z(t) に対応するので、それを入力 x_sub と比較する
                x_recon = pred_seq[-1] 
                
                # Loss Calculation
                recon = mse_loss(x_recon, x_sub)
                kl = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp()) / x_sub.size(0)
                
                # loss = recon + 0.01 * kl # KLの重みは調整が必要
                loss = recon + 0.005 * kl # KLの重みは調整が必要
                batch_loss += loss
            
            if batch_loss!= 0:
                batch_loss.backward()
                optimizer.step()
                total_loss += batch_loss.item()
                
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

    # 4. 検証の実行
    print("\nRunning Validation Protocols...")
    
    # (A) Interpolation Check
    validate_interpolation(model, dataset, held_out_time=hold_out_time, device=device)
    
    # (B) Trajectory Smoothness
    all_data, all_times = dataset.get_all_data()
    validate_trajectory_smoothness(model, all_data[:50], t_start=0, t_end=2.0, device=device)
    
    # (C) Perturbation Response (Control t=0 -> Treated t=2.0)
    # Controlデータ(t=0)とTreatedデータ(t=2.0)を抽出
    control_mask = (all_times == 0.0)
    treated_mask = (all_times == 2.0)
    
    if control_mask.sum() > 0 and treated_mask.sum() > 0:
        control_data = all_data[control_mask]
        treated_data = all_data[treated_mask]
        validate_perturbation_response(model, control_data, treated_data, device=device)
    else:
        print("Skipping perturbation validation: Missing t=0 or t=2.0 data.")

    visualize_results(model, dataset, device)

    print("\nPipeline Completed.")

if __name__ == "__main__":
    main_validation_pipeline()
