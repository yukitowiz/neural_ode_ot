import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import scanpy as sc
import anndata
from torch.utils.data import Dataset, DataLoader
from torchdiffeq import odeint
from sklearn.preprocessing import StandardScaler
from geomloss import SamplesLoss
import scipy.stats as stats
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# --- 1. Dataset Class ---
class TimeSeriesSingleCellDataset(Dataset):
    def __init__(self, adata, time_key='days', gene_key=None, hold_out_time=None, normalize=True):
        self.adata = adata
        self.time_key = time_key
        
        if gene_key is not None:
            raw_data = adata[:, gene_key].X
        else:
            raw_data = adata.X

        if hasattr(raw_data, "toarray"):
            raw_data = raw_data.toarray()
            
        self.data = raw_data.astype(np.float32)
        self.times = adata.obs[time_key].values.astype(np.float32)
        
        if normalize:
            self.scaler = StandardScaler()
            self.data = self.scaler.fit_transform(self.data)
        else:
            self.scaler = None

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
        batch_size = x.shape
        t_vec = torch.ones(batch_size[0], 1).to(x.device) * t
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
        mean, logvar = self.encode(x)
        z_t0 = self.reparameterize(mean, logvar)
        z_t_seq = odeint(self.ode_func, z_t0, t_target, method='dopri5', rtol=1e-3, atol=1e-3)
        
        # Decode all time steps
        T, B, L = z_t_seq.shape
        z_flat = z_t_seq.view(T * B, L)
        x_rec_flat = self.decoder(z_flat)
        pred_x = x_rec_flat.view(T, B, -1)
        
        return pred_x, mean, logvar

# --- 3. Data Generation (New Feature) ---
def generate_synthetic_data(n_cells=1000, n_genes=50, mode='linear'):
    """
    合成データを生成する関数
    mode='linear': 直線的な遷移 (Control -> Transition -> Treated)
    mode='bifurcation': 分岐する遷移 (Stem -> Branch A / Branch B)
    """
    # タイムポイントの作成（共通）
    n_per_time = n_cells // 3
    times = np.concatenate([
        np.zeros(n_per_time), 
        np.ones(n_per_time), 
        np.ones(n_per_time) * 2.0
    ])
    # 配列サイズを合わせるために n_cells を更新
    real_n_cells = len(times)
    X = np.zeros((real_n_cells, n_genes))

    if mode == 'linear':
        print("Generating Linear Data (Control -> Transition -> Treated)...")
        # ベースライン
        X = np.random.randn(real_n_cells, n_genes)
        # 時間経過に伴う全体的なシフト (Drift)
        drift = times[:, None] * np.ones((1, n_genes)) 
        X += drift

    elif mode == 'bifurcation':
        print("Generating Bifurcation Data (Stem -> Branch A / Branch B)...")
        # 運命決定 (0 or 1)
        branch_id = np.random.randint(0, 2, real_n_cells)
        
        # Gene 0: 全細胞で共通して時間とともに増加 (分化マーカー)
        X[:, 0] = times + np.random.normal(0, 0.2, real_n_cells)
        
        # Gene 1: 分岐マーカー (Branch Aはプラス, Branch Bはマイナスへ)
        # t=0では0, t=2で大きく分かれる
        X[:, 1] = (2 * branch_id - 1) * (times ** 2) * 0.5 + np.random.normal(0, 0.2, real_n_cells)
        
        # Gene 2~: ノイズ + ランダムな相関
        X[:, 2:] = np.random.randn(real_n_cells, n_genes - 2)
        
        # 全体を回転させて複雑にする
        rot_matrix = np.random.randn(n_genes, n_genes)
        X = X @ rot_matrix

    adata = anndata.AnnData(X=X)
    adata.obs['days'] = times
    if mode == 'bifurcation':
        adata.obs['branch'] = branch_id # 可視化用に保存
    else:
        adata.obs['branch'] = 0

    return adata

# --- 4. Validation Functions ---
def validate_interpolation(model, dataset, held_out_time, device):
    print(f"\n--- Validation 1: Interpolation (t={held_out_time}) ---")
    model.eval()
    all_data, all_times = dataset.get_all_data()
    x_start = all_data[all_times == 0.0].to(device)
    x_val_true = all_data[all_times == held_out_time].to(device)
    
    t_target = torch.tensor([0.0, held_out_time]).float().to(device)
    with torch.no_grad():
        pred_seq, _, _ = model(x_start, t_target)
        x_val_pred = pred_seq[1]
    
    sinkhorn = SamplesLoss(loss="sinkhorn", p=2, blur=0.05)
    w_dist = sinkhorn(x_val_pred, x_val_true).item()
    print(f"Wasserstein Dist: {w_dist:.4f}")

def validate_perturbation_response(model, control_data, treated_data_true, device):
    print(f"\n--- Validation 3: Perturbation Response (Control -> Treated) ---")
    model.eval()
    control_data = control_data.to(device)
    treated_data_true = treated_data_true.to(device)
    
    t_target = torch.tensor([0.0, 2.0]).to(device)
    with torch.no_grad():
        pred_seq, _, _ = model(control_data, t_target)
        pred_treated = pred_seq[1]
        
    mmd_loss = SamplesLoss(loss="energy") 
    mmd_val = mmd_loss(pred_treated, treated_data_true).item()
    print(f"Model MMD: {mmd_val:.4f}")

def visualize_results(model, dataset, device):
    print("\nGenerating Visualizations...")
    model.eval()
    all_data, all_times = dataset.get_all_data()
    X_real = all_data.numpy()
    T_real = all_times.numpy()
    
    # 予測軌跡
    idx_start = (T_real == 0.0)
    x_start = all_data[idx_start][:50].to(device)
    t_span = torch.linspace(0, 2.0, 50).to(device)
    
    with torch.no_grad():
        pred_seq, _, _ = model(x_start, t_span)
        pred_seq_np = pred_seq.cpu().numpy()
        
    # PCA Plot
    X_pred_flat = pred_seq_np.reshape(-1, pred_seq_np.shape[-1])
    pca = PCA(n_components=2)
    pca.fit(np.vstack([X_real, X_pred_flat]))
    real_pca = pca.transform(X_real)
    
    plt.figure(figsize=(10, 6))
    plt.scatter(real_pca[:, 0], real_pca[:, 1], c=T_real, cmap='viridis', alpha=0.3, label='Real Data')
    plt.colorbar(label='Time')
    
    for i in range(len(x_start)):
        single_cell_trace = pred_seq_np[:, i, :]
        trace_pca = pca.transform(single_cell_trace)
        plt.plot(trace_pca[:, 0], trace_pca[:, 1], color='red', alpha=0.2, linewidth=1)
        
    plt.title("Neural ODE Trajectories (Red) on Data")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.savefig("trajectory_pca.png")
    print("Saved: trajectory_pca.png")

# --- 5. Main Pipeline ---
def main_validation_pipeline(adata_path=None, data_mode='linear', hold_out_time=1.0, epochs=50):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. データ準備 (モード指定)
    if adata_path:
        adata = sc.read_h5ad(adata_path)
    else:
        # ここで linear か bifurcation を指定
        adata = generate_synthetic_data(n_cells=1000, n_genes=50, mode=data_mode)
    
    dataset = TimeSeriesSingleCellDataset(adata, time_key='days', hold_out_time=hold_out_time)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    # 2. モデル構築
    model = LatentODE(input_dim=dataset.data.shape[1], latent_dim=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    mse_loss = nn.MSELoss()
    
    # 3. 学習ループ
    print(f"Starting Training ({data_mode} mode)...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch in dataloader:
            x_batch = batch['expression'].to(device)
            t_batch = batch['time'].to(device)
            optimizer.zero_grad()
            
            unique_times = torch.unique(t_batch)
            batch_loss = 0
            
            for t in unique_times:
                mask = (t_batch == t)
                x_sub = x_batch[mask]
                if len(x_sub) == 0: continue
                
                # t=0 の場合はスキップまたは自己再構成 (t_targetの扱いに注意)
                if t == 0: continue 

                t_target = torch.tensor([0.0, t]).float().to(device)
                
                # Forward: t=0 -> t
                pred_seq, mean, logvar = model(x_sub, t_target)
                x_recon = pred_seq[-1]
                
                recon = mse_loss(x_recon, x_sub)
                kl = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp()) / x_sub.size(0)
                
                loss = recon + 0.005 * kl
                batch_loss += loss
            
            if batch_loss!= 0:
                batch_loss.backward()
                optimizer.step()
                total_loss += batch_loss.item()
                
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

    # 4. 検証と可視化
    validate_interpolation(model, dataset, held_out_time=hold_out_time, device=device)
    
    # Control(t=0) と Treated(t=2.0)
    all_data, all_times = dataset.get_all_data()
    control_mask = (all_times == 0.0)
    treated_mask = (all_times == 2.0)
    if control_mask.sum() > 0 and treated_mask.sum() > 0:
        validate_perturbation_response(model, all_data[control_mask], all_data[treated_mask], device)

    visualize_results(model, dataset, device)
    print("Pipeline Completed.")

if __name__ == "__main__":
    # モードを 'bifurcation' に指定して実行
    main_validation_pipeline(data_mode='bifurcation')
