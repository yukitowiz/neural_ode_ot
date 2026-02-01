import os
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler

# torchcdeのインポート（未インストールの場合はエラーメッセージを表示）
try:
    import torchcde
except ImportError:
    raise ImportError("torchcde is required. Please install it using: pip install torchcde")

# ==========================================
# 1. 設定とハイパーパラメータ
# ==========================================
DATA_FILE = "brain_aging_integrated.h5ad"
BATCH_SIZE = 32
N_EPOCHS = 50
LEARNING_RATE = 0.005
PCA_DIMS = 20        # CDEに入力するPCAの次元数
WINDOW_SIZE = 50     # 1つの軌跡として扱う細胞数（スライディングウィンドウ）
STRIDE = 10          # ウィンドウのずらし幅
HIDDEN_CHANNELS = 32 # CDEの隠れ層の次元
LATENT_DIM = 16      # 潜在空間の次元

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ==========================================
# 2. データセットクラス (Sliding Window & Spline)
# ==========================================
class BrainAgingCDEDataset(Dataset):
    def __init__(self, adata, window_size=50, stride=10, pca_dims=20):
        """
        年齢順にソートされた細胞データからスライディングウィンドウでパスを作成し、
        Neural CDE用のスプライン係数を計算する。
        """
        # 1. 年齢でソート
        if 'age_numerical' not in adata.obs:
            raise ValueError("Data must have 'age_numerical' column.")
        
        # データを年齢順に並べ替え
        sorted_indices = np.argsort(adata.obs['age_numerical'].values)
        self.ages = adata.obs['age_numerical'].values[sorted_indices]
        
        # PCAデータの取得 (なければ計算)
        if 'X_pca' not in adata.obsm:
            print("Computing PCA...")
            sc.tl.pca(adata, n_comps=pca_dims)
        self.data = adata.obsm['X_pca'][sorted_indices, :pca_dims]
        
        # 2. データの正規化
        # 年齢を  に正規化 (ODEソルバーの安定性のため)
        self.age_scaler = MinMaxScaler()
        self.ages_norm = self.age_scaler.fit_transform(self.ages.reshape(-1, 1)).flatten()
        
        # PCAスコアもスケーリング (標準化だと外れ値に弱いためMinMaxなどを検討するが、ここでは簡易的にそのまま)
        
        # 3. スライディングウィンドウでパスを作成
        self.paths = []
        self.path_times = []
        
        num_cells = len(self.data)
        for i in range(0, num_cells - window_size, stride):
            # ウィンドウ内のデータ
            window_data = self.data[i : i + window_size]
            window_times = self.ages_norm[i : i + window_size]
            
            # 時間重複の除去（微小なノイズを加えて単調増加にする）
            # torchcdeは時間が重複しているとエラーになるため
            window_times = window_times + np.linspace(0, 1e-4, window_size)
            
            # Tensor変換
            path_tensor = torch.FloatTensor(window_data)
            time_tensor = torch.FloatTensor(window_times)
            
            # 時間をチャネルとして追加 (Time, Features + 1)
            # これによりCDEは「時間の経過」自体を入力として使える
            path_with_time = torch.cat([time_tensor.unsqueeze(1), path_tensor], dim=1)
            
            self.paths.append(path_with_time)
            self.path_times.append(time_tensor)
            
        print(f"Created {len(self.paths)} trajectories from {num_cells} cells.")
        
        # 4. スプライン係数の事前計算 (CPUで実行)
        print("Pre-calculating spline coefficients...")
        self.coeffs = []
        for path in self.paths:
            # 自然三次スプライン係数
            coeff = torchcde.natural_cubic_spline_coeffs(path)
            self.coeffs.append(coeff)
            
    def __len__(self):
        return len(self.coeffs)

    def __getitem__(self, idx):
        return self.coeffs[idx]

# ==========================================
# 3. Neural CDE モデル定義
# ==========================================
class CDEFunc(nn.Module):
    def __init__(self, input_channels, hidden_channels):
        super(CDEFunc, self).__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels

        # f(z) -> Matrix (hidden x input)
        self.linear1 = nn.Linear(hidden_channels, 128)
        self.linear2 = nn.Linear(128, hidden_channels * input_channels)
        self.act = nn.Tanh() # Tanh is stable for ODEs

    def forward(self, t, z):
        z = self.linear1(z)
        z = self.act(z)
        z = self.linear2(z)
        print(z.shape)
        batch = torch.numel(z[:,:,-1])
        z = z.view(batch, self.hidden_channels, self.input_channels)
        return z

class BrainCDE(nn.Module):
    def __init__(self, input_channels, hidden_channels, output_channels):
        super(BrainCDE, self).__init__()
        self.func = CDEFunc(input_channels, hidden_channels)
        self.initial = nn.Linear(input_channels, hidden_channels)
        self.readout = nn.Linear(hidden_channels, output_channels)

    def forward(self, coeffs):
        # スプラインの構築
        X = torchcde.CubicSpline(coeffs)

        # 初期値 z0
        X0 = X.evaluate(X.interval)
        z0 = self.initial(X0)

        # 積分 (t_start -> t_end)
        # adjoint=False for speed in simple demo, True for memory efficiency
        z_T = torchcde.cdeint(X=X, func=self.func, z0=z0, t=X.interval)

        # 最終状態だけでなく、軌跡全体をデコードして再構成させたい場合は
        # t引数に評価ポイントを渡すが、ここではシンプルに「最終状態の予測」または
        # 「入力パスの自己符号化(Autoencoding)」を行う。
        # 今回はパス全体の再構成を行う（Sequence to Sequence）
        
        # パス上の点をサンプリングして評価
        # (Batch, Time, Hidden)
        # 注意: cdeintはtを指定しないと端点しか返さない場合があるため、明示的にGridを作る
        # ここでは簡易化のため、最終点のみを使用する設定とする
        
        z_final = z_T[:, -1]
        pred = self.readout(z_final)
        return pred

# ==========================================
# 4. メイン処理
# ==========================================
def main():
    if not os.path.exists(DATA_FILE):
        print(f"Error: {DATA_FILE} not found. Please run prepare_data.py first.")
        return

    # 1. データ読み込み
    print(f"Loading {DATA_FILE}...")
    adata = sc.read_h5ad(DATA_FILE)
    print(f"Data shape: {adata.shape}")

    # 2. データセット作成
    # 入力チャネル数 = PCA次元 + 1 (時間)
    input_channels = PCA_DIMS + 1
    
    dataset = BrainAgingCDEDataset(adata, window_size=WINDOW_SIZE, stride=STRIDE, pca_dims=PCA_DIMS)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 3. モデル初期化
    # タスク: 入力軌跡の最後の点のPCA座標を予測する（未来予測タスク）
    # 入力: (t, PC1,..., PC20), 出力: (PC1,..., PC20)
    output_channels = PCA_DIMS 
    
    model = BrainCDE(input_channels, HIDDEN_CHANNELS, output_channels).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    # 4. 学習ループ
    print("Starting CDE training...")
    loss_history = []
    
    for epoch in range(N_EPOCHS):
        model.train()
        batch_losses = []
        
        for batch_coeffs in dataloader:
            batch_coeffs = batch_coeffs.to(DEVICE)
            
            optimizer.zero_grad()
            
            # Forward: パス全体を処理し、最終状態から値を予測
            pred = model(batch_coeffs)
            
            # Target: パスの最後の点のPCA座標 (スプラインから真値を取得するのはコスト高いので近似)
            # 正確には Dataset で target を返すのが良いが、ここでは coeffs から計算も可能。
            # 簡易的に: CubicSpline(coeffs).evaluate(end_time) を正解とする
            X = torchcde.CubicSpline(batch_coeffs)
            target = X.evaluate(X.interval[:, 1]) # 終了時刻の値 (Time, PC1...)
            target_pca = target[:, 1:] # 時間を除いたPCA部分
            
            loss = criterion(pred, target_pca)
            
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
            
        avg_loss = np.mean(batch_losses)
        loss_history.append(avg_loss)
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}/{N_EPOCHS}, Loss: {avg_loss:.5f}")

    # 5. 結果の可視化 (Trajectory Inference)
    print("Visualizing trajectories...")
    model.eval()
    
    # 全データ（背景用）
    all_pca = adata.obsm['X_pca'][:, :2] # PC1, PC2
    all_ages = adata.obs['age_numerical'].values
    
    plt.figure(figsize=(10, 8))
    # 背景：全細胞
    plt.scatter(all_pca[:, 0], all_pca[:, 1], c=all_ages, cmap='viridis', alpha=0.3, s=5, label='Cells')
    plt.colorbar(label='Age (Years)')
    
    # 予測軌跡の描画 (いくつかのサンプルについて)
    # 若い時期からスタートするパスをいくつか選んで描画
    indices_to_plot = np.linspace(0, len(dataset)-1, 10, dtype=int)
    
    for idx in indices_to_plot:
        coeffs = dataset[idx].unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            X = torchcde.CubicSpline(coeffs)
            # 時間区間を細かく刻んで評価
            t_start = X.interval.item()
            t_end = X.interval.item()
            t_eval = torch.linspace(t_start, t_end, 50).to(DEVICE)
            
            # CDE積分して潜在状態の軌跡を得る
            # 注: 上記モデルのforwardは最終点しか返さないので、ここでは可視化用に別途積分する
            z0 = model.initial(X.evaluate(t_start))
            z_traj = torchcde.cdeint(X=X, func=model.func, z0=z0, t=t_eval)
            
            # デコード
            # (1, Time, Hidden) -> (Time, Output)
            pred_traj = model.readout(z_traj.squeeze(0)).cpu().numpy()
            
            # PC1, PC2 をプロット
            plt.plot(pred_traj[:, 0], pred_traj[:, 1], 'r-', linewidth=2, alpha=0.8)
            plt.plot(pred_traj, pred_traj, 'ro', markersize=5) # 始点
            
    plt.title('Neural CDE Inferred Aging Trajectories (PC1 vs PC2)')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.savefig("cde_aging_trajectory.png")
    print("Saved 'cde_aging_trajectory.png'")

    # 学習曲線の保存
    plt.figure()
    plt.plot(loss_history)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.savefig("cde_training_loss.png")

if __name__ == "__main__":
    main()
