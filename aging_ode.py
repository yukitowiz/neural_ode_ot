import torch
import torch.nn as nn
from torchdiffeq import odeint

class ODEFunc(nn.Module):
    """
    時間連続的な変化（ベクトル場）を学習するニューラルネットワーク。
    dz/dt = f(z, t) を定義します。
    """
    def __init__(self, input_dim, hidden_dim=64):
        super(ODEFunc, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim), # +1 は時間 t の入力用
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, t, z):
        # tをバッチサイズに合わせて拡張し、zと結合して入力
        t_vec = torch.ones(z.shape[0], 1).to(z.device) * t
        zt = torch.cat([z, t_vec], dim=1)
        return self.net(zt)

class AgingNODE(nn.Module):
    """
    Encoder-Decoder構造を持つNeural ODEモデル。
    高次元の遺伝子発現データを低次元(latent)に圧縮し、そこでODEを解きます。
    """
    def __init__(self, input_dim, latent_dim=10):
        super(AgingNODE, self).__init__()
        self.latent_dim = latent_dim
        
        # Encoder: 遺伝子発現 -> 潜在変数
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        
        # ODE Dynamics: 潜在空間での時間発展
        self.ode_func = ODEFunc(latent_dim)
        
        # Decoder: 潜在変数 -> 遺伝子発現 (復元)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def forward(self, x, t_span):
        # 1. Encode
        z0 = self.encoder(x)
        
        # 2. Integrate ODE (z0からt_spanまでの軌跡を計算)
        # 戻り値のshapeは (time_steps, batch_size, latent_dim)
        z_t = odeint(self.ode_func, z0, t_span, method='rk4')
        
        # 3. Decode (各タイムステップの結果を遺伝子空間に戻す)
        # 扱いやすくするため (batch_size, time_steps, feature_dim) に並べ替え
        z_t = z_t.permute(1, 0, 2) 
        x_recon = self.decoder(z_t)
        
        return x_recon, z_t

def mmd_loss(x, y):
    """
    Maximum Mean Discrepancy (MMD) Loss
    2つの分布（予測された未来の細胞集団と、実際の未来の細胞集団）の
    類似度を測る指標。分布が似ていれば値は小さくなる。
    """
    def gaussian_kernel(a, b):
        dim = a.shape[1]
        dist = torch.cdist(a, b, p=2).pow(2)
        return torch.exp(-dist / dim)

    xx = gaussian_kernel(x, x).mean()
    yy = gaussian_kernel(y, y).mean()
    xy = gaussian_kernel(x, y).mean()
    return xx + yy - 2 * xy
