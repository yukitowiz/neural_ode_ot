"""
Dynamics-Aware Generative Modeling: VAE-NODE-OT Implementation
--------------------------------------------------------------
【概要】
Neural ODEを用いたVAEにおいて、再構成誤差、KLダイバージェンスに加え、
時間発展後の潜在分布と事前分布の間の最適輸送（Optimal Transport）距離を
損失関数として組み込んだ完全な学習スクリプト。

【主要コンポーネント】
1. VAE Encoder/Decoder
2. Neural ODE Latent Dynamics (with Adjoint logic)
3. Sinkhorn-Wasserstein Loss (Log-domain implementation)
4. Verification Suite (Gradient check, Shape check)

【著者】
AI Research & Development - Expert System
"""

import os
import math
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

# -------------------------------------------------------------------------
# 0. 環境設定 & 依存関係チェック
# -------------------------------------------------------------------------
# torchdiffeqはNeural ODEのデファクトスタンダードライブラリであるが、
# 未インストールの場合でも動作するように簡易ソルバーを定義する。
try:
    from torchdiffeq import odeint_adjoint as odeint
    print("[INFO] Using `torchdiffeq.odeint_adjoint` for efficient backprop.")
except ImportError:
    print(" `torchdiffeq` not found. Falling back to simple Euler integration.")
    print("          For production, install via: pip install torchdiffeq")
    
    # 簡易Eulerソルバー（学習用・デバッグ用）
    # Adjoint法は使用せず、通常のAutogradで逆伝播を行う。
    def odeint(func, y0, t, rtol=1e-7, atol=1e-9, method=None):
        dt = (t[1] - t).item()
        y = y0
        ys = [y0]
        # 非常に単純なループ展開
        for i in range(len(t) - 1):
            curr_t = t[i]
            dy = func(curr_t, y)
            y = y + dy * dt
            ys.append(y)
        return torch.stack(ys)

# -------------------------------------------------------------------------
# 1. 最適輸送ロジック (The Omitted Logic: OT Loss)
# -------------------------------------------------------------------------

class SinkhornDistance(nn.Module):
    """
    Sinkhornアルゴリズムを用いた近似Wasserstein距離を計算するモジュール。
    数値安定性のためにLog-Sum-Expトリックを用いた対数領域計算を行う。
    
    Args:
        eps (float): 正則化パラメータ。小さいほどWasserstein距離に近づくが計算が不安定になる。
        max_iter (int): Sinkhorn反復の最大回数。
    """
    def __init__(self, eps=0.1, max_iter=100):
        super(SinkhornDistance, self).__init__()
        self.eps = eps
        self.max_iter = max_iter

    def forward(self, x, y):
        """
        x: - 生成された分布 (z_T)
        y: - ターゲット分布 (z_prior)
        """
        # コスト行列 C の計算 (二乗ユークリッド距離)
        C = self._cost_matrix(x, y)
        
        # 最適輸送計画の計算
        x_points = x.shape
        y_points = y.shape
        
        # 周辺分布の制約（一様分布と仮定）
        mu = torch.empty(x_points, dtype=torch.float, requires_grad=False).fill_(1.0 / x_points).to(x.device)
        nu = torch.empty(y_points, dtype=torch.float, requires_grad=False).fill_(1.0 / y_points).to(y.device)

        # 対数領域でのポテンシャル u, v の初期化
        u = torch.zeros_like(mu)
        v = torch.zeros_like(nu)

        # Sinkhorn Iterations (Log Domain)
        # 固定回数回すことで、計算グラフを保持しつつ勾配計算可能にする
        for _ in range(self.max_iter):
            u = self._log_sinkhorn_step(C, u, v, mu)
            v = self._log_sinkhorn_step(C.t(), v, u, nu)

        # 輸送コストの計算 (Sinkhorn Distance)
        # Transport Plan P = exp((u + v - C) / eps)
        # Distance = sum(P * C)
        
        # 対数領域で計算された u, v から P を復元
        P_log = (u.unsqueeze(1) + v.unsqueeze(0) - C) / self.eps
        P = torch.exp(P_log)
        
        # 最終的なコスト
        cost = torch.sum(P * C)
        
        return cost

    def _cost_matrix(self, x, y):
        """||x - y||^2 = ||x||^2 + ||y||^2 - 2<x, y> を効率的に計算"""
        x_norm = (x**2).sum(1).view(-1, 1)
        y_norm = (y**2).sum(1).view(1, -1)
        dist = x_norm + y_norm - 2.0 * torch.mm(x, y.t())
        return torch.clamp(dist, min=0.0) # 浮動小数点誤差による負値を防ぐ

    def _log_sinkhorn_step(self, C, u, v, target_marginal):
        """
        対数領域での1ステップ更新:
        log(u) = log(target) - logsumexp((-C + v)/eps)
        """
        # (v - C) / eps
        val = (v.unsqueeze(0) - C) / self.eps
        # LogSumExp
        log_sum_exp = torch.logsumexp(val, dim=1)
        # Update u (in log space relative to potentials)
        # 本来のSinkhorn更新式 u = mu / (K @ v) の対数版
        return torch.log(target_marginal) - log_sum_exp * self.eps

# -------------------------------------------------------------------------
# 2. Neural ODE コンポーネント
# -------------------------------------------------------------------------

class ODEFunc(nn.Module):
    """
    時間発展を司るベクトル場 f(z, t) を定義するニューラルネットワーク。
    時間 t も入力として受け取り、非自律系 (Non-autonomous) ダイナミクスを許容する。
    """
    def __init__(self, latent_dim, hidden_dim=64):
        super(ODEFunc, self).__init__()
        # 時間 t を含めるため入力次元は latent_dim + 1
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),
            nn.SiLU(), # Swish関数 (微分可能性と滑らかさがODEには重要)
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
        
        # 重みの初期化 (ODEの学習安定化のため重要)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, val=0)

    def forward(self, t, z):
        # t はスカラーまたは(Batch,)だが、ここで全バッチに対してブロードキャスト
        # z: (Batch, Dim)
        batch_size = z.shape
        t_vec = torch.ones(batch_size, 1).to(z.device) * t
        z_aug = torch.cat([z, t_vec], dim=1)
        return self.net(z_aug)

class LatentODE(nn.Module):
    """
    odeintをラップし、積分操作を隠蔽するクラス。
    """
    def __init__(self, ode_func, t0=0.0, t1=1.0):
        super(LatentODE, self).__init__()
        self.ode_func = ode_func
        self.integration_time = torch.tensor([t0, t1]).float()

    def forward(self, z0):
        t_span = self.integration_time.to(z0.device)
        # odeint は (Time, Batch, Dim) を返す
        z_t = odeint(self.ode_func, z0, t_span, rtol=1e-4, atol=1e-5)
        # 最終時刻の状態 z(t1) のみを取り出す
        return z_t[-1]

# -------------------------------------------------------------------------
# 3. ハイブリッドアーキテクチャ (VAE + NODE + OT)
# -------------------------------------------------------------------------

class VAE_NODE_OT(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dim=128):
        super(VAE_NODE_OT, self).__init__()
        
        # [Encoder]
        self.encoder_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_var = nn.Linear(hidden_dim, latent_dim)
        
        #
        self.ode_func = ODEFunc(latent_dim, hidden_dim)
        self.node = LatentODE(self.ode_func)
        
        #
        # 時間発展後の z_T からデータを再構成する
        self.decoder_net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        
        #
        self.sinkhorn = SinkhornDistance(eps=0.1, max_iter=50)

    def reparameterize(self, mu, logvar):
        """Reparameterization Trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, x):
        h = self.encoder_net(x)
        return self.fc_mu(h), self.fc_var(h)

    def decode(self, z):
        return self.decoder_net(z)

    def forward(self, x):
        # 1. Encode
        mu, logvar = self.encode(x)
        z0 = self.reparameterize(mu, logvar)
        
        # 2. Evolve (Time Integration)
        zT = self.node(z0)
        
        # 3. Decode
        x_recon = self.decode(zT)
        
        return x_recon, mu, logvar, z0, zT

# -------------------------------------------------------------------------
# 4. 複合損失関数の計算ロジック
# -------------------------------------------------------------------------

def calculate_composite_loss(recon_x, x, mu, logvar, zT, model, beta=1.0, gamma=10.0):
    """
    3つの要素からなる損失関数を計算する。
    L = L_Recon + beta * L_KL + gamma * L_OT
    
    Args:
        recon_x: 再構成データ
        x: 入力データ
        mu, logvar: 潜在変数の平均と対数分散 (z0分布)
        zT: 時間発展後の潜在変数バッチ
        model: Sinkhornモジュールを持つモデルインスタンス
        beta: KL項の重み (beta-VAE)
        gamma: OT項の重み
    """
    # 1. 再構成誤差 (MSE)
    # 入力データが  に正規化されている前提。そうでなければ適宜調整。
    MSE = F.mse_loss(recon_x, x, reduction='sum') / x.shape # バッチ平均
    
    # 2. KLダイバージェンス (Analytical)
    # q(z0|x) と p(z0)=N(0,I) の間のKL
    # -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.shape
    
    # 3. 最適輸送損失 (Distributional Distance at T)
    # zT (現在のバッチの時間発展後分布) と p(z) (事前分布) の距離
    batch_size = zT.shape
    z_dim = zT.shape[1]
    
    # ターゲット事前分布からサンプリング (標準正規分布)
    z_prior = torch.randn(batch_size, z_dim).to(zT.device)
    
    # Sinkhorn距離の計算
    OT_loss = model.sinkhorn(zT, z_prior)
    
    # 全損失の統合
    total_loss = MSE + (beta * KLD) + (gamma * OT_loss)
    
    return total_loss, MSE, KLD, OT_loss

# -------------------------------------------------------------------------
# 5. 検証および実行スイート (Verification Suite)
# -------------------------------------------------------------------------

def run_verification():
    print("="*70)
    print("STARTING COMPREHENSIVE VERIFICATION SUITE")
    print("Target: VAE-NODE-OT Architecture & Loss Logics")
    print("="*70)
    
    # 設定
    BATCH_SIZE = 32
    INPUT_DIM = 784  # MNISTサイズを想定
    LATENT_DIM = 2
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on Device: {DEVICE}")

    # モデル構築
    model = VAE_NODE_OT(INPUT_DIM, LATENT_DIM).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # ---------------------------------------------------------
    # Test 1: Forward Pass & Shape Consistency
    # ---------------------------------------------------------
    print("\n Forward Pass & Shape Consistency Check")
    dummy_input = torch.randn(BATCH_SIZE, INPUT_DIM).to(DEVICE)
    try:
        recon_x, mu, logvar, z0, zT = model(dummy_input)
        
        shapes = {
            "Input": dummy_input.shape,
            "Recon": recon_x.shape,
            "Latent z0": z0.shape,
            "Latent zT": zT.shape,
            "Mu": mu.shape
        }
        for k, v in shapes.items():
            print(f"  > {k}: {v}")
            
        assert recon_x.shape == dummy_input.shape, "Error: Recon shape mismatch"
        assert z0.shape == (BATCH_SIZE, LATENT_DIM), "Error: Latent z0 shape mismatch"
        assert zT.shape == (BATCH_SIZE, LATENT_DIM), "Error: Latent zT shape mismatch"
        print("  >> PASSED: All shapes are consistent.")
    except Exception as e:
        print(f"  >> FAILED: {str(e)}")
        return

    # ---------------------------------------------------------
    # Test 2: Loss Computation Logic (KL, OT, Recon)
    # ---------------------------------------------------------
    print("\n Loss Component Logic Check")
    try:
        loss, mse, kld, ot = calculate_composite_loss(
            recon_x, dummy_input, mu, logvar, zT, model
        )
        print(f"  > Total Loss: {loss.item():.4f}")
        print(f"  > MSE (Recon): {mse.item():.4f}")
        print(f"  > KLD (Regularization): {kld.item():.4f}")
        print(f"  > OT (Sinkhorn): {ot.item():.4f}")
        
        assert not torch.isnan(loss), "Error: Loss is NaN"
        assert ot.item() >= 0, "Error: Sinkhorn distance is negative"
        assert kld.item() >= 0, "Error: KL Divergence is negative (theoretical violation)"
        print("  >> PASSED: Loss components computed successfully.")
    except Exception as e:
        print(f"  >> FAILED: {str(e)}")
        return

    # ---------------------------------------------------------
    # Test 3: Gradient Flow Check (Adjoint & Sinkhorn)
    # ---------------------------------------------------------
    print("\n Gradient Flow & Backward Pass Check")
    try:
        optimizer.zero_grad()
        loss.backward()
        
        # 各コンポーネントの勾配をチェック
        enc_grad = model.encoder_net.weight.grad
        ode_grad = model.ode_func.net.weight.grad
        dec_grad = model.decoder_net.weight.grad
        
        print(f"  > Encoder Grad Norm: {enc_grad.norm().item():.6f}")
        print(f"  > ODE Func Grad Norm: {ode_grad.norm().item():.6f}")
        print(f"  > Decoder Grad Norm: {dec_grad.norm().item():.6f}")
        
        assert enc_grad is not None, "Error: No gradient in Encoder"
        assert ode_grad is not None, "Error: No gradient in ODE Func (Adjoint/Backprop failed)"
        assert ode_grad.norm().item() > 0, "Error: ODE Gradient is zero"
        
        optimizer.step()
        print("  >> PASSED: Gradients flow through ODE and Sinkhorn loop.")
    except Exception as e:
        print(f"  >> FAILED: {str(e)}")
        return

    # ---------------------------------------------------------
    # Test 4: Optimization Step Simulation
    # ---------------------------------------------------------
    print("\n Optimization Stability Check (5 Steps)")
    model.train()
    initial_loss = loss.item()
    print(f"  Step 0 Loss: {initial_loss:.4f}")
    
    for i in range(5):
        # 新しいバッチデータ
        data = torch.randn(BATCH_SIZE, INPUT_DIM).to(DEVICE)
        optimizer.zero_grad()
        
        recon, mu, logvar, z0, zT = model(data)
        loss_val, _, _, _ = calculate_composite_loss(recon, data, mu, logvar, zT, model)
        
        loss_val.backward()
        optimizer.step()
        print(f"  Step {i+1} Loss: {loss_val.item():.4f}")

    if loss_val.item() < initial_loss:
        print("  >> PASSED: Loss decreased implies learning capability.")
    else:
        print("  >> WARNING: Loss did not decrease immediately (check LR or init).")

    print("\n" + "="*70)
    print("VERIFICATION COMPLETE: The script is fully functional.")
    print("="*70)

if __name__ == "__main__":
    run_verification()
