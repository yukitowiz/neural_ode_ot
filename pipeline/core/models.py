from __future__ import annotations
import pandas as pd

import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchdiffeq import odeint
from tqdm.auto import tqdm

from pipeline.config import AutoencoderConfig, NodeConfig
from .losses import (
    correlation_preservation_loss,
    combined_distribution_matching_loss,
    diversity_loss,
    mmd_loss,
    sliced_wasserstein_loss,
    trapping_sindy_penalty,
)


class RobustCellAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + 1, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, hidden_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, input_dim),
        )

    def encode(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.encoder(torch.cat([x, t], dim=-1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


class ConditionedAutoencoder(nn.Module):
    def __init__(self, input_dim: int, condition_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + condition_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, hidden_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim + condition_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, input_dim),
        )

    def encode(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.encoder(torch.cat([x, condition], dim=-1))

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, condition], dim=-1))


class VariationalAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, latent_dim: int = 32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

    def encode(self, x: torch.Tensor):
        h = torch.relu(self.fc1(x))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor):
        return torch.sigmoid(self.fc4(torch.relu(self.fc3(z))))

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar, z


class TimeAwareAutoencoder(nn.Module):
    """Transformer-based AE used in v3, v4."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.encoder_linear = nn.Linear(input_dim, hidden_dim)
        self.time_embed = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=4, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.decoder = nn.Linear(hidden_dim, input_dim)

    def encode(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.transformer(self.encoder_linear(x) + self.time_embed(t))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


class TimeAwareTransformer(nn.Module):
    """Early Transformer used in v1, v2."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.time_embed = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=4, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.decoder = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        out = self.transformer(self.encoder(x) + self.time_embed(t))
        return self.decoder(out)

    def encode(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.transformer(self.encoder(x) + self.time_embed(t))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


class ConditionedTimeAwareAutoencoder(nn.Module):
    def __init__(self, input_dim: int, condition_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.encoder_linear = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.time_embed = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=4, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.decoder = nn.Linear(hidden_dim + condition_dim, input_dim)

    def encode(
        self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        return self.transformer(
            self.encoder_linear(torch.cat([x, condition], dim=-1)) + self.time_embed(t)
        )

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, condition], dim=-1))


class ConditionedTimeAwareTransformer(nn.Module):
    def __init__(self, input_dim: int, condition_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.encoder = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.time_embed = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=4, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.decoder = nn.Linear(hidden_dim + condition_dim, input_dim)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        out = self.transformer(
            self.encoder(torch.cat([x, condition], dim=-1)) + self.time_embed(t)
        )
        return self.decoder(torch.cat([out, condition], dim=-1))

    def encode(
        self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        return self.transformer(
            self.encoder(torch.cat([x, condition], dim=-1)) + self.time_embed(t)
        )

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, condition], dim=-1))


class VectorFieldNet(nn.Module):
    """Drift function for Neural ODE."""

    def __init__(self, dim: int, dropout_p: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 64), nn.Tanh(), nn.Dropout(p=dropout_p), nn.Linear(64, dim)
        )

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class ConditionedVectorFieldNet(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        condition_dim: int,
        hidden_dim: int = 64,
        dropout_p: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + condition_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(
        self, t: torch.Tensor, z: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        if not torch.is_tensor(t):
            t = torch.tensor(t, dtype=torch.float32).to(z.device)
        # Handle shapes properly: condition needs to match z batch size
        # Condition comes in as [batch_size, condition_dim] usually.
        # But odeint can pass z of different shapes if not careful.
        if z.dim() == 3 and condition.dim() == 2:
            condition = condition.unsqueeze(1).expand(-1, z.size(1), -1)
        z_c = torch.cat([z, condition], dim=-1)
        return self.net(z_c)


class ConditionedODERunner(nn.Module):
    def __init__(self, ode_func, condition):
        super().__init__()
        self.ode_func = ode_func
        self.condition = condition

    def forward(self, t, z):
        return self.ode_func(t, z, self.condition)


class DiffusionNet(nn.Module):
    """Diffusion function for SDE (v11-v13)."""

    def __init__(self, dim: int, dropout_p: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 64),
            nn.Tanh(),
            nn.Dropout(p=dropout_p),
            nn.Linear(64, dim),
            nn.Softplus(),
        )

    def forward(
        self, t_or_z: torch.Tensor, z: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.net(z if z is not None else t_or_z)


class HillActivation(nn.Module):
    def __init__(self, n=2.0, k=1.0):
        super().__init__()
        self.n = n
        self.k = k

    def forward(self, x):
        # Hill equation: x^n / (k^n + x^n)
        # Using abs() or ReLU to avoid negative bases for power
        x_pos = F.relu(x)
        return (x_pos**self.n) / (self.k**self.n + x_pos**self.n + 1e-8)


class PHOENIX_ODEFunc(nn.Module):
    def __init__(self, num_genes: int, hill_n: float = 2.0, hill_k: float = 1.0):
        super().__init__()
        # Dynamic GRN weights
        self.fc = nn.Linear(num_genes, num_genes, bias=False)
        self.hill = HillActivation(n=hill_n, k=hill_k)
        # Degradation rate
        self.decay = nn.Parameter(torch.ones(num_genes) * 0.1)

    def forward(self, t, x):
        production = self.hill(self.fc(x))
        degradation = self.decay * x
        return production - degradation


def train_autoencoder(
    x_train: torch.Tensor,
    t_train: torch.Tensor,
    cfg: AutoencoderConfig,
    device: str = "cpu",
    x_all: torch.Tensor | None = None,
    t_all: torch.Tensor | None = None,
    conditions: torch.Tensor | None = None,
):

    input_dim = x_train.shape[1]
    if cfg.use_condition and conditions is not None:
        if cfg.model_type == "transformer":
            model = ConditionedTimeAwareTransformer(
                input_dim, conditions.shape[1], cfg.hidden_dim
            )
        elif cfg.model_type == "time_aware":
            model = ConditionedTimeAwareAutoencoder(
                input_dim, conditions.shape[1], cfg.hidden_dim
            )
        else:
            model = ConditionedAutoencoder(
                input_dim, conditions.shape[1], cfg.hidden_dim
            )
    else:
        if cfg.model_type == "transformer":
            model = TimeAwareTransformer(input_dim, cfg.hidden_dim)
        elif cfg.model_type == "time_aware":
            model = TimeAwareAutoencoder(input_dim, cfg.hidden_dim)
        elif cfg.model_type == "vae":
            model = VariationalAutoencoder(input_dim, cfg.hidden_dim)
        else:
            model = RobustCellAutoencoder(input_dim, cfg.hidden_dim)

    model.to(device)
    is_transformer = isinstance(
        model,
        (
            TimeAwareAutoencoder,
            TimeAwareTransformer,
            ConditionedTimeAwareAutoencoder,
            ConditionedTimeAwareTransformer,
        ),
    )
    is_vae = isinstance(model, VariationalAutoencoder)

    def prepare_t(t):
        return t.unsqueeze(0).unsqueeze(-1) if is_transformer else t.unsqueeze(1)

    def prepare_x(x):
        return x.unsqueeze(0) if is_transformer else x

    # 1. Pre-training (Legacy support)
    if x_all is not None and t_all is not None and cfg.ae_pretrain_epochs > 0:
        opt_pre = optim.Adam(model.parameters(), lr=cfg.lr)
        xa, ta = prepare_x(x_all.to(device)), prepare_t(t_all.to(device))
        model.train()
        for _ in tqdm(range(cfg.ae_pretrain_epochs), desc="Autoencoder Pre-training"):
            opt_pre.zero_grad()
            if is_vae:
                recon, mu, logvar, z = model(xa)
                loss_recon = F.smooth_l1_loss(recon, xa)
                loss_kl = (
                    -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / xa.size(0)
                )
                loss = loss_recon + 0.01 * loss_kl
            else:
                if cfg.use_condition and conditions is not None:
                    if is_transformer:
                        z = model.encode(xa, ta, conditions.to(device))
                    else:
                        z = model.encode(xa, conditions.to(device))
                else:
                    z = model.encode(xa, ta)
                if cfg.use_condition and conditions is not None:
                    recon = model.decode(z, conditions.to(device))
                else:
                    recon = model.decode(z)
                loss = F.smooth_l1_loss(recon, xa)
            loss.backward()
            opt_pre.step()

    # 2. Fine-tuning
    opt_ft = optim.Adam(
        model.parameters(), lr=cfg.lr if cfg.ae_pretrain_epochs == 0 else cfg.lr / 10.0
    )
    xt, tt = prepare_x(x_train.to(device)), prepare_t(t_train.to(device))
    model.train()
    # Prioritize ae_finetune_epochs from legacy modules support
    n_epochs = cfg.ae_finetune_epochs if cfg.ae_finetune_epochs > 0 else cfg.epochs
    for _ in tqdm(range(n_epochs), desc="Autoencoder Fine-tuning"):
        opt_ft.zero_grad()
        if is_vae:
            recon, mu, logvar, z = model(xt)
            loss = F.smooth_l1_loss(recon, xt)
            loss_kl = (
                -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / xt.size(0)
            )
            loss = loss + 0.01 * loss_kl
        else:
            if cfg.use_condition and conditions is not None:
                if is_transformer:
                    z = model.encode(xt, tt, conditions.to(device))
                else:
                    z = model.encode(xt, conditions.to(device))
            else:
                z = model.encode(xt, tt)
            if cfg.use_condition and conditions is not None:
                recon = model.decode(z, conditions.to(device))
            else:
                recon = model.decode(z)
            loss = F.smooth_l1_loss(recon, xt)

        if cfg.use_covariance_loss:
            # Using the optimized version in losses.py
            loss = loss + correlation_preservation_loss(
                recon.squeeze(0) if is_transformer else recon,
                xt.squeeze(0) if is_transformer else xt,
                cfg.cov_loss_weight,
            )

        if cfg.use_distribution_matching and not is_vae:
            z_flat = z.reshape(-1, z.shape[-1])
            z_target = torch.randn_like(z_flat)
            loss = loss + combined_distribution_matching_loss(
                z_flat, z_target, mmd_weight=cfg.mmd_weight, swd_weight=cfg.swd_weight
            )

        loss.backward()
        opt_ft.step()

    model.eval()
    with torch.no_grad():
        if is_vae:
            mu, _ = model.encode(xt)
            z_train = mu.reshape(-1, cfg.hidden_dim).cpu()
        elif cfg.use_condition and conditions is not None:
            if is_transformer:
                z_train = (
                    model.encode(xt, tt, conditions.to(device))
                    .reshape(-1, cfg.hidden_dim)
                    .cpu()
                )
            else:
                z_train = (
                    model.encode(xt, conditions.to(device))
                    .reshape(-1, cfg.hidden_dim)
                    .cpu()
                )
        else:
            z_train = model.encode(xt, tt).reshape(-1, cfg.hidden_dim).cpu()
    return model, z_train


def train_node(
    z0: torch.Tensor,
    t_obs: torch.Tensor,
    ot_trajs: torch.Tensor,
    cfg: NodeConfig,
    device: str = "cpu",
    conditions: torch.Tensor | None = None,
):

    if cfg.use_condition and conditions is not None:
        node_vf = ConditionedVectorFieldNet(
            latent_dim=z0.shape[1],
            condition_dim=conditions.shape[1],
            dropout_p=cfg.dropout_p,
        ).to(device)
    elif cfg.model_type == "phoenix":
        node_vf = PHOENIX_ODEFunc(
            num_genes=z0.shape[1], hill_n=cfg.hill_n, hill_k=cfg.hill_k
        ).to(device)
    else:
        node_vf = VectorFieldNet(dim=z0.shape[1], dropout_p=cfg.dropout_p).to(device)

    params = list(node_vf.parameters())

    # Load prior mask for PHOENIX soft constraints
    prior_mask = None
    if cfg.model_type == "phoenix" and cfg.prior_network_mask_path:
        try:
            mask_df = pd.read_csv(cfg.prior_network_mask_path, index_col=0)
            prior_mask = torch.tensor(mask_df.values, dtype=torch.float32).to(device)
        except Exception as e:
            warnings.warn(
                f"Failed to load prior network mask from {cfg.prior_network_mask_path}: {e}"
            )

    diffusion_net = None
    if cfg.model_type == "sde":
        diffusion_net = DiffusionNet(dim=z0.shape[1], dropout_p=cfg.dropout_p).to(
            device
        )
        params += list(diffusion_net.parameters())

    opt = optim.Adam(params, lr=cfg.lr)
    node_vf.train()

    for _ in tqdm(range(cfg.epochs), desc=f"Training {cfg.model_type.upper()}"):
        opt.zero_grad()
        # Note: torchdiffeq only supports ODE. For SDE, we would need torchsde.
        # Here we follow the logic in modules/pipeline_logic.py which uses odeint even for SDE type
        # but adds a diffusion penalty.
        if cfg.use_condition and conditions is not None:
            runner = ConditionedODERunner(node_vf, conditions.to(device))
            pred_z = odeint(runner, z0.to(device), t_obs.to(device), method=cfg.method)
        else:
            pred_z = odeint(node_vf, z0.to(device), t_obs.to(device), method=cfg.method)
        loss = F.smooth_l1_loss(pred_z, ot_trajs.to(device))

        if cfg.use_diversity_loss:
            loss = loss + diversity_loss(
                pred_z, z0.to(device), weight=cfg.diversity_weight
            )

        if cfg.use_covariance_loss:
            loss = loss + correlation_preservation_loss(
                pred_z, ot_trajs.to(device), weight=cfg.cov_loss_weight
            )

        if cfg.use_mmd_loss:
            loss = loss + mmd_loss(
                pred_z, ot_trajs.to(device), weight=cfg.mmd_loss_weight
            )

        if cfg.use_swd_loss:
            loss = loss + sliced_wasserstein_loss(
                pred_z,
                ot_trajs.to(device),
                n_projections=cfg.swd_projections,
                weight=cfg.swd_loss_weight,
            )

        if cfg.trapping_enabled:
            loss = loss + trapping_sindy_penalty(
                pred_z, margin=cfg.trapping_margin, weight=cfg.trapping_weight
            )

        if cfg.model_type == "sde" and diffusion_net is not None:
            loss = loss + cfg.sde_diffusion_weight * diffusion_net(pred_z).mean()

        if cfg.model_type == "phoenix" and prior_mask is not None:
            # Soft constraint: penalty for edges NOT in the prior mask
            # prior_mask is 1 for existing edges, 0 for non-existing
            # We penalize weights where prior_mask is 0
            penalty = torch.norm(node_vf.fc.weight * (1.0 - prior_mask), p=1)
            loss = loss + cfg.prior_penalty_weight * penalty

        loss.backward()
        opt.step()
    return node_vf
