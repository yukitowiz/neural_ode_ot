from __future__ import annotations
import numpy as np
import pandas as pd

import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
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


class TimeAwareMLPAutoencoder(nn.Module):
    """Transformer-based Autoencoder with non-linear MLP decoder and proportional FFN scaling."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, ffn_multiplier: int = 4):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        ffn_dim = hidden_dim * ffn_multiplier
        self.encoder_linear = nn.Linear(input_dim, hidden_dim)
        self.time_embed = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=4, dim_feedforward=ffn_dim, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.LayerNorm(ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, input_dim),
        )

    def encode(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.transformer(self.encoder_linear(x) + self.time_embed(t))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


class ConditionedTimeAwareMLPAutoencoder(nn.Module):
    """Conditioned Transformer-based Autoencoder with non-linear MLP decoder and proportional FFN scaling."""

    def __init__(
        self, input_dim: int, condition_dim: int, hidden_dim: int = 64, ffn_multiplier: int = 4
    ):
        super().__init__()
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        ffn_dim = hidden_dim * ffn_multiplier
        self.encoder_linear = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.time_embed = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=4, dim_feedforward=ffn_dim, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim + condition_dim, ffn_dim),
            nn.LayerNorm(ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, input_dim),
        )

    def encode(
        self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        return self.transformer(
            self.encoder_linear(torch.cat([x, condition], dim=-1)) + self.time_embed(t)
        )

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, condition], dim=-1))


class VectorFieldNet(nn.Module):
    """Drift function for Neural ODE."""

    def __init__(self, dim: int, dropout_p: float = 0.1, hidden_dim: int = 64):
        super().__init__()
        self.dim = dim
        self.dropout_p = dropout_p
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, dim),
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
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.dropout_p = dropout_p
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
        if z.dim() == 3 and condition.dim() == 2:
            condition = condition.unsqueeze(1).expand(-1, z.size(1), -1)
        elif z.dim() == 2 and condition.dim() == 2 and condition.size(0) == 1 and z.size(0) > 1:
            condition = condition.expand(z.size(0), -1)
        z_c = torch.cat([z, condition], dim=-1)
        return self.net(z_c)


class ConditionedODERunner(nn.Module):
    def __init__(self, ode_func, condition):
        super().__init__()
        self.ode_func = ode_func
        self.condition = condition

    def forward(self, t, z):
        return self.ode_func(t, z, self.condition)


class BranchedVectorFieldNet(nn.Module):
    """
    Vector field network that shares a single trunk before `branch_age`,
    and smoothly transitions into separate branches after `branch_age`.
    `branch_age` can be an nn.Parameter (learned from data) or fixed buffer.
    """

    def __init__(
        self,
        latent_dim: int,
        num_branches: int = 2,
        branch_age: float = 45.0,
        learnable_branch_age: bool = True,
        transition_width: float = 5.0,
        dropout_p: float = 0.1,
        condition_dim: int | None = None,
    ):
        super().__init__()
        if learnable_branch_age:
            self.branch_age = nn.Parameter(
                torch.tensor(float(branch_age), dtype=torch.float32)
            )
        else:
            self.register_buffer(
                "branch_age",
                torch.tensor(float(branch_age), dtype=torch.float32),
            )

        self.transition_width = transition_width
        self.num_branches = num_branches
        self.condition_dim = condition_dim

        if condition_dim is not None and condition_dim > 0:
            self.trunk_vf = ConditionedVectorFieldNet(
                latent_dim=latent_dim,
                condition_dim=condition_dim,
                dropout_p=dropout_p,
            )
            self.branch_vfs = nn.ModuleList(
                [
                    ConditionedVectorFieldNet(
                        latent_dim=latent_dim,
                        condition_dim=condition_dim,
                        dropout_p=dropout_p,
                    )
                    for _ in range(num_branches)
                ]
            )
        else:
            self.trunk_vf = VectorFieldNet(dim=latent_dim, dropout_p=dropout_p)
            self.branch_vfs = nn.ModuleList(
                [
                    VectorFieldNet(dim=latent_dim, dropout_p=dropout_p)
                    for _ in range(num_branches)
                ]
            )

    def forward(
        self,
        t: torch.Tensor | float,
        z: torch.Tensor,
        condition: torch.Tensor | None = None,
        branch_idx: int = 0,
    ) -> torch.Tensor:
        if self.condition_dim is not None and condition is not None:
            v_trunk = self.trunk_vf(t, z, condition)
        else:
            v_trunk = self.trunk_vf(t, z)

        t_tensor = (
            t if torch.is_tensor(t) else torch.tensor(float(t), device=z.device)
        )
        t_tensor = t_tensor.to(device=z.device, dtype=z.dtype)

        width = max(float(self.transition_width), 1e-4)
        weight = torch.sigmoid((t_tensor - self.branch_age) / width)
        if weight.dim() == 1 and z.dim() == 2:
            weight = weight.unsqueeze(-1)
        elif weight.dim() == 1 and z.dim() == 3:
            weight = weight.unsqueeze(-1).unsqueeze(-1)

        if self.condition_dim is not None and condition is not None:
            v_branch = self.branch_vfs[branch_idx](t, z, condition)
        else:
            v_branch = self.branch_vfs[branch_idx](t, z)
        return (1.0 - weight) * v_trunk + weight * v_branch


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
    return_history: bool = False,
):

    history: dict[str, list[float]] = {
        "pretrain_loss": [],
        "finetune_recon": [],
        "finetune_cov": [],
        "finetune_total": [],
    }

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
        elif cfg.model_type == "time_aware_mlp":
            model = ConditionedTimeAwareMLPAutoencoder(
                input_dim,
                conditions.shape[1],
                cfg.hidden_dim,
                ffn_multiplier=getattr(cfg, "ffn_multiplier", 4),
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
        elif cfg.model_type == "time_aware_mlp":
            model = TimeAwareMLPAutoencoder(
                input_dim,
                cfg.hidden_dim,
                ffn_multiplier=getattr(cfg, "ffn_multiplier", 4),
            )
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
            TimeAwareMLPAutoencoder,
            ConditionedTimeAwareAutoencoder,
            ConditionedTimeAwareTransformer,
            ConditionedTimeAwareMLPAutoencoder,
        ),
    )
    is_vae = isinstance(model, VariationalAutoencoder)

    def prepare_t(t):
        return t.unsqueeze(0).unsqueeze(-1) if is_transformer else t.unsqueeze(1)

    def prepare_x(x):
        return x.unsqueeze(0) if is_transformer else x

    batch_size = getattr(cfg, "batch_size", 64)

    # 1. Pre-training (Legacy support)
    if x_all is not None and t_all is not None and cfg.ae_pretrain_epochs > 0:
        opt_pre = optim.Adam(model.parameters(), lr=cfg.lr)
        model.train()
        t_all_2d = t_all.unsqueeze(1) if t_all.ndim == 1 else t_all
        if cfg.use_condition and conditions is not None:
            dataset_pre = TensorDataset(x_all, t_all_2d, conditions)
        else:
            dataset_pre = TensorDataset(x_all, t_all_2d)
        loader_pre = DataLoader(dataset_pre, batch_size=batch_size, shuffle=True)
        for _ in tqdm(range(cfg.ae_pretrain_epochs), desc="Autoencoder Pre-training"):
            epoch_losses = []
            for batch in loader_pre:
                opt_pre.zero_grad()
                xb = batch[0].to(device)
                tb = batch[1].to(device)
                cb = batch[2].to(device) if len(batch) > 2 else None
                if is_vae:
                    recon, mu, logvar, z = model(xb)
                    loss_recon = F.smooth_l1_loss(recon, xb)
                    loss_kl = (
                        -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / xb.size(0)
                    )
                    loss = loss_recon + 0.01 * loss_kl
                elif is_transformer:
                    xb_3d = xb.unsqueeze(0)
                    tb_3d = tb.unsqueeze(0)
                    if cfg.use_condition and cb is not None:
                        cb_3d = cb.unsqueeze(0)
                        z = model.encode(xb_3d, tb_3d, cb_3d)
                        recon = model.decode(z, cb_3d).squeeze(0)
                    else:
                        z = model.encode(xb_3d, tb_3d)
                        recon = model.decode(z).squeeze(0)
                    loss = F.smooth_l1_loss(recon, xb)
                else:
                    if cfg.use_condition and cb is not None:
                        z = model.encode(xb, cb)
                        recon = model.decode(z, cb)
                    else:
                        z = model.encode(xb, tb)
                        recon = model.decode(z)
                    loss = F.smooth_l1_loss(recon, xb)
                loss.backward()
                opt_pre.step()
                epoch_losses.append(float(loss.item()))
            history["pretrain_loss"].append(
                float(sum(epoch_losses) / len(epoch_losses)) if epoch_losses else 0.0
            )

    # 2. Fine-tuning
    opt_ft = optim.Adam(
        model.parameters(), lr=cfg.lr if cfg.ae_pretrain_epochs == 0 else cfg.lr / 10.0
    )
    model.train()
    n_epochs = cfg.ae_finetune_epochs if cfg.ae_finetune_epochs > 0 else cfg.epochs

    t_train_2d = t_train.unsqueeze(1) if t_train.ndim == 1 else t_train
    if cfg.use_condition and conditions is not None:
        dataset_ft = TensorDataset(x_train, t_train_2d, conditions)
    else:
        dataset_ft = TensorDataset(x_train, t_train_2d)
    loader_ft = DataLoader(dataset_ft, batch_size=batch_size, shuffle=True)

    for _ in tqdm(range(n_epochs), desc="Autoencoder Fine-tuning"):
        epoch_recon = []
        epoch_cov = []
        epoch_total = []
        for batch in loader_ft:
            opt_ft.zero_grad()
            xb = batch[0].to(device)
            tb = batch[1].to(device)
            cb = batch[2].to(device) if len(batch) > 2 else None
            if is_vae:
                recon, mu, logvar, z = model(xb)
                loss_recon = F.smooth_l1_loss(recon, xb)
                loss_kl = (
                    -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / xb.size(0)
                )
                loss = loss_recon + 0.01 * loss_kl
            elif is_transformer:
                xb_3d = xb.unsqueeze(0)
                tb_3d = tb.unsqueeze(0)
                if cfg.use_condition and cb is not None:
                    cb_3d = cb.unsqueeze(0)
                    z = model.encode(xb_3d, tb_3d, cb_3d)
                    recon = model.decode(z, cb_3d).squeeze(0)
                else:
                    z = model.encode(xb_3d, tb_3d)
                    recon = model.decode(z).squeeze(0)
                loss_recon = F.smooth_l1_loss(recon, xb)
                loss = loss_recon
            else:
                if cfg.use_condition and cb is not None:
                    z = model.encode(xb, cb)
                    recon = model.decode(z, cb)
                else:
                    z = model.encode(xb, tb)
                    recon = model.decode(z)
                loss_recon = F.smooth_l1_loss(recon, xb)
                loss = loss_recon

            cov_val = 0.0
            if cfg.use_covariance_loss:
                c_loss = correlation_preservation_loss(
                    recon,
                    xb,
                    cfg.cov_loss_weight,
                )
                cov_val = float(c_loss.item())
                loss = loss + c_loss

            if cfg.use_distribution_matching and not is_vae:
                z_flat = z.reshape(-1, z.shape[-1])
                z_target = torch.randn_like(z_flat)
                loss = loss + combined_distribution_matching_loss(
                    z_flat, z_target, mmd_weight=cfg.mmd_weight, swd_weight=cfg.swd_weight
                )

            loss.backward()
            opt_ft.step()
            epoch_recon.append(float(loss_recon.item()))
            epoch_cov.append(cov_val)
            epoch_total.append(float(loss.item()))

        history["finetune_recon"].append(
            float(sum(epoch_recon) / len(epoch_recon)) if epoch_recon else 0.0
        )
        history["finetune_cov"].append(
            float(sum(epoch_cov) / len(epoch_cov)) if epoch_cov else 0.0
        )
        history["finetune_total"].append(
            float(sum(epoch_total) / len(epoch_total)) if epoch_total else 0.0
        )

    model.eval()
    with torch.no_grad():
        xt = x_train.to(device)
        tt = t_train_2d.to(device)
        if is_transformer:
            xt_3d = xt.unsqueeze(0)
            tt_3d = tt.unsqueeze(0)
            if cfg.use_condition and conditions is not None:
                ct_3d = conditions.to(device).unsqueeze(0)
                z_train = (
                    model.encode(xt_3d, tt_3d, ct_3d)
                    .reshape(-1, cfg.hidden_dim)
                    .cpu()
                )
            else:
                z_train = model.encode(xt_3d, tt_3d).reshape(-1, cfg.hidden_dim).cpu()
        else:
            if is_vae:
                mu, _ = model.encode(xt)
                z_train = mu.cpu()
            elif cfg.use_condition and conditions is not None:
                z_train = (
                    model.encode(xt, conditions.to(device))
                    .reshape(-1, cfg.hidden_dim)
                    .cpu()
                )
            else:
                z_train = model.encode(xt, tt).reshape(-1, cfg.hidden_dim).cpu()

    if return_history:
        return model, z_train, history
    return model, z_train


def train_node(
    z0: torch.Tensor,
    t_obs: torch.Tensor,
    ot_trajs: torch.Tensor,
    cfg: NodeConfig,
    device: str = "cpu",
    conditions: torch.Tensor | None = None,
    return_history: bool = False,
):

    history: dict[str, list[float]] = {"loss": []}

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

    opt = optim.Adam(params, lr=float(cfg.lr))
    scheduler = None
    lr_sched_type = getattr(cfg, "lr_scheduler", "none").lower()
    if lr_sched_type == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg.epochs, eta_min=float(getattr(cfg, "lr_min", 1e-5))
        )
    elif lr_sched_type == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=10, min_lr=float(getattr(cfg, "lr_min", 1e-5))
        )
    node_vf.train()

    # Ensure ot_trajs is a 3D float tensor [T, N, D]
    if isinstance(ot_trajs, list):
        ot_trajs_tensor = torch.stack(
            [torch.as_tensor(x, dtype=torch.float32) for x in ot_trajs]
        )
    elif isinstance(ot_trajs, np.ndarray):
        ot_trajs_tensor = torch.as_tensor(ot_trajs, dtype=torch.float32)
    else:
        ot_trajs_tensor = ot_trajs.float()

    num_samples = z0.shape[0]
    batch_size = getattr(cfg, "batch_size", None)
    use_minibatch = (
        batch_size is not None and 0 < batch_size < num_samples
    )

    t_obs_dev = t_obs.to(device)
    ot_trajs_dev = ot_trajs_tensor.to(device)

    for _ in tqdm(range(cfg.epochs), desc=f"Training {cfg.model_type.upper()}"):
        epoch_losses: list[float] = []
        if use_minibatch:
            perm = torch.randperm(num_samples, device=device)
            for i in range(0, num_samples, batch_size):
                b_idx = perm[i : i + batch_size]
                b_idx_cpu = b_idx.cpu()
                z0_b = z0[b_idx_cpu].to(device)
                ot_trajs_b = ot_trajs_dev[:, b_idx, :]
                cond_b = (
                    conditions[b_idx_cpu].to(device)
                    if (cfg.use_condition and conditions is not None)
                    else None
                )

                opt.zero_grad()
                if cfg.use_condition and cond_b is not None:
                    runner = ConditionedODERunner(node_vf, cond_b)
                    pred_z = odeint(runner, z0_b, t_obs_dev, method=cfg.method)
                else:
                    pred_z = odeint(node_vf, z0_b, t_obs_dev, method=cfg.method)

                loss = F.smooth_l1_loss(pred_z, ot_trajs_b)

                if cfg.use_diversity_loss:
                    loss = loss + diversity_loss(
                        pred_z, z0_b, weight=cfg.diversity_weight
                    )

                if cfg.use_covariance_loss:
                    loss = loss + correlation_preservation_loss(
                        pred_z, ot_trajs_b, weight=cfg.cov_loss_weight
                    )

                if cfg.use_mmd_loss:
                    loss = loss + mmd_loss(
                        pred_z, ot_trajs_b, weight=cfg.mmd_loss_weight
                    )

                if cfg.use_swd_loss:
                    loss = loss + sliced_wasserstein_loss(
                        pred_z,
                        ot_trajs_b,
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
                    penalty = torch.norm(node_vf.fc.weight * (1.0 - prior_mask), p=1)
                    loss = loss + cfg.prior_penalty_weight * penalty

                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                epoch_losses.append(float(loss.item()))
        else:
            opt.zero_grad()
            cond_all = (
                conditions.to(device)
                if (cfg.use_condition and conditions is not None)
                else None
            )
            if cfg.use_condition and cond_all is not None:
                runner = ConditionedODERunner(node_vf, cond_all)
                pred_z = odeint(runner, z0.to(device), t_obs_dev, method=cfg.method)
            else:
                pred_z = odeint(node_vf, z0.to(device), t_obs_dev, method=cfg.method)
            loss = F.smooth_l1_loss(pred_z, ot_trajs_dev)

            if cfg.use_diversity_loss:
                loss = loss + diversity_loss(
                    pred_z, z0.to(device), weight=cfg.diversity_weight
                )

            if cfg.use_covariance_loss:
                loss = loss + correlation_preservation_loss(
                    pred_z, ot_trajs_dev, weight=cfg.cov_loss_weight
                )

            if cfg.use_mmd_loss:
                loss = loss + mmd_loss(
                    pred_z, ot_trajs_dev, weight=cfg.mmd_loss_weight
                )

            if cfg.use_swd_loss:
                loss = loss + sliced_wasserstein_loss(
                    pred_z,
                    ot_trajs_dev,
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
                penalty = torch.norm(node_vf.fc.weight * (1.0 - prior_mask), p=1)
                loss = loss + cfg.prior_penalty_weight * penalty

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        mean_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        history["loss"].append(mean_loss)

        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(mean_loss)
            else:
                scheduler.step()

    if return_history:
        return node_vf, history
    return node_vf


def simulate_sde(
    drift_fn: nn.Module,
    z0: torch.Tensor,
    t_continuous: torch.Tensor,
    branch_idx: int = 0,
    sigma: float = 0.05,
    condition: torch.Tensor | None = None,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Euler-Maruyama numerical simulation for SDE:
        dz = f(t, z) dt + sigma * dW_t
    Returns:
        traj: Tensor of shape [len(t_continuous), N, D]
    """
    z_curr = z0.clone().to(device)
    trajs = [z_curr.unsqueeze(0)]
    t_vals = t_continuous.to(device)
    cond_dev = condition.to(device) if condition is not None else None

    for i in range(len(t_vals) - 1):
        t_curr = t_vals[i]
        dt = (t_vals[i + 1] - t_curr).clamp(min=1e-5)
        sqrt_dt = torch.sqrt(dt)

        if hasattr(drift_fn, "branch_vfs"):
            if getattr(drift_fn, "condition_dim", None) is not None and cond_dev is not None:
                drift = drift_fn(t_curr, z_curr, condition=cond_dev, branch_idx=branch_idx)
            else:
                drift = drift_fn(t_curr, z_curr, branch_idx=branch_idx)
        elif cond_dev is not None and (getattr(drift_fn, "condition_dim", None) is not None or isinstance(drift_fn, ConditionedVectorFieldNet)):
            drift = drift_fn(t_curr, z_curr, cond_dev)
        else:
            drift = drift_fn(t_curr, z_curr)

        noise = torch.randn_like(z_curr)
        z_curr = z_curr + drift * dt + sigma * sqrt_dt * noise
        trajs.append(z_curr.unsqueeze(0))

    return torch.cat(trajs, dim=0)


def train_flow_matching(
    couplings: list[
        tuple[
            np.ndarray,
            np.ndarray,
            float,
            float,
            np.ndarray,
            np.ndarray | None,
            np.ndarray | None,
        ]
    ],
    cfg: NodeConfig,
    latent_dim: int,
    device: str = "cpu",
    conditions: torch.Tensor | None = None,
    return_history: bool = False,
) -> nn.Module | tuple[nn.Module, dict[str, list[float]]]:
    """
    Simulation-free Flow Matching / Schrödinger Bridge matching training routine
    with Chained Barycentric Trajectory Anchoring and Cohort Branch Splitting.
    Supports:
      - Axis 1: Standard OT-FM
      - Axis 2-A: Branched Mixture Vector Field (Trunk + Branches)
      - Axis 2-B: Branched Schrödinger Bridge (Brownian Bridge noise addition)
    """
    history: dict[str, list[float]] = {
        "loss": [],
        "branch0_loss": [],
        "branch1_loss": [],
        "branch_age_history": [],
    }

    is_branched = cfg.trajectory_mode in ("branched_mixture", "branched_sb")
    is_sb = cfg.trajectory_mode == "branched_sb"

    if is_branched:
        cond_dim = (
            conditions.shape[1]
            if (getattr(cfg, "use_condition", False) and conditions is not None)
            else None
        )
        model = BranchedVectorFieldNet(
            latent_dim=latent_dim,
            num_branches=cfg.num_branches,
            branch_age=cfg.branch_age,
            learnable_branch_age=getattr(cfg, "learnable_branch_age", True),
            transition_width=cfg.branch_transition_width,
            dropout_p=cfg.dropout_p,
            condition_dim=cond_dim,
        ).to(device)
    elif cfg.use_condition and conditions is not None:
        model = ConditionedVectorFieldNet(
            latent_dim=latent_dim,
            condition_dim=conditions.shape[1],
            dropout_p=cfg.dropout_p,
        ).to(device)
    else:
        model = VectorFieldNet(dim=latent_dim, dropout_p=cfg.dropout_p).to(device)

    optimizer = optim.Adam(model.parameters(), lr=float(cfg.lr))
    model.train()

    batch_size = getattr(cfg, "fm_batch_size", 256)
    sigma_sb = getattr(cfg, "sb_diffusion_scale", 0.05) if is_sb else 0.0

    for _ in tqdm(
        range(cfg.epochs),
        desc=f"Training Flow Matching ({cfg.trajectory_mode})",
    ):
        optimizer.zero_grad()
        epoch_loss = torch.tensor(0.0, device=device)
        ep_b0 = 0.0
        ep_b1 = 0.0

        for z1, z2, t1, t2, P, c1, c2 in couplings:
            n_pairs = min(max(32, batch_size // max(len(couplings), 1)), 512)
            n_pairs = min(n_pairs, P.size)

            flat_indices = np.random.choice(
                P.size, size=n_pairs, p=P.ravel()
            )
            idx_0, idx_1 = np.unravel_index(flat_indices, P.shape)

            z0_s = torch.tensor(z1[idx_0], dtype=torch.float32, device=device)
            z1_s = torch.tensor(z2[idx_1], dtype=torch.float32, device=device)
            dt = max(float(t2 - t1), 1e-4)

            tau = torch.rand(n_pairs, 1, device=device)
            t_interp = float(t1) + tau.squeeze(-1) * dt

            target_v = (z1_s - z0_s) / dt
            z_t = (1.0 - tau) * z0_s + tau * z1_s

            c0_s = None
            if c1 is not None and getattr(cfg, "use_condition", False):
                c0_s = torch.tensor(c1[idx_0], dtype=torch.float32, device=device)

            if is_sb and sigma_sb > 0:
                bridge_type = getattr(cfg, "sb_bridge_type", "standard").lower()
                if bridge_type == "normalized":
                    dt_ref = float(getattr(cfg, "sb_bridge_dt_ref", 4.0))
                    dt_eff = dt / (1.0 + dt / max(dt_ref, 1e-3))
                    bridge_std = sigma_sb * torch.sqrt(
                        tau * (1.0 - tau) * dt_eff + 1e-8
                    )
                elif bridge_type == "unit":
                    bridge_std = sigma_sb * torch.sqrt(
                        tau * (1.0 - tau) + 1e-8
                    )
                else:
                    bridge_std = sigma_sb * torch.sqrt(
                        tau * (1.0 - tau) * dt + 1e-8
                    )
                z_t = z_t + bridge_std * torch.randn_like(z_t)

            if is_branched:
                has_cond = getattr(model, "condition_dim", None) is not None and c0_s is not None
                cur_b_age = (
                    float(model.branch_age.item())
                    if hasattr(model, "branch_age")
                    else float(cfg.branch_age)
                )
                is_post_branch = float(t2) > (cur_b_age - float(cfg.branch_transition_width))

                if cfg.num_branches > 1 and is_post_branch:
                    # Break branch symmetry along the principal displacement axis without magic constants
                    disp = z1_s - z0_s
                    disp_c = disp - disp.mean(dim=0, keepdim=True)
                    v_axis = disp_c.mean(dim=0)
                    if torch.norm(v_axis) < 1e-6:
                        v_axis = torch.ones(latent_dim, device=device)
                    v_axis = v_axis / (torch.norm(v_axis) + 1e-8)
                    proj = disp_c @ v_axis
                    mask_b0 = proj >= 0
                    mask_b1 = ~mask_b0
                    if mask_b0.sum() == 0 or mask_b1.sum() == 0:
                        mask_b0 = torch.ones_like(proj, dtype=torch.bool)
                        mask_b1 = torch.ones_like(proj, dtype=torch.bool)

                    pred_v_0 = (
                        model(t_interp[mask_b0], z_t[mask_b0], condition=c0_s[mask_b0], branch_idx=0)
                        if has_cond
                        else model(t_interp[mask_b0], z_t[mask_b0], branch_idx=0)
                    )
                    pred_v_1 = (
                        model(t_interp[mask_b1], z_t[mask_b1], condition=c0_s[mask_b1], branch_idx=1)
                        if has_cond
                        else model(t_interp[mask_b1], z_t[mask_b1], branch_idx=1)
                    )
                    l0 = F.smooth_l1_loss(pred_v_0, target_v[mask_b0])
                    l1 = F.smooth_l1_loss(pred_v_1, target_v[mask_b1])
                    loss_step = 0.5 * (l0 + l1)
                    ep_b0 += float(l0.item())
                    ep_b1 += float(l1.item())
                else:
                    pred_v_0 = (
                        model(t_interp, z_t, condition=c0_s, branch_idx=0)
                        if has_cond
                        else model(t_interp, z_t, branch_idx=0)
                    )
                    l0 = F.smooth_l1_loss(pred_v_0, target_v)
                    loss_step = l0
                    ep_b0 += float(l0.item())
            elif getattr(cfg, "use_condition", False) and c0_s is not None:
                pred_v = model(t_interp, z_t, c0_s)
                loss_step = F.smooth_l1_loss(pred_v, target_v)
            else:
                pred_v = model(t_interp, z_t)
                loss_step = F.smooth_l1_loss(pred_v, target_v)

            epoch_loss = epoch_loss + loss_step / len(couplings)

        epoch_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        history["loss"].append(float(epoch_loss.item()))
        if is_branched:
            history["branch0_loss"].append(ep_b0 / max(len(couplings), 1))
            history["branch1_loss"].append(ep_b1 / max(len(couplings), 1))
            if hasattr(model, "branch_age"):
                history["branch_age_history"].append(float(model.branch_age.item()))

    if return_history:
        return model, history
    return model

