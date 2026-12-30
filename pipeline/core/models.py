from __future__ import annotations

import logging
import math
from typing import Any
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
from pipeline.core.ot import inverse_log_age, transform_to_log_age
from pipeline.utils.status import STATUS_DEGRADED, STATUS_FAILED, report_status
from .losses import (
    correlation_preservation_loss,
    combined_distribution_matching_loss,
    diversity_loss,
    mmd_loss,
    sliced_wasserstein_loss,
    trapping_sindy_penalty,
)

logger = logging.getLogger(__name__)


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


class ConditionedResidualBiasAutoencoder(nn.Module):
    """R6a: ConditionedAutoencoder with learnable per-region output bias skip decoupling static regional offsets."""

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
        self.region_bias = nn.Linear(condition_dim, input_dim, bias=False)
        nn.init.zeros_(self.region_bias.weight)

    def encode(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        x_centered = x - self.region_bias(condition)
        return self.encoder(torch.cat([x_centered, condition], dim=-1))

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, condition], dim=-1)) + self.region_bias(condition)


class ConditionedAffineAutoencoder(nn.Module):
    """R6b: ConditionedAutoencoder with learnable per-region affine (bounded scale + bias) head."""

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
        self.region_bias = nn.Linear(condition_dim, input_dim, bias=False)
        self.region_log_scale = nn.Linear(condition_dim, input_dim, bias=False)
        nn.init.zeros_(self.region_bias.weight)
        nn.init.zeros_(self.region_log_scale.weight)

    def encode(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        bias = self.region_bias(condition)
        inv_scale = torch.exp(-self.region_log_scale(condition).clamp(-0.5, 0.5))
        x_norm = (x - bias) * inv_scale
        return self.encoder(torch.cat([x_norm, condition], dim=-1))

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        bias = self.region_bias(condition)
        scale = torch.exp(self.region_log_scale(condition).clamp(-0.5, 0.5))
        return self.decoder(torch.cat([z, condition], dim=-1)) * scale + bias


class ConditionedFiLMAffineAutoencoder(nn.Module):
    """R6c: Pre-GELU regional FiLM modulation on LayerNorm(256) + learnable per-region output affine skip."""

    def __init__(self, input_dim: int, condition_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.enc_fc1 = nn.Linear(input_dim + condition_dim, 256)
        self.enc_ln = nn.LayerNorm(256)
        self.enc_film_gamma = nn.Linear(condition_dim, 256, bias=False)
        self.enc_film_beta = nn.Linear(condition_dim, 256, bias=False)
        self.enc_fc2 = nn.Linear(256, hidden_dim)

        self.dec_fc1 = nn.Linear(hidden_dim + condition_dim, 256)
        self.dec_ln = nn.LayerNorm(256)
        self.dec_film_gamma = nn.Linear(condition_dim, 256, bias=False)
        self.dec_film_beta = nn.Linear(condition_dim, 256, bias=False)
        self.dec_fc2 = nn.Linear(256, input_dim)

        self.region_bias = nn.Linear(condition_dim, input_dim, bias=False)
        self.region_log_scale = nn.Linear(condition_dim, input_dim, bias=False)
        for layer in (
            self.enc_film_gamma,
            self.enc_film_beta,
            self.dec_film_gamma,
            self.dec_film_beta,
            self.region_bias,
            self.region_log_scale,
        ):
            nn.init.zeros_(layer.weight)

    def encode(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        bias = self.region_bias(condition)
        inv_scale = torch.exp(-self.region_log_scale(condition).clamp(-0.5, 0.5))
        x_norm = (x - bias) * inv_scale
        h = self.enc_ln(self.enc_fc1(torch.cat([x_norm, condition], dim=-1)))
        h = h * (1.0 + self.enc_film_gamma(condition)) + self.enc_film_beta(condition)
        return self.enc_fc2(F.gelu(h))

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        h = self.dec_ln(self.dec_fc1(torch.cat([z, condition], dim=-1)))
        h = h * (1.0 + self.dec_film_gamma(condition)) + self.dec_film_beta(condition)
        out = self.dec_fc2(F.gelu(h))
        bias = self.region_bias(condition)
        scale = torch.exp(self.region_log_scale(condition).clamp(-0.5, 0.5))
        return out * scale + bias


class ConditionedEmpiricalRevINAutoencoder(nn.Module):
    """
    Empirical Region-Conditioned Reversible Normalization (Region-RevIN) Autoencoder.

    Decouples static anatomical region location (mu_r) and optional scale (sigma_r), initialized
    strictly from training-set per-region statistics (zero holdout leakage) and persisted as
    state_dict buffers for exact zero-shot regional & unseen-donor rollout.
    """

    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        hidden_dim: int = 64,
        use_scale: bool = True,
        learnable_residual: bool = False,
    ):
        super().__init__()
        self.use_scale = bool(use_scale)
        self.learnable_residual = bool(learnable_residual)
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
        self.register_buffer("region_mean", torch.zeros(condition_dim, input_dim))
        self.register_buffer("region_scale", torch.ones(condition_dim, input_dim))
        if self.learnable_residual:
            self.res_bias = nn.Linear(condition_dim, input_dim, bias=False)
            self.res_log_scale = nn.Linear(condition_dim, input_dim, bias=False)
            nn.init.zeros_(self.res_bias.weight)
            nn.init.zeros_(self.res_log_scale.weight)

    @torch.no_grad()
    def fit_region_stats(self, x_train: torch.Tensor, conditions: torch.Tensor) -> None:
        """Compute empirical per-region mean & clamped SD strictly on training samples."""
        x_cpu = x_train.detach().float()
        c_cpu = conditions.detach().float()
        glob_mean = x_cpu.mean(dim=0)
        glob_std = x_cpu.std(dim=0, unbiased=False).clamp(min=0.25, max=2.5)
        n_cond = c_cpu.shape[1]
        means = []
        scales = []
        for r in range(n_cond):
            mask = c_cpu[:, r] > 0.5
            if int(mask.sum().item()) >= 2:
                means.append(x_cpu[mask].mean(dim=0))
                if self.use_scale:
                    scales.append(x_cpu[mask].std(dim=0, unbiased=False).clamp(min=0.25, max=2.5))
                else:
                    scales.append(torch.ones_like(glob_std))
            else:
                means.append(glob_mean)
                scales.append(glob_std if self.use_scale else torch.ones_like(glob_std))
        self.region_mean.copy_(torch.stack(means, dim=0).to(self.region_mean.device))
        self.region_scale.copy_(torch.stack(scales, dim=0).to(self.region_scale.device))

    def _effective_stats(self, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c_sum = condition.sum(dim=-1, keepdim=True)
        c_norm = torch.where(c_sum > 1e-6, condition / c_sum.clamp(min=1e-6), condition)
        mean = c_norm @ self.region_mean
        scale = (c_norm @ self.region_scale).clamp(min=0.25)
        if self.learnable_residual:
            mean = mean + self.res_bias(c_norm)
            if self.use_scale:
                scale = scale * torch.exp(self.res_log_scale(c_norm).clamp(-0.5, 0.5))
        return mean, scale

    def encode(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        mean, scale = self._effective_stats(condition)
        x_norm = (x - mean) / scale
        return self.encoder(torch.cat([x_norm, condition], dim=-1))

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        mean, scale = self._effective_stats(condition)
        return self.decoder(torch.cat([z, condition], dim=-1)) * scale + mean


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
        h3 = F.gelu(self.fc3(z))
        return self.fc4(h3)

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

    def __init__(
        self,
        dim: int,
        dropout_p: float = 0.1,
        hidden_dim: int = 64,
        t_min_ref: float = -0.5,
    ):
        super().__init__()
        self.dim = dim
        self.dropout_p = dropout_p
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, dim),
        )
        self.register_buffer(
            "_t_min_ref", torch.tensor(float(t_min_ref), dtype=torch.float32)
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        if prefix + "_t_min_ref" not in state_dict and hasattr(self, "_t_min_ref"):
            state_dict[prefix + "_t_min_ref"] = self._t_min_ref.clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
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
        t_min_ref: float = -0.5,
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
        self.register_buffer(
            "_t_min_ref", torch.tensor(float(t_min_ref), dtype=torch.float32)
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        if prefix + "_t_min_ref" not in state_dict and hasattr(self, "_t_min_ref"):
            state_dict[prefix + "_t_min_ref"] = self._t_min_ref.clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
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
        t_min_ref: float = -0.5,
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
                t_min_ref=t_min_ref,
            )
            self.branch_vfs = nn.ModuleList(
                [
                    ConditionedVectorFieldNet(
                        latent_dim=latent_dim,
                        condition_dim=condition_dim,
                        dropout_p=dropout_p,
                        t_min_ref=t_min_ref,
                    )
                    for _ in range(num_branches)
                ]
            )
        else:
            self.trunk_vf = VectorFieldNet(
                dim=latent_dim, dropout_p=dropout_p, t_min_ref=t_min_ref
            )
            self.branch_vfs = nn.ModuleList(
                [
                    VectorFieldNet(
                        dim=latent_dim, dropout_p=dropout_p, t_min_ref=t_min_ref
                    )
                    for _ in range(num_branches)
                ]
            )
        self.register_buffer(
            "_t_min_ref", torch.tensor(float(t_min_ref), dtype=torch.float32)
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        if prefix + "_t_min_ref" not in state_dict and hasattr(self, "_t_min_ref"):
            state_dict[prefix + "_t_min_ref"] = self._t_min_ref.clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(
        self,
        t: torch.Tensor | float,
        z: torch.Tensor,
        condition: torch.Tensor | None = None,
        branch_idx: int = 0,
        detach_branch_age: bool = False,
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
        b_age = self.branch_age.detach() if detach_branch_age else self.branch_age
        u = (t_tensor - b_age) / width
        weight = torch.sigmoid(u) * torch.clamp((u + 6.0) / 6.0, 0.0, 1.0)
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


class NeuralSDE(nn.Module):
    """Latent Neural SDE with state-dependent drift and diffusion networks."""

    def __init__(
        self,
        latent_dim: int,
        dropout_p: float = 0.1,
        condition_dim: int | None = None,
        t_min_ref: float = -0.5,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        if condition_dim is not None and condition_dim > 0:
            self.drift_net = ConditionedVectorFieldNet(
                latent_dim=latent_dim,
                condition_dim=condition_dim,
                dropout_p=dropout_p,
                t_min_ref=t_min_ref,
            )
        else:
            self.drift_net = VectorFieldNet(
                dim=latent_dim,
                dropout_p=dropout_p,
                t_min_ref=t_min_ref,
            )
        self.diffusion_net = DiffusionNet(dim=latent_dim, dropout_p=dropout_p)
        nn.init.constant_(self.diffusion_net.net[3].bias, -1.2)
        self.register_buffer(
            "_t_min_ref", torch.tensor(float(t_min_ref), dtype=torch.float32)
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        if prefix + "_t_min_ref" not in state_dict and hasattr(self, "_t_min_ref"):
            state_dict[prefix + "_t_min_ref"] = self._t_min_ref.clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(
        self,
        t: torch.Tensor | float,
        z: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.condition_dim is not None and condition is not None:
            return self.drift_net(t, z, condition)
        return self.drift_net(t, z)

    def diffusion(self, t: torch.Tensor | float, z: torch.Tensor) -> torch.Tensor:
        return self.diffusion_net(t, z)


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
    def __init__(
        self,
        num_genes: int,
        hill_n: float = 2.0,
        hill_k: float = 1.0,
        t_min_ref: float = -0.5,
    ):
        super().__init__()
        # Dynamic GRN weights
        self.fc = nn.Linear(num_genes, num_genes, bias=False)
        self.hill = HillActivation(n=hill_n, k=hill_k)
        # Degradation rate
        self.decay = nn.Parameter(torch.ones(num_genes) * 0.1)
        self.register_buffer(
            "_t_min_ref", torch.tensor(float(t_min_ref), dtype=torch.float32)
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        if prefix + "_t_min_ref" not in state_dict and hasattr(self, "_t_min_ref"):
            state_dict[prefix + "_t_min_ref"] = self._t_min_ref.clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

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
        elif cfg.model_type == "region_bias":
            model = ConditionedResidualBiasAutoencoder(
                input_dim, conditions.shape[1], cfg.hidden_dim
            )
        elif cfg.model_type == "region_affine":
            model = ConditionedAffineAutoencoder(
                input_dim, conditions.shape[1], cfg.hidden_dim
            )
        elif cfg.model_type == "region_film_affine":
            model = ConditionedFiLMAffineAutoencoder(
                input_dim, conditions.shape[1], cfg.hidden_dim
            )
        elif cfg.model_type in ("region_revin_mean", "region_revin_affine", "region_revin_tunable"):
            model = ConditionedEmpiricalRevINAutoencoder(
                input_dim,
                conditions.shape[1],
                cfg.hidden_dim,
                use_scale=(cfg.model_type != "region_revin_mean"),
                learnable_residual=(cfg.model_type == "region_revin_tunable"),
            )
            model.fit_region_stats(x_train, conditions)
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

    def _build_ae_loader(dataset: TensorDataset, cond_tensor: torch.Tensor | None) -> DataLoader:
        if (
            getattr(cfg, "region_balanced_sampling", False)
            and cfg.use_condition
            and cond_tensor is not None
            and cond_tensor.ndim == 2
            and cond_tensor.shape[1] > 1
        ):
            reg_ids = cond_tensor.argmax(dim=1).cpu().numpy()
            counts = np.bincount(reg_ids, minlength=cond_tensor.shape[1]).astype(np.float64)
            inv_w = np.where(counts > 0, 1.0 / np.maximum(counts, 1.0), 0.0)
            sample_w = torch.as_tensor(inv_w[reg_ids], dtype=torch.double)
            sampler = torch.utils.data.WeightedRandomSampler(
                weights=sample_w,
                num_samples=len(dataset),
                replacement=True,
            )
            return DataLoader(dataset, batch_size=batch_size, sampler=sampler)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 1. Pre-training (Legacy support)
    if x_all is not None and t_all is not None and cfg.ae_pretrain_epochs > 0:
        opt_pre = optim.Adam(model.parameters(), lr=cfg.lr)
        model.train()
        t_all_2d = t_all.unsqueeze(1) if t_all.ndim == 1 else t_all
        if cfg.use_condition and conditions is not None:
            dataset_pre = TensorDataset(x_all, t_all_2d, conditions)
        else:
            dataset_pre = TensorDataset(x_all, t_all_2d)
        loader_pre = _build_ae_loader(dataset_pre, conditions)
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
    loader_ft = _build_ae_loader(dataset_ft, conditions)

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


def _build_lr_scheduler(
    optimizer: optim.Optimizer, cfg: NodeConfig
) -> tuple[Any, int]:
    warmup_epochs = max(0, int(getattr(cfg, "warmup_epochs", 0)))
    for group in optimizer.param_groups:
        group["initial_lr"] = float(group["lr"])

    lr_sched_type = getattr(cfg, "lr_scheduler", "none").lower()
    lr_min = float(getattr(cfg, "lr_min", 1e-5))
    scheduler: Any = None
    if lr_sched_type == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(cfg.epochs) - warmup_epochs),
            eta_min=lr_min,
        )
    elif lr_sched_type == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=lr_min,
        )
    return scheduler, warmup_epochs


def _apply_epoch_warmup(
    optimizer: optim.Optimizer, ep: int, warmup_epochs: int
) -> None:
    if warmup_epochs > 0 and ep < warmup_epochs:
        scale = float(ep + 1) / float(warmup_epochs + 1)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * scale
    elif warmup_epochs > 0 and ep == warmup_epochs:
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"]


def _step_lr_scheduler(
    scheduler: Any, ep: int, warmup_epochs: int, metric: float
) -> None:
    if scheduler is not None and ep >= warmup_epochs:
        if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(metric)
        else:
            scheduler.step()


def _to_ot_trajs_tensor(ot_trajs: torch.Tensor | list | np.ndarray) -> torch.Tensor:
    if isinstance(ot_trajs, list):
        return torch.stack(
            [torch.as_tensor(x, dtype=torch.float32) for x in ot_trajs]
        )
    if isinstance(ot_trajs, np.ndarray):
        return torch.as_tensor(ot_trajs, dtype=torch.float32)
    return ot_trajs.float()


def _sde_rollout_and_loss(
    model: NeuralSDE,
    b_z0: torch.Tensor,
    b_targets: torch.Tensor,
    t_obs_dev: torch.Tensor,
    b_cond: torch.Tensor | None,
    cfg: NodeConfig,
    latent_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    k_particles = max(4, min(int(getattr(cfg, "sde_num_samples", 8)), 16))
    if k_particles % 2 == 1:
        k_particles += 1
    half_k = k_particles // 2
    b_bsz = b_z0.shape[0]
    device = b_z0.device

    z_curr = (
        b_z0.unsqueeze(0)
        .expand(k_particles, b_bsz, latent_dim)
        .reshape(k_particles * b_bsz, latent_dim)
    )
    cond_rep = (
        b_cond.unsqueeze(0)
        .expand(k_particles, b_bsz, b_cond.shape[-1])
        .reshape(k_particles * b_bsz, b_cond.shape[-1])
        if b_cond is not None
        else None
    )

    traj_list = [z_curr.reshape(k_particles, b_bsz, latent_dim)]
    diff_sq_list: list[torch.Tensor] = []

    total_span = (
        max(float((t_obs_dev[-1] - t_obs_dev[0]).item()), 1e-4)
        if len(t_obs_dev) > 1
        else 1.0
    )
    ref_max_dt = max(total_span / 25.0, 1e-4)

    for i in range(len(t_obs_dev) - 1):
        t_c = float(t_obs_dev[i].item())
        t_n = float(t_obs_dev[i + 1].item())
        dt_total = t_n - t_c
        if dt_total <= 0:
            traj_list.append(z_curr.reshape(k_particles, b_bsz, latent_dim))
            continue
        n_sub = max(1, min(8, int(math.ceil(dt_total / ref_max_dt))))
        dt_sub = dt_total / n_sub
        sqrt_dt = math.sqrt(dt_sub)

        for s_idx in range(n_sub):
            t_sub_t = torch.tensor(
                t_c + s_idx * dt_sub, device=device, dtype=z_curr.dtype
            )
            v = model(t_sub_t, z_curr, cond_rep)
            g = model.diffusion(t_sub_t, z_curr)
            diff_sq_list.append((g ** 2).mean())
            eps_half = torch.randn(
                half_k, b_bsz, latent_dim, device=device, dtype=z_curr.dtype
            )
            noise = torch.cat([eps_half, -eps_half], dim=0).reshape(
                k_particles * b_bsz, latent_dim
            )
            z_curr = z_curr + v * dt_sub + g * sqrt_dt * noise

        traj_list.append(z_curr.reshape(k_particles, b_bsz, latent_dim))

    pred_particles = torch.stack(traj_list, dim=0)  # [T, K, B, D]
    pred_mean = pred_particles.mean(dim=1)  # [T, B, D]
    loss_mean = F.mse_loss(pred_mean, b_targets)

    if len(t_obs_dev) > 1:
        target_std = torch.sqrt(b_targets[1:].var(dim=1, unbiased=False) + 1e-8)
        pred_flat = pred_particles[1:].reshape(
            len(t_obs_dev) - 1, k_particles * b_bsz, latent_dim
        )
        pred_std = torch.sqrt(pred_flat.var(dim=1, unbiased=False) + 1e-8)
        loss_std = F.mse_loss(pred_std, target_std)

        num_proj = 16
        thetas = torch.randn(latent_dim, num_proj, device=device, dtype=b_z0.dtype)
        thetas = thetas / (torch.norm(thetas, dim=0, keepdim=True) + 1e-8)
        proj_p = torch.sort(torch.matmul(pred_flat, thetas), dim=1)[0]
        targ_rep = b_targets[1:].repeat(1, k_particles, 1)
        proj_t = torch.sort(torch.matmul(targ_rep, thetas), dim=1)[0]
        loss_swd = F.mse_loss(proj_p, proj_t)

        diff_energy = (
            torch.stack(diff_sq_list).mean()
            if diff_sq_list
            else torch.tensor(0.0, device=device)
        )
        disp_weight = max(float(getattr(cfg, "sde_diffusion_weight", 0.1)), 0.5)
        loss = loss_mean + disp_weight * (loss_std + loss_swd) + 1e-3 * diff_energy
    else:
        loss = loss_mean

    return pred_mean, loss


def train_node(
    z0: torch.Tensor | list | np.ndarray | None = None,
    t_obs: torch.Tensor | None = None,
    ot_trajs: torch.Tensor | list | np.ndarray | NodeConfig | None = None,
    cfg: NodeConfig | int | None = None,
    device: str = "cpu",
    conditions: torch.Tensor | None = None,
    return_history: bool = False,
    t_min_ref: float | None = None,
    latent_dim: int | None = None,
    prior_mask: torch.Tensor | None = None,
):
    if isinstance(ot_trajs, NodeConfig):
        # Support shorthand (ot_trajs, t_obs, cfg, latent_dim, ...) signature
        actual_cfg: NodeConfig = ot_trajs
        if isinstance(cfg, int):
            latent_dim = cfg
        if z0 is None:
            raise ValueError("ot_trajs must be provided when calling train_node.")
        ot_trajs_tensor = _to_ot_trajs_tensor(z0)
        z0_tensor = ot_trajs_tensor[0]
        if (
            conditions is not None
            and prior_mask is None
            and actual_cfg.model_type == "phoenix"
            and not getattr(actual_cfg, "use_condition", False)
            and conditions.ndim == 2
            and conditions.shape[0] == conditions.shape[1] == z0_tensor.shape[1]
        ):
            prior_mask = conditions
            conditions = None
    else:
        if not isinstance(cfg, NodeConfig):
            raise ValueError("cfg (NodeConfig) must be provided to train_node.")
        actual_cfg = cfg
        if ot_trajs is None:
            raise ValueError("ot_trajs must be provided to train_node.")
        ot_trajs_tensor = _to_ot_trajs_tensor(ot_trajs)
        if z0 is None:
            z0_tensor = ot_trajs_tensor[0]
        else:
            z0_tensor = torch.as_tensor(z0, dtype=torch.float32)

    if t_obs is None:
        raise ValueError("t_obs must be provided to train_node.")
    t_obs = torch.as_tensor(t_obs, dtype=torch.float32)

    if latent_dim is None:
        latent_dim = int(z0_tensor.shape[1])

    history: dict[str, list[float]] = {"loss": [], "lr": []}
    t_min_val = (
        float(t_min_ref)
        if t_min_ref is not None
        else float(t_obs.min().item())
    )
    cond_dim = (
        conditions.shape[1]
        if (actual_cfg.use_condition and conditions is not None)
        else None
    )

    is_sde_model = actual_cfg.model_type == "sde"
    if is_sde_model:
        node_vf: nn.Module = NeuralSDE(
            latent_dim=latent_dim,
            dropout_p=actual_cfg.dropout_p,
            condition_dim=cond_dim,
            t_min_ref=t_min_val,
        ).to(device)
    elif actual_cfg.use_condition and conditions is not None:
        node_vf = ConditionedVectorFieldNet(
            latent_dim=latent_dim,
            condition_dim=conditions.shape[1],
            dropout_p=actual_cfg.dropout_p,
            t_min_ref=t_min_val,
        ).to(device)
    elif actual_cfg.model_type == "phoenix":
        node_vf = PHOENIX_ODEFunc(
            num_genes=latent_dim, hill_n=actual_cfg.hill_n, hill_k=actual_cfg.hill_k
        ).to(device)
        node_vf.register_buffer(
            "_t_min_ref",
            torch.tensor(float(t_min_val), dtype=torch.float32, device=device),
        )
    else:
        node_vf = VectorFieldNet(
            dim=latent_dim,
            dropout_p=actual_cfg.dropout_p,
            t_min_ref=t_min_val,
        ).to(device)

    params = list(node_vf.parameters())

    # Load prior mask for PHOENIX soft constraints
    if prior_mask is not None:
        prior_mask = prior_mask.to(device)
    elif actual_cfg.model_type == "phoenix" and actual_cfg.prior_network_mask_path:
        try:
            mask_df = pd.read_csv(actual_cfg.prior_network_mask_path, index_col=0)
            prior_mask = torch.tensor(mask_df.values, dtype=torch.float32).to(device)
        except FileNotFoundError as e:
            report_status(
                "models.train_node",
                STATUS_FAILED,
                f"Configured prior_network_mask_path not found: {actual_cfg.prior_network_mask_path}",
                fallback_used=False,
                fallback_reason="missing_prior_network_mask",
                logger_obj=logger,
            )
            raise FileNotFoundError(
                f"Configured prior_network_mask_path not found: {actual_cfg.prior_network_mask_path}"
            ) from e
        except Exception as e:
            report_status(
                "models.train_node",
                STATUS_FAILED,
                f"Failed to load prior network mask from {actual_cfg.prior_network_mask_path}: {e}",
                fallback_used=False,
                fallback_reason="invalid_prior_network_mask",
                logger_obj=logger,
            )
            raise RuntimeError(
                f"Failed to load prior network mask from {actual_cfg.prior_network_mask_path}: {e}"
            ) from e

    opt = optim.Adam(params, lr=float(actual_cfg.lr))
    scheduler, warmup_epochs = _build_lr_scheduler(opt, actual_cfg)
    node_vf.train()

    num_samples = z0_tensor.shape[0]
    batch_size = getattr(actual_cfg, "batch_size", None)
    use_minibatch = batch_size is not None and 0 < batch_size < num_samples

    t_obs_dev = t_obs.to(device)
    ot_trajs_dev = ot_trajs_tensor.to(device)

    for ep in tqdm(
        range(actual_cfg.epochs), desc=f"Training {actual_cfg.model_type.upper()}"
    ):
        _apply_epoch_warmup(opt, ep, warmup_epochs)
        history["lr"].append(float(opt.param_groups[0]["lr"]))
        epoch_losses: list[float] = []

        if use_minibatch:
            perm = torch.randperm(num_samples, device=device)
            for i in range(0, num_samples, batch_size):
                b_idx = perm[i : i + batch_size]
                b_idx_cpu = b_idx.cpu()
                z0_b = z0_tensor[b_idx_cpu].to(device)
                ot_trajs_b = ot_trajs_dev[:, b_idx, :]
                cond_b = (
                    conditions[b_idx_cpu].to(device)
                    if (actual_cfg.use_condition and conditions is not None)
                    else None
                )

                opt.zero_grad()
                if is_sde_model and isinstance(node_vf, NeuralSDE):
                    pred_z, loss = _sde_rollout_and_loss(
                        node_vf,
                        z0_b,
                        ot_trajs_b,
                        t_obs_dev,
                        cond_b,
                        actual_cfg,
                        latent_dim,
                    )
                else:
                    if actual_cfg.use_condition and cond_b is not None:
                        runner = ConditionedODERunner(node_vf, cond_b)
                        pred_z = odeint(
                            runner, z0_b, t_obs_dev, method=actual_cfg.method
                        )
                    else:
                        pred_z = odeint(
                            node_vf, z0_b, t_obs_dev, method=actual_cfg.method
                        )
                    loss = F.smooth_l1_loss(pred_z, ot_trajs_b)

                if actual_cfg.use_diversity_loss:
                    loss = loss + diversity_loss(
                        pred_z, z0_b, weight=actual_cfg.diversity_weight
                    )

                if actual_cfg.use_covariance_loss:
                    loss = loss + correlation_preservation_loss(
                        pred_z, ot_trajs_b, weight=actual_cfg.cov_loss_weight
                    )

                if actual_cfg.use_mmd_loss:
                    loss = loss + mmd_loss(
                        pred_z, ot_trajs_b, weight=actual_cfg.mmd_loss_weight
                    )

                if actual_cfg.use_swd_loss:
                    loss = loss + sliced_wasserstein_loss(
                        pred_z,
                        ot_trajs_b,
                        n_projections=actual_cfg.swd_projections,
                        weight=actual_cfg.swd_loss_weight,
                    )

                if actual_cfg.trapping_enabled:
                    loss = loss + trapping_sindy_penalty(
                        pred_z,
                        margin=actual_cfg.trapping_margin,
                        weight=actual_cfg.trapping_weight,
                    )

                if actual_cfg.model_type == "phoenix" and prior_mask is not None:
                    penalty = torch.norm(node_vf.fc.weight * (1.0 - prior_mask), p=1)
                    loss = loss + actual_cfg.prior_penalty_weight * penalty

                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                epoch_losses.append(float(loss.item()))
        else:
            opt.zero_grad()
            z0_dev = z0_tensor.to(device)
            cond_all = (
                conditions.to(device)
                if (actual_cfg.use_condition and conditions is not None)
                else None
            )
            if is_sde_model and isinstance(node_vf, NeuralSDE):
                pred_z, loss = _sde_rollout_and_loss(
                    node_vf,
                    z0_dev,
                    ot_trajs_dev,
                    t_obs_dev,
                    cond_all,
                    actual_cfg,
                    latent_dim,
                )
            else:
                if actual_cfg.use_condition and cond_all is not None:
                    runner = ConditionedODERunner(node_vf, cond_all)
                    pred_z = odeint(
                        runner, z0_dev, t_obs_dev, method=actual_cfg.method
                    )
                else:
                    pred_z = odeint(
                        node_vf, z0_dev, t_obs_dev, method=actual_cfg.method
                    )
                loss = F.smooth_l1_loss(pred_z, ot_trajs_dev)

            if actual_cfg.use_diversity_loss:
                loss = loss + diversity_loss(
                    pred_z, z0_dev, weight=actual_cfg.diversity_weight
                )

            if actual_cfg.use_covariance_loss:
                loss = loss + correlation_preservation_loss(
                    pred_z, ot_trajs_dev, weight=actual_cfg.cov_loss_weight
                )

            if actual_cfg.use_mmd_loss:
                loss = loss + mmd_loss(
                    pred_z, ot_trajs_dev, weight=actual_cfg.mmd_loss_weight
                )

            if actual_cfg.use_swd_loss:
                loss = loss + sliced_wasserstein_loss(
                    pred_z,
                    ot_trajs_dev,
                    n_projections=actual_cfg.swd_projections,
                    weight=actual_cfg.swd_loss_weight,
                )

            if actual_cfg.trapping_enabled:
                loss = loss + trapping_sindy_penalty(
                    pred_z,
                    margin=actual_cfg.trapping_margin,
                    weight=actual_cfg.trapping_weight,
                )

            if actual_cfg.model_type == "phoenix" and prior_mask is not None:
                penalty = torch.norm(node_vf.fc.weight * (1.0 - prior_mask), p=1)
                loss = loss + actual_cfg.prior_penalty_weight * penalty

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            epoch_losses.append(float(loss.item()))

        mean_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        history["loss"].append(mean_loss)
        _step_lr_scheduler(scheduler, ep, warmup_epochs, mean_loss)

    if return_history:
        return node_vf, history
    return node_vf


def simulate_sde(
    model: nn.Module | None = None,
    z0: torch.Tensor | None = None,
    t_span: torch.Tensor | None = None,
    branch_idx: int = 0,
    sigma: float = 0.05,
    condition: torch.Tensor | None = None,
    device: str = "cpu",
    max_dt: float | None = None,
    *,
    drift_fn: nn.Module | None = None,
    t_continuous: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Euler-Maruyama numerical simulation for SDE with optional substepping:
        dz = f(t, z) dt + g(t, z) dW_t
    Returns:
        traj: Tensor of shape [len(t_span), N, D]
    """
    if model is None:
        model = drift_fn
    if t_span is None:
        t_span = t_continuous
    if model is None or z0 is None or t_span is None:
        raise ValueError(
            "simulate_sde requires model (or drift_fn), z0, and t_span (or t_continuous)."
        )

    z_curr = z0.clone().to(device)
    if len(t_span) == 0:
        return torch.empty((0, *z_curr.shape), device=device, dtype=z_curr.dtype)

    traj = [z_curr]
    t_vals = t_span.to(device=device, dtype=z_curr.dtype)
    cond_dev = (
        condition.to(device=device, dtype=z_curr.dtype)
        if condition is not None
        else None
    )
    has_state_diffusion = isinstance(model, NeuralSDE) or hasattr(model, "diffusion")
    is_branched_model = isinstance(model, BranchedVectorFieldNet) or hasattr(
        model, "branch_vfs"
    )
    has_cond_model = getattr(model, "condition_dim", None) is not None or isinstance(
        model, ConditionedVectorFieldNet
    )

    for i in range(len(t_vals) - 1):
        t_curr = float(t_vals[i].item())
        t_next = float(t_vals[i + 1].item())
        dt_total = t_next - t_curr
        if dt_total <= 0:
            traj.append(z_curr)
            continue

        if max_dt is not None and max_dt > 0 and dt_total > max_dt:
            n_sub = max(1, int(math.ceil(dt_total / max_dt)))
        else:
            n_sub = 1
        dt_sub = dt_total / n_sub
        sqrt_dt_sub = math.sqrt(dt_sub)

        for k in range(n_sub):
            t_sub_t = torch.tensor(
                t_curr + k * dt_sub, device=device, dtype=z_curr.dtype
            )
            if is_branched_model:
                if (
                    getattr(model, "condition_dim", None) is not None
                    and cond_dev is not None
                ):
                    v = model(
                        t_sub_t, z_curr, condition=cond_dev, branch_idx=branch_idx
                    )
                else:
                    v = model(t_sub_t, z_curr, branch_idx=branch_idx)
            elif cond_dev is not None and has_cond_model:
                v = model(t_sub_t, z_curr, cond_dev)
            else:
                v = model(t_sub_t, z_curr)

            noise = torch.randn_like(z_curr)
            if has_state_diffusion:
                g = model.diffusion(t_sub_t, z_curr)
                z_curr = z_curr + v * dt_sub + g * sqrt_dt_sub * noise
            else:
                z_curr = z_curr + v * dt_sub + sigma * sqrt_dt_sub * noise

        traj.append(z_curr)

    return torch.stack(traj, dim=0)


def _sample_coupling_indices(
    P: np.ndarray, n_samples: int, rng: np.random.RandomState | None = None
) -> tuple[np.ndarray, np.ndarray]:
    p_flat = np.asarray(P, dtype=np.float64).ravel()
    p_sum = float(p_flat.sum())
    if p_sum <= 0.0 or not np.isfinite(p_sum):
        report_status(
            "models._sample_coupling_indices",
            STATUS_DEGRADED,
            f"OT coupling matrix had invalid total mass (p_sum={p_sum}); falling back to uniform sampling.",
            fallback_used=True,
            fallback_reason="nonpositive_or_nonfinite_coupling_mass",
            logger_obj=logger,
        )
        p_flat = np.full(P.size, 1.0 / max(P.size, 1), dtype=np.float64)
    else:
        p_flat = p_flat / p_sum
    if rng is not None:
        flat_indices = rng.choice(P.size, size=n_samples, p=p_flat)
    else:
        flat_indices = np.random.choice(P.size, size=n_samples, p=p_flat)
    return np.unravel_index(flat_indices, P.shape)


def _compute_split_gain(
    proj_t: torch.Tensor, cond_t: torch.Tensor | None = None
) -> float:
    """
    Computes 1D Two-way Split Gain eta = SSB / SST along the principal velocity projection.
    For unimodal Gaussian distributions, eta ~ 2/pi ~ 0.6366. For true bifurcations, eta -> 1.0.
    Supports pooling condition-wise between-split variance when condition matrix is provided,
    requiring >= 4 samples per subgroup (and >= 2 qualifying groups covering >= 50% of samples)
    to avoid small-sample inflation (e.g., eta = 1.0 for n_sub = 2).
    """
    if (
        cond_t is not None
        and cond_t.ndim == 2
        and cond_t.shape[0] == proj_t.shape[0]
        and cond_t.shape[1] > 1
    ):
        labels = cond_t.argmax(dim=-1)
        tot_ssb = torch.tensor(0.0, device=proj_t.device)
        tot_sst = torch.tensor(0.0, device=proj_t.device)
        n_qualifying_groups = 0
        n_qualifying_samples = 0
        for lbl in torch.unique(labels):
            m = labels == lbl
            p_sub = proj_t[m]
            if p_sub.numel() >= 4:
                n_qualifying_groups += 1
                n_qualifying_samples += int(p_sub.numel())
                mu = p_sub.mean()
                sst = ((p_sub - mu) ** 2).sum()
                m0 = p_sub >= 0
                m1 = ~m0
                if m0.sum() > 0 and m1.sum() > 0:
                    mu0 = p_sub[m0].mean()
                    mu1 = p_sub[m1].mean()
                    ssb = m0.sum() * ((mu0 - mu) ** 2) + m1.sum() * ((mu1 - mu) ** 2)
                else:
                    ssb = torch.tensor(0.0, device=proj_t.device)
                tot_ssb = tot_ssb + ssb
                tot_sst = tot_sst + sst
        if (
            n_qualifying_groups >= 2
            and n_qualifying_samples >= 0.5 * proj_t.numel()
            and tot_sst.item() > 1e-8
        ):
            return float((tot_ssb / (tot_sst + 1e-8)).item())

    if proj_t.numel() >= 2:
        mu = proj_t.mean()
        sst = ((proj_t - mu) ** 2).sum()
        m0 = proj_t >= 0
        m1 = ~m0
        if m0.sum() > 0 and m1.sum() > 0:
            mu0 = proj_t[m0].mean()
            mu1 = proj_t[m1].mean()
            ssb = m0.sum() * ((mu0 - mu) ** 2) + m1.sum() * ((mu1 - mu) ** 2)
            return float((ssb / (sst + 1e-8)).item())
    return 0.0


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
    t_min_ref: float | None = None,
) -> nn.Module | tuple[nn.Module, dict[str, Any]]:
    """
    Simulation-free Flow Matching / Schrödinger Bridge matching training routine
    with Chained Barycentric Trajectory Anchoring and Cohort Branch Splitting.
    Supports:
      - Axis 1: Standard OT-FM
      - Axis 2-A: Branched Mixture Vector Field (Trunk + Branches)
      - Axis 2-B: Branched Schrödinger Bridge (Brownian Bridge noise addition)
    """
    history: dict[str, Any] = {
        "loss": [],
        "lr": [],
        "branch0_loss": [],
        "branch1_loss": [],
        "branch_age_history": [],
    }

    is_branched = cfg.trajectory_mode in ("branched_mixture", "branched_sb")
    is_sb = cfg.trajectory_mode == "branched_sb"

    is_log_time = getattr(cfg, "time_space", "linear") == "log"
    log_offset = float(getattr(cfg, "log_time_offset", 1.0))
    t_min_val = float(t_min_ref) if t_min_ref is not None else -0.5

    if len(couplings) > 0:
        all_t1 = min(float(c[2]) for c in couplings)
        all_t2 = max(float(c[3]) for c in couplings)
    else:
        all_t1, all_t2 = 0.0, 1.0
    t_span = max(all_t2 - all_t1, 1e-2)

    if is_log_time:
        b_init_arr, _ = transform_to_log_age(
            np.array([float(cfg.branch_age)]), offset=log_offset, t_min=t_min_val
        )
        init_branch_age = float(b_init_arr[0])
        b_hi, _ = transform_to_log_age(
            np.array(
                [float(cfg.branch_age) + 0.5 * float(cfg.branch_transition_width)]
            ),
            offset=log_offset,
            t_min=t_min_val,
        )
        b_lo, _ = transform_to_log_age(
            np.array(
                [
                    max(
                        t_min_val,
                        float(cfg.branch_age)
                        - 0.5 * float(cfg.branch_transition_width),
                    )
                ]
            ),
            offset=log_offset,
            t_min=t_min_val,
        )
        init_trans_width = max(float(b_hi[0] - b_lo[0]), 0.15)
    else:
        init_branch_age = float(cfg.branch_age)
        init_trans_width = float(cfg.branch_transition_width)

    if is_branched:
        cond_dim = (
            conditions.shape[1]
            if (getattr(cfg, "use_condition", False) and conditions is not None)
            else None
        )
        model: nn.Module = BranchedVectorFieldNet(
            latent_dim=latent_dim,
            num_branches=cfg.num_branches,
            branch_age=init_branch_age,
            learnable_branch_age=getattr(cfg, "learnable_branch_age", True),
            transition_width=init_trans_width,
            dropout_p=cfg.dropout_p,
            condition_dim=cond_dim,
            t_min_ref=t_min_val,
        ).to(device)
    elif cfg.use_condition and conditions is not None:
        model = ConditionedVectorFieldNet(
            latent_dim=latent_dim,
            condition_dim=conditions.shape[1],
            dropout_p=cfg.dropout_p,
            t_min_ref=t_min_val,
        ).to(device)
    else:
        model = VectorFieldNet(
            dim=latent_dim, dropout_p=cfg.dropout_p, t_min_ref=t_min_val
        ).to(device)

    if len(couplings) == 0:
        report_status(
            "models.train_flow_matching",
            STATUS_FAILED,
            "train_flow_matching received 0 OT couplings; refusing silent untrained model return.",
            fallback_used=False,
            fallback_reason="empty_couplings",
            logger_obj=logger,
        )
        raise ValueError("train_flow_matching received 0 OT couplings; cannot train Flow Matching model.")

    batch_size = getattr(cfg, "fm_batch_size", 256)
    sigma_sb = getattr(cfg, "sb_diffusion_scale", 0.05) if is_sb else 0.0

    def _center_vel_by_cond(
        vel: torch.Tensor, cond_t: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            cond_t is not None
            and cond_t.ndim == 2
            and cond_t.shape[0] == vel.shape[0]
            and cond_t.shape[1] > 1
        ):
            labels = cond_t.argmax(dim=-1)
            uniq = torch.unique(labels)
            if uniq.numel() > 1:
                vel_c_out = torch.empty_like(vel)
                grp_means: list[torch.Tensor] = []
                for lbl in uniq:
                    m = labels == lbl
                    mu_g = vel[m].mean(dim=0, keepdim=True)
                    vel_c_out[m] = vel[m] - mu_g
                    grp_means.append(mu_g.squeeze(0))
                mean_drift = torch.stack(grp_means, dim=0).abs().mean(dim=0)
                return vel_c_out, mean_drift
        mu_all = vel.mean(dim=0)
        return vel - mu_all.unsqueeze(0), mu_all

    def _split_masks_by_cond(
        proj_t: torch.Tensor, cond_t: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            cond_t is not None
            and cond_t.ndim == 2
            and cond_t.shape[0] == proj_t.shape[0]
            and cond_t.shape[1] > 1
        ):
            labels = cond_t.argmax(dim=-1)
            uniq = torch.unique(labels)
            if uniq.numel() > 1:
                m0 = torch.zeros_like(proj_t, dtype=torch.bool)
                m1 = torch.zeros_like(proj_t, dtype=torch.bool)
                for lbl in uniq:
                    gm = labels == lbl
                    pg = proj_t[gm]
                    if pg.numel() >= 2:
                        b0_g = pg >= 0
                        if b0_g.all() or (~b0_g).all():
                            b0_g = pg >= pg.median()
                        if b0_g.all() or (~b0_g).all():
                            b0_g = torch.arange(pg.numel(), device=proj_t.device) < (
                                pg.numel() // 2
                            )
                        m0[gm] = b0_g
                        m1[gm] = ~b0_g
                    else:
                        b0_s = pg >= 0
                        m0[gm] = b0_s
                        m1[gm] = ~b0_s
                if m0.sum() > 0 and m1.sum() > 0:
                    return m0, m1

        m0 = proj_t >= 0
        m1 = ~m0
        if m0.sum() == 0 or m1.sum() == 0:
            med = proj_t.median()
            m0 = proj_t >= med
            m1 = ~m0
            if m0.sum() == 0 or m1.sum() == 0:
                m0 = torch.arange(len(proj_t), device=proj_t.device) < max(
                    len(proj_t) // 2, 1
                )
                m1 = ~m0
                if m0.sum() == 0:
                    m0 = torch.ones_like(proj_t, dtype=torch.bool)
                if m1.sum() == 0:
                    m1 = torch.ones_like(proj_t, dtype=torch.bool)
        return m0, m1

    # Distinguish chronological adjacent-bin couplings from cross-gap single-region bridge couplings
    dts_all = np.array(
        [max(float(c[3] - c[2]), 1e-4) for c in couplings], dtype=np.float64
    )
    med_dt = float(np.median(dts_all)) if len(dts_all) > 0 else 1.0
    regular_flags: list[bool] = []
    prev_t1 = -1e18
    hit_bridge = False
    for _, _, t1_c, t2_c, _, _, _ in couplings:
        t1_f = float(t1_c)
        dt_f = max(float(t2_c - t1_c), 1e-4)
        if not hit_bridge and t1_f >= prev_t1 - 1e-6 and dt_f <= 3.0 * med_dt:
            regular_flags.append(True)
            prev_t1 = t1_f
        else:
            hit_bridge = True
            regular_flags.append(False)
    if not any(regular_flags):
        regular_flags = [True] * len(couplings)

    regular_couplings = sorted(
        [c for c, is_reg in zip(couplings, regular_flags) if is_reg],
        key=lambda x: 0.5 * (float(x[2]) + float(x[3])),
    )
    n_regular = max(len(regular_couplings), 1)
    coupling_weights = [
        1.0 if is_reg else min(0.15, float(len(c[0])) / 200.0)
        for c, is_reg in zip(couplings, regular_flags)
    ]
    total_coupling_weight = max(float(sum(coupling_weights)), 1e-6)

    # Precompute global reference SVD axis v_ref & baseline anisotropy threshold r_thresh
    v_ref = torch.zeros(latent_dim, dtype=torch.float32, device=device)
    v_ref[0] = 1.0
    r_thresh = 2.5
    med_early = 0.0
    per_coupling_eta: list[dict[str, float]] = []
    use_cond_flag = bool(getattr(cfg, "use_condition", False))

    if is_branched and cfg.num_branches > 1 and len(regular_couplings) > 0:
        rng_ref = np.random.RandomState(42)
        upper_vels: list[torch.Tensor] = []
        upper_start = max(0, (2 * len(regular_couplings)) // 3)
        for z1_c, z2_c, t1_c, t2_c, P_c, c1_c, _ in regular_couplings[upper_start:]:
            dt_c = max(float(t2_c - t1_c), 1e-4)
            n_s = min(512, P_c.size)
            i0, i1 = _sample_coupling_indices(P_c, n_s, rng=rng_ref)
            disp_u_t = torch.tensor(
                (z2_c[i1] - z1_c[i0]) / dt_c, dtype=torch.float32, device=device
            )
            cond_u_t = (
                torch.tensor(c1_c[i0], dtype=torch.float32, device=device)
                if (use_cond_flag and c1_c is not None)
                else None
            )
            disp_u_c, _ = _center_vel_by_cond(disp_u_t, cond_u_t)
            upper_vels.append(disp_u_c)

        if upper_vels:
            upper_mat = torch.cat(upper_vels, dim=0)
            if upper_mat.shape[0] >= 2 and float(torch.norm(upper_mat).item()) > 1e-6:
                _, _, vh_ref = torch.linalg.svd(upper_mat, full_matrices=False)
                v_cand = vh_ref[0]
                if float(torch.norm(v_cand).item()) >= 1e-6:
                    v_ref = v_cand / (torch.norm(v_cand) + 1e-8)

        rng_early = np.random.RandomState(42)
        n_eff = min(max(64, batch_size // n_regular), 512)
        early_etas: list[float] = []
        early_sub_ns: list[float] = []
        n_early = max(1, len(regular_couplings) // 4)
        for idx_c, (z1_e, z2_e, t1_e, t2_e, P_e, c1_e, _) in enumerate(
            regular_couplings
        ):
            dt_e = max(float(t2_e - t1_e), 1e-4)
            n_se = min(n_eff, P_e.size)
            i0_e, i1_e = _sample_coupling_indices(P_e, n_se, rng=rng_early)
            raw_e = torch.tensor(
                (z2_e[i1_e] - z1_e[i0_e]) / dt_e,
                dtype=torch.float32,
                device=device,
            )
            cond_e_t = (
                torch.tensor(c1_e[i0_e], dtype=torch.float32, device=device)
                if (use_cond_flag and c1_e is not None)
                else None
            )
            dc_e, _ = _center_vel_by_cond(raw_e, cond_e_t)
            eta_val = 0.0
            if dc_e.shape[0] >= 2 and float(torch.norm(dc_e).item()) > 1e-6:
                if latent_dim > 1:
                    _, _, vh_e = torch.linalg.svd(dc_e, full_matrices=False)
                    v_axis_e = vh_e[0]
                    if torch.dot(v_axis_e, v_ref) < 0:
                        v_axis_e = -v_axis_e
                    proj_e = dc_e @ v_axis_e
                else:
                    proj_e = dc_e.squeeze(-1)
                eta_val = _compute_split_gain(proj_e, cond_e_t)
                if idx_c < n_early:
                    early_etas.append(eta_val)
                    sub_n = float(n_se)
                    if (
                        cond_e_t is not None
                        and cond_e_t.ndim == 2
                        and cond_e_t.shape[1] > 1
                    ):
                        lbls_e = cond_e_t.argmax(dim=-1)
                        qual_sizes = [
                            int((lbls_e == lbl).sum().item())
                            for lbl in torch.unique(lbls_e)
                        ]
                        qual_sizes = [sz for sz in qual_sizes if sz >= 4]
                        if (
                            len(qual_sizes) >= 2
                            and sum(qual_sizes) >= 0.5 * proj_e.numel()
                        ):
                            # Unique draws are bounded by P_e rows when sampling with replacement
                            n_unique_rows = max(int(P_e.shape[0]), 1)
                            eff_ratio = min(1.0, n_unique_rows / max(n_se, 1))
                            sub_n = max(4.0, float(np.mean(qual_sizes)) * eff_ratio)
                    early_sub_ns.append(sub_n)
            t1_real = (
                float(
                    inverse_log_age(
                        np.array([float(t1_e)]), offset=log_offset, t_min=t_min_val
                    )[0]
                )
                if is_log_time
                else float(t1_e)
            )
            t2_real = (
                float(
                    inverse_log_age(
                        np.array([float(t2_e)]), offset=log_offset, t_min=t_min_val
                    )[0]
                )
                if is_log_time
                else float(t2_e)
            )
            per_coupling_eta.append(
                {"t1": t1_real, "t2": t2_real, "eta": float(eta_val)}
            )

        n_eff_sub = float(np.median(early_sub_ns)) if early_sub_ns else float(n_eff)
        null_eta = 2.0 / math.pi + 0.6 / max(n_eff_sub, 4.0)
        null_std = 0.34 / math.sqrt(max(n_eff, 4))
        med_early = float(np.median(early_etas)) if early_etas else null_eta
        base_eta = max(med_early, null_eta)
        gate_reg = float(getattr(cfg, "branch_gate_reg", 0.05))
        r_thresh = min(
            max(base_eta * (1.0 + gate_reg), null_eta + 2.0 * null_std), 0.95
        )

    learnable_b_age = (
        is_branched
        and getattr(cfg, "learnable_branch_age", True)
        and hasattr(model, "branch_age")
        and isinstance(model.branch_age, nn.Parameter)
    )
    if learnable_b_age:
        net_params = [p for n, p in model.named_parameters() if n != "branch_age"]
        lr_scale = float(getattr(cfg, "branch_age_lr_scale", 6.0))
        branch_lr = float(cfg.lr) * t_span * lr_scale
        optimizer = optim.Adam(
            [
                {"params": net_params, "lr": float(cfg.lr)},
                {"params": [model.branch_age], "lr": branch_lr},
            ]
        )
    else:
        net_params = list(model.parameters())
        optimizer = optim.Adam(net_params, lr=float(cfg.lr))

    scheduler, warmup_epochs = _build_lr_scheduler(optimizer, cfg)
    model.train()

    for ep in tqdm(
        range(cfg.epochs),
        desc=f"Training Flow Matching ({cfg.trajectory_mode})",
    ):
        _apply_epoch_warmup(optimizer, ep, warmup_epochs)
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        optimizer.zero_grad()
        epoch_loss = torch.tensor(0.0, device=device)
        ep_b0 = 0.0
        ep_b1 = 0.0

        cur_sense_w = max(
            init_trans_width,
            (0.22 * t_span) * max(0.0, 1.0 - ep / max(0.75 * cfg.epochs, 1.0)),
        )

        for (z1, z2, t1, t2, P, c1, c2), is_reg, w_coup in zip(
            couplings, regular_flags, coupling_weights
        ):
            n_pairs = min(max(64, batch_size // n_regular), 512)
            n_pairs = min(n_pairs, P.size)

            idx_0, idx_1 = _sample_coupling_indices(P, n_pairs)

            z0_s = torch.tensor(z1[idx_0], dtype=torch.float32, device=device)
            z1_s = torch.tensor(z2[idx_1], dtype=torch.float32, device=device)
            dt = max(float(t2 - t1), 1e-4)

            tau = torch.rand(n_pairs, 1, device=device)
            t_interp = float(t1) + tau.squeeze(-1) * dt

            target_v = (z1_s - z0_s) / dt
            z_t = (1.0 - tau) * z0_s + tau * z1_s

            c0_s = None
            if c1 is not None and use_cond_flag:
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
                    bridge_std = sigma_sb * torch.sqrt(tau * (1.0 - tau) + 1e-8)
                else:
                    bridge_std = sigma_sb * torch.sqrt(
                        tau * (1.0 - tau) * dt + 1e-8
                    )
                z_t = z_t + bridge_std * torch.randn_like(z_t)

            if is_branched and isinstance(model, BranchedVectorFieldNet):
                has_cond = (
                    getattr(model, "condition_dim", None) is not None
                    and c0_s is not None
                )
                if cfg.num_branches > 1:
                    vel_c, v_mean = _center_vel_by_cond(
                        target_v, c0_s if has_cond else None
                    )
                    if (
                        vel_c.shape[0] >= 2
                        and float(torch.norm(vel_c).item()) > 1e-6
                    ):
                        _, _, vh = torch.linalg.svd(vel_c, full_matrices=False)
                        v_axis = vh[0]
                    else:
                        v_axis = v_ref
                    if torch.dot(v_axis, v_ref) < 0:
                        v_axis = -v_axis

                    proj = vel_c @ v_axis
                    mask_b0, mask_b1 = _split_masks_by_cond(
                        proj, c0_s if has_cond else None
                    )

                    v_trunk_all = (
                        model.trunk_vf(t_interp, z_t, c0_s)
                        if has_cond
                        else model.trunk_vf(t_interp, z_t)
                    )
                    l_trunk = F.smooth_l1_loss(v_trunk_all, target_v)

                    pred_v_0 = (
                        model(
                            t_interp[mask_b0],
                            z_t[mask_b0],
                            condition=c0_s[mask_b0],
                            branch_idx=0,
                            detach_branch_age=learnable_b_age,
                        )
                        if has_cond
                        else model(
                            t_interp[mask_b0],
                            z_t[mask_b0],
                            branch_idx=0,
                            detach_branch_age=learnable_b_age,
                        )
                    )
                    pred_v_1 = (
                        model(
                            t_interp[mask_b1],
                            z_t[mask_b1],
                            condition=c0_s[mask_b1],
                            branch_idx=1,
                            detach_branch_age=learnable_b_age,
                        )
                        if has_cond
                        else model(
                            t_interp[mask_b1],
                            z_t[mask_b1],
                            branch_idx=1,
                            detach_branch_age=learnable_b_age,
                        )
                    )
                    l0 = F.smooth_l1_loss(pred_v_0, target_v[mask_b0])
                    l1 = F.smooth_l1_loss(pred_v_1, target_v[mask_b1])
                    l_gated = 0.5 * (l0 + l1)

                    if learnable_b_age and is_reg:
                        eta_curr = _compute_split_gain(
                            proj, c0_s if has_cond else None
                        )
                        g_score = torch.tanh(
                            torch.tensor((eta_curr - r_thresh) / 0.1, device=device)
                        ).detach()
                        w_sense = torch.sigmoid(
                            (t_interp - model.branch_age) / max(cur_sense_w, 1e-4)
                        )
                        l_gate: torch.Tensor | float = -0.1 * g_score * w_sense.mean()
                    else:
                        l_gate = 0.0

                    loss_step = 0.25 * l_trunk + l_gated + l_gate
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
            elif use_cond_flag and c0_s is not None:
                pred_v = model(t_interp, z_t, c0_s)
                loss_step = F.smooth_l1_loss(pred_v, target_v)
            else:
                pred_v = model(t_interp, z_t)
                loss_step = F.smooth_l1_loss(pred_v, target_v)

            epoch_loss = epoch_loss + (float(w_coup) / total_coupling_weight) * loss_step

        epoch_loss.backward()
        torch.nn.utils.clip_grad_norm_(net_params, 1.0)
        optimizer.step()

        if learnable_b_age:
            raw_span = max(all_t2 - all_t1, 0.0)
            clamp_lo = all_t1 + 0.10 * raw_span
            clamp_hi = max(clamp_lo, all_t2 - 0.05 * raw_span)
            model.branch_age.data.clamp_(clamp_lo, clamp_hi)

        ep_loss_val = float(epoch_loss.item())
        history["loss"].append(ep_loss_val)
        _step_lr_scheduler(scheduler, ep, warmup_epochs, ep_loss_val)

        if is_branched:
            history["branch0_loss"].append(ep_b0 / max(len(couplings), 1))
            history["branch1_loss"].append(ep_b1 / max(len(couplings), 1))
            if hasattr(model, "branch_age"):
                raw_b_age = float(model.branch_age.item())
                if is_log_time:
                    real_b_age = float(
                        inverse_log_age(
                            np.array([raw_b_age]),
                            offset=log_offset,
                            t_min=t_min_val,
                        )[0]
                    )
                    history["branch_age_history"].append(real_b_age)
                else:
                    history["branch_age_history"].append(raw_b_age)

    raw_span = max(all_t2 - all_t1, 0.0)
    clamp_lo = all_t1 + 0.10 * raw_span
    clamp_hi = max(clamp_lo, all_t2 - 0.05 * raw_span)
    if is_branched and hasattr(model, "branch_age"):
        raw_b_age = float(model.branch_age.item())
        if is_log_time:
            real_clamp_lo = float(
                inverse_log_age(
                    np.array([clamp_lo]), offset=log_offset, t_min=t_min_val
                )[0]
            )
            real_clamp_hi = float(
                inverse_log_age(
                    np.array([clamp_hi]), offset=log_offset, t_min=t_min_val
                )[0]
            )
        else:
            real_clamp_lo = float(clamp_lo)
            real_clamp_hi = float(clamp_hi)
        hit_lo = bool(raw_b_age <= clamp_lo + 1e-3 * max(raw_span, 1e-4))
        hit_hi = bool(raw_b_age >= clamp_hi - 1e-3 * max(raw_span, 1e-4))
        history["branch_age_clamp_lo"] = real_clamp_lo
        history["branch_age_clamp_hi"] = real_clamp_hi
        history["branch_age_hit_lower_clamp"] = hit_lo
        history["branch_age_hit_upper_clamp"] = hit_hi
        history["bifurcation_detected"] = bool(not hit_hi and not hit_lo)
        history["branch_gate_r_thresh"] = float(r_thresh)
        history["branch_gate_early_med_eta"] = float(med_early)
        history["branch_gate_per_coupling_eta"] = per_coupling_eta

    if return_history:
        return model, history
    return model

