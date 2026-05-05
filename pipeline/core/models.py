from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchdiffeq import odeint

from pipeline.config import AutoencoderConfig, NodeConfig
from .losses import correlation_preservation_loss, combined_distribution_matching_loss, diversity_loss


class RobustCellAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim + 1, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, hidden_dim))
        self.decoder = nn.Sequential(nn.Linear(hidden_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, input_dim))

    def encode(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.encoder(torch.cat([x, t], dim=-1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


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


class VectorFieldNet(nn.Module):
    def __init__(self, dim: int, dropout_p: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 64), nn.Tanh(), nn.Dropout(p=dropout_p), nn.Linear(64, dim))

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def train_autoencoder(x_train: torch.Tensor, t_train: torch.Tensor, cfg: AutoencoderConfig, device: str = "cpu"):
    model = RobustCellAutoencoder(x_train.shape[1], cfg.hidden_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=cfg.lr)
    x_batch = x_train.unsqueeze(0).to(device)
    t_batch = t_train.unsqueeze(0).unsqueeze(-1).to(device)

    model.train()
    for _ in range(cfg.epochs):
        opt.zero_grad()
        z = model.encode(x_batch, t_batch)
        pred = model.decode(z)
        loss = F.smooth_l1_loss(pred, x_batch)
        if cfg.use_covariance_loss and not cfg.use_distribution_matching:
            loss = loss + correlation_preservation_loss(pred.squeeze(0), x_batch.squeeze(0), cfg.cov_loss_weight)
        if cfg.use_distribution_matching:
            z_flat = z.squeeze(0)
            z_target = torch.randn_like(z_flat)
            loss = loss + combined_distribution_matching_loss(z_flat, z_target, mmd_weight=cfg.mmd_weight, swd_weight=cfg.swd_weight)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        z_train = model.encode(x_batch, t_batch).squeeze(0).cpu()
    return model, z_train


def train_node(z0: torch.Tensor, t_obs: torch.Tensor, ot_trajs: torch.Tensor, cfg: NodeConfig, device: str = "cpu"):
    node_vf = VectorFieldNet(dim=z0.shape[1], dropout_p=cfg.dropout_p).to(device)
    opt = optim.Adam(node_vf.parameters(), lr=cfg.lr)
    node_vf.train()

    for _ in range(cfg.epochs):
        opt.zero_grad()
        pred_z = odeint(node_vf, z0.to(device), t_obs.to(device), method=cfg.method)
        loss = F.smooth_l1_loss(pred_z, ot_trajs.to(device))
        if cfg.use_diversity_loss:
            loss = loss + diversity_loss(pred_z, z0.to(device), weight=cfg.diversity_weight)
        loss.backward()
        opt.step()
    return node_vf
