from __future__ import annotations

import torch
import torch.nn.functional as F


def batch_pearson_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_c = pred - pred.mean(dim=1, keepdim=True)
    target_c = target - target.mean(dim=1, keepdim=True)
    cov = (pred_c * target_c).mean(dim=1)
    pred_var = pred_c.var(dim=1) + 1e-8
    target_var = target_c.var(dim=1) + 1e-8
    corr = cov / torch.sqrt(pred_var * target_var)
    return 1.0 - corr.mean()


def correlation_preservation_loss(pred: torch.Tensor, target: torch.Tensor, weight: float = 0.05) -> torch.Tensor:
    pred_centered = pred - pred.mean(dim=0, keepdim=True)
    target_centered = target - target.mean(dim=0, keepdim=True)
    pred_cov = (pred_centered.T @ pred_centered) / max(pred_centered.shape[0] - 1, 1)
    target_cov = (target_centered.T @ target_centered) / max(target_centered.shape[0] - 1, 1)
    corr_loss = torch.norm(pred_cov - target_cov, p="fro") / (target_cov.shape[0] ** 2 + 1e-8)
    return corr_loss * weight


def diversity_loss(pred_z: torch.Tensor, z0: torch.Tensor, weight: float = 0.1) -> torch.Tensor:
    return F.mse_loss(pred_z[0].var(dim=0).mean(), z0.var(dim=0).mean()) * weight


def mmd_loss(x: torch.Tensor, y: torch.Tensor, bandwidth: float = 1.0, weight: float = 0.1) -> torch.Tensor:
    n = min(x.shape[0], y.shape[0])
    x, y = x[:n], y[:n]
    dist_xx = torch.cdist(x, x, p=2)
    dist_yy = torch.cdist(y, y, p=2)
    dist_xy = torch.cdist(x, y, p=2)
    k_xx = torch.exp(-(dist_xx ** 2) / (2 * bandwidth ** 2))
    k_yy = torch.exp(-(dist_yy ** 2) / (2 * bandwidth ** 2))
    k_xy = torch.exp(-(dist_xy ** 2) / (2 * bandwidth ** 2))
    mmd = k_xx.mean() + k_yy.mean() - 2 * k_xy.mean()
    return torch.clamp(mmd, min=0.0) * weight


def sliced_wasserstein_loss(x: torch.Tensor, y: torch.Tensor, n_projections: int = 50, weight: float = 0.1) -> torch.Tensor:
    n = min(x.shape[0], y.shape[0])
    x, y = x[:n], y[:n]
    d = x.shape[1]
    total = torch.tensor(0.0, device=x.device)
    for _ in range(n_projections):
        theta = torch.randn(d, device=x.device)
        theta = theta / (torch.norm(theta) + 1e-8)
        xp = torch.sort(x @ theta)[0]
        yp = torch.sort(y @ theta)[0]
        total = total + torch.norm(xp - yp, p=2)
    return (total / n_projections) * weight


def combined_distribution_matching_loss(
    x: torch.Tensor,
    y: torch.Tensor,
    use_mmd: bool = True,
    use_swd: bool = True,
    mmd_weight: float = 0.05,
    swd_weight: float = 0.05,
) -> torch.Tensor:
    loss = torch.tensor(0.0, device=x.device)
    if use_mmd:
        loss = loss + mmd_loss(x, y, weight=mmd_weight)
    if use_swd:
        loss = loss + sliced_wasserstein_loss(x, y, weight=swd_weight)
    return loss
