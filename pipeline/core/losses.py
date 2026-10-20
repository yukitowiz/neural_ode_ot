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


def correlation_preservation_loss(
    pred: torch.Tensor, target: torch.Tensor, weight: float = 0.05
) -> torch.Tensor:
    """
    Memory-efficient covariance loss calculation using O(N^2) trick for D >> N.
    """
    pred_flat = pred.reshape(-1, pred.shape[-1])
    target_flat = target.reshape(-1, target.shape[-1])

    N, D = pred_flat.shape
    pred_centered = pred_flat - pred_flat.mean(dim=0, keepdim=True)
    target_centered = target_flat - target_flat.mean(dim=0, keepdim=True)
    n_minus_1 = max(N - 1, 1)

    if D > N:
        AA_t = pred_centered @ pred_centered.t()
        BB_t = target_centered @ target_centered.t()
        AB_t = pred_centered @ target_centered.t()

        term1 = torch.sum(AA_t.double() * AA_t.double())
        term2 = torch.sum(BB_t.double() * BB_t.double())
        term3 = torch.sum(AB_t.double() * AB_t.double())

        fro_sq = (term1 + term2 - 2 * term3) / (n_minus_1**2)
        loss = (torch.clamp(fro_sq, min=0.0) / (D**2)).to(pred.dtype)
    else:
        pred_cov = (pred_centered.t() @ pred_centered) / n_minus_1
        target_cov = (target_centered.t() @ target_centered) / n_minus_1
        loss = F.mse_loss(pred_cov, target_cov)

    return loss * weight


def diversity_loss(
    pred_z: torch.Tensor, z0: torch.Tensor, weight: float = 0.1
) -> torch.Tensor:
    """Ensures diversity across trajectories over time relative to initial distribution."""
    target_var = z0.var(dim=0).mean()
    if pred_z.dim() == 3:
        pred_var = (
            pred_z[1:].var(dim=1).mean()
            if pred_z.shape[0] > 1
            else pred_z.var(dim=1).mean()
        )
    else:
        pred_var = pred_z.var(dim=0).mean()
    return F.mse_loss(pred_var, target_var) * weight


def trapping_sindy_penalty(
    traj: torch.Tensor, margin: float = 0.0, weight: float = 0.1
) -> torch.Tensor:
    """Ensures stability by penalizing excessive radial expansion in state space."""
    traj_flat = traj.reshape(-1, traj.shape[-1])
    centered = traj_flat - traj_flat.mean(dim=0, keepdim=True)
    radial_energy = (centered * centered).mean(dim=-1)
    threshold = float(margin) if float(margin) > 0.0 else 1.0
    return torch.mean(F.relu(radial_energy - threshold) ** 2) * weight



def mmd_loss(
    x: torch.Tensor, y: torch.Tensor, sigma: float | None = None, weight: float = 0.1
) -> torch.Tensor:
    x_flat = x.reshape(-1, x.shape[-1])
    y_flat = y.reshape(-1, y.shape[-1])
    if sigma is None:
        with torch.no_grad():
            xy = torch.cat([x_flat, y_flat], dim=0)
            dists = torch.cdist(xy, xy, p=2)
            sigma = torch.median(dists[dists > 0])
            if not torch.isfinite(sigma) or sigma.item() <= 0:
                sigma = torch.tensor(1.0, device=xy.device, dtype=xy.dtype)
    gamma = 1.0 / (2.0 * (sigma**2) + 1e-8)

    def kernel(a, b):
        return torch.exp(-gamma * torch.cdist(a, b, p=2) ** 2)

    mmd = (
        kernel(x_flat, x_flat).mean()
        + kernel(y_flat, y_flat).mean()
        - 2.0 * kernel(x_flat, y_flat).mean()
    )
    return mmd * weight


def sliced_wasserstein_loss(
    x: torch.Tensor, y: torch.Tensor, n_projections: int = 50, weight: float = 0.1
) -> torch.Tensor:
    """Compute sliced Wasserstein between two tensors by flattening samples over leading dims and projecting along last dim.

    Expects x,y shaped [..., D], will flatten to [N, D] where N is total samples.
    """
    x_flat = x.reshape(-1, x.shape[-1])
    y_flat = y.reshape(-1, y.shape[-1])
    n = min(x_flat.shape[0], y_flat.shape[0])
    x_flat, y_flat = x_flat[:n], y_flat[:n]
    d = x_flat.shape[1]
    total = torch.tensor(0.0, device=x.device)
    for _ in range(n_projections):
        theta = torch.randn(d, device=x.device)
        theta = theta / (torch.norm(theta) + 1e-8)
        xp = torch.sort(x_flat @ theta)[0]
        yp = torch.sort(y_flat @ theta)[0]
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
