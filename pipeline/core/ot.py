from __future__ import annotations

import warnings
import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.signal import savgol_filter
import ot


def build_ot_trajectory_highres(
    z: torch.Tensor,
    t: torch.Tensor,
    c: torch.Tensor | None = None,
    num_bins: int = 30,
    reg_start: float = 0.1,
    reg_end: float = 0.01,
    sinkhorn_eps: float = 0.1,
    unbalanced: bool = False,
    reg_m: float = 1.0,
    normalize_cells: bool = True,
    smooth: bool = True,
):
    """
    Builds high-resolution OT trajectories in latent space.
    Supports balanced/unbalanced Sinkhorn and temporal smoothing.
    """
    z_np = z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else np.asarray(z)
    t_np = (
        t.detach().cpu().numpy()
        if isinstance(t, torch.Tensor)
        else np.asarray(t).flatten()
    )

    # Temporal binning
    edges = np.histogram_bin_edges(t_np, bins=num_bins)
    age_bins = np.digitize(t_np, bins=edges)
    unique_bins = np.unique(age_bins)
    print(f"Edges: {edges}")
    print(f"Age bins: {age_bins}")
    print(f"Unique bins: {unique_bins}")

    z_binned = [z_np[age_bins == b] for b in unique_bins if np.any(age_bins == b)]
    t_binned = [
        t_np[age_bins == b].mean() for b in unique_bins if np.any(age_bins == b)
    ]
    c_binned = (
        [
            c.detach().cpu().numpy()[age_bins == b]
            for b in unique_bins
            if np.any(age_bins == b)
        ]
        if c is not None
        else None
    )

    print(f"Z binned[0].shape: {z_binned[0].shape}")
    print(f"T binned: {t_binned}")

    ot_trajs = [z_binned[0]]
    current = z_binned[0]

    # Optional: Penalty for transporting between different conditions
    mismatch_penalty = 1e6

    # Iterative OT mapping
    for i in range(len(z_binned) - 1):
        z1, z2 = current, z_binned[i + 1]
        a, b = np.ones(len(z1)) / len(z1), np.ones(len(z2)) / len(z2)
        m = cdist(z1, z2, metric="sqeuclidean")

        # Apply region-aware penalty if conditions are provided
        if c_binned is not None:
            c1, c2 = c_binned[0], c_binned[i + 1]
            # Assumes one-hot vectors or numerical labels. Compare rows for inequality.
            # If they are one-hot, different classes will have distance > 0.
            # Let's check exact mismatch using argmax if it's one-hot
            mismatch_mask = c1.argmax(axis=-1)[:, None] != c2.argmax(axis=-1)[None, :]
            m[mismatch_mask] += mismatch_penalty

        if m.max() > 0:
            m = m / m.max()

        # Select OT algorithm
        if unbalanced:
            try:
                p = ot.unbalanced.sinkhorn_knopp_unbalanced(
                    a, b, m, sinkhorn_eps, reg_m
                )
            except Exception as exc:
                warnings.warn(
                    f"Unbalanced Sinkhorn failed; falling back to balanced Sinkhorn: {exc}"
                )
                p = ot.sinkhorn(a, b, m, sinkhorn_eps)
        else:
            p = ot.sinkhorn(a, b, m, sinkhorn_eps)

        current = (p / (a[:, None] + 1e-10)) @ z2
        ot_trajs.append(current)

    ot_np = np.asarray(ot_trajs, dtype=np.float32)

    # Cell count normalization
    if normalize_cells:
        max_cells = 512
        if ot_np.shape[1] > max_cells:
            ot_np = ot_np[:, :max_cells, :]

    # Smoothing
    if smooth and ot_np.shape[0] > 5:
        window_length = min(
            5, ot_np.shape[0] if ot_np.shape[0] % 2 == 1 else ot_np.shape[0] - 1
        )
        if window_length >= 3:
            for i in range(ot_np.shape[1]):
                for j in range(ot_np.shape[2]):
                    ot_np[:, i, j] = savgol_filter(ot_np[:, i, j], window_length, 2)

    c_out = None
    if c_binned is not None:
        c_out_np = c_binned[0]
        if normalize_cells and len(c_out_np) > max_cells:
            c_out_np = c_out_np[:max_cells]
        c_out = torch.tensor(c_out_np, dtype=torch.float32)

    return (
        torch.tensor(ot_np, dtype=torch.float32),
        torch.tensor(np.asarray(t_binned, dtype=np.float32)),
        c_out,
    )


def compute_binned_ot_couplings(
    z: torch.Tensor,
    t: torch.Tensor,
    c: torch.Tensor | None = None,
    num_bins: int = 15,
    sinkhorn_eps: float = 0.05,
    unbalanced: bool = False,
    reg_m: float = 1.0,
) -> tuple[
    list[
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
    list[float],
]:
    """
    Computes pairwise Optimal Transport (Sinkhorn) couplings between adjacent age bins
    for simulation-free Flow Matching / Schrödinger Bridge matching.

    Returns:
        couplings: list of tuples: (z_start, z_end, t_start, t_end, P_coupling, c_start, c_end)
        t_binned: list of mean bin ages
    """
    z_np = z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else np.asarray(z)
    t_np = (
        t.detach().cpu().numpy()
        if isinstance(t, torch.Tensor)
        else np.asarray(t).flatten()
    )

    edges = np.histogram_bin_edges(t_np, bins=num_bins)
    age_bins = np.digitize(t_np, bins=edges)
    unique_bins = np.unique(age_bins)

    z_binned = [z_np[age_bins == b] for b in unique_bins if np.any(age_bins == b)]
    t_binned = [
        float(t_np[age_bins == b].mean()) for b in unique_bins if np.any(age_bins == b)
    ]
    c_binned = (
        [
            c.detach().cpu().numpy()[age_bins == b]
            for b in unique_bins
            if np.any(age_bins == b)
        ]
        if c is not None
        else None
    )

    couplings = []
    mismatch_penalty = 1e6

    for i in range(len(z_binned) - 1):
        z1, z2 = z_binned[i], z_binned[i + 1]
        t1, t2 = t_binned[i], t_binned[i + 1]
        a, b = np.ones(len(z1)) / len(z1), np.ones(len(z2)) / len(z2)
        m = cdist(z1, z2, metric="sqeuclidean")

        if c_binned is not None:
            c1, c2 = c_binned[i], c_binned[i + 1]
            mismatch_mask = c1.argmax(axis=-1)[:, None] != c2.argmax(axis=-1)[None, :]
            m[mismatch_mask] += mismatch_penalty
        else:
            c1, c2 = None, None

        if m.max() > 0:
            m = m / m.max()

        if unbalanced:
            try:
                p = ot.unbalanced.sinkhorn_knopp_unbalanced(
                    a, b, m, sinkhorn_eps, reg_m
                )
            except Exception as exc:
                warnings.warn(
                    f"Unbalanced Sinkhorn failed in coupling; fallback to balanced: {exc}"
                )
                p = ot.sinkhorn(a, b, m, sinkhorn_eps)
        else:
            p = ot.sinkhorn(a, b, m, sinkhorn_eps)

        p = p / (p.sum() + 1e-12)
        couplings.append((z1, z2, t1, t2, p, c1, c2))

    return couplings, t_binned

