from __future__ import annotations

import logging
import warnings
import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.signal import savgol_filter
import ot

from pipeline.utils.status import STATUS_DEGRADED, STATUS_NORMAL, report_status

logger = logging.getLogger(__name__)


def transform_to_log_age(
    t: np.ndarray | torch.Tensor,
    offset: float = 1.0,
    t_min: float | None = None,
) -> tuple[np.ndarray | torch.Tensor, float]:
    """
    Transforms age coordinates to log-age space:
        t_log = log2(t - t_min + offset)
    where t_min is empirical min(t).
    Returns (t_log, t_min).
    """
    is_torch = torch.is_tensor(t)
    if is_torch:
        t_dev = t.device
        t_arr = t.detach().cpu().numpy()
    else:
        t_arr = np.asarray(t)

    if t_min is None:
        t_min = float(np.min(t_arr)) if len(t_arr) > 0 else 0.0

    t_shifted = np.maximum(t_arr - t_min + offset, 1e-4)
    t_log = np.log2(t_shifted)

    if is_torch:
        return torch.tensor(t_log, dtype=t.dtype, device=t_dev), t_min
    return t_log, t_min


def inverse_log_age(
    t_log: np.ndarray | torch.Tensor,
    offset: float = 1.0,
    t_min: float = 0.0,
) -> np.ndarray | torch.Tensor:
    """Inverts log-age space back to linear age coordinates."""
    is_torch = torch.is_tensor(t_log)
    if is_torch:
        return torch.exp2(t_log) - offset + t_min
    return np.exp2(t_log) - offset + t_min


def _compute_smart_age_bins(
    t_np: np.ndarray,
    num_bins: int = 15,
    raw_t: np.ndarray | None = None,
) -> np.ndarray:
    """
    Computes age bin assignments that:
    1. Strictly separate prenatal (t < 0) and postnatal (t >= 0) samples when both exist.
    2. Include the maximum age in the final bin (no stray singleton bin at edges[-1]).
    """
    t_flat = np.asarray(t_np, dtype=np.float64).flatten()
    if len(t_flat) == 0:
        return np.array([], dtype=int)
    ref_flat = (
        np.asarray(raw_t, dtype=np.float64).flatten()
        if raw_t is not None
        else t_flat
    )

    has_pre = np.any(ref_flat < 0)
    has_post = np.any(ref_flat >= 0)

    if has_pre and has_post and num_bins >= 2:
        n_post_bins = max(num_bins - 1, 1)
        post_mask = ref_flat >= 0
        post_vals = t_flat[post_mask]
        if len(np.unique(post_vals)) > 1:
            post_edges = np.histogram_bin_edges(post_vals, bins=n_post_bins)
            post_edges[0] -= 1e-5
            post_edges[-1] += 1e-5
            bins = np.zeros(len(t_flat), dtype=int)
            bins[post_mask] = np.clip(
                np.digitize(t_flat[post_mask], bins=post_edges), 1, n_post_bins
            )
            # Prenatal is bin 1, postnatal is 2 .. n_post_bins + 1
            bins = bins + 1
            bins[~post_mask] = 1
        else:
            bins = np.where(ref_flat < 0, 1, 2)
    else:
        edges = np.histogram_bin_edges(t_flat, bins=max(num_bins, 1))
        edges[0] -= 1e-5
        edges[-1] += 1e-5
        bins = np.clip(np.digitize(t_flat, bins=edges), 1, max(num_bins, 1))

    return bins


def _solve_ot_block(
    z1: np.ndarray,
    z2: np.ndarray,
    sinkhorn_eps: float,
    unbalanced: bool,
    reg_m: float,
) -> np.ndarray:
    """Solves a single normalized OT coupling matrix between z1 and z2."""
    a = np.ones(len(z1), dtype=np.float64) / max(len(z1), 1)
    b = np.ones(len(z2), dtype=np.float64) / max(len(z2), 1)
    m = cdist(z1, z2, metric="sqeuclidean").astype(np.float64)
    if m.max() > 0:
        m = m / m.max()

    if unbalanced:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = ot.unbalanced.sinkhorn_knopp_unbalanced(
                    a, b, m, sinkhorn_eps, reg_m
                )
            if not np.all(np.isfinite(p)) or p.sum() <= 1e-12:
                report_status(
                    "ot._solve_ot_block",
                    STATUS_DEGRADED,
                    "Unbalanced Sinkhorn returned non-finite or zero-sum plan; falling back to balanced Sinkhorn.",
                    fallback_used=True,
                    fallback_reason="unbalanced_to_balanced_sinkhorn",
                    logger_obj=logger,
                )
                p = ot.sinkhorn(a, b, m, sinkhorn_eps)
        except Exception as exc:
            report_status(
                "ot._solve_ot_block",
                STATUS_DEGRADED,
                f"Unbalanced Sinkhorn failed ({exc}); falling back to balanced Sinkhorn.",
                fallback_used=True,
                fallback_reason="unbalanced_to_balanced_sinkhorn",
                logger_obj=logger,
            )
            p = ot.sinkhorn(a, b, m, sinkhorn_eps)
    else:
        p = ot.sinkhorn(a, b, m, sinkhorn_eps)

    if not np.all(np.isfinite(p)) or p.sum() <= 1e-12:
        report_status(
            "ot._solve_ot_block",
            STATUS_DEGRADED,
            "Sinkhorn returned non-finite or zero-sum plan; falling back to uniform outer product np.outer(a, b).",
            fallback_used=True,
            fallback_reason="sinkhorn_uniform_outer_product_fallback",
            logger_obj=logger,
        )
        p = np.outer(a, b)
    return p.astype(np.float32)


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
    max_cells: int = 512,
    smooth: bool = True,
    time_space: str = "linear",
    log_time_offset: float = 1.0,
    t_min_ref: float | None = None,
):
    """
    Builds high-resolution OT trajectories in latent space.
    Supports balanced/unbalanced Sinkhorn, region-conditioned block OT, temporal smoothing,
    and log-age temporal space transformation.
    """
    z_np = z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else np.asarray(z)
    t_np = (
        t.detach().cpu().numpy().flatten()
        if isinstance(t, torch.Tensor)
        else np.asarray(t).flatten()
    )

    t_for_bins = t_np
    if time_space == "log":
        t_for_bins, _ = transform_to_log_age(
            t_np, offset=log_time_offset, t_min=t_min_ref
        )

    age_bins = _compute_smart_age_bins(t_for_bins, num_bins=num_bins, raw_t=t_np)
    unique_bins = np.unique(age_bins)

    z_binned = [z_np[age_bins == b] for b in unique_bins if np.any(age_bins == b)]
    t_binned = [
        float(t_for_bins[age_bins == b].mean())
        for b in unique_bins
        if np.any(age_bins == b)
    ]
    c_binned = (
        [
            (c.detach().cpu().numpy() if isinstance(c, torch.Tensor) else np.asarray(c))[
                age_bins == b
            ]
            for b in unique_bins
            if np.any(age_bins == b)
        ]
        if c is not None
        else None
    )

    n_bins = len(z_binned)
    n0 = len(z_binned[0])
    dim = z_np.shape[1]

    # Check if multi-region conditioning is active
    has_multi_cond = False
    if c_binned is not None and c_binned[0].ndim >= 2 and c_binned[0].shape[1] > 1:
        all_labels = np.concatenate([cb.argmax(axis=-1) for cb in c_binned])
        has_multi_cond = len(np.unique(all_labels)) > 1

    if has_multi_cond:
        ot_np = np.zeros((n_bins, n0, dim), dtype=np.float32)
        ot_np[0] = z_binned[0]
        c0_labels = c_binned[0].argmax(axis=-1)

        for r in np.unique(c0_labels):
            r_mask0 = np.where(c0_labels == r)[0]
            curr_r = z_binned[0][r_mask0].copy()
            present_bins = [0]
            r_states = {0: curr_r}

            for b_idx in range(1, n_bins):
                cb_labels = c_binned[b_idx].argmax(axis=-1)
                r_mask_b = np.where(cb_labels == r)[0]
                if len(r_mask_b) > 0:
                    z2_r = z_binned[b_idx][r_mask_b]
                    p_r = _solve_ot_block(
                        curr_r, z2_r, sinkhorn_eps, unbalanced, reg_m
                    )
                    row_sums = p_r.sum(axis=1, keepdims=True)
                    curr_r = (p_r / np.maximum(row_sums, 1e-10)) @ z2_r
                    r_states[b_idx] = curr_r
                    present_bins.append(b_idx)

            # Fill bins (interpolating across any intermediate bin where region r had 0 samples)
            for b_idx in range(1, n_bins):
                if b_idx in r_states:
                    ot_np[b_idx, r_mask0] = r_states[b_idx]
                else:
                    prev_b = max([pb for pb in present_bins if pb < b_idx])
                    next_bs = [pb for pb in present_bins if pb > b_idx]
                    if next_bs:
                        next_b = min(next_bs)
                        dt_span = max(t_binned[next_b] - t_binned[prev_b], 1e-5)
                        w = (t_binned[b_idx] - t_binned[prev_b]) / dt_span
                        ot_np[b_idx, r_mask0] = (
                            1.0 - w
                        ) * r_states[prev_b] + w * r_states[next_b]
                    else:
                        ot_np[b_idx, r_mask0] = r_states[prev_b]
    else:
        ot_trajs = [z_binned[0]]
        current = z_binned[0].copy()
        for i in range(n_bins - 1):
            z1, z2 = current, z_binned[i + 1]
            p = _solve_ot_block(z1, z2, sinkhorn_eps, unbalanced, reg_m)
            row_sums = p.sum(axis=1, keepdims=True)
            current = (p / np.maximum(row_sums, 1e-10)) @ z2
            ot_trajs.append(current)
        ot_np = np.asarray(ot_trajs, dtype=np.float32)

    # Cell count normalization
    if normalize_cells and max_cells > 0:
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

    report_status(
        "ot.build_ot_trajectory_highres",
        STATUS_NORMAL,
        f"Built high-res OT trajectory: shape={ot_np.shape}, bins={n_bins}, multi_cond={has_multi_cond}, time_space={time_space}.",
        logger_obj=logger,
    )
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
    time_space: str = "linear",
    log_time_offset: float = 1.0,
    t_min_ref: float | None = None,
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
    Uses per-region block OT when region conditions `c` are provided.
    Supports log-age space transformation for non-uniform lifespan intervals.
    """
    z_np = z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else np.asarray(z)
    t_np = (
        t.detach().cpu().numpy().flatten()
        if isinstance(t, torch.Tensor)
        else np.asarray(t).flatten()
    )

    t_for_bins = t_np
    if time_space == "log":
        t_for_bins, _ = transform_to_log_age(
            t_np, offset=log_time_offset, t_min=t_min_ref
        )

    age_bins = _compute_smart_age_bins(t_for_bins, num_bins=num_bins, raw_t=t_np)
    valid_bins = [b for b in np.unique(age_bins) if np.any(age_bins == b)]

    z_binned = [z_np[age_bins == b] for b in valid_bins]
    t_binned = [float(t_for_bins[age_bins == b].mean()) for b in valid_bins]
    t_vals_binned = [t_for_bins[age_bins == b] for b in valid_bins]
    c_binned = (
        [
            (c.detach().cpu().numpy() if isinstance(c, torch.Tensor) else np.asarray(c))[
                age_bins == b
            ]
            for b in valid_bins
        ]
        if c is not None
        else None
    )

    couplings = []
    n_bins = len(z_binned)

    has_multi_cond = False
    if c_binned is not None and c_binned[0].ndim >= 2 and c_binned[0].shape[1] > 1:
        all_labels = np.concatenate([cb.argmax(axis=-1) for cb in c_binned])
        has_multi_cond = len(np.unique(all_labels)) > 1

    had_cross_region_fallback = False
    for i in range(n_bins - 1):
        z1, z2 = z_binned[i], z_binned[i + 1]
        t1, t2 = t_binned[i], t_binned[i + 1]
        c1 = c_binned[i] if c_binned is not None else None
        c2 = c_binned[i + 1] if c_binned is not None else None

        if has_multi_cond and c1 is not None and c2 is not None:
            l1 = c1.argmax(axis=-1)
            l2 = c2.argmax(axis=-1)
            shared_regs = np.intersect1d(np.unique(l1), np.unique(l2))
            p = np.zeros((len(z1), len(z2)), dtype=np.float32)
            for r in shared_regs:
                idx1 = np.where(l1 == r)[0]
                idx2 = np.where(l2 == r)[0]
                p_r = _solve_ot_block(
                    z1[idx1], z2[idx2], sinkhorn_eps, unbalanced, reg_m
                )
                p_r = p_r / (p_r.sum() + 1e-12)
                weight_r = float(len(idx1)) / max(len(z1), 1)
                p[np.ix_(idx1, idx2)] = p_r * weight_r
            if p.sum() <= 1e-12:
                had_cross_region_fallback = True
                report_status(
                    "ot.compute_binned_ot_couplings",
                    STATUS_DEGRADED,
                    f"Bin transition {i}->{i + 1} had 0 shared-region OT mass; falling back to unconditioned cross-region OT coupling.",
                    fallback_used=True,
                    fallback_reason="cross_region_block_ot_fallback",
                    logger_obj=logger,
                )
                p = _solve_ot_block(z1, z2, sinkhorn_eps, unbalanced, reg_m)
        else:
            p = _solve_ot_block(z1, z2, sinkhorn_eps, unbalanced, reg_m)

        p = p / (p.sum() + 1e-12)
        couplings.append((z1, z2, t1, t2, p, c1, c2))

    # Also add bridge couplings for any region that skipped intermediate bins (e.g. CB/Ocx from bin 0 to bin 4)
    if has_multi_cond and c_binned is not None:
        all_regs = np.unique(np.concatenate([cb.argmax(axis=-1) for cb in c_binned]))
        for r in all_regs:
            present = [
                b_idx
                for b_idx in range(n_bins)
                if np.any(c_binned[b_idx].argmax(axis=-1) == r)
            ]
            for k in range(len(present) - 1):
                b_start, b_end = present[k], present[k + 1]
                if b_end - b_start > 1:
                    idx1 = np.where(c_binned[b_start].argmax(axis=-1) == r)[0]
                    idx2 = np.where(c_binned[b_end].argmax(axis=-1) == r)[0]
                    z1_r = z_binned[b_start][idx1]
                    z2_r = z_binned[b_end][idx2]
                    c1_r = c_binned[b_start][idx1]
                    c2_r = c_binned[b_end][idx2]
                    t_r1 = float(t_vals_binned[b_start][idx1].mean())
                    t_r2 = float(t_vals_binned[b_end][idx2].mean())
                    p_r = _solve_ot_block(
                        z1_r, z2_r, sinkhorn_eps, unbalanced, reg_m
                    )
                    p_r = p_r / (p_r.sum() + 1e-12)
                    couplings.append(
                        (z1_r, z2_r, t_r1, t_r2, p_r, c1_r, c2_r)
                    )

    if not had_cross_region_fallback:
        report_status(
            "ot.compute_binned_ot_couplings",
            STATUS_NORMAL,
            f"Computed {len(couplings)} OT couplings across {n_bins} bins (multi_cond={has_multi_cond}, time_space={time_space}).",
            logger_obj=logger,
        )
    return couplings, t_binned


