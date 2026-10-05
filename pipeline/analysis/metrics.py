import numpy as np
from scipy.stats import wasserstein_distance

from pipeline.analysis.theoretical_metrics import (
    compute_coverage,
    compute_dise,
    compute_distance_to_design,
    compute_gap_ise,
    compute_interval_width,
    compute_ise,
    compute_largest_gap_mask,
    compute_peak_age_error,
    compute_sampling_geometry,
    compute_turning_point_error,
    compute_uncertainty_error_correlation,
    evaluate_theoretical_consistency,
    evaluate_theoretical_metrics,
    trapz_mean,
)


def compute_emd(pred_traj: np.ndarray, target_dist: np.ndarray) -> float:
    pred_midpoint = pred_traj[len(pred_traj) // 2]
    return float(wasserstein_distance(pred_midpoint.flatten(), target_dist.flatten()))


def compute_smoothness(traj: np.ndarray) -> float:
    traj_mean = traj.mean(axis=1) if traj.ndim == 3 else traj
    return float(np.linalg.norm(np.diff(traj_mean, n=2, axis=0)))


def compute_continuity(traj: np.ndarray) -> float:
    """Standard variance-based continuity."""
    traj_mean = traj.mean(axis=1) if traj.ndim == 3 else traj
    return float(np.var(traj_mean, axis=0).mean())


def compute_local_continuity(traj: np.ndarray) -> float:
    """scTRAM implementation from modules/pipeline_logic.py."""
    traj_mean = traj.mean(axis=1) if traj.ndim == 3 else traj
    local_vars = [
        np.var(traj_mean[i + 1] - traj_mean[i]) for i in range(len(traj_mean) - 1)
    ]
    return float(1.0 / (1.0 + np.mean(local_vars) + 1e-10))


def compute_all_metrics(
    pred_traj: np.ndarray, target_dist: np.ndarray
) -> dict[str, float]:
    return {
        "emd": compute_emd(pred_traj, target_dist),
        "smoothness": compute_smoothness(pred_traj),
        "continuity": compute_continuity(pred_traj),
        "local_continuity": compute_local_continuity(pred_traj),
    }
