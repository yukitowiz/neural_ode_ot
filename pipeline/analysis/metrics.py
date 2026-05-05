from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance


def compute_emd(pred_traj: np.ndarray, target_dist: np.ndarray) -> float:
    pred_midpoint = pred_traj[len(pred_traj) // 2]
    return float(wasserstein_distance(pred_midpoint.flatten(), target_dist.flatten()))


def compute_smoothness(traj: np.ndarray) -> float:
    traj_mean = traj.mean(axis=1) if traj.ndim == 3 else traj
    return float(np.linalg.norm(np.diff(traj_mean, n=2, axis=0)))


def compute_continuity(traj: np.ndarray) -> float:
    traj_mean = traj.mean(axis=1) if traj.ndim == 3 else traj
    return float(np.var(traj_mean, axis=0).mean())


def compute_all_metrics(pred_traj: np.ndarray, target_dist: np.ndarray) -> dict[str, float]:
    return {
        "emd": compute_emd(pred_traj, target_dist),
        "smoothness": compute_smoothness(pred_traj),
        "continuity": compute_continuity(pred_traj),
    }
