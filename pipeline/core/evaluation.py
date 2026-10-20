from __future__ import annotations
from scipy.interpolate import interp1d
from sklearn.metrics import r2_score
import numpy as np

from pipeline.core.ot import _compute_smart_age_bins


def compute_trajectory_metrics(
    pred_traj: np.ndarray, true_traj: np.ndarray
) -> dict[str, float]:
    """
    Computes trajectory fidelity metrics (R2 score and MSE).

    Args:
        pred_traj: Predicted trajectory of shape (T, Genes)
        true_traj: True trajectory of shape (T, Genes)

    Returns:
        Dictionary containing r2_mean, r2_median, and mse metrics.
    """
    # 1. R2 Score (Mean and Median over all genes)
    pred_clean = np.nan_to_num(pred_traj, nan=0.0)
    true_clean = np.nan_to_num(true_traj, nan=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2_per_gene = r2_score(true_clean, pred_clean, multioutput="raw_values")

    # Filter out NaNs if any zero-variance genes exist in true_traj
    r2_per_gene = r2_per_gene[~np.isnan(r2_per_gene)]

    # 2. Mean Squared Error
    mse = np.mean((pred_traj - true_traj) ** 2)

    r2_mean = float(np.mean(r2_per_gene)) if len(r2_per_gene) > 0 else 0.0
    r2_median = float(np.median(r2_per_gene)) if len(r2_per_gene) > 0 else 0.0

    return {"r2_mean": r2_mean, "r2_median": r2_median, "mse": float(mse)}


def compute_binned_trajectory_metrics(
    mean_pred_x: np.ndarray,
    t_continuous: np.ndarray,
    x_obs: np.ndarray,
    t_obs: np.ndarray,
    num_bins: int = 15,
) -> dict[str, float]:
    """
    Computes genome-wide age-binned trajectory fidelity metrics (Pearson r, R2, and MSE
    against empirical age-bin means, free of unmodeled single-donor noise).
    """
    t_np = np.asarray(t_obs, dtype=np.float64).ravel()
    x_np = np.asarray(x_obs, dtype=np.float64)
    age_bins = _compute_smart_age_bins(t_np, num_bins=num_bins)
    unique_bins = [b for b in np.unique(age_bins) if np.any(age_bins == b)]
    bin_idx_list = [np.where(age_bins == b)[0] for b in unique_bins]
    t_binned_vals = np.array([float(t_np[idx].mean()) for idx in bin_idx_list], dtype=np.float64)

    if len(bin_idx_list) < 2:
        return {
            "r_binned_median": 0.0,
            "r_binned_mean": 0.0,
            "r_binned_pos_frac": 0.0,
            "r2_binned_median": 0.0,
            "r2_binned_mean": 0.0,
            "mse_binned": 0.0,
        }

    obs_bin_means = np.stack([x_np[idx].mean(axis=0) for idx in bin_idx_list], axis=0)
    f_interp = interp1d(
        np.asarray(t_continuous, dtype=np.float64).ravel(),
        np.asarray(mean_pred_x, dtype=np.float64),
        axis=0,
        fill_value="extrapolate",
    )
    pred_bin_means = f_interp(t_binned_vals)

    obs_c = obs_bin_means - obs_bin_means.mean(axis=0, keepdims=True)
    pred_c = pred_bin_means - pred_bin_means.mean(axis=0, keepdims=True)
    num = (obs_c * pred_c).sum(axis=0)
    den = np.sqrt((obs_c**2).sum(axis=0) * (pred_c**2).sum(axis=0)) + 1e-12
    r_genes = num / den

    ss_res = ((obs_bin_means - pred_bin_means) ** 2).sum(axis=0)
    ss_tot = (obs_c**2).sum(axis=0) + 1e-12
    r2_genes = 1.0 - ss_res / ss_tot

    mse_binned = float(np.mean((obs_bin_means - pred_bin_means) ** 2))

    return {
        "r_binned_median": float(np.median(r_genes)),
        "r_binned_mean": float(np.mean(r_genes)),
        "r_binned_pos_frac": float(np.mean(r_genes > 0)),
        "r2_binned_median": float(np.median(r2_genes)),
        "r2_binned_mean": float(np.mean(r2_genes)),
        "mse_binned": mse_binned,
    }

