from __future__ import annotations
from sklearn.metrics import r2_score
import numpy as np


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
