from __future__ import annotations

import os
import numpy as np
import pandas as pd
from numba import jit, prange


@jit(nopython=True)
def fast_dtw_distance(s1: np.ndarray, s2: np.ndarray) -> float:
    """Computes the Dynamic Time Warping (DTW) distance between two 1D arrays."""
    l1 = len(s1)
    l2 = len(s2)
    dtw_matrix = np.full((l1 + 1, l2 + 1), np.inf)
    dtw_matrix[0, 0] = 0.0

    for i in range(1, l1 + 1):
        for j in range(1, l2 + 1):
            cost = abs(s1[i - 1] - s2[j - 1])
            last_min = min(
                dtw_matrix[i - 1, j],  # insertion
                dtw_matrix[i, j - 1],  # deletion
                dtw_matrix[i - 1, j - 1],  # match
            )
            dtw_matrix[i, j] = cost + last_min
    return dtw_matrix[l1, l2]


@jit(nopython=True, parallel=True)
def compute_dtw_matrix_parallel(trajectories: np.ndarray) -> np.ndarray:
    """Computes the pairwise DTW distance matrix for all trajectories in parallel.

    trajectories: np.ndarray of shape [N, T] (N genes, T timepoints)
    """
    N, T = trajectories.shape
    dtw_mat = np.zeros((N, N))
    for i in prange(N):
        for j in range(i + 1, N):
            dist = fast_dtw_distance(trajectories[i], trajectories[j])
            dtw_mat[i, j] = dist
            dtw_mat[j, i] = dist
    return dtw_mat


def remove_linear_age_effect(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Removes the linear effect of age from raw gene expression data.

    x: np.ndarray of shape [cells, genes] (normalized/standardized expression)
    t: np.ndarray of shape [cells] (age/numerical time)
    """
    t_centered = t - np.mean(t)
    t_var = np.var(t)
    if t_var < 1e-8:
        # If age variance is virtually zero, just center the expression data
        return x - np.mean(x, axis=0)

    cov_xt = np.mean((x - np.mean(x, axis=0)) * t_centered[:, None], axis=0)
    w = cov_xt / t_var
    b = np.mean(x, axis=0) - w * np.mean(t)
    residuals = x - (t[:, None] * w + b)
    return residuals


def analyze_non_linear_discovery(
    x_train: np.ndarray,
    t_train: np.ndarray,
    mean_pred_x: np.ndarray,
    gene_names: list[str] | np.ndarray,
    output_dir: str,
    corr_threshold: float = 0.2,
    top_k: int = 10,
    logger=None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Identifies gene pairs with low raw residual correlation but high dynamic synchrony.

    Returns:
        df_top: pd.DataFrame of top K discovered gene pairs.
        residuals: Residual expression matrix [cells, genes].
        corr_matrix: Pairwise residual correlation matrix [genes, genes].
        dtw_matrix: Pairwise trajectory DTW distance matrix [genes, genes].
    """
    if logger:
        logger.info("Discovery: Removing linear age effect from expression data")
    residuals = remove_linear_age_effect(x_train, t_train)

    if logger:
        logger.info("Discovery: Computing residual Pearson correlation matrix")
    # np.corrcoef computes Pearson correlation coefficients.
    # rowvar=False means columns (genes) represent variables.
    corr_matrix = np.corrcoef(residuals, rowvar=False)
    corr_matrix = np.nan_to_num(corr_matrix)

    if logger:
        logger.info(
            "Discovery: Computing pairwise DTW distance matrix on NODE trajectories (parallelized)"
        )
    # Trajectories are shape [T, genes] -> transpose to [genes, T] for pairwise distances
    trajectories = mean_pred_x.T
    dtw_matrix = compute_dtw_matrix_parallel(trajectories)

    # Normalize DTW distance to [0, 1] range to evaluate Discovery Score
    dtw_min = dtw_matrix.min()
    dtw_max = dtw_matrix.max()
    if dtw_max - dtw_min > 1e-8:
        norm_dtw = (dtw_matrix - dtw_min) / (dtw_max - dtw_min)
    else:
        norm_dtw = np.zeros_like(dtw_matrix)

    N = len(gene_names)
    results = []

    # Process pairwise statistics
    for i in range(N):
        for j in range(i + 1, N):
            r_val = corr_matrix[i, j]
            abs_r = abs(r_val)
            dtw_val = dtw_matrix[i, j]
            norm_dtw_val = norm_dtw[i, j]

            # Discovery Score: high if raw residual correlation is close to 0
            # AND the NODE trajectory DTW distance is close to 0 (norm_dtw is small, 1 - norm_dtw is large)
            score = (1.0 - abs_r) * (1.0 - norm_dtw_val)

            results.append(
                {
                    "gene_i": gene_names[i],
                    "gene_j": gene_names[j],
                    "idx_i": i,
                    "idx_j": j,
                    "residual_corr": r_val,
                    "dtw_distance": dtw_val,
                    "norm_dtw": norm_dtw_val,
                    "discovery_score": score,
                }
            )

    df_all = pd.DataFrame(results)

    # Filter for low linear correlation
    df_filtered = df_all[df_all["residual_corr"].abs() < corr_threshold].copy()

    # Sort by discovery score descending (highest discovery score represents best candidate pairs)
    df_filtered = df_filtered.sort_values(by="discovery_score", ascending=False)

    if logger:
        logger.info(
            f"Discovery: Identified {len(df_filtered)} pairs with |R_residual| < {corr_threshold}"
        )

    # Extract top K candidates
    df_top = df_filtered.head(top_k)

    # Save results to a CSV file
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "nonlinear_discovery_pairs.csv")
    df_top.to_csv(csv_path, index=False)
    if logger:
        logger.info(f"Discovery: Saved top discovery pairs to {csv_path}")

    return df_top, residuals, corr_matrix, dtw_matrix
