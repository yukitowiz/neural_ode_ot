from __future__ import annotations

import os
import numpy as np
import pandas as pd
from numba import jit, prange


@jit(nopython=True)
def fast_dtw_distance(s1: np.ndarray, s2: np.ndarray) -> float:
    """Computes the exact Dynamic Time Warping (DTW) distance between two 1D arrays using O(T) rolling-row memory."""
    l1 = len(s1)
    l2 = len(s2)
    prev = np.full(l2 + 1, np.inf)
    curr = np.full(l2 + 1, np.inf)
    prev[0] = 0.0

    for i in range(1, l1 + 1):
        curr[0] = np.inf
        s1_val = s1[i - 1]
        for j in range(1, l2 + 1):
            cost = abs(s1_val - s2[j - 1])
            last_min = prev[j - 1]
            if prev[j] < last_min:
                last_min = prev[j]
            if curr[j - 1] < last_min:
                last_min = curr[j - 1]
            curr[j] = cost + last_min
        for j in range(0, l2 + 1):
            prev[j] = curr[j]
    return prev[l2]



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
    corr_matrix = np.corrcoef(residuals, rowvar=False)
    corr_matrix = np.nan_to_num(corr_matrix)

    if logger:
        logger.info(
            "Discovery: Computing pairwise DTW distance matrix on NODE trajectories (parallelized)"
        )
    trajectories = np.ascontiguousarray(mean_pred_x.T, dtype=np.float64)
    dtw_matrix = compute_dtw_matrix_parallel(trajectories)

    dtw_min = dtw_matrix.min()
    dtw_max = dtw_matrix.max()
    if dtw_max - dtw_min > 1e-8:
        norm_dtw = (dtw_matrix - dtw_min) / (dtw_max - dtw_min)
    else:
        norm_dtw = np.zeros_like(dtw_matrix)

    abs_corr = np.abs(corr_matrix)
    valid_mask = np.triu(abs_corr < corr_threshold, k=1)
    n_filtered = int(valid_mask.sum())

    if logger:
        logger.info(
            f"Discovery: Identified {n_filtered} pairs with |R_residual| < {corr_threshold}"
        )

    if n_filtered > 0:
        score_mat = np.where(valid_mask, (1.0 - abs_corr) * (1.0 - norm_dtw), -1.0)
        flat_scores = score_mat.ravel()
        k_eff = min(top_k, n_filtered)
        top_flat_idx = np.argpartition(flat_scores, -k_eff)[-k_eff:]
        top_flat_idx = top_flat_idx[np.argsort(flat_scores[top_flat_idx])[::-1]]
        idx_i_arr, idx_j_arr = np.unravel_index(top_flat_idx, score_mat.shape)

        results = [
            {
                "gene_i": gene_names[int(i)],
                "gene_j": gene_names[int(j)],
                "idx_i": int(i),
                "idx_j": int(j),
                "residual_corr": float(corr_matrix[i, j]),
                "dtw_distance": float(dtw_matrix[i, j]),
                "norm_dtw": float(norm_dtw[i, j]),
                "discovery_score": float(score_mat[i, j]),
            }
            for i, j in zip(idx_i_arr, idx_j_arr)
        ]
        df_top = pd.DataFrame(results)
    else:
        df_top = pd.DataFrame(
            columns=[
                "gene_i",
                "gene_j",
                "idx_i",
                "idx_j",
                "residual_corr",
                "dtw_distance",
                "norm_dtw",
                "discovery_score",
            ]
        )

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "nonlinear_discovery_pairs.csv")
    df_top.to_csv(csv_path, index=False)
    if logger:
        logger.info(f"Discovery: Saved top discovery pairs to {csv_path}")

    return df_top, residuals, corr_matrix, dtw_matrix

