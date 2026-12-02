from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.stats import spearmanr, wasserstein_distance

from pipeline.core.evaluation import compute_binned_trajectory_metrics
from pipeline.core.ot import _compute_smart_age_bins
from pipeline.utils.status import STATUS_DEGRADED, STATUS_NORMAL, report_status

logger = logging.getLogger(__name__)


def _is_missing(val: Any) -> bool:
    """Helper to check if a donor identifier or metadata field is missing."""
    if val is None:
        return True
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return True
    if pd.isna(val):
        return True
    s = str(val).strip()
    return s.lower() in {"", "nan", "none", "na", "<na>", "null"}


def _safe_interp1d(
    t_grid: np.ndarray, y_grid: np.ndarray, t_target: np.ndarray
) -> np.ndarray:
    """Safely interpolate multidimensional arrays along axis 0 even with edge cases."""
    t_g = np.asarray(t_grid, dtype=np.float64).ravel()
    y_g = np.asarray(y_grid, dtype=np.float64)
    t_t = np.asarray(t_target, dtype=np.float64).ravel()

    if len(t_g) == 0:
        report_status(
            "ablation_splits._safe_interp1d",
            STATUS_DEGRADED,
            "Empty t_grid (len=0); returning zero-filled interpolation fallback.",
            fallback_used=True,
            fallback_reason="empty_t_grid",
            logger_obj=logger,
        )
        return np.zeros((len(t_t), y_g.shape[-1]), dtype=np.float64)
    if len(t_g) == 1:
        report_status(
            "ablation_splits._safe_interp1d",
            STATUS_DEGRADED,
            "Single-point t_grid (len=1); repeating constant prediction across t_target.",
            fallback_used=True,
            fallback_reason="singleton_t_grid",
            logger_obj=logger,
        )
        return np.repeat(y_g[:1], len(t_t), axis=0)

    order = np.argsort(t_g)
    t_sorted = t_g[order]
    y_sorted = y_g[order]

    unique_mask = np.concatenate(([True], np.diff(t_sorted) > 1e-12))
    t_unique = t_sorted[unique_mask]
    y_unique = y_sorted[unique_mask]

    if len(t_unique) == 1:
        return np.repeat(y_unique[:1], len(t_t), axis=0)

    f = interp1d(
        t_unique,
        y_unique,
        axis=0,
        bounds_error=False,
        fill_value="extrapolate",
    )
    return f(t_t)


def resolve_unified_donor_ids(
    obs: pd.DataFrame, preferred_col: str = "donor_id"
) -> np.ndarray:
    """
    Coalesces donor identifiers across BrainSpan (donor_id) and GTEx (subject_id)
    so zero samples have missing/NaN donor IDs.

    Args:
        obs: Cell/sample metadata DataFrame.
        preferred_col: Primary donor column to check first.

    Returns:
        1D np.ndarray of str of length len(obs).
    """
    if len(obs) == 0:
        return np.array([], dtype=str)

    # Candidate columns checked in order, deduplicated
    candidate_cols: list[str] = []
    for col in [preferred_col, "donor_id", "subject_id", "SUBJID", "donor_name"]:
        if col and col not in candidate_cols:
            candidate_cols.append(col)

    avail_cols = [c for c in candidate_cols if c in obs.columns]
    col_series = [obs[c].to_numpy() for c in avail_cols]

    has_dataset = "dataset" in obs.columns
    dataset_vals = obs["dataset"].to_numpy() if has_dataset else None

    indices = obs.index.to_numpy()
    n = len(obs)
    donor_ids: list[str] = ["" for _ in range(n)]

    for i in range(n):
        chosen_id: str | None = None
        for series in col_series:
            val = series[i]
            if not _is_missing(val):
                if isinstance(val, float) and val.is_integer():
                    chosen_id = str(int(val))
                else:
                    chosen_id = str(val).strip()
                break

        if chosen_id is None:
            idx_str = str(indices[i]).strip()
            if idx_str.startswith("GTEX-"):
                chosen_id = "-".join(idx_str.split("-")[:2])
            else:
                chosen_id = idx_str

        if has_dataset and dataset_vals is not None:
            ds_val = dataset_vals[i]
            if not _is_missing(ds_val):
                ds_str = str(ds_val).strip()
                prefix = f"{ds_str}:"
                if not chosen_id.startswith(prefix):
                    chosen_id = f"{prefix}{chosen_id}"

        donor_ids[i] = chosen_id

    return np.asarray(donor_ids, dtype=str)


def compute_ablation_test_mask(
    obs: pd.DataFrame,
    split_strategy: str = "none",
    age_col: str = "age_numerical",
    test_age_min: float = 30.0,
    test_age_max: float = 40.0,
    holdout_windows: list[list[float]] | list[tuple[float, float]] | None = None,
    donor_col: str = "donor_id",
    donor_holdout_frac: float = 0.2,
    random_holdout_frac: float = 0.5,
    cv_n_folds: int = 5,
    cv_fold_index: int = 0,
    seed: int = 42,
    are_all_data_used_for_train: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Computes boolean test mask and split diagnostics for train/test cross-sectional splits.

    Supports:
        - "none": legacy training on full data (when are_all_data_used_for_train=True)
                  or age window holdout (when are_all_data_used_for_train=False)
        - "age_window" / "age_window_holdout": holdout by continuous age interval(s)
        - "donor_holdout": donor-level age-stratified cross-sectional holdout (zero donor overlap)
        - "donor_kfold": donor-level age-stratified K-fold cross-validation (zero donor overlap)
        - "donor_subsample" / "random_subsample" / "random_holdout":
          donor-level random holdout (zero donor overlap)

    Returns:
        (test_mask, split_info)
    """
    n_samples = len(obs)
    if n_samples == 0:
        report_status(
            "ablation_splits.compute_ablation_test_mask",
            STATUS_DEGRADED,
            "Empty obs DataFrame (n_samples=0); returning empty test mask.",
            fallback_used=True,
            fallback_reason="empty_obs",
            logger_obj=logger,
        )
        return np.zeros(0, dtype=bool), {
            "split_strategy": (split_strategy or "none").lower().strip(),
            "n_train_samples": 0,
            "n_test_samples": 0,
            "n_train_donors": 0,
            "n_test_donors": 0,
            "donor_overlap_count": 0,
            "status": STATUS_DEGRADED,
        }

    # Resolve numerical ages
    if age_col in obs.columns:
        ages = pd.to_numeric(obs[age_col], errors="coerce").to_numpy(dtype=np.float64)
    elif "age" in obs.columns:
        ages = pd.to_numeric(obs["age"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        ages = np.full(n_samples, np.nan, dtype=np.float64)

    strategy = (split_strategy or "none").lower().strip()
    test_mask = np.zeros(n_samples, dtype=bool)
    split_degraded_reason: str | None = None

    if strategy == "none":
        if are_all_data_used_for_train:
            test_mask = np.zeros(n_samples, dtype=bool)
        else:
            if holdout_windows and len(holdout_windows) > 0:
                for w in holdout_windows:
                    test_mask |= (ages >= float(w[0])) & (ages <= float(w[1]))
            else:
                test_mask = (ages >= float(test_age_min)) & (ages <= float(test_age_max))

    elif strategy in ("age_window", "age_window_holdout"):
        windows = (
            holdout_windows
            if holdout_windows and len(holdout_windows) > 0
            else [[test_age_min, test_age_max]]
        )
        for w in windows:
            test_mask |= (ages >= float(w[0])) & (ages <= float(w[1]))

    elif strategy == "donor_holdout":
        donor_ids = resolve_unified_donor_ids(obs, donor_col)
        unique_donors = np.unique(donor_ids)
        n_unique_donors = len(unique_donors)

        if n_unique_donors >= 2:
            donor_mean_ages = np.zeros(n_unique_donors, dtype=np.float64)
            for idx_u, u in enumerate(unique_donors):
                sample_ages = ages[donor_ids == u]
                valid_ages = sample_ages[~np.isnan(sample_ages)]
                donor_mean_ages[idx_u] = (
                    float(np.mean(valid_ages)) if len(valid_ages) > 0 else 0.0
                )

            sorted_indices = sorted(
                range(n_unique_donors),
                key=lambda i: (donor_mean_ages[i], unique_donors[i]),
            )
            sorted_donors = unique_donors[sorted_indices]

            n_strata = min(10, max(2, n_unique_donors // 4))
            n_strata = min(n_strata, n_unique_donors)
            strata = np.array_split(sorted_donors, n_strata)

            rng = np.random.RandomState(seed)
            heldout_donors: set[str] = set()
            for stratum in strata:
                n_stratum = len(stratum)
                k_stratum = int(round(n_stratum * donor_holdout_frac))
                if k_stratum > 0:
                    chosen = rng.choice(
                        stratum, size=min(k_stratum, n_stratum), replace=False
                    )
                    heldout_donors.update(chosen)

            # Ensure at least 1 test donor and at least 1 train donor when n_unique_donors >= 2
            if len(heldout_donors) == 0:
                heldout_donors.add(str(rng.choice(sorted_donors)))
            elif len(heldout_donors) >= n_unique_donors:
                to_keep = rng.choice(sorted(list(heldout_donors)))
                heldout_donors.remove(to_keep)

            test_mask = np.isin(donor_ids, list(heldout_donors))
        else:
            split_degraded_reason = f"donor_holdout_insufficient_donors:{n_unique_donors}"
            report_status(
                "ablation_splits.compute_ablation_test_mask",
                STATUS_DEGRADED,
                f"donor_holdout requires >=2 unique donors (got {n_unique_donors}); returning empty test mask.",
                fallback_used=True,
                fallback_reason="insufficient_unique_donors",
                logger_obj=logger,
            )
            test_mask = np.zeros(n_samples, dtype=bool)

    elif strategy == "donor_kfold":
        donor_ids = resolve_unified_donor_ids(obs, donor_col)
        unique_donors = np.unique(donor_ids)
        n_unique_donors = len(unique_donors)
        n_folds = max(1, int(cv_n_folds))

        if n_unique_donors >= 2 and n_folds > 1:
            donor_mean_ages = np.zeros(n_unique_donors, dtype=np.float64)
            for idx_u, u in enumerate(unique_donors):
                sample_ages = ages[donor_ids == u]
                valid_ages = sample_ages[~np.isnan(sample_ages)]
                donor_mean_ages[idx_u] = (
                    float(np.mean(valid_ages)) if len(valid_ages) > 0 else 0.0
                )

            sorted_indices = sorted(
                range(n_unique_donors),
                key=lambda i: (donor_mean_ages[i], unique_donors[i]),
            )
            sorted_donors = unique_donors[sorted_indices]

            perm_offset = int(np.random.RandomState(seed).randint(0, n_folds))
            target_fold = int(cv_fold_index) % n_folds

            heldout_donors = [
                str(donor)
                for rank, donor in enumerate(sorted_donors)
                if (rank + perm_offset) % n_folds == target_fold
            ]
            test_mask = np.isin(donor_ids, list(heldout_donors))
        else:
            split_degraded_reason = f"donor_kfold_insufficient_donors_or_folds:{n_unique_donors}:{n_folds}"
            report_status(
                "ablation_splits.compute_ablation_test_mask",
                STATUS_DEGRADED,
                f"donor_kfold requires >=2 unique donors and >1 folds (got donors={n_unique_donors}, folds={n_folds}); returning empty test mask.",
                fallback_used=True,
                fallback_reason="insufficient_unique_donors",
                logger_obj=logger,
            )
            test_mask = np.zeros(n_samples, dtype=bool)

    elif strategy in ("donor_subsample", "random_subsample", "random_holdout"):
        donor_ids = resolve_unified_donor_ids(obs, donor_col)
        unique_donors = np.unique(donor_ids)
        n_unique_donors = len(unique_donors)

        if n_unique_donors >= 2:
            rng = np.random.RandomState(seed)
            n_test_donors = int(round(n_unique_donors * float(random_holdout_frac)))
            n_test_donors = min(max(1, n_test_donors), n_unique_donors - 1)
            heldout_donors = rng.choice(
                unique_donors, size=n_test_donors, replace=False
            )
            test_mask = np.isin(donor_ids, heldout_donors)
        else:
            split_degraded_reason = f"{strategy}_insufficient_donors:{n_unique_donors}"
            report_status(
                "ablation_splits.compute_ablation_test_mask",
                STATUS_DEGRADED,
                f"{strategy} requires >=2 unique donors (got {n_unique_donors}); returning empty test mask.",
                fallback_used=True,
                fallback_reason="insufficient_unique_donors",
                logger_obj=logger,
            )
            test_mask = np.zeros(n_samples, dtype=bool)

    else:
        raise ValueError(
            f"Unknown split_strategy '{split_strategy}'. "
            "Supported: 'none', 'age_window', 'donor_holdout', 'donor_kfold', "
            "'donor_subsample', 'random_subsample'."
        )

    # Compute diagnostics
    train_mask = ~test_mask
    n_train_samples = int(np.sum(train_mask))
    n_test_samples = int(np.sum(test_mask))

    unified_donors = resolve_unified_donor_ids(obs, donor_col)
    train_donors = set(unified_donors[train_mask])
    test_donors = set(unified_donors[test_mask])
    donor_overlap_count = len(train_donors.intersection(test_donors))

    split_status = STATUS_DEGRADED if split_degraded_reason else STATUS_NORMAL
    if not split_degraded_reason:
        report_status(
            "ablation_splits.compute_ablation_test_mask",
            STATUS_NORMAL,
            (
                f"Split strategy='{strategy}': train={n_train_samples} ({len(train_donors)} donors), "
                f"test={n_test_samples} ({len(test_donors)} donors), overlap={donor_overlap_count}"
            ),
            logger_obj=logger,
        )

    split_info: dict[str, Any] = {
        "split_strategy": strategy,
        "n_train_samples": n_train_samples,
        "n_test_samples": n_test_samples,
        "n_train_donors": len(train_donors),
        "n_test_donors": len(test_donors),
        "donor_overlap_count": int(donor_overlap_count),
        "status": split_status,
    }

    return test_mask, split_info


def restandardize_train_test_arrays(
    x_raw_or_scaled: np.ndarray,
    train_mask: np.ndarray,
    scale_max_value: float | None = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Standardizes training and test arrays using train-only mean and standard deviation.

    Matches sc.pp.scale(..., max_value=scale_max_value) without data leakage across
    heldout test donors or age windows.

    Args:
        x_raw_or_scaled: Expression matrix of shape (N, G).
        train_mask: Boolean mask of shape (N,) indicating training samples.
        scale_max_value: Optional upper/lower clipping threshold matching sc.pp.scale.

    Returns:
        (x_train, x_test, mean, std)
    """
    if hasattr(x_raw_or_scaled, "toarray"):
        x = x_raw_or_scaled.toarray()
    elif hasattr(x_raw_or_scaled, "values"):
        x = x_raw_or_scaled.values
    else:
        x = np.asarray(x_raw_or_scaled)

    x = np.asarray(x, dtype=np.float64)
    train_mask = np.asarray(train_mask, dtype=bool)

    n_train = int(np.sum(train_mask))
    if n_train <= 1:
        mean = (
            x[train_mask].mean(axis=0, keepdims=True)
            if n_train == 1
            else np.zeros((1, x.shape[1]), dtype=np.float64)
        )
        std = np.ones((1, x.shape[1]), dtype=np.float64)
    else:
        mean = x[train_mask].mean(axis=0, keepdims=True)
        std = x[train_mask].std(axis=0, ddof=1, keepdims=True)
        std = np.where(np.isnan(std) | (std < 1e-8), 1.0, std)

    x_train = (x[train_mask] - mean) / std
    x_test = (x[~train_mask] - mean) / std

    if scale_max_value is not None:
        clip_val = float(scale_max_value)
        x_train = np.clip(x_train, -clip_val, clip_val)
        x_test = np.clip(x_test, -clip_val, clip_val)

    return (
        x_train.astype(np.float32),
        x_test.astype(np.float32),
        mean.ravel().astype(np.float32),
        std.ravel().astype(np.float32),
    )


def evaluate_holdout_and_uncertainty_calibration(
    mean_pred_x: np.ndarray,
    std_pred_x: np.ndarray | None,
    t_continuous: np.ndarray,
    x_train: np.ndarray,
    t_train: np.ndarray,
    x_test: np.ndarray | None = None,
    t_test: np.ndarray | None = None,
    num_bins: int = 15,
    pred_x_node: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Evaluates sampling-density uncertainty calibration on continuous time grid,
    binned trajectory fidelity on holdout test set, gene-wise 1D Wasserstein distance
    (both raw and residual-calibrated), multivariate covariance/SWD fidelity,
    and cell-level 95% prediction interval coverage.

    Returns:
        Dictionary of finite float metrics.
    """
    t_c = np.asarray(t_continuous, dtype=np.float64).ravel()
    t_tr = np.asarray(t_train, dtype=np.float64).ravel()
    mean_pred_arr = np.asarray(mean_pred_x, dtype=np.float64)
    if mean_pred_arr.ndim == 1:
        mean_pred_arr = mean_pred_arr[:, None]
    metrics: dict[str, float] = {}
    degraded_reasons: list[str] = []

    # 1. Sampling-density uncertainty calibration on t_continuous
    if len(t_tr) > 0 and len(t_c) > 0:
        d_t = np.min(np.abs(t_c[:, None] - t_tr[None, :]), axis=1)
    else:
        d_t = np.zeros(len(t_c), dtype=np.float64)

    if std_pred_x is not None:
        std_arr = np.asarray(std_pred_x, dtype=np.float64)
        if std_arr.ndim == 2:
            u_t = np.mean(std_arr, axis=1)
        elif std_arr.ndim == 3:
            u_t = np.mean(std_arr, axis=(1, 2))
        else:
            u_t = std_arr.ravel()

        d_t_const = len(d_t) < 2 or np.all(d_t == d_t[0]) or np.std(d_t) < 1e-12
        u_t_const = len(u_t) < 2 or np.all(u_t == u_t[0]) or np.std(u_t) < 1e-12

        if d_t_const or u_t_const:
            metrics["uncertainty_design_dist_spearman"] = float("nan")
            metrics["uncertainty_design_dist_pvalue"] = float("nan")
            degraded_reasons.append("constant_design_dist_or_uncertainty")
            report_status(
                "ablation_splits.evaluate_holdout",
                STATUS_DEGRADED,
                f"Constant design distance or uncertainty (d_t_const={d_t_const}, u_t_const={u_t_const}); returning NaN for Spearman calibration.",
                fallback_used=True,
                fallback_reason="constant_uncertainty_or_design_dist",
                logger_obj=logger,
            )
        else:
            res = spearmanr(d_t, u_t)
            corr = float(res.statistic if hasattr(res, "statistic") else res.correlation)
            pval = float(res.pvalue)
            if np.isnan(corr) or np.isnan(pval):
                degraded_reasons.append("nan_spearman_calibration")
                report_status(
                    "ablation_splits.evaluate_holdout",
                    STATUS_DEGRADED,
                    "Spearman uncertainty calibration produced NaN; preserving NaN.",
                    fallback_used=True,
                    fallback_reason="nan_spearman_calibration",
                    logger_obj=logger,
                )
            metrics["uncertainty_design_dist_spearman"] = corr
            metrics["uncertainty_design_dist_pvalue"] = pval

    # 2. Holdout test evaluation
    if x_test is not None and t_test is not None and len(x_test) > 0:
        x_te = np.asarray(x_test, dtype=np.float64)
        if x_te.ndim == 1:
            x_te = x_te[:, None]
        t_te = np.asarray(t_test, dtype=np.float64).ravel()

        # A. Binned trajectory fidelity + effective bin count diagnostic
        n_unique_t_test = len(np.unique(t_te))
        effective_bins = min(num_bins, max(2, n_unique_t_test))
        age_bins_te = _compute_smart_age_bins(t_te, num_bins=effective_bins)
        n_effective_bins = int(
            len([b for b in np.unique(age_bins_te) if np.any(age_bins_te == b)])
        )
        metrics["test_n_effective_bins"] = float(n_effective_bins)

        binned_res = compute_binned_trajectory_metrics(
            mean_pred_x=mean_pred_arr,
            t_continuous=t_c,
            x_obs=x_te,
            t_obs=t_te,
            num_bins=effective_bins,
        )
        for k, v in binned_res.items():
            if k == "status" or isinstance(v, (bool, str)):
                continue
            metrics[f"test_{k}"] = float(v)

        # B. Point prediction accuracy, residual train dispersion, and 95% PI coverage
        pred_test_mean = _safe_interp1d(t_c, mean_pred_arr, t_te)
        diff_te = pred_test_mean - x_te
        metrics["holdout_mean_abs_error"] = float(np.mean(np.abs(diff_te)))
        metrics["test_rmse"] = float(np.sqrt(np.mean(diff_te**2)))

        x_tr = np.asarray(x_train, dtype=np.float64)
        if x_tr.ndim == 1:
            x_tr = x_tr[:, None]
        pred_train_mean = _safe_interp1d(t_c, mean_pred_arr, t_tr)
        if len(x_tr) > 1 and len(pred_train_mean) == len(x_tr):
            resid_train = x_tr - pred_train_mean
            train_resid_std = np.std(resid_train, axis=0, ddof=1, keepdims=True)
        else:
            train_resid_std = np.ones((1, x_te.shape[1]), dtype=np.float64)

        train_resid_std = np.where(
            np.isnan(train_resid_std) | (train_resid_std < 1e-8),
            1e-4,
            train_resid_std,
        )

        if std_pred_x is not None:
            std_arr_in = np.asarray(std_pred_x, dtype=np.float64)
            if std_arr_in.ndim == 3:
                std_arr_in = np.mean(std_arr_in, axis=1)
            elif std_arr_in.ndim == 1:
                std_arr_in = std_arr_in[:, None]
            std_pred_at_t = np.maximum(_safe_interp1d(t_c, std_arr_in, t_te), 0.0)
            total_pred_std = np.sqrt(std_pred_at_t**2 + train_resid_std**2)

            lower_95 = pred_test_mean - 1.96 * total_pred_std
            upper_95 = pred_test_mean + 1.96 * total_pred_std
            is_covered = (x_te >= lower_95) & (x_te <= upper_95)
            metrics["holdout_coverage_95"] = float(np.mean(is_covered))
        else:
            total_pred_std = np.broadcast_to(train_resid_std, pred_test_mean.shape)

        # C. Gene-wise 1D Wasserstein distance: raw (backward-compatible) and residual-calibrated
        q_grid = np.linspace(0.005, 0.995, 100)
        q_test = np.quantile(x_te, q_grid, axis=0)  # [100, G]

        if pred_x_node is not None:
            pred_arr = np.asarray(pred_x_node, dtype=np.float64)
            t_min, t_max = float(np.min(t_te)), float(np.max(t_te))
            time_mask = (t_c >= t_min) & (t_c <= t_max)
            if not np.any(time_mask):
                nearest_idx = int(np.argmin(np.abs(t_c - (t_min + t_max) / 2.0)))
                time_mask = np.zeros(len(t_c), dtype=bool)
                time_mask[nearest_idx] = True

            if pred_arr.ndim == 3:  # [T, cells, G]
                pred_sub = pred_arr[time_mask]
                pred_dist = pred_sub.reshape(-1, pred_sub.shape[-1])
            elif pred_arr.ndim == 2:  # [T, G]
                pred_dist = pred_arr[time_mask]
            else:
                pred_dist = (
                    pred_arr.reshape(-1, x_te.shape[1])
                    if pred_arr.size >= x_te.shape[1]
                    else pred_test_mean
                )
        else:
            pred_dist = pred_test_mean

        if pred_dist.ndim == 1:
            pred_dist = pred_dist[None, :]
        if pred_dist.shape[0] == 0:
            pred_dist = pred_test_mean

        q_pred = np.quantile(pred_dist, q_grid, axis=0)  # [100, G]
        w1_per_gene = np.mean(np.abs(q_pred - q_test), axis=0)  # [G]
        metrics["test_gene_w1"] = float(np.mean(w1_per_gene))

        rng_cal = np.random.RandomState(42)
        n_te_samples, n_genes = pred_test_mean.shape
        m_cal = 20
        noise_cal = rng_cal.normal(0.0, 1.0, size=(n_te_samples, m_cal, n_genes))
        pred_dist_calibrated = (
            pred_test_mean[:, None, :] + total_pred_std[:, None, :] * noise_cal
        ).reshape(-1, n_genes)
        q_pred_cal = np.quantile(pred_dist_calibrated, q_grid, axis=0)  # [100, G]
        w1_cal_per_gene = np.mean(np.abs(q_pred_cal - q_test), axis=0)  # [G]
        metrics["test_gene_w1_calibrated"] = float(np.mean(w1_cal_per_gene))

        # D. Multivariate joint structure / covariance fidelity & top-gene SWD
        k_top = min(200, n_genes)
        if x_te.shape[0] >= 2:
            gene_vars = np.var(x_te, axis=0)
        else:
            gene_vars = np.zeros(n_genes, dtype=np.float64)
        top_idx = np.argsort(-gene_vars, kind="mergesort")[:k_top]

        x_te_raw = x_te[:, top_idx]
        pred_raw = pred_dist[:, top_idx]
        has_nonfinite_cov_inputs = (
            not np.all(np.isfinite(x_te_raw))
            or not np.all(np.isfinite(pred_raw))
        )

        if has_nonfinite_cov_inputs:
            degraded_reasons.append("nonfinite_cov_swd_inputs")
            report_status(
                "ablation_splits.evaluate_holdout",
                STATUS_DEGRADED,
                "Non-finite values in holdout/predicted expression; returning NaN for covariance and SWD metrics.",
                fallback_used=True,
                fallback_reason="nonfinite_inputs",
                logger_obj=logger,
            )
            metrics["test_cov_corr"] = float("nan")
            metrics["test_cov_frobenius_rel"] = float("nan")
            metrics["test_swd_top_genes"] = float("nan")
        else:
            x_te_top = x_te_raw
            pred_top = pred_raw

            if x_te_top.shape[0] >= 3 and pred_top.shape[0] >= 3 and k_top >= 1:
                c_test = np.atleast_2d(np.cov(x_te_top, rowvar=False))
                c_pred = np.atleast_2d(np.cov(pred_top, rowvar=False))
                if not np.all(np.isfinite(c_test)) or not np.all(np.isfinite(c_pred)):
                    degraded_reasons.append("nonfinite_covariance")
                    report_status(
                        "ablation_splits.evaluate_holdout",
                        STATUS_DEGRADED,
                        "Non-finite covariance matrix; returning NaN for covariance metrics.",
                        fallback_used=True,
                        fallback_reason="nonfinite_covariance",
                        logger_obj=logger,
                    )
                    metrics["test_cov_frobenius_rel"] = float("nan")
                    metrics["test_cov_corr"] = float("nan")
                else:
                    frob_diff = float(np.linalg.norm(c_pred - c_test, ord="fro"))
                    frob_test = float(np.linalg.norm(c_test, ord="fro"))
                    if frob_test < 1e-12:
                        metrics["test_cov_frobenius_rel"] = float("nan")
                        degraded_reasons.append("degenerate_test_covariance")
                        report_status(
                            "ablation_splits.evaluate_holdout",
                            STATUS_DEGRADED,
                            "Test covariance Frobenius norm is ~0; returning NaN for test_cov_frobenius_rel.",
                            fallback_used=True,
                            fallback_reason="degenerate_covariance",
                            logger_obj=logger,
                        )
                    else:
                        metrics["test_cov_frobenius_rel"] = frob_diff / frob_test

                    if k_top >= 2:
                        triu_i, triu_j = np.triu_indices(k_top, k=1)
                        off_test = c_test[triu_i, triu_j]
                        off_pred = c_pred[triu_i, triu_j]
                        if (
                            len(off_test) >= 2
                            and np.std(off_test) >= 1e-12
                            and np.std(off_pred) >= 1e-12
                        ):
                            ct_c = off_test - np.mean(off_test)
                            cp_c = off_pred - np.mean(off_pred)
                            denom = float(np.sqrt(np.sum(ct_c**2) * np.sum(cp_c**2)))
                            if denom >= 1e-12:
                                cov_corr = float(np.sum(ct_c * cp_c) / denom)
                            else:
                                cov_corr = float("nan")
                                degraded_reasons.append("degenerate_offdiag_cov")
                        else:
                            cov_corr = float("nan")
                            degraded_reasons.append("degenerate_offdiag_cov")
                            report_status(
                                "ablation_splits.evaluate_holdout",
                                STATUS_DEGRADED,
                                "Degenerate off-diagonal covariance variance; returning NaN for test_cov_corr.",
                                fallback_used=True,
                                fallback_reason="degenerate_covariance",
                                logger_obj=logger,
                            )
                    else:
                        cov_corr = float("nan")
                        degraded_reasons.append("k_top_lt_2")
                        report_status(
                            "ablation_splits.evaluate_holdout",
                            STATUS_DEGRADED,
                            f"Need k_top >= 2 for off-diagonal covariance correlation (got k_top={k_top}); returning NaN for test_cov_corr.",
                            fallback_used=True,
                            fallback_reason="insufficient_genes_for_cov_corr",
                            logger_obj=logger,
                        )
                    metrics["test_cov_corr"] = cov_corr
            else:
                degraded_reasons.append("insufficient_samples_for_cov")
                report_status(
                    "ablation_splits.evaluate_holdout",
                    STATUS_DEGRADED,
                    f"Insufficient samples for covariance evaluation (x_te_top={x_te_top.shape[0]}, pred_top={pred_top.shape[0]}, k_top={k_top}); returning NaN.",
                    fallback_used=True,
                    fallback_reason="insufficient_samples_for_cov",
                    logger_obj=logger,
                )
                metrics["test_cov_corr"] = float("nan")
                metrics["test_cov_frobenius_rel"] = float("nan")

            if k_top >= 1 and pred_top.shape[0] >= 1 and x_te_top.shape[0] >= 1:
                rng_swd = np.random.RandomState(42)
                directions = rng_swd.normal(0.0, 1.0, size=(k_top, 50))
                dir_norms = np.linalg.norm(directions, axis=0, keepdims=True)
                dir_norms = np.where(dir_norms < 1e-12, 1.0, dir_norms)
                directions = directions / dir_norms

                proj_pred = pred_top @ directions
                proj_test = x_te_top @ directions
                swd_vals = [
                    float(wasserstein_distance(proj_pred[:, j], proj_test[:, j]))
                    for j in range(50)
                ]
                metrics["test_swd_top_genes"] = float(np.mean(swd_vals))
            else:
                degraded_reasons.append("empty_swd")
                report_status(
                    "ablation_splits.evaluate_holdout",
                    STATUS_DEGRADED,
                    "Empty projection array for SWD; returning NaN for test_swd_top_genes.",
                    fallback_used=True,
                    fallback_reason="empty_swd",
                    logger_obj=logger,
                )
                metrics["test_swd_top_genes"] = float("nan")

    out_metrics = {k: float(v) for k, v in metrics.items()}
    nonfinite = [k for k, v in out_metrics.items() if not np.isfinite(v)]
    if nonfinite:
        report_status(
            "ablation_splits.evaluate_holdout",
            STATUS_DEGRADED,
            f"Non-finite metrics preserved as NaN: {nonfinite}",
            fallback_used=True,
            fallback_reason="nonfinite_metrics",
            logger_obj=logger,
        )
    elif not degraded_reasons:
        report_status(
            "ablation_splits.evaluate_holdout",
            STATUS_NORMAL,
            f"Completed holdout/uncertainty evaluation cleanly across {len(out_metrics)} finite metrics.",
            logger_obj=logger,
        )

    return out_metrics
