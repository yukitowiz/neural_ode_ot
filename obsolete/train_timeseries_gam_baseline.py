#!/usr/bin/env python3
"""
GAM baseline runner for fair comparison against Neural ODE + OT runs.

This script is intentionally aligned with the shared comparison helpers so that
the baseline and the ODE pipeline:
- load the same real-data inputs
- use the same age-based train/test split
- apply the same train-only scaling
- write the same core output artifacts
- serialize metrics using a common schema

The model here is a per-gene GAM-like smoother over age. The runner is designed
to be conservative and explicit so that the baseline remains a clean comparator
rather than a moving target.

Expected usage:
    python train_timeseries_gam_baseline.py --config experiments/configs/exp_000_gam_baseline.yaml
    python train_timeseries_gam_baseline.py --config experiments/configs/exp_000_gam_baseline.yaml --out_dir experiments/runs/exp_000_gam_baseline_YYYYMMDD_HHMMSS

Outputs:
    - config.yaml
    - git_info.json
    - metrics.json
    - summary.txt
    - evaluation_summary.txt
    - gene_ranks.csv
    - predictions.csv
    - plots/...
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from tqdm.auto import tqdm

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline

try:
    import yaml
except Exception:
    yaml = None

from experiments.tools.comparison_shared import (
    build_split_data,
    compute_common_metrics,
    ensure_dir,
    ensure_plot_dir,
    load_config,
    load_anndata_pair,
    log,
    make_summary_lines,
    save_dataframe_csv,
    save_evaluation_summary,
    save_gene_rank_table,
    save_summary,
    snapshot_code_and_git,
    write_json,
    write_metrics,
)

from target_gene_sets import flatten_target_genes, genes_in_data, iter_target_genes_within_data


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


DEFAULT_CONFIG: Dict[str, Any] = {
    "name": "exp_000_gam_baseline",
    "notes": "Clean GAM baseline for fair comparison against Neural ODE+OT runs.",
    "seed": 42,
    "data": {
        "gtex_all_h5ad": "./data/gtex.h5ad",
        "gtex_brain_h5ad": "./data/gtex_brain.h5ad",
    },
    "model": {
        "type": "gam",
        "family": "gaussian",
        "formula": "expression ~ s(age_numerical)",
        "include_random_effects": False,
        "include_covariates": ["donor_id", "batch"],
        "use_global_scaling": True,
    },
    "preprocessing": {
        "age_column": "age_numerical",
        "age_holdout_min": 30.0,
        "age_holdout_max": 40.0,
        "standardize_on_train_only": True,
        "filter_low_variance": False,
        "variance_percentile": 30,
        "min_genes_per_sample": 1,
        "min_samples_per_gene": 1,
        "drop_all_nan_genes": True,
        "drop_all_nan_samples": True,
    },
    "gam": {
        "spline_df": 5,
        "spline_degree": 3,
        "smoothing_alpha": 0.05,
        "fit_method": "univariate_spline",
        "extrapolation_grid_points": 100,
        "predict_intervals": True,
        "interval_alpha": 0.05,
    },
    "evaluation": {
        "metrics": [
            "rmse",
            "mae",
            "r2",
            "spearman_corr",
            "coverage_95",
            "ci_width_mean",
            "extrapolation_rmse",
            "extrapolation_mae",
            "marker_rank_spearman",
            "stability_across_seeds",
        ],
        "holdout_strategy": "age_range",
        "holdout_age_range": [30.0, 40.0],
        "cv_folds": 5,
        "seed_repeats": 1,
    },
    "outputs": {
        "save_config_copy": True,
        "save_git_info": True,
        "save_metrics": True,
        "save_summary": True,
        "save_evaluation_summary": True,
        "save_plots": True,
        "save_predictions": True,
        "save_gene_rank_table": True,
        "save_intervals": True,
        "plot_dir_name": "plots",
    },
    "comparison": {
        "baseline_name": "exp_000_gam_baseline",
        "compare_against": [
            "exp_027_trapping_sindy_degree1",
            "exp_028_trapping_sindy_degree2",
        ],
        "shared_run_root": "./experiments/runs",
        "shared_metrics_schema": True,
        "shared_split_definition": True,
        "shared_preprocessing_contract": True,
        "shared_logging_contract": True,
    },
    "analysis": {
        "target_marker_set": "curated_neuroplasticity_v1",
        "target_markers": flatten_target_genes(),
    },
    "run_tags": ["baseline", "gam", "fair-comparison", "real-data"],
}


@dataclass
class GeneFitResult:
    gene: str
    success: bool
    age_grid: Optional[np.ndarray] = None
    mean_pred: Optional[np.ndarray] = None
    lower_ci: Optional[np.ndarray] = None
    upper_ci: Optional[np.ndarray] = None
    train_metrics: Optional[Dict[str, float]] = None
    test_metrics: Optional[Dict[str, float]] = None
    extrapolation_metrics: Optional[Dict[str, float]] = None
    rank_score: Optional[float] = None
    error: Optional[str] = None


def _merge_defaults(cfg: Dict[str, Any], default_cfg: Dict[str, Any]) -> Dict[str, Any]:
    merged = default_cfg.copy()
    for k, v in cfg.items():
        if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
            merged[k] = {**merged[k], **v}
        else:
            merged[k] = v
    return merged


def _prepare_config(path: Optional[str]) -> Dict[str, Any]:
    cfg = load_config(path, default_config=DEFAULT_CONFIG)
    cfg = _merge_defaults(cfg, DEFAULT_CONFIG)
    return cfg


def _get_age_column(cfg: Dict[str, Any]) -> str:
    return cfg.get("preprocessing", {}).get("age_column", "age_numerical")


def _safe_to_dense(X: Any) -> np.ndarray:
    if hasattr(X, "toarray"):
        return X.toarray()
    return np.asarray(X)


def _build_age_basis(age: np.ndarray, spline_df: int = 5, spline_degree: int = 3):
    """
    Return a spline basis builder.

    This script prefers a simple spline-based baseline so it can be run without
    depending on a heavy statistical modeling stack. The same age handling and
    split semantics are still shared with the ODE pipeline.
    """
    age = np.asarray(age, dtype=float)
    if age.size < 4:
        raise ValueError("Need at least 4 samples to fit a spline baseline.")

    unique_n = len(np.unique(age))
    k = max(2, min(int(spline_df), unique_n - 1))
    degree = max(1, min(int(spline_degree), k - 1 if k > 1 else 1))

    # UnivariateSpline requires m > k, so cap the degree against the
    # number of unique samples rather than the nominal spline_df alone.
    degree = max(1, min(degree, unique_n - 1))

    return k, degree


def _fit_gene_spline(
    age_train: np.ndarray,
    y_train: np.ndarray,
    age_grid: np.ndarray,
    spline_df: int = 5,
    spline_degree: int = 3,
    smoothing_alpha: float = 0.05,
    predict_intervals: bool = True,
    interval_alpha: float = 0.05,
) -> GeneFitResult:
    """
    Fit a per-gene smoothing spline baseline.

    This is a GAM-like baseline that remains explicit and reproducible.
    """
    age_train = np.asarray(age_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    age_grid = np.asarray(age_grid, dtype=float)

    mask = np.isfinite(age_train) & np.isfinite(y_train)
    age_train = age_train[mask]
    y_train = y_train[mask]

    if age_train.size < 4:
        return GeneFitResult(gene="", success=False, error="insufficient_samples_after_cleaning")

    try:
        _, degree = _build_age_basis(age_train, spline_df=spline_df, spline_degree=spline_degree)

        order = np.argsort(age_train)
        xs = age_train[order]
        ys = y_train[order]

        # Choose smoothing conservatively: if the signal is nearly constant,
        # keep a tiny smoother; otherwise allow visible variation.
        y_var = float(np.var(ys)) if np.isfinite(np.var(ys)) else 0.0
        if y_var <= 1e-12:
            y_center = np.full_like(ys, float(np.mean(ys)))
            pred_center = np.full_like(age_grid, float(np.mean(ys)))
            residual_std = 0.0
            lower = pred_center.copy() if predict_intervals else np.full_like(pred_center, np.nan, dtype=float)
            upper = pred_center.copy() if predict_intervals else np.full_like(pred_center, np.nan, dtype=float)
            train_metrics = compute_common_metrics(ys, y_center, lower=None, upper=None)
            return GeneFitResult(
                gene="",
                success=True,
                age_grid=age_grid,
                mean_pred=np.asarray(pred_center, dtype=float),
                lower_ci=np.asarray(lower, dtype=float),
                upper_ci=np.asarray(upper, dtype=float),
                train_metrics=train_metrics,
                extrapolation_metrics={"residual_std": residual_std, "spline_degree": float(degree)},
            )

        # Use a smaller smoothing factor so the fit can retain age structure.
        s_factor = max(0.0, float(smoothing_alpha) * len(ys) * y_var * 0.1)

        # In the common case the fit can pass through the observed variation.
        # Fall back to a very small linear-style spline if the chosen degree is
        # not feasible for the available unique sample count.
        degree = max(1, min(degree, len(np.unique(xs)) - 1))
        spline = UnivariateSpline(xs, ys, k=degree, s=s_factor)

        pred = spline(age_grid)
        resid = ys - spline(xs)
        residual_std = float(np.std(resid)) if resid.size > 1 else 0.0

        if predict_intervals:
            z = 1.96 if abs(interval_alpha - 0.05) < 1e-9 else 1.0
            width = z * residual_std
            lower = pred - width
            upper = pred + width
        else:
            lower = np.full_like(pred, np.nan, dtype=float)
            upper = np.full_like(pred, np.nan, dtype=float)

        train_metrics = compute_common_metrics(ys, spline(xs), lower=None, upper=None)

        return GeneFitResult(
            gene="",
            success=True,
            age_grid=age_grid,
            mean_pred=np.asarray(pred, dtype=float),
            lower_ci=np.asarray(lower, dtype=float),
            upper_ci=np.asarray(upper, dtype=float),
            train_metrics=train_metrics,
            extrapolation_metrics={"residual_std": residual_std, "spline_degree": float(degree)},
        )
    except Exception as e:
        return GeneFitResult(gene="", success=False, error=str(e))


def _compute_gene_rank_score(pred: np.ndarray, age_grid: np.ndarray) -> float:
    """
    Rank genes by dynamic range over the fitted trajectory.

    This is a simple, model-agnostic score used for comparison only.
    """
    pred = np.asarray(pred, dtype=float)
    age_grid = np.asarray(age_grid, dtype=float)
    if pred.size == 0:
        return float("nan")
    if not np.any(np.isfinite(pred)):
        return float("nan")
    dynamic_range = float(np.nanmax(pred) - np.nanmin(pred))
    slope = float(np.nanmean(np.abs(np.gradient(pred, age_grid)))) if pred.size > 2 else 0.0
    return dynamic_range + slope


def _fit_all_genes(
    adata_train,
    adata_test,
    cfg: Dict[str, Any],
) -> Tuple[List[GeneFitResult], pd.DataFrame, pd.DataFrame]:
    """
    Fit per-gene spline trajectories and return:
    - gene fit results
    - per-gene prediction table over the common age grid
    - per-gene summary table
    """
    gam_cfg = cfg.get("gam", {})
    age_column = _get_age_column(cfg)

    if age_column not in adata_train.obs.columns:
        raise KeyError(f"Age column '{age_column}' not found in train metadata")
    if age_column not in adata_test.obs.columns:
        raise KeyError(f"Age column '{age_column}' not found in test metadata")

    age_train = np.asarray(adata_train.obs[age_column].values, dtype=float)
    age_test = np.asarray(adata_test.obs[age_column].values, dtype=float)

    age_min = float(np.nanmin(np.concatenate([age_train, age_test])))
    age_max = float(np.nanmax(np.concatenate([age_train, age_test])))
    age_grid = np.linspace(age_min, age_max, int(gam_cfg.get("extrapolation_grid_points", 100)))

    X_train = _safe_to_dense(adata_train.X)
    X_test = _safe_to_dense(adata_test.X)
    genes = list(adata_train.var_names)

    results: List[GeneFitResult] = []
    pred_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for gi, gene in enumerate(tqdm(genes, desc="Fitting GAM splines", unit="gene")):
        _log(f"Fitting gene {gi + 1}/{len(genes)}: {gene}")
        y_train = np.asarray(X_train[:, gi], dtype=float)
        y_test = np.asarray(X_test[:, gi], dtype=float)

        fit = _fit_gene_spline(
            age_train=age_train,
            y_train=y_train,
            age_grid=age_grid,
            spline_df=int(gam_cfg.get("spline_df", 5)),
            spline_degree=int(gam_cfg.get("spline_degree", 3)),
            smoothing_alpha=float(gam_cfg.get("smoothing_alpha", 0.05)),
            predict_intervals=bool(gam_cfg.get("predict_intervals", True)),
            interval_alpha=float(gam_cfg.get("interval_alpha", 0.05)),
        )
        fit.gene = gene

        if fit.success and fit.mean_pred is not None:
            fit.rank_score = _compute_gene_rank_score(fit.mean_pred, age_grid)

            try:
                order = np.argsort(age_train)
                xs = age_train[order]
                ys = y_train[order]
                y_var = float(np.var(ys)) if np.isfinite(np.var(ys)) else 0.0

                if y_var <= 1e-12:
                    y_pred_test = np.full_like(y_test, float(np.mean(ys)))
                    test_metrics = compute_common_metrics(y_test, y_pred_test)
                else:
                    degree = max(1, min(int(gam_cfg.get("spline_degree", 3)), len(np.unique(xs)) - 1))
                    s_factor = max(0.0, float(gam_cfg.get("smoothing_alpha", 0.05)) * len(ys) * y_var * 0.1)
                    spline = UnivariateSpline(xs, ys, k=degree, s=s_factor)
                    y_pred_test = spline(age_test)
                    test_metrics = compute_common_metrics(y_test, y_pred_test)

                fit.test_metrics = test_metrics
                fit.extrapolation_metrics = {
                    **(fit.extrapolation_metrics or {}),
                    "extrapolation_rmse": test_metrics["rmse"],
                    "extrapolation_mae": test_metrics["mae"],
                    "extrapolation_r2": test_metrics["r2"],
                }

                pred_rows.extend(
                    {
                        "gene": gene,
                        "age": float(a),
                        "pred_mean": float(p),
                        "pred_lower": float(l),
                        "pred_upper": float(u),
                    }
                    for a, p, l, u in zip(
                        age_grid,
                        fit.mean_pred,
                        fit.lower_ci if fit.lower_ci is not None else np.full_like(fit.mean_pred, np.nan),
                        fit.upper_ci if fit.upper_ci is not None else np.full_like(fit.mean_pred, np.nan),
                    )
                )
                summary_rows.append(
                    {
                        "gene": gene,
                        "rank_score": float(fit.rank_score),
                        "train_rmse": float(fit.train_metrics["rmse"]) if fit.train_metrics else np.nan,
                        "test_rmse": float(test_metrics["rmse"]),
                        "test_mae": float(test_metrics["mae"]),
                        "test_r2": float(test_metrics["r2"]),
                        "train_spearman_corr": float(fit.train_metrics["spearman_corr"]) if fit.train_metrics else np.nan,
                        "test_spearman_corr": float(test_metrics["spearman_corr"]),
                        "train_coverage_95": float(fit.train_metrics["coverage_95"]) if fit.train_metrics else np.nan,
                        "train_ci_width_mean": float(fit.train_metrics["ci_width_mean"]) if fit.train_metrics else np.nan,
                        "test_coverage_95": float(test_metrics["coverage_95"]),
                        "test_ci_width_mean": float(test_metrics["ci_width_mean"]),
                    }
                )
            except Exception as e:
                fit.success = False
                fit.error = str(e)

        results.append(fit)

    pred_df = pd.DataFrame(pred_rows)
    summary_df = pd.DataFrame(summary_rows)
    return results, pred_df, summary_df


def _summarize_targets(adata_train) -> str:
    """
    Build a short text block describing which curated targets are present.
    """
    present = genes_in_data(adata_train.var_names)
    lines = []
    for group_name, genes in present.items():
        lines.append(f"{group_name}: {', '.join(genes)}")
    if not lines:
        lines.append("No curated target markers present in this dataset.")
    return make_summary_lines("Target markers present", lines)


def _build_metrics(results: List[GeneFitResult], summary_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Convert fit results into a common metrics bundle for comparison.
    """
    train_rmses = [r.train_metrics["rmse"] for r in results if r.success and r.train_metrics]
    test_rmses = [r.test_metrics["rmse"] for r in results if r.success and r.test_metrics]
    test_maes = [r.test_metrics["mae"] for r in results if r.success and r.test_metrics]
    test_r2s = [r.test_metrics["r2"] for r in results if r.success and r.test_metrics]
    rank_scores = [r.rank_score for r in results if r.success and r.rank_score is not None]

    metrics: Dict[str, Any] = {
        "model_type": "gam",
        "n_genes_total": int(len(results)),
        "n_genes_success": int(sum(1 for r in results if r.success)),
        "train_rmse_mean": float(np.nanmean(train_rmses)) if train_rmses else np.nan,
        "test_rmse_mean": float(np.nanmean(test_rmses)) if test_rmses else np.nan,
        "test_mae_mean": float(np.nanmean(test_maes)) if test_maes else np.nan,
        "test_r2_mean": float(np.nanmean(test_r2s)) if test_r2s else np.nan,
        "rank_score_mean": float(np.nanmean(rank_scores)) if rank_scores else np.nan,
        "rank_score_std": float(np.nanstd(rank_scores)) if rank_scores else np.nan,
    }

    if len(summary_df) > 0 and "rank_score" in summary_df.columns:
        metrics["top_rank_gene"] = str(summary_df.sort_values("rank_score", ascending=False).iloc[0]["gene"])
    else:
        metrics["top_rank_gene"] = None

    return metrics


def _plot_gene_trajectories(
    out_dir: str,
    results: List[GeneFitResult],
    summary_df: pd.DataFrame,
    adata_train,
    adata_test,
    cfg: Dict[str, Any],
) -> None:
    """
    Create a small set of diagnostic plots for the GAM baseline.
    """
    if not bool(cfg.get("outputs", {}).get("save_plots", True)):
        return

    plot_dir = ensure_plot_dir(out_dir, cfg.get("outputs", {}).get("plot_dir_name", "plots"))

    if len(summary_df) == 0:
        return

    top_n = min(8, len(summary_df))
    top_genes = summary_df.sort_values("rank_score", ascending=False).head(top_n)["gene"].tolist()
    age_column = _get_age_column(cfg)

    age_train = np.asarray(adata_train.obs[age_column].values, dtype=float)
    X_train = _safe_to_dense(adata_train.X)
    genes = list(adata_train.var_names)
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    fig, axes = plt.subplots(max(1, int(np.ceil(top_n / 2))), 2, figsize=(12, 4 * max(1, int(np.ceil(top_n / 2)))))
    axes = np.asarray(axes).reshape(-1)

    for ax, gene in zip(axes, top_genes):
        gi = gene_to_idx[gene]
        y_train = np.asarray(X_train[:, gi], dtype=float)
        fit = next((r for r in results if r.gene == gene), None)
        if fit is None or fit.mean_pred is None or fit.age_grid is None:
            continue

        ax.scatter(age_train, y_train, s=10, alpha=0.35, color="black", label="train")
        ax.plot(fit.age_grid, fit.mean_pred, color="#d62728", lw=2.0, label="GAM fit")
        if fit.lower_ci is not None and fit.upper_ci is not None:
            ax.fill_between(fit.age_grid, fit.lower_ci, fit.upper_ci, color="#d62728", alpha=0.18, label="95% CI")
        ax.set_title(gene)
        ax.set_xlabel(age_column)
        ax.set_ylabel("scaled expression")
        ax.grid(True, alpha=0.25)

    for ax in axes[len(top_genes):]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(plot_dir, "gam_top_gene_trajectories.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    if "rank_score" in summary_df.columns:
        fig = plt.figure(figsize=(8, 5))
        plt.hist(summary_df["rank_score"].values, bins=30, color="#1f77b4", alpha=0.85)
        plt.xlabel("rank score")
        plt.ylabel("gene count")
        plt.title("GAM rank score distribution")
        plt.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "gam_rank_score_histogram.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)


def run_pipeline(cfg: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    """
    Main shared-contract GAM baseline pipeline.
    """
    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)

    ensure_dir(out_dir)

    _log("Saving config and snapshot metadata...")
    try:
        with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as fh:
            if yaml is not None:
                yaml.safe_dump(cfg, fh, sort_keys=False)
            else:
                json.dump(cfg, fh, indent=2, ensure_ascii=False)
    except Exception:
        pass

    snapshot_code_and_git(out_dir, os.path.abspath(__file__))

    data_cfg = cfg.get("data", {})
    gtex_all_h5ad = data_cfg.get("gtex_all_h5ad", "./data/gtex.h5ad")
    gtex_brain_h5ad = data_cfg.get("gtex_brain_h5ad", "./data/gtex_brain.h5ad")

    preprocessing = cfg.get("preprocessing", {})
    age_column = preprocessing.get("age_column", "age_numerical")
    holdout_min = float(preprocessing.get("age_holdout_min", 30.0))
    holdout_max = float(preprocessing.get("age_holdout_max", 40.0))
    filter_low_variance = bool(preprocessing.get("filter_low_variance", False))
    variance_percentile = int(preprocessing.get("variance_percentile", 30))

    _log("Loading real-data inputs...")
    adata_all, adata_brain = load_anndata_pair(gtex_all_h5ad, gtex_brain_h5ad)

    if age_column not in adata_brain.obs.columns:
        raise KeyError(f"Age column '{age_column}' not found in adata_brain.obs")

    _log("Building shared split and scaling contract...")
    split = build_split_data(
        adata_all=adata_all,
        adata_brain=adata_brain,
        age_column=age_column,
        holdout_min=holdout_min,
        holdout_max=holdout_max,
        filter_low_variance_flag=filter_low_variance,
        variance_percentile=variance_percentile,
    )

    adata_train = split.adata_train
    adata_test = split.adata_test

    _log(f"Train samples: {adata_train.n_obs}, Test samples: {adata_test.n_obs}, Genes: {adata_train.n_vars}")

    if adata_train.n_obs < 4 or adata_test.n_obs < 1:
        raise ValueError("Insufficient samples after shared split.")

    _log("Fitting per-gene GAM-like splines...")
    results, pred_df, summary_df = _fit_all_genes(adata_train, adata_test, cfg)
    _log(f"Completed spline fitting for {len(results)} genes")

    metrics = _build_metrics(results, summary_df)
    metrics["age_holdout_min"] = holdout_min
    metrics["age_holdout_max"] = holdout_max
    metrics["n_train_samples"] = int(adata_train.n_obs)
    metrics["n_test_samples"] = int(adata_test.n_obs)
    metrics["n_genes"] = int(adata_train.n_vars)
    metrics["seed"] = seed
    metrics["shared_contract"] = True
    metrics["train_spearman_corr_mean"] = float(np.nanmean(summary_df["train_spearman_corr"])) if len(summary_df) > 0 else np.nan
    metrics["test_spearman_corr_mean"] = float(np.nanmean(summary_df["test_spearman_corr"])) if len(summary_df) > 0 else np.nan
    metrics["train_coverage_95_mean"] = float(np.nanmean(summary_df["train_coverage_95"])) if len(summary_df) > 0 else np.nan
    metrics["train_ci_width_mean"] = float(np.nanmean(summary_df["train_ci_width_mean"])) if len(summary_df) > 0 else np.nan
    metrics["test_coverage_95_mean"] = float(np.nanmean(summary_df["test_coverage_95"])) if len(summary_df) > 0 else np.nan
    metrics["test_ci_width_mean"] = float(np.nanmean(summary_df["test_ci_width_mean"])) if len(summary_df) > 0 else np.nan

    if bool(cfg.get("outputs", {}).get("save_predictions", True)):
        save_dataframe_csv(pred_df, os.path.join(out_dir, "predictions.csv"))

    if bool(cfg.get("outputs", {}).get("save_gene_rank_table", True)):
        if len(summary_df) > 0 and "rank_score" in summary_df.columns:
            rank_df = summary_df.sort_values("rank_score", ascending=False).reset_index(drop=True)
            rank_df["rank"] = np.arange(1, len(rank_df) + 1)
            save_dataframe_csv(rank_df, os.path.join(out_dir, "gene_ranks.csv"))
        else:
            save_dataframe_csv(pd.DataFrame(columns=["gene", "rank_score", "rank"]), os.path.join(out_dir, "gene_ranks.csv"))

    target_summary = _summarize_targets(adata_train)

    summary_lines = [
        f"Model: GAM baseline",
        f"Seed: {seed}",
        f"Train samples: {adata_train.n_obs}",
        f"Test samples: {adata_test.n_obs}",
        f"Genes: {adata_train.n_vars}",
        f"Age holdout: [{holdout_min}, {holdout_max}]",
        f"Successful gene fits: {metrics['n_genes_success']}/{metrics['n_genes_total']}",
        f"Mean train RMSE: {metrics['train_rmse_mean']}",
        f"Mean test RMSE: {metrics['test_rmse_mean']}",
        f"Mean test MAE: {metrics['test_mae_mean']}",
        f"Mean test R2: {metrics['test_r2_mean']}",
        f"Mean train Spearman: {metrics['train_spearman_corr_mean']}",
        f"Mean test Spearman: {metrics['test_spearman_corr_mean']}",
        f"Mean train CI width: {metrics['train_ci_width_mean']}",
        f"Mean test CI width: {metrics['test_ci_width_mean']}",
        f"Mean train coverage: {metrics['train_coverage_95_mean']}",
        f"Mean test coverage: {metrics['test_coverage_95_mean']}",
        f"Top rank gene: {metrics['top_rank_gene']}",
    ]

    summary_text = make_summary_lines("GAM baseline summary", summary_lines)
    summary_text += "\n"
    summary_text += target_summary
    summary_text += "\n"
    summary_text += make_summary_lines(
        "Evaluation summary",
        [
            f"rmse_mean: {metrics['test_rmse_mean']}",
            f"mae_mean: {metrics['test_mae_mean']}",
            f"r2_mean: {metrics['test_r2_mean']}",
            f"rank_score_mean: {metrics['rank_score_mean']}",
            f"rank_score_std: {metrics['rank_score_std']}",
        ],
    )

    if bool(cfg.get("outputs", {}).get("save_summary", True)):
        save_summary(out_dir, summary_text, filename="summary.txt")

    eval_metrics = {
        "model_type": "gam",
        "shared_contract": True,
        "rmse_mean": metrics["test_rmse_mean"],
        "mae_mean": metrics["test_mae_mean"],
        "r2_mean": metrics["test_r2_mean"],
        "spearman_corr_mean": metrics["test_spearman_corr_mean"],
        "coverage_95_mean": metrics["test_coverage_95_mean"],
        "ci_width_mean": metrics["test_ci_width_mean"],
        "n_genes_success": metrics["n_genes_success"],
        "n_genes_total": metrics["n_genes_total"],
        "n_train_samples": metrics["n_train_samples"],
        "n_test_samples": metrics["n_test_samples"],
        "age_holdout_min": holdout_min,
        "age_holdout_max": holdout_max,
        "seed": seed,
    }

    if bool(cfg.get("outputs", {}).get("save_evaluation_summary", True)):
        save_evaluation_summary(out_dir, eval_metrics, filename="evaluation_summary.txt")

    if bool(cfg.get("outputs", {}).get("save_metrics", True)):
        write_metrics(out_dir, metrics)

    _log("Writing diagnostic plots and summary tables...")
    _plot_gene_trajectories(out_dir, results, summary_df, adata_train, adata_test, cfg)

    target_rank_rows = []
    for group_name, gene, within_rank in iter_target_genes_within_data(adata_train.var_names):
        fit = next((r for r in results if r.gene == gene), None)
        if fit is None or fit.rank_score is None:
            continue
        target_rank_rows.append({
            "group": group_name,
            "gene": gene,
            "within_group_rank": within_rank,
            "rank_score": float(fit.rank_score),
        })

    if target_rank_rows:
        save_gene_rank_table(out_dir, target_rank_rows, filename="target_gene_ranks.csv")

    comparison_payload = {
        "name": cfg.get("name", "exp_000_gam_baseline"),
        "model_type": "gam",
        "seed": seed,
        "age_holdout_min": holdout_min,
        "age_holdout_max": holdout_max,
        "n_train_samples": metrics["n_train_samples"],
        "n_test_samples": metrics["n_test_samples"],
        "n_genes": metrics["n_genes"],
        "n_genes_success": metrics["n_genes_success"],
        "train_rmse_mean": metrics["train_rmse_mean"],
        "test_rmse_mean": metrics["test_rmse_mean"],
        "test_mae_mean": metrics["test_mae_mean"],
        "test_r2_mean": metrics["test_r2_mean"],
        "rank_score_mean": metrics["rank_score_mean"],
        "rank_score_std": metrics["rank_score_std"],
        "shared_contract": True,
    }
    write_json(os.path.join(out_dir, "comparison_summary.json"), comparison_payload)

    _log(f"Saved outputs to: {out_dir}")
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train GAM baseline with shared comparison contract.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML/JSON config file.")
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Directory to write outputs. If omitted, creates ./experiments/runs/{name}_{timestamp}",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = _prepare_config(args.config)

    if args.out_dir is not None:
        out_dir = args.out_dir
    else:
        runs_root = cfg.get("comparison", {}).get("shared_run_root", "./experiments/runs")
        run_name = cfg.get("name", "exp_000_gam_baseline")
        out_dir = os.path.join(runs_root, f"{run_name}_{_ts()}")

    ensure_dir(out_dir)
    try:
        run_pipeline(cfg, out_dir)
    except Exception as e:
        err_path = os.path.join(out_dir, "error.log")
        try:
            with open(err_path, "w", encoding="utf-8") as fh:
                fh.write(str(e))
        except Exception:
            pass
        print(f"Pipeline failed: {e}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
