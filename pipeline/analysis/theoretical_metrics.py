"""Theoretical evaluation metrics for lifelong brain transcriptome trajectory modeling.

Implements minimax and WFR benchmark metrics:
- ISE (Integrated Squared Error)
- GapISE (ISE restricted to the largest sampling gap)
- DISE (Derivative Integrated Squared Error)
- Peak Age Error
- Turning Point Error
- Uncertainty calibration: Coverage, Interval Width, Uncertainty-Error Correlation
- Sampling Geometry: fill distance, separation distance, mesh ratio, max gap
"""
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scipy import integrate


def _trapz(y: np.ndarray, x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Trapezoidal integration compatible across NumPy versions."""
    if hasattr(integrate, "trapezoid"):
        return integrate.trapezoid(y, x=x, axis=axis)
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x=x, axis=axis)
    return np.trapz(y, x=x, axis=axis)




def age_to_scaled(age_years: np.ndarray | float) -> np.ndarray:
    """Transform chronological age in years to [0, 1] scaled time."""
    age_years = np.asarray(age_years, dtype=float)
    conception_days = np.maximum((age_years + 0.75) * 365.25, 7.0)
    lo, hi = np.log2(7.0), np.log2(90.75 * 365.25)
    return np.clip((np.log2(conception_days) - lo) / (hi - lo), 0.0, 1.0)


def scaled_to_age(t: np.ndarray | float) -> np.ndarray:
    """Transform [0, 1] scaled time back to chronological age in years."""
    t = np.asarray(t, dtype=float)
    lo, hi = np.log2(7.0), np.log2(90.75 * 365.25)
    return np.power(2.0, lo + t * (hi - lo)) / 365.25 - 0.75


def trapz_mean(x: np.ndarray, t: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Time-averaged integral (1 / Delta T) * int x(t) dt."""
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    if mask is not None:
        x = x[mask]
        t = t[mask]
    if len(t) < 2:
        return float(np.nan)
    dt = float(t[-1] - t[0])
    if abs(dt) < 1e-12:
        return float(np.nan)
    return float(_trapz(x, t) / dt)


def compute_sampling_geometry(
    observed_t: np.ndarray,
    domain: tuple[float, float] | None = None,
    local_bins: int = 20,
) -> dict[str, float]:
    """Compute sampling design geometry quantities (fill distance, separation, mesh ratio)."""
    t = np.sort(np.unique(np.asarray(observed_t, dtype=float)))
    if len(t) == 0:
        raise ValueError("At least one sampling time is required to compute sampling geometry.")

    if domain is None:
        t_min, t_max = (float(np.min(t)), float(np.max(t))) if t.size > 0 else (0.0, 1.0)
        if t_max <= t_min:
            t_max = t_min + 1.0
    else:
        t_min, t_max = float(domain[0]), float(domain[1])

    a, b = t_min, t_max
    span = max(t_max - t_min, 1e-12)

    internal = np.diff(t) if len(t) > 1 else np.array([b - a])
    boundary = np.array([max(t[0] - a, 0.0), max(b - t[-1], 0.0)])
    max_gap = float(max(internal.max(initial=0.0), boundary.max(initial=0.0)))
    fill_distance = float(max(boundary.max(initial=0.0), 0.5 * internal.max(initial=0.0)))
    separation = float(0.5 * internal.min()) if len(t) > 1 else float("nan")
    mesh_ratio = float(fill_distance / separation) if (separation > 0 and np.isfinite(separation)) else float("inf")
    counts, edges = np.histogram(t, bins=local_bins, range=(a, b))
    width = edges[1] - edges[0]
    local_density = counts / max(len(t) * width, 1e-12)
    return {
        "n_unique_times": float(len(t)),
        "max_gap": max_gap,
        "fill_distance": fill_distance,
        "separation_distance": separation,
        "mesh_ratio": mesh_ratio,
        "minimum_local_density": float(local_density.min()),
        "median_local_density": float(np.median(local_density)),
    }


def compute_largest_gap_mask(grid_t: np.ndarray, observed_t: np.ndarray) -> np.ndarray:
    """Mask dense-grid points in the largest empty observation interval."""
    grid_t = np.asarray(grid_t, dtype=float)
    t = np.sort(np.unique(np.asarray(observed_t, dtype=float)))
    if len(t) < 2:
        return np.ones(len(grid_t), dtype=bool)
    gaps = np.diff(t)
    j = int(np.argmax(gaps))
    return (grid_t > t[j]) & (grid_t < t[j + 1])


def compute_distance_to_design(grid_t: np.ndarray, observed_t: np.ndarray) -> np.ndarray:
    """Distance from each dense evaluation point to the nearest observation."""
    grid_t = np.asarray(grid_t, dtype=float)
    observed_t = np.asarray(observed_t, dtype=float)
    return np.min(np.abs(grid_t[:, None] - observed_t[None, :]), axis=1)


def compute_ise(
    pred: np.ndarray,
    truth: np.ndarray,
    t: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Gene-wise Integrated Squared Error: (1 / Delta T) int (pred - truth)^2 dt."""
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    t = np.asarray(t, dtype=float)
    if mask is not None:
        pred = pred[mask]
        truth = truth[mask]
        t = t[mask]
    if len(t) < 2:
        return np.full(pred.shape[1], np.nan)
    err_sq = (pred - truth) ** 2  # [time, genes]
    dt = float(t[-1] - t[0])
    if abs(dt) < 1e-12:
        return np.full(pred.shape[1], np.nan)
    return _trapz(err_sq, t, axis=0) / dt


def compute_gap_ise(
    pred: np.ndarray,
    truth: np.ndarray,
    t: np.ndarray,
    observed_t: np.ndarray,
) -> np.ndarray:
    """Gene-wise GapISE: ISE evaluated on the largest observation gap."""
    gap_mask = compute_largest_gap_mask(t, observed_t)
    return compute_ise(pred, truth, t, mask=gap_mask)


def compute_dise(
    pred: np.ndarray,
    truth: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Gene-wise Derivative Integrated Squared Error: (1 / Delta T) int (d_t pred - d_t truth)^2 dt."""
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    t = np.asarray(t, dtype=float)
    if len(t) < 2:
        return np.full(pred.shape[1], np.nan)
    dp = np.gradient(pred, t, axis=0)
    dt = np.gradient(truth, t, axis=0)
    diff_sq = (dp - dt) ** 2
    delta_t = float(t[-1] - t[0])
    if abs(delta_t) < 1e-12:
        return np.full(pred.shape[1], np.nan)
    return _trapz(diff_sq, t, axis=0) / delta_t


def compute_peak_age_error(
    pred: np.ndarray,
    truth: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Gene-wise Peak Age Error: |argmax_t pred - argmax_t truth|."""
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    t = np.asarray(t, dtype=float)
    idx_pred = np.argmax(pred, axis=0)
    idx_truth = np.argmax(truth, axis=0)
    return np.abs(t[idx_pred] - t[idx_truth])


def compute_turning_point_error(
    pred: np.ndarray,
    truth: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Gene-wise Turning Point Error: |#extrema(pred) - #extrema(truth)|."""
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    t = np.asarray(t, dtype=float)
    if len(t) < 3:
        return np.zeros(pred.shape[1], dtype=int)
    dp = np.gradient(pred, t, axis=0)
    dt = np.gradient(truth, t, axis=0)
    n_pred_extrema = np.sum(np.diff(np.sign(dp), axis=0) != 0, axis=0)
    n_truth_extrema = np.sum(np.diff(np.sign(dt), axis=0) != 0, axis=0)
    return np.abs(n_pred_extrema - n_truth_extrema)


def compute_coverage(
    pred: np.ndarray,
    truth: np.ndarray,
    std: np.ndarray,
    z: float = 1.96,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Proportion of time points where ground truth falls within credible intervals."""
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    std = np.asarray(std, dtype=float)
    if mask is not None:
        pred = pred[mask]
        truth = truth[mask]
        std = std[mask]
    if len(pred) == 0:
        return np.full(pred.shape[1], np.nan)
    lo = pred - z * std
    hi = pred + z * std
    covered = (truth >= lo) & (truth <= hi)
    return np.mean(covered, axis=0)


def compute_interval_width(
    std: np.ndarray,
    z: float = 1.96,
) -> np.ndarray:
    """Mean credible interval width: mean_t(2 * z * std)."""
    std = np.asarray(std, dtype=float)
    return 2.0 * z * np.mean(std, axis=0)


def compute_uncertainty_error_correlation(
    pred: np.ndarray,
    truth: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Gene-wise Pearson correlation between absolute error and predicted std."""
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    std = np.asarray(std, dtype=float)
    abs_err = np.abs(pred - truth)
    n_genes = pred.shape[1]
    corrs = np.zeros(n_genes, dtype=float)
    for g in range(n_genes):
        s = std[:, g]
        e = abs_err[:, g]
        if np.std(s) > 1e-12 and np.std(e) > 1e-12:
            r = np.corrcoef(e, s)[0, 1]
            corrs[g] = float(r) if np.isfinite(r) else 0.0
        else:
            corrs[g] = 0.0
    return corrs


def evaluate_theoretical_metrics(
    pred: np.ndarray,
    truth: np.ndarray,
    t: np.ndarray,
    observed_t: np.ndarray,
    std: np.ndarray | None = None,
    gene_names: list[str] | None = None,
    model_name: str = "model",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate full suite of theoretical and minimax benchmark metrics.

    Returns:
        gene_df: DataFrame of per-gene theoretical metrics
        summary: Dictionary of aggregated (mean/median) and sampling geometry metrics
    """
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    t = np.asarray(t, dtype=float)
    observed_t = np.asarray(observed_t, dtype=float)
    n_genes = pred.shape[1]

    ise = compute_ise(pred, truth, t)
    gap_ise = compute_gap_ise(pred, truth, t, observed_t)
    dise = compute_dise(pred, truth, t)
    peak_err = compute_peak_age_error(pred, truth, t)
    turn_err = compute_turning_point_error(pred, truth, t)

    records: dict[str, list | np.ndarray] = {
        "model": [model_name] * n_genes,
        "gene_index": np.arange(n_genes),
        "ISE": ise,
        "GapISE": gap_ise,
        "DISE": dise,
        "peak_age_error": peak_err,
        "turning_point_error": turn_err,
    }

    if gene_names is not None and len(gene_names) == n_genes:
        records["gene_symbol"] = gene_names
        records["gene_id"] = gene_names

    if std is not None:
        std = np.asarray(std, dtype=float)
        gap_mask = compute_largest_gap_mask(t, observed_t)
        cov = compute_coverage(pred, truth, std)
        gap_cov = compute_coverage(pred, truth, std, mask=gap_mask)
        i_width = compute_interval_width(std)
        err_corr = compute_uncertainty_error_correlation(pred, truth, std)
        records["coverage"] = cov
        records["gap_coverage"] = gap_cov
        records["interval_width"] = i_width
        records["error_uncertainty_corr"] = err_corr

    gene_df = pd.DataFrame(records)

    # Summary metrics for MLflow logging
    geom = compute_sampling_geometry(observed_t, domain=(float(np.min(t)), float(np.max(t))))
    summary: dict[str, float] = {
        "mean_ISE": float(np.nanmean(ise)),
        "median_ISE": float(np.nanmedian(ise)),
        "mean_GapISE": float(np.nanmean(gap_ise)),
        "median_GapISE": float(np.nanmedian(gap_ise)),
        "mean_DISE": float(np.nanmean(dise)),
        "median_DISE": float(np.nanmedian(dise)),
        "mean_peak_age_error": float(np.nanmean(peak_err)),
        "median_peak_age_error": float(np.nanmedian(peak_err)),
        "mean_turning_point_error": float(np.nanmean(turn_err)),
        "geom_fill_distance": geom["fill_distance"],
        "geom_separation_distance": geom["separation_distance"],
        "geom_mesh_ratio": geom["mesh_ratio"],
        "geom_max_gap": geom["max_gap"],
        "geom_n_unique_times": geom["n_unique_times"],
    }

    if std is not None:
        summary.update({
            "mean_coverage": float(np.nanmean(records["coverage"])),
            "mean_gap_coverage": float(np.nanmean(records["gap_coverage"])),
            "mean_interval_width": float(np.nanmean(records["interval_width"])),
            "mean_error_uncertainty_corr": float(np.nanmean(records["error_uncertainty_corr"])),
        })

    return gene_df, summary


def evaluate_theoretical_consistency(
    gene_df: pd.DataFrame,
    grid_t: np.ndarray,
    obs_t: np.ndarray,
    pred: np.ndarray,
    truth: np.ndarray,
    out_dir: str | Path | None = None,
    std: np.ndarray | None = None,
    summary_metrics: dict[str, float] | None = None,
    model_name: str = "Neural ODE",
) -> tuple[dict[str, any], str]:
    """Evaluate theoretical consistency against 4 fundamental minimax & dynamical hypotheses.

    Hypotheses:
    1. Gap Error Inflation: median(GapISE) >= median(ISE) due to lack of local observations.
    2. Distance-Error Monotonicity: Pearson r(distance_to_design, MAE(t)) > 0.
    3. Velocity Boundedness & Regularity: DISE is bounded relative to ISE (no derivative explosion).
    4. Uncertainty Calibration: Credible interval coverage aligns with nominal and widens in gaps.
    """
    grid_t = np.asarray(grid_t, dtype=float)
    obs_t = np.asarray(obs_t, dtype=float)
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)

    # 1. Gap Error Inflation
    med_ise = float(np.nanmedian(gene_df["ISE"])) if "ISE" in gene_df.columns else float(np.nan)
    med_gap_ise = float(np.nanmedian(gene_df["GapISE"])) if "GapISE" in gene_df.columns else float(np.nan)
    gap_ratio = med_gap_ise / max(med_ise, 1e-12) if (np.isfinite(med_ise) and np.isfinite(med_gap_ise)) else float("nan")

    if gap_ratio >= 1.20:
        h1_status = "VERIFIED (Strong)"
        h1_desc = f"Significant gap error inflation observed (GapISE / ISE = {gap_ratio:.2f}x). Consistent with minimax lower bounds."
    elif gap_ratio >= 1.00:
        h1_status = "VERIFIED"
        h1_desc = f"Gap error exceeds global error (GapISE / ISE = {gap_ratio:.2f}x). Consistent with sampling sparsity."
    else:
        h1_status = "UNEXPECTED_SMOOTH"
        h1_desc = f"Gap error is lower than global error (Ratio = {gap_ratio:.2f}x). Model regularizer provides strong inductive bias."

    # 2. Distance-Error Monotonicity
    dist = compute_distance_to_design(grid_t, obs_t)
    mae_t = np.nanmean(np.abs(pred - truth), axis=1)
    if len(dist) > 2 and np.std(dist) > 1e-12 and np.std(mae_t) > 1e-12:
        r_dist_err = float(np.corrcoef(dist, mae_t)[0, 1])
    else:
        r_dist_err = 0.0

    if r_dist_err > 0.35:
        h2_status = "VERIFIED (Strong)"
        h2_desc = f"Error scales monotonically with distance to observations (Pearson r = {r_dist_err:.3f})."
    elif r_dist_err > 0.05:
        h2_status = "VERIFIED"
        h2_desc = f"Positive correlation between distance and error (Pearson r = {r_dist_err:.3f})."
    else:
        h2_status = "UNCORRELATED"
        h2_desc = f"Error does not strictly scale with observation distance (Pearson r = {r_dist_err:.3f})."

    # 3. Velocity Boundedness & Smoothness
    med_dise = float(np.nanmedian(gene_df["DISE"])) if "DISE" in gene_df.columns else float(np.nan)
    dise_ratio = med_dise / max(med_ise, 1e-12) if (np.isfinite(med_ise) and np.isfinite(med_dise)) else float("nan")
    if np.isfinite(dise_ratio) and dise_ratio < 50.0:
        h3_status = "VERIFIED"
        h3_desc = f"Derivative error is smoothly bounded (DISE / ISE = {dise_ratio:.2f}). ODE avoids oscillatory Runge divergence."
    else:
        h3_status = "HIGH_DERIVATIVE_VARIANCE"
        h3_desc = f"Derivative error ratio is elevated (DISE / ISE = {dise_ratio:.2f})."

    # 4. Uncertainty Calibration
    geom = compute_sampling_geometry(obs_t, domain=(float(np.min(grid_t)), float(np.max(grid_t))))
    if std is not None:
        mean_cov = float(np.nanmean(gene_df.get("coverage", [np.nan])))
        mean_gap_cov = float(np.nanmean(gene_df.get("gap_coverage", [np.nan])))
        mean_sd_t = np.nanmean(std, axis=1)
        r_dist_sd = float(np.corrcoef(dist, mean_sd_t)[0, 1]) if (len(dist) > 2 and np.std(mean_sd_t) > 1e-12) else 0.0
        if mean_cov >= 0.80 and r_dist_sd > 0:
            h4_status = "VERIFIED"
            h4_desc = f"Good coverage ({mean_cov * 100:.1f}%) and epistemic uncertainty widens with distance (r = {r_dist_sd:.3f})."
        elif mean_cov >= 0.70:
            h4_status = "MODERATE"
            h4_desc = f"Moderate coverage ({mean_cov * 100:.1f}%), distance correlation r = {r_dist_sd:.3f}."
        else:
            h4_status = "MISCALIBRATED"
            h4_desc = f"Coverage ({mean_cov * 100:.1f}%) is lower than 95% nominal band."
    else:
        mean_cov = float("nan")
        mean_gap_cov = float("nan")
        r_dist_sd = float("nan")
        h4_status = "NOT_APPLICABLE"
        h4_desc = "Deterministic model (no predictive standard deviation evaluated)."

    results = {
        "model_name": model_name,
        "hypothesis_1_gap_inflation": {
            "status": h1_status,
            "description": h1_desc,
            "median_ISE": med_ise,
            "median_GapISE": med_gap_ise,
            "gap_inflation_ratio": gap_ratio,
        },
        "hypothesis_2_distance_monotonicity": {
            "status": h2_status,
            "description": h2_desc,
            "pearson_r_dist_error": r_dist_err,
        },
        "hypothesis_3_velocity_boundedness": {
            "status": h3_status,
            "description": h3_desc,
            "median_DISE": med_dise,
            "dise_to_ise_ratio": dise_ratio,
        },
        "hypothesis_4_uncertainty_calibration": {
            "status": h4_status,
            "description": h4_desc,
            "mean_coverage": mean_cov,
            "mean_gap_coverage": mean_gap_cov,
            "pearson_r_dist_uncertainty": r_dist_sd,
        },
        "sampling_geometry": geom,
    }

    # Generate Markdown Report
    lines = [
        f"# Theoretical & Minimax Consistency Report: `{model_name}`\n",
        "## 1. Executive Summary",
        f"Evaluation of continuous transcriptome dynamics against minimax trajectory theory on time grid $t \\in [{grid_t[0]:.2f}, {grid_t[-1]:.2f}]$.\n",
        "| Hypothesis | Theoretical Principle | Metric / Ratio | Status | Evaluation |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| **H1: Gap Error Inflation** | $\\mathrm{{GapISE}} \\ge \\mathrm{{ISE}}$ | Ratio: `{gap_ratio:.2f}x` | **{h1_status}** | {h1_desc} |",
        f"| **H2: Distance Monotonicity** | $r(d(t), \\mathrm{{MAE}}(t)) > 0$ | $r$: `{r_dist_err:+.3f}` | **{h2_status}** | {h2_desc} |",
        f"| **H3: Derivative Regularity** | Bounded velocity error | DISE/ISE: `{dise_ratio:.2f}` | **{h3_status}** | {h3_desc} |",
        f"| **H4: Uncertainty Calibration** | 95% Coverage & Gap Widening | Cov: `{mean_cov * 100:.1f}%` | **{h4_status}** | {h4_desc} |",
        "\n## 2. Sampling Design Geometry",
        f"- **Unique Observation Ages ($N_t$)**: `{int(geom['n_unique_times'])}`",
        f"- **Design Fill Distance ($h_X$)**: `{geom['fill_distance']:.4f}`",
        f"- **Max Gap ($H$)**: `{geom['max_gap']:.4f}`",
        f"- **Separation Distance ($q_X$)**: `{geom['separation_distance']:.4f}`",
        f"- **Mesh Ratio ($\\rho_X = h_X / q_X$)**: `{geom['mesh_ratio']:.2f}`",
        f"- **Local Sampling Density**: Min `{geom['minimum_local_density']:.3f}`, Median `{geom['median_local_density']:.3f}`",
        "\n## 3. Quantitative Summary Table",
        "| Metric | Mean | Median | Std | Min | Max |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for col in ["ISE", "GapISE", "DISE", "peak_age_error", "coverage", "interval_width"]:
        if col in gene_df.columns:
            vals = gene_df[col].dropna()
            lines.append(
                f"| `{col}` | {vals.mean():.4f} | {vals.median():.4f} | {vals.std():.4f} | {vals.min():.4f} | {vals.max():.4f} |"
            )

    report_md = "\n".join(lines) + "\n"

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        report_file = out_dir / "theoretical_consistency_report.md"
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(report_md)

    return results, report_md
