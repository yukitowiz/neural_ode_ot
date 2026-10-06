"""Visualization modules for theoretical and minimax trajectory estimation benchmarks.

Figures generated:
1. theoretical_error_distributions.png:
   Transcriptome-wide distribution of ISE, GapISE, DISE, and peak age error.
2. theoretical_gene_gallery.png:
   Multi-panel gallery of key genes (high variance, high gap error, plasticity markers)
   comparing observations, ground-truth trajectories, model predictions, and credible intervals.
3. theoretical_distance_vs_error_uncertainty.png:
   Analysis of error and predictive uncertainty as a function of distance to nearest observation.
4. theoretical_sampling_design_geometry.png:
   Chronological and model-time sampling density, highlighting gaps and fill distance.
"""
from __future__ import annotations

import os
from pathlib import Path
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline.analysis.theoretical_metrics import (
    compute_distance_to_design,
    compute_largest_gap_mask,
    compute_sampling_geometry,
    age_to_scaled,
)


def plot_theoretical_error_distributions(
    gene_df: pd.DataFrame,
    out_dir: str | Path,
    model_name: str = "model",
) -> str:
    """Plot boxplots of ISE, GapISE, DISE, and Peak Age Error across the transcriptome."""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "theoretical_error_distributions.png")

    metric_cols = [c for c in ["ISE", "GapISE", "DISE", "peak_age_error"] if c in gene_df.columns]
    if not metric_cols:
        return ""

    titles = {
        "ISE": "Integrated Squared Error (ISE)\nGlobal Trajectory Error",
        "GapISE": "Gap ISE (GapISE)\nError in Largest Unobserved Gap",
        "DISE": "Derivative ISE (DISE)\nVelocity Dynamics Error",
        "peak_age_error": "Peak Age Absolute Error\nExtreme Timing Alignment",
    }
    ylabels = {
        "ISE": "ISE (log scale)",
        "GapISE": "GapISE (log scale)",
        "DISE": "DISE (log scale)",
        "peak_age_error": "Peak Age Error (scaled time)",
    }

    fig, axes = plt.subplots(1, len(metric_cols), figsize=(4.8 * len(metric_cols), 4.5), squeeze=False)

    for ax, col in zip(axes.flat, metric_cols):
        vals = gene_df[col].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue

        # Plot boxplot
        bp = ax.boxplot([vals], tick_labels=[model_name], patch_artist=True, showfliers=False)
        for box in bp["boxes"]:
            box.set_facecolor("#4A90E2")
            box.set_alpha(0.65)
            box.set_edgecolor("#1B365D")

        # Scatter jittered subset of points for visibility
        n_pts = min(len(vals), 300)
        rng = np.random.default_rng(42)
        idx = rng.choice(len(vals), n_pts, replace=False)
        jitter = rng.normal(1.0, 0.04, n_pts)
        ax.scatter(jitter, vals[idx], s=9, alpha=0.3, color="#1B365D", zorder=3)

        med_val = float(np.median(vals))
        mean_val = float(np.mean(vals))
        ax.axhline(med_val, color="#D0021B", linestyle="--", lw=1.2, label=f"Median: {med_val:.4f}")
        ax.axhline(mean_val, color="#F5A623", linestyle=":", lw=1.2, label=f"Mean: {mean_val:.4f}")

        if col in ["ISE", "GapISE", "DISE"] and med_val > 0:
            ax.set_yscale("log")

        ax.set_title(titles.get(col, col), fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabels.get(col, col), fontsize=9)
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.legend(frameon=True, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_theoretical_gene_gallery(
    obs_adata: ad.AnnData,
    truth_adata: ad.AnnData,
    pred_traj: np.ndarray,
    t_grid: np.ndarray,
    gene_df: pd.DataFrame,
    out_dir: str | Path,
    std_traj: np.ndarray | None = None,
    n_genes: int = 6,
    model_name: str = "Neural ODE",
) -> str:
    """Plot multi-panel gallery of key genes comparing observations, truth, prediction, and uncertainty."""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "theoretical_gene_gallery.png")

    # Match genes
    pred_genes = list(gene_df["gene_symbol"]) if "gene_symbol" in gene_df.columns else list(gene_df["gene_id"])
    truth_genes = list(truth_adata.var_names)
    obs_genes = list(obs_adata.var_names)

    # Candidate selection:
    # 1. Key plasticity markers
    known_markers = ["BDNF", "ARC", "FOS", "EGR1", "NTRK2", "GAP43"]
    selected_genes: list[str] = [m for m in known_markers if m in pred_genes and m in truth_genes and m in obs_genes][:2]

    # 2. Highest GapISE genes
    if "GapISE" in gene_df.columns:
        sorted_gap = gene_df.sort_values("GapISE", ascending=False)
        for g in sorted_gap["gene_symbol"] if "gene_symbol" in sorted_gap.columns else sorted_gap["gene_id"]:
            if g in pred_genes and g in truth_genes and g in obs_genes and g not in selected_genes:
                selected_genes.append(g)
                if len(selected_genes) >= 4:
                    break

    # 3. Highest variance genes
    truth_mat = np.asarray(truth_adata.X)
    var_order = np.argsort(np.var(truth_mat, axis=0))[::-1]
    for idx in var_order:
        g = truth_genes[idx]
        if g in pred_genes and g in obs_genes and g not in selected_genes:
            selected_genes.append(g)
            if len(selected_genes) >= n_genes:
                break

    if not selected_genes:
        return ""

    ncols = 2
    nrows = int(np.ceil(len(selected_genes) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.8 * nrows), squeeze=False)

    # Observation times
    if "age_scaled" in obs_adata.obs.columns:
        obs_t = obs_adata.obs["age_scaled"].to_numpy(dtype=float)
    elif "age_numerical" in obs_adata.obs.columns:
        obs_t = age_to_scaled(obs_adata.obs["age_numerical"].to_numpy(dtype=float))
    else:
        obs_t = age_to_scaled(obs_adata.obs["age_years"].to_numpy(dtype=float))

    batch_col = "batch" if "batch" in obs_adata.obs.columns else ("dataset" if "dataset" in obs_adata.obs.columns else None)
    obs_mat = obs_adata.X.toarray() if hasattr(obs_adata.X, "toarray") else np.asarray(obs_adata.X)

    for ax, gene in zip(axes.flat, selected_genes):
        p_idx = pred_genes.index(gene)
        t_idx = truth_genes.index(gene)
        o_idx = obs_genes.index(gene)

        # Plot observations
        if batch_col:
            for b_name, b_group in obs_adata.obs.groupby(batch_col, observed=True):
                b_rows = obs_adata.obs_names.get_indexer(b_group.index)
                color = "#4A90E2" if "BrainSpan" in str(b_name) else "#E94E77"
                ax.scatter(obs_t[b_rows], obs_mat[b_rows, o_idx], s=12, alpha=0.32, color=color, label=f"Observed: {b_name}")
        else:
            ax.scatter(obs_t, obs_mat[:, o_idx], s=12, alpha=0.32, color="#4A90E2", label="Observed")

        # Plot ground truth
        ax.plot(t_grid, truth_mat[:, t_idx], color="black", lw=2.4, label="Ground Truth $m^*(t)$", zorder=4)

        # Plot prediction
        ax.plot(t_grid, pred_traj[:, p_idx], color="#2ECC71", lw=2.0, label=f"Predicted $\\hat{{m}}(t)$ ({model_name})", zorder=5)

        # Plot uncertainty band if available
        if std_traj is not None:
            sd = std_traj[:, p_idx]
            lo = pred_traj[:, p_idx] - 1.96 * sd
            hi = pred_traj[:, p_idx] + 1.96 * sd
            ax.fill_between(t_grid, lo, hi, color="#2ECC71", alpha=0.15, label="95% Credible Interval", zorder=3)

        # Get metrics for gene
        g_row = gene_df[gene_df.get("gene_symbol", gene_df.get("gene_id")) == gene]
        ise_str = f"ISE: {float(g_row['ISE'].iloc[0]):.4f}" if "ISE" in g_row else ""
        gap_str = f"GapISE: {float(g_row['GapISE'].iloc[0]):.4f}" if "GapISE" in g_row else ""
        subtitle = " | ".join(filter(None, [ise_str, gap_str]))

        ax.set_title(f"{gene} ({subtitle})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Scaled Age [0, 1]", fontsize=9)
        ax.set_ylabel("log1p(CPM)", fontsize=9)
        ax.grid(True, alpha=0.25, linestyle="--")

    for ax in axes.flat[len(selected_genes):]:
        ax.axis("off")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    # Deduplicate legend items
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc="upper center", ncol=min(4, len(by_label)), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_theoretical_distance_vs_error_uncertainty(
    grid_t: np.ndarray,
    obs_t: np.ndarray,
    pred_matrix: np.ndarray,
    truth_matrix: np.ndarray,
    out_dir: str | Path,
    std_matrix: np.ndarray | None = None,
) -> str:
    """Plot local estimation error and predictive uncertainty as a function of distance to nearest observations."""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "theoretical_distance_vs_error_uncertainty.png")

    dist = compute_distance_to_design(grid_t, obs_t)
    mae = np.nanmean(np.abs(pred_matrix - truth_matrix), axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel 1: Distance vs MAE
    ax1 = axes[0]
    ax1.scatter(dist, mae, s=14, alpha=0.55, color="#1B365D", edgecolor="none")
    # Linear fit trendline
    if len(dist) > 2 and np.std(dist) > 1e-12:
        z = np.polyfit(dist, mae, 1)
        p = np.poly1d(z)
        x_trend = np.linspace(dist.min(), dist.max(), 100)
        ax1.plot(x_trend, p(x_trend), color="#D0021B", lw=2.0, linestyle="--", label="Linear Trend")
        corr = float(np.corrcoef(dist, mae)[0, 1])
        ax1.text(0.05, 0.90, f"Pearson r = {corr:.3f}", transform=ax1.transAxes, fontsize=10,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    ax1.set_title("Estimation Error vs Distance to Observations\nMinimax Gap Behavior", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Distance to Nearest Observation $d(t)$", fontsize=9)
    ax1.set_ylabel("Transcriptome Mean Absolute Error", fontsize=9)
    ax1.grid(True, alpha=0.25, linestyle="--")
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend(frameon=True, fontsize=8, loc="lower right")

    # Panel 2: Distance vs Uncertainty (or Error vs Time)
    ax2 = axes[1]
    if std_matrix is not None:
        mean_sd = np.nanmean(std_matrix, axis=1)
        ax2.scatter(dist, mean_sd, s=14, alpha=0.55, color="#2ECC71", edgecolor="none")
        if len(dist) > 2 and np.std(dist) > 1e-12 and np.std(mean_sd) > 1e-12:
            z2 = np.polyfit(dist, mean_sd, 1)
            p2 = np.poly1d(z2)
            x_trend2 = np.linspace(dist.min(), dist.max(), 100)
            ax2.plot(x_trend2, p2(x_trend2), color="#D0021B", lw=2.0, linestyle="--", label="Linear Trend")
            corr2 = float(np.corrcoef(dist, mean_sd)[0, 1])
            ax2.text(0.05, 0.90, f"Pearson r = {corr2:.3f}", transform=ax2.transAxes, fontsize=10,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        ax2.set_title("Predictive Uncertainty vs Distance\nEpistemic Uncertainty Widening", fontsize=10, fontweight="bold")
        ax2.set_xlabel("Distance to Nearest Observation $d(t)$", fontsize=9)
        ax2.set_ylabel("Mean Predictive SD $\\hat{\\sigma}(t)$", fontsize=9)
    else:
        # Fallback: Error trajectory across time showing the gap interval
        gap_mask = compute_largest_gap_mask(grid_t, obs_t)
        ax2.plot(grid_t, mae, color="#1B365D", lw=2.0, label="MAE(t)")
        if gap_mask.any():
            ax2.axvspan(grid_t[gap_mask][0], grid_t[gap_mask][-1], color="#E94E77", alpha=0.2, label="Largest Gap Interval")
        ax2.set_title("Estimation Error Trajectory across Time\nGap Error Profile", fontsize=10, fontweight="bold")
        ax2.set_xlabel("Scaled Age [0, 1]", fontsize=9)
        ax2.set_ylabel("Transcriptome Mean Absolute Error", fontsize=9)

    ax2.grid(True, alpha=0.25, linestyle="--")
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(frameon=True, fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_theoretical_sampling_design_geometry(
    obs_adata: ad.AnnData,
    out_dir: str | Path,
    grid_t: np.ndarray | None = None,
) -> str:
    """Plot sampling design geometry (chronological age vs model-time scaled age)."""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "theoretical_sampling_design_geometry.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    age_col = "age_numerical" if "age_numerical" in obs_adata.obs.columns else "age_years"
    batch_col = "batch" if "batch" in obs_adata.obs.columns else ("dataset" if "dataset" in obs_adata.obs.columns else None)

    if "age_scaled" in obs_adata.obs.columns:
        obs_scaled = obs_adata.obs["age_scaled"].to_numpy(dtype=float)
    else:
        obs_scaled = age_to_scaled(obs_adata.obs[age_col].to_numpy(dtype=float))

    geom = compute_sampling_geometry(obs_scaled)

    # Panel 1: Chronological age design
    ax1 = axes[0]
    if batch_col:
        for b_name, b_group in obs_adata.obs.groupby(batch_col, observed=True):
            color = "#4A90E2" if "BrainSpan" in str(b_name) else "#E94E77"
            ax1.hist(b_group[age_col], bins=35, alpha=0.6, color=color, label=str(b_name), edgecolor="black")
    else:
        ax1.hist(obs_adata.obs[age_col], bins=35, alpha=0.6, color="#4A90E2", edgecolor="black")
    ax1.set_title("Chronological Age Sampling Design\n(Cross-Sectional Donors)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Age (years; prenatal < 0)", fontsize=9)
    ax1.set_ylabel("Donor Count", fontsize=9)
    ax1.grid(True, alpha=0.25, linestyle="--")
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend(frameon=True, fontsize=8)

    # Panel 2: Model-time scaled age design
    ax2 = axes[1]
    if batch_col:
        for b_name, b_group in obs_adata.obs.groupby(batch_col, observed=True):
            b_scaled = b_group["age_scaled"] if "age_scaled" in b_group.columns else age_to_scaled(b_group[age_col])
            color = "#4A90E2" if "BrainSpan" in str(b_name) else "#E94E77"
            ax2.hist(b_scaled, bins=35, alpha=0.6, color=color, label=str(b_name), edgecolor="black")
    else:
        ax2.hist(obs_scaled, bins=35, alpha=0.6, color="#4A90E2", edgecolor="black")

    # Annotate geometry parameters
    info_text = (
        f"Fill distance $h_X$: {geom['fill_distance']:.4f}\n"
        f"Max gap $H$: {geom['max_gap']:.4f}\n"
        f"Separation $q_X$: {geom['separation_distance']:.4f}\n"
        f"Mesh ratio $\\rho_X$: {geom['mesh_ratio']:.2f}"
    )
    ax2.text(0.05, 0.70, info_text, transform=ax2.transAxes, fontsize=9,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85, edgecolor="#999"))

    ax2.set_title("Model-Time Scaled Age Design $[0, 1]$\nSampling Geometry & Density", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Scaled Age $t \\in [0, 1]$", fontsize=9)
    ax2.set_ylabel("Donor Count", fontsize=9)
    ax2.grid(True, alpha=0.25, linestyle="--")
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(frameon=True, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path
