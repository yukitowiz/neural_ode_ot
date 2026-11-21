import numpy as np
import pandas as pd
import pytest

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
    evaluate_theoretical_metrics,
    trapz_mean,
)


def test_ise_zero_on_identity():
    t = np.linspace(0, 1, 101)
    truth = np.sin(2 * np.pi * t)[:, None]
    pred = truth.copy()
    ise = compute_ise(pred, truth, t)
    assert np.allclose(ise, 0.0, atol=1e-7)


def test_ise_known_constant_offset():
    t = np.linspace(0, 1, 101)
    truth = np.zeros((101, 1))
    pred = np.ones((101, 1)) * 2.0  # error = 2, error^2 = 4, integral over [0,1] is 4
    ise = compute_ise(pred, truth, t)
    assert np.isclose(ise[0], 4.0, atol=1e-3)


def test_gap_ise_and_largest_gap():
    grid_t = np.linspace(0, 1, 100)
    observed_t = np.array([0.0, 0.1, 0.2, 0.7, 0.8, 1.0])  # largest gap is (0.2, 0.7)
    mask = compute_largest_gap_mask(grid_t, observed_t)
    assert np.all(grid_t[mask] > 0.2)
    assert np.all(grid_t[mask] < 0.7)

    truth = np.zeros((100, 1))
    pred = np.zeros((100, 1))
    # inject error only inside gap
    pred[mask, 0] = 3.0
    gap_ise = compute_gap_ise(pred, truth, grid_t, observed_t)
    assert np.isclose(gap_ise[0], 9.0, atol=1e-2)


def test_dise_derivatives():
    t = np.linspace(0, 1, 101)
    truth = (t ** 2)[:, None]  # derivative = 2t
    pred = (t ** 2 + 5.0)[:, None]  # constant offset, derivative is also 2t
    dise = compute_dise(pred, truth, t)
    assert np.isclose(dise[0], 0.0, atol=1e-4)

    pred_slope = (2 * t ** 2)[:, None]  # derivative = 4t, diff = 2t, diff^2 = 4t^2, int = 4/3
    dise_slope = compute_dise(pred_slope, truth, t)
    assert np.isclose(dise_slope[0], 4.0 / 3.0, atol=1e-2)


def test_peak_age_and_turning_point_error():
    t = np.linspace(0, 1, 101)
    # Peak at 0.3 vs peak at 0.7
    truth = np.exp(-((t - 0.3) / 0.1) ** 2)[:, None]
    pred = np.exp(-((t - 0.7) / 0.1) ** 2)[:, None]
    peak_err = compute_peak_age_error(pred, truth, t)
    assert np.isclose(peak_err[0], 0.4, atol=1e-2)

    # 1 peak vs 2 peaks
    pred_2peak = (truth + np.exp(-((t - 0.8) / 0.05) ** 2)[:, None])
    turn_err = compute_turning_point_error(pred_2peak, truth, t)
    assert turn_err[0] >= 1


def test_uncertainty_metrics():
    truth = np.zeros((50, 1))
    pred = np.zeros((50, 1))
    std = np.ones((50, 1)) * 0.5  # intervals [-0.98, +0.98]
    cov = compute_coverage(pred, truth, std)
    assert np.isclose(cov[0], 1.0)

    width = compute_interval_width(std)
    assert np.isclose(width[0], 2.0 * 1.96 * 0.5)


def test_sampling_geometry():
    obs_t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    geom = compute_sampling_geometry(obs_t, domain=(0.0, 1.0))
    assert geom["n_unique_times"] == 5
    assert np.isclose(geom["max_gap"], 0.25)
    assert np.isclose(geom["fill_distance"], 0.125)
    assert np.isclose(geom["separation_distance"], 0.125)
    assert np.isclose(geom["mesh_ratio"], 1.0)


def test_evaluate_theoretical_metrics():
    t = np.linspace(0, 1, 51)
    obs_t = np.linspace(0, 1, 11)
    truth = np.sin(np.pi * t)[:, None]
    pred = truth + 0.1
    std = np.ones_like(pred) * 0.2
    gene_df, summary = evaluate_theoretical_metrics(
        pred, truth, t, obs_t, std=std, gene_names=["GENE1"], model_name="test_model"
    )
    assert len(gene_df) == 1
    assert "ISE" in gene_df.columns
    assert "GapISE" in gene_df.columns
    assert "DISE" in gene_df.columns
    assert "coverage" in gene_df.columns
    assert "median_ISE" in summary
    assert "geom_fill_distance" in summary


def test_align_ground_truth_scale_reduces_mismatched_ise(tmp_path):
    import anndata as ad
    from pipeline.workflow import _align_ground_truth_scale

    rng = np.random.default_rng(42)
    n_obs, n_grid, n_genes = 120, 60, 8
    t_grid = np.linspace(-0.5, 80.0, n_grid)
    t_obs = rng.uniform(-0.5, 80.0, n_obs)

    # Raw log-CPM scale truth (non-zero mean ~2.5, gene-varying offsets & scales)
    gene_offsets = np.linspace(1.5, 4.0, n_genes)[None, :]
    gene_amps = np.linspace(0.6, 2.2, n_genes)[None, :]
    truth_raw = gene_offsets + gene_amps * np.sin(0.08 * t_grid[:, None])
    obs_raw = gene_offsets + gene_amps * np.sin(0.08 * t_obs[:, None]) + rng.normal(0, 0.2, (n_obs, n_genes))

    genes = [f"GENE_{i}" for i in range(n_genes)]
    obs_names = [f"cell_{i}" for i in range(n_obs)]
    obs_path = tmp_path / "observations.h5ad"
    truth_path = tmp_path / "truth_grid.h5ad"
    ad.AnnData(X=obs_raw.astype(np.float32), obs=pd.DataFrame(index=obs_names), var=pd.DataFrame(index=genes)).write(obs_path)
    ad.AnnData(X=truth_raw.astype(np.float32), obs=pd.DataFrame({"age_numerical": t_grid}), var=pd.DataFrame(index=genes)).write(truth_path)

    # Standardized training observations (mean ~0, std ~1) and accurate Z-scored prediction
    mu = obs_raw.mean(axis=0, keepdims=True)
    sd = obs_raw.std(axis=0, ddof=1, keepdims=True)
    x_train_z = (obs_raw - mu) / sd
    pred_z = (truth_raw - mu) / sd

    _, raw_summary = evaluate_theoretical_metrics(
        pred=pred_z, truth=truth_raw, t=t_grid, observed_t=t_obs, gene_names=genes
    )
    aligned_truth, scale_aligned, _, _ = _align_ground_truth_scale(
        truth_matrix=truth_raw,
        x_train_np=x_train_z,
        common_genes=genes,
        raw_obs_path=str(obs_path),
        truth_grid_path=str(truth_path),
        train_obs_names=obs_names,
        standardize_on_train_only=False,
    )
    _, aligned_summary = evaluate_theoretical_metrics(
        pred=pred_z, truth=aligned_truth, t=t_grid, observed_t=t_obs, gene_names=genes
    )

    assert scale_aligned is True
    assert raw_summary["mean_ISE"] > 1.0
    assert aligned_summary["mean_ISE"] < 1e-6
    assert aligned_summary["mean_ISE"] < 0.01 * raw_summary["mean_ISE"]

    # Already-aligned truth should not trigger re-alignment
    _, already_aligned, _, _ = _align_ground_truth_scale(
        truth_matrix=aligned_truth,
        x_train_np=x_train_z,
        common_genes=genes,
        raw_obs_path=str(obs_path),
        truth_grid_path=str(truth_path),
    )
    assert already_aligned is False


def test_evaluate_bifurcating_branch_ground_truth(tmp_path):
    import json
    import anndata as ad
    from pipeline.workflow import _evaluate_bifurcating_branch_ground_truth

    t_grid = np.linspace(0.0, 80.0, 81)
    genes = ["G0", "G1", "G2"]
    tb0 = np.stack([np.sin(0.05 * t_grid), np.cos(0.05 * t_grid), 0.01 * t_grid], axis=1)
    tb1 = np.stack([-np.sin(0.05 * t_grid), np.cos(0.05 * t_grid), -0.01 * t_grid], axis=1)

    truth_path = tmp_path / "truth_grid.h5ad"
    ad.AnnData(X=0.5 * (tb0 + tb1), obs=pd.DataFrame({"age_numerical": t_grid}), var=pd.DataFrame(index=genes)).write(truth_path)
    ad.AnnData(X=tb0, obs=pd.DataFrame({"age_numerical": t_grid}), var=pd.DataFrame(index=genes)).write(tmp_path / "truth_branch0.h5ad")
    ad.AnnData(X=tb1, obs=pd.DataFrame({"age_numerical": t_grid}), var=pd.DataFrame(index=genes)).write(tmp_path / "truth_branch1.h5ad")
    (tmp_path / "metadata.json").write_text(json.dumps({"true_branch_age": 42.5}))

    # Intentionally swap predicted branches (b0 predicts tb1, b1 predicts tb0)
    res = _evaluate_bifurcating_branch_ground_truth(
        truth_grid_path=str(truth_path),
        pred_genes=genes,
        common_genes=genes,
        t_cont_np=t_grid,
        mean_b0=tb1,
        mean_b1=tb0,
        b_age=45.0,
    )
    assert np.isclose(res["branch_matched_mean_ISE"], 0.0, atol=1e-7)
    assert np.isclose(res["true_branch_age"], 42.5)
    assert np.isclose(res["true_branch_age_error"], 2.5)


def test_compute_branch_gate_metrics_clamp_flags():
    import torch
    from pipeline.workflow import _compute_branch_gate_metrics

    t_train = torch.linspace(0.0, 80.0, 50)
    # Clamp bounds: lo = 0 + 0.10 * 80 = 8.0, hi = 80 - 0.05 * 80 = 76.0
    m_interior = _compute_branch_gate_metrics(branch_age=42.0, t_train=t_train)
    assert np.isclose(m_interior["branch_age_clamp_lo"], 8.0)
    assert np.isclose(m_interior["branch_age_clamp_hi"], 76.0)
    assert m_interior["branch_age_hit_lower_clamp"] == 0.0
    assert m_interior["branch_age_hit_upper_clamp"] == 0.0
    assert m_interior["bifurcation_detected"] == 1.0

    m_upper = _compute_branch_gate_metrics(branch_age=76.0, t_train=t_train)
    assert m_upper["branch_age_hit_lower_clamp"] == 0.0
    assert m_upper["branch_age_hit_upper_clamp"] == 1.0
    assert m_upper["bifurcation_detected"] == 0.0

    m_lower = _compute_branch_gate_metrics(branch_age=8.0, t_train=t_train)
    assert m_lower["branch_age_hit_lower_clamp"] == 1.0
    assert m_lower["branch_age_hit_upper_clamp"] == 0.0
    assert m_lower["bifurcation_detected"] == 0.0

