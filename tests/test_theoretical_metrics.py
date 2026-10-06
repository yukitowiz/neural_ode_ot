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
