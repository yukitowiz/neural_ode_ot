import os
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from pipeline.analysis.theoretical_metrics import evaluate_theoretical_consistency
from pipeline.visualization.theoretical_viz import (
    plot_theoretical_distance_vs_error_uncertainty,
    plot_theoretical_error_distributions,
    plot_theoretical_gene_gallery,
    plot_theoretical_sampling_design_geometry,
)


def test_theoretical_visualization_generation(tmp_path):
    out_dir = tmp_path / "plots"
    n_genes = 10
    n_grid = 50
    n_obs = 30

    grid_t = np.linspace(0, 1, n_grid)
    obs_t = np.sort(np.random.default_rng(42).uniform(0, 1, n_obs))

    gene_names = ["BDNF", "ARC", "FOS", "EGR1", "NTRK2", "GAP43", "GENE7", "GENE8", "GENE9", "GENE10"]

    gene_df = pd.DataFrame({
        "gene_id": gene_names,
        "gene_symbol": gene_names,
        "ISE": np.random.default_rng(42).uniform(0.01, 0.5, n_genes),
        "GapISE": np.random.default_rng(43).uniform(0.05, 0.8, n_genes),
        "DISE": np.random.default_rng(44).uniform(0.1, 1.2, n_genes),
        "peak_age_error": np.random.default_rng(45).uniform(0.0, 0.2, n_genes),
        "coverage": np.random.default_rng(46).uniform(0.85, 0.98, n_genes),
        "interval_width": np.random.default_rng(47).uniform(0.2, 0.6, n_genes),
    })

    truth_X = np.sin(2 * np.pi * grid_t)[:, None] + np.linspace(0, 1, n_genes)[None, :]
    pred_X = truth_X + 0.05
    std_X = np.ones_like(pred_X) * 0.1

    obs_X = np.sin(2 * np.pi * obs_t)[:, None] + np.linspace(0, 1, n_genes)[None, :]
    obs_adata = ad.AnnData(
        X=obs_X,
        obs=pd.DataFrame({
            "age_scaled": obs_t,
            "age_numerical": obs_t * 80.0,
            "batch": np.where(obs_t < 0.4, "BrainSpan", "GTEx"),
            "structure_acronym": ["MFC"] * n_obs,
        }),
        var=pd.DataFrame(index=gene_names, data={"gene_symbol": gene_names}),
    )

    truth_adata = ad.AnnData(
        X=truth_X,
        obs=pd.DataFrame({"age_scaled": grid_t, "age_numerical": grid_t * 80.0}),
        var=pd.DataFrame(index=gene_names, data={"gene_symbol": gene_names}),
    )

    # 1. Error distributions
    p1 = plot_theoretical_error_distributions(gene_df, out_dir, model_name="TestNODE")
    assert os.path.exists(p1)
    assert os.path.getsize(p1) > 1000

    # 2. Gene gallery
    p2 = plot_theoretical_gene_gallery(
        obs_adata=obs_adata,
        truth_adata=truth_adata,
        pred_traj=pred_X,
        t_grid=grid_t,
        gene_df=gene_df,
        out_dir=out_dir,
        std_traj=std_X,
        model_name="TestNODE",
    )
    assert os.path.exists(p2)
    assert os.path.getsize(p2) > 1000

    # 3. Distance vs Error / Uncertainty
    p3 = plot_theoretical_distance_vs_error_uncertainty(
        grid_t=grid_t,
        obs_t=obs_t,
        pred_matrix=pred_X,
        truth_matrix=truth_X,
        out_dir=out_dir,
        std_matrix=std_X,
    )
    assert os.path.exists(p3)
    assert os.path.getsize(p3) > 1000

    # 4. Sampling design geometry
    p4 = plot_theoretical_sampling_design_geometry(
        obs_adata=obs_adata,
        out_dir=out_dir,
        grid_t=grid_t,
    )
    assert os.path.exists(p4)
    assert os.path.getsize(p4) > 1000


def test_evaluate_theoretical_consistency(tmp_path):
    n_genes = 20
    n_grid = 101
    n_obs = 50

    grid_t = np.linspace(0, 1, n_grid)
    obs_t = np.r_[np.linspace(0, 0.35, 25), np.linspace(0.65, 1.0, 25)]  # gap in (0.35, 0.65)

    truth = np.sin(2 * np.pi * grid_t)[:, None] * np.ones((1, n_genes))
    pred = truth.copy()
    # Inject error in gap
    gap_mask = (grid_t > 0.35) & (grid_t < 0.65)
    pred[gap_mask] += 0.3
    std = np.ones_like(pred) * 0.2

    gene_df = pd.DataFrame({
        "gene_id": [f"G{i}" for i in range(n_genes)],
        "ISE": [0.05] * n_genes,
        "GapISE": [0.25] * n_genes,
        "DISE": [0.10] * n_genes,
        "coverage": [0.95] * n_genes,
    })

    results, report_md = evaluate_theoretical_consistency(
        gene_df=gene_df,
        grid_t=grid_t,
        obs_t=obs_t,
        pred=pred,
        truth=truth,
        out_dir=tmp_path,
        std=std,
        model_name="Neural ODE Test",
    )

    assert "hypothesis_1_gap_inflation" in results
    assert "VERIFIED" in results["hypothesis_1_gap_inflation"]["status"]
    assert results["hypothesis_1_gap_inflation"]["gap_inflation_ratio"] > 1.0

    assert "hypothesis_2_distance_monotonicity" in results
    assert "sampling_geometry" in results

    report_file = tmp_path / "theoretical_consistency_report.md"
    assert report_file.exists()
    content = report_file.read_text()
    assert "Theoretical & Minimax Consistency Report" in content
    assert "H1: Gap Error Inflation" in content
