from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from pipeline.analysis.theoretical_metrics import evaluate_theoretical_metrics
from pipeline.config import Config, DataConfig, StagesConfig


def test_config_ground_truth_path_support():
    cfg = Config()
    assert hasattr(cfg.data, "ground_truth_grid_path")
    assert cfg.data.ground_truth_grid_path is None
    assert hasattr(cfg.stages, "evaluate_theoretical_metrics")
    assert cfg.stages.evaluate_theoretical_metrics is True


def test_simulation_data_matches_real_schema_and_loads():
    # Verify that simulated AnnData has the same key columns as real data
    obs_path = Path("benchmark/lifelong_wfr_minimax_code/simulated_anndata/brainspan_gtex_like/replicate_000/observations.h5ad")
    truth_path = Path("benchmark/lifelong_wfr_minimax_code/simulated_anndata/brainspan_gtex_like/replicate_000/truth_grid.h5ad")

    assert obs_path.exists()
    assert truth_path.exists()

    obs_ad = ad.read_h5ad(obs_path)
    truth_ad = ad.read_h5ad(truth_path)

    # Required real-data schema columns
    assert "age_numerical" in obs_ad.obs.columns
    assert "structure_acronym" in obs_ad.obs.columns
    assert "batch" in obs_ad.obs.columns
    assert "sex" in obs_ad.obs.columns

    # Protein coding real gene names
    assert obs_ad.var_names[0] in {"BDNF", "ARC", "FOS", "EGR1", "NTRK2"}
    assert truth_ad.var_names[0] == obs_ad.var_names[0]

    # Evaluate theoretical metrics between a dummy prediction and truth_ad
    t_grid = truth_ad.obs["age_scaled"].to_numpy(dtype=float) if "age_scaled" in truth_ad.obs.columns else np.linspace(0, 1, len(truth_ad))
    obs_t = obs_ad.obs["age_scaled"].to_numpy(dtype=float) if "age_scaled" in obs_ad.obs.columns else np.linspace(0, 1, len(obs_ad))

    # Subset to 20 genes
    sub_truth = np.asarray(truth_ad.X[:, :20])
    sub_pred = sub_truth + 0.05
    sub_std = np.ones_like(sub_pred) * 0.1
    gene_names = list(truth_ad.var_names[:20])

    gene_df, summary = evaluate_theoretical_metrics(
        pred=sub_pred,
        truth=sub_truth,
        t=t_grid,
        observed_t=obs_t,
        std=sub_std,
        gene_names=gene_names,
        model_name="neural_ode_test",
    )

    assert len(gene_df) == 20
    assert "ISE" in gene_df.columns
    assert "GapISE" in gene_df.columns
    assert "DISE" in gene_df.columns
    assert "coverage" in gene_df.columns
    assert "gene_symbol" in gene_df.columns
    assert gene_df["gene_symbol"].iloc[0] == gene_names[0]
    assert "median_ISE" in summary
    assert "geom_fill_distance" in summary
    assert summary["median_ISE"] > 0.0
