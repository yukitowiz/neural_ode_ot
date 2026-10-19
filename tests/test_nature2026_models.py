import os
import numpy as np
import pytest
import torch
import yaml

from pipeline.config import Config
from pipeline.models.nature2026 import (
    Nature2026Model,
    build_polynomial_basis,
    fit_vectorized_log_poly,
)


def test_build_polynomial_basis():
    u = np.array([0.0, 1.0, 2.0, 4.0, 6.0])
    Phi_raw, _ = build_polynomial_basis(u, degree=2, orthogonal=False)
    assert Phi_raw.shape == (5, 3)
    np.testing.assert_allclose(Phi_raw[:, 0], 1.0)
    np.testing.assert_allclose(Phi_raw[:, 1], u)
    np.testing.assert_allclose(Phi_raw[:, 2], u ** 2)

    Phi_orth, R = build_polynomial_basis(u, degree=2, orthogonal=True)
    assert Phi_orth.shape == (5, 3)
    assert R.shape == (3, 3)
    # Check orthogonality: Q^T Q = I
    inner = Phi_orth.T @ Phi_orth
    np.testing.assert_allclose(inner, np.eye(3), atol=1e-5)


def test_fit_vectorized_log_poly():
    np.random.seed(42)
    N, G = 30, 10
    t = np.random.uniform(0.5, 80.0, N)
    u = np.log2(t + 1.0)
    # True relationship: quadratic in log-age
    X = 2.0 + 1.5 * u[:, None] - 0.3 * (u[:, None] ** 2) + np.random.randn(N, G) * 0.05
    t_grid = np.linspace(0.0, 80.0, 50)

    pred_grid, pred_eval, std_pred, W, R = fit_vectorized_log_poly(
        X=X,
        t=t,
        t_grid=t_grid,
        degree=2,
        log_transform=True,
    )

    assert pred_grid.shape == (50, G)
    assert pred_eval.shape == (N, G)
    assert std_pred.shape == (50, G)
    assert not np.isnan(pred_grid).any()
    assert not np.isnan(pred_eval).any()


def test_nature2026_model_fit_and_predict():
    np.random.seed(42)
    N, G = 25, 8
    t_train = torch.tensor(np.random.uniform(0.5, 80.0, N), dtype=torch.float32)
    x_train = torch.tensor(np.random.randn(N, G), dtype=torch.float32)
    t_cont = torch.linspace(0.0, 80.0, 30)

    model = Nature2026Model(backend="log_poly", degree=2, log_transform=True)
    mean_pred_x, std_pred_x, pred_x_train, pred_z = model.fit_and_predict(
        x_train=x_train,
        t_train=t_train,
        t_continuous=t_cont,
    )

    assert mean_pred_x.shape == (30, G)
    assert pred_x_train.shape == (N, G)
    assert std_pred_x.shape == (30, G)
    assert not np.isnan(mean_pred_x).any()


def test_yaml_config_loading():
    poly2_yaml = "experiments/configs/exp_000_nature2026_poly2_baseline.yaml"
    dreamlet_yaml = "experiments/configs/exp_000_nature2026_dreamlet_baseline.yaml"

    cfg_poly = Config.from_yaml(poly2_yaml)
    assert cfg_poly.node.model_type == "log_poly"
    assert cfg_poly.dreamlet.backend == "log_poly"
    assert cfg_poly.dreamlet.degree == 2

    cfg_dl = Config.from_yaml(dreamlet_yaml)
    assert cfg_dl.node.model_type == "dreamlet"
    assert cfg_dl.dreamlet.backend == "dreamlet"
    assert cfg_dl.dreamlet.degree == 2
    assert cfg_dl.dreamlet.use_donor_random_effects is True


def test_nature2026_dreamlet_backend():
    np.random.seed(42)
    N, G = 20, 5
    t_train = torch.tensor(np.random.uniform(1.0, 75.0, N), dtype=torch.float32)
    x_train = torch.tensor(np.random.poisson(20, (N, G)), dtype=torch.float32)
    t_cont = torch.linspace(0.0, 80.0, 15)
    donor_ids = [f"D_{i % 4}" for i in range(N)]
    gene_names = [f"Gene_{j}" for j in range(G)]

    model = Nature2026Model(
        backend="dreamlet",
        degree=2,
        log_transform=True,
        rscript_path="scripts/fit_dreamlet_model.R",
    )
    mean_pred_x, std_pred_x, pred_x_train, pred_z = model.fit_and_predict(
        x_train=x_train,
        t_train=t_train,
        t_continuous=t_cont,
        gene_names=gene_names,
        donor_ids=donor_ids,
    )

    assert mean_pred_x.shape == (15, G)
    assert pred_x_train.shape == (N, G)
    assert std_pred_x.shape == (15, G)
    assert not np.isnan(mean_pred_x).any()


def test_nature2026_workflow_integration(tmp_path, monkeypatch):
    import anndata as ad
    import pandas as pd
    from pipeline.workflow import NeuralODEPipeline

    np.random.seed(42)
    n_cells = 40
    n_genes = 30
    ages = np.linspace(10.0, 75.0, n_cells).astype(np.float32)
    X = np.random.randn(n_cells, n_genes).astype(np.float32)

    var_names = [f"GENE_{i}" for i in range(n_genes)]
    var_names[0] = "BDNF"

    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame({
            "age_numerical": ages,
            "structure_acronym": ["DFC"] * n_cells,
            "donor_id": [f"D{i % 5}" for i in range(n_cells)],
            "batch": ["BrainSpan"] * n_cells,
        }),
        var=pd.DataFrame(index=var_names),
    )
    x_tensor = torch.tensor(X, dtype=torch.float32)
    t_tensor = torch.tensor(ages, dtype=torch.float32)

    def _mock_load(*args, **kwargs):
        return adata.copy(), adata.copy(), x_tensor.clone(), t_tensor.clone(), x_tensor.clone(), t_tensor.clone()

    monkeypatch.setattr("pipeline.workflow.load_data", _mock_load)

    out_dir = str(tmp_path / "out_nature2026")
    cfg = Config()
    cfg.output_dir = out_dir
    cfg.node.model_type = "log_poly"
    cfg.node.inference_time_step = 15
    cfg.dreamlet.backend = "log_poly"
    cfg.dreamlet.degree = 2
    cfg.dreamlet.log_transform = True
    cfg.ae.epochs = 0

    cfg.stages.sindy = False
    cfg.stages.grn = False
    cfg.discovery.enabled = False
    cfg.clustering.n_clusters = 2
    cfg.clustering.umap_n_neighbors = 5
    cfg.plots.hierarchical_clustermap = False
    cfg.outputs.save_plots = False
    cfg.outputs.enable_tier3_viz = False
    cfg.outputs.enable_tier4_viz = False

    pipeline = NeuralODEPipeline(cfg)
    results = pipeline.run()

    assert results is not None
    assert "metrics" in results
    assert "emd" in results["metrics"]
    assert "smoothness" in results["metrics"]
