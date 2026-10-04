import os
import shutil
import tempfile
import numpy as np
import pandas as pd
import anndata as ad
import torch
import pytest

from pipeline.config import Config
from pipeline.workflow import NeuralODEPipeline


@pytest.fixture
def mock_load_data_fixture(monkeypatch):
    """Mocks load_data to provide clean synthetic dataset without file I/O."""
    np.random.seed(42)
    n_cells = 80
    n_genes = 25
    ages = np.linspace(20.0, 70.0, n_cells).astype(np.float32)

    X = np.zeros((n_cells, n_genes), dtype=np.float32)
    for g in range(n_genes):
        if g % 3 == 0:
            X[:, g] = (ages - 20.0) / 50.0 + np.random.normal(0, 0.05, n_cells)
        elif g % 3 == 1:
            X[:, g] = np.sin((ages - 20.0) / 10.0) + np.random.normal(0, 0.05, n_cells)
        else:
            X[:, g] = 2.0 + np.random.normal(0, 0.05, n_cells)

    var_names = [f"GENE_{i}" for i in range(n_genes)]
    var_names[0] = "BDNF"
    var_names[1] = "ARC"

    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame({
            "age_numerical": ages,
            "structure_acronym": ["CTX"] * n_cells,
            "batch": ["GTEx"] * (n_cells // 2) + ["BrainSpan"] * (n_cells - n_cells // 2),
        }),
        var=pd.DataFrame(index=var_names),
    )
    x_tensor = torch.tensor(X, dtype=torch.float32)
    t_tensor = torch.tensor(ages, dtype=torch.float32)

    def _mock_load(*args, **kwargs):
        return adata.copy(), adata.copy(), x_tensor.clone(), t_tensor.clone(), x_tensor.clone(), t_tensor.clone()

    monkeypatch.setattr("pipeline.workflow.load_data", _mock_load)
    return adata


@pytest.mark.parametrize("mode,fit_space,ae_epochs,degree", [
    ("pure_no_ae", "gene", 0, 3),
    ("with_ae", "gene", 2, 3),
    ("latent_spline", "latent", 2, 3),
    ("linear_degree1", "gene", 0, 1),
])
def test_gam_workflow_modes(tmp_path, mock_load_data_fixture, mode, fit_space, ae_epochs, degree):
    """Verifies that each GAM mode runs to completion and produces expected artifacts."""
    out_dir = str(tmp_path / f"out_{mode}")

    cfg = Config()
    cfg.output_dir = out_dir
    cfg.data.are_all_data_used_for_train = True
    cfg.data.age_column = "age_numerical"
    cfg.data.min_genes_per_sample = 1
    cfg.data.min_samples_per_gene = 1

    # GAM configuration
    cfg.node.model_type = "gam"
    cfg.node.inference_time_step = 20
    cfg.gam.fit_space = fit_space
    cfg.gam.spline_degree = degree
    cfg.gam.n_jobs = 2
    # AE configuration
    cfg.ae.epochs = ae_epochs
    cfg.ae.hidden_dim = 16
    cfg.ae.batch_size = 32

    # Run without SINDy for fast mode evaluation
    cfg.stages.sindy = False
    cfg.stages.grn = False
    cfg.discovery.enabled = False
    cfg.clustering.n_clusters = 3
    cfg.plots.hierarchical_clustermap = True
    cfg.outputs.save_plots = True
    cfg.outputs.save_metrics = True
    cfg.outputs.enable_tier3_viz = False
    cfg.outputs.enable_tier4_viz = False

    workflow = NeuralODEPipeline(cfg)
    results = workflow.run()

    assert results is not None
    assert "metrics" in results
    assert "emd" in results["metrics"]
    assert "smoothness" in results["metrics"]

    actual_out_dir = workflow.cfg.output_dir
    # Verify key plots exist in plots directory
    kinematics_dir = os.path.join(actual_out_dir, "plots", "kinematics")
    if not os.path.exists(kinematics_dir):
        kinematics_dir = os.path.join(actual_out_dir, "global", "plots", "kinematics")

    assert os.path.exists(os.path.join(kinematics_dir, "expression_heatmap.png"))
    assert os.path.exists(os.path.join(kinematics_dir, "hierarchical_clustermap.png"))
    assert os.path.exists(os.path.join(kinematics_dir, "hierarchical_clustermap_time_ordered.png"))

    # Verify checkpoints
    ckpt_dir = os.path.join(actual_out_dir, "checkpoints")
    assert os.path.exists(os.path.join(ckpt_dir, "node_model.pt"))
    assert os.path.exists(os.path.join(ckpt_dir, "pred_x_samples.pt"))


def test_sindy_clustermap_options_with_gam(tmp_path, mock_load_data_fixture):
    """Verifies that Option A (stratified) and Option B (kinematic balanced) clustermaps are generated."""
    out_dir = str(tmp_path / "out_sindy_clustermap")

    cfg = Config()
    cfg.output_dir = out_dir
    cfg.data.are_all_data_used_for_train = True
    cfg.data.age_column = "age_numerical"
    cfg.data.min_genes_per_sample = 1
    cfg.data.min_samples_per_gene = 1

    # Fast GAM configuration
    cfg.node.model_type = "gam"
    cfg.node.inference_time_step = 20
    cfg.gam.fit_space = "gene"
    cfg.gam.spline_degree = 1
    cfg.gam.n_jobs = 2
    cfg.ae.epochs = 0

    # SINDy configuration (degree=1 linear ODE for stability and instantaneous solving)
    cfg.stages.sindy = True
    cfg.stages.grn = False
    cfg.discovery.enabled = False
    cfg.clustering.n_clusters = 3
    cfg.sindy.degree = 1
    cfg.sindy.include_interaction = False
    cfg.plots.hierarchical_clustermap = True
    cfg.plots.hierarchical_clustermap_sindy_annotated = True
    cfg.outputs.save_plots = True
    cfg.outputs.save_metrics = True
    cfg.outputs.enable_tier3_viz = False
    cfg.outputs.enable_tier4_viz = False

    workflow = NeuralODEPipeline(cfg)
    results = workflow.run()

    assert results is not None
    actual_out_dir = workflow.cfg.output_dir
    kinematics_dir = os.path.join(actual_out_dir, "plots", "kinematics")
    if not os.path.exists(kinematics_dir):
        kinematics_dir = os.path.join(actual_out_dir, "global", "plots", "kinematics")

    # Verify both Option A and Option B clustermaps
    assert os.path.exists(os.path.join(kinematics_dir, "hierarchical_clustermap_sindy_annotated.png"))
    assert os.path.exists(os.path.join(kinematics_dir, "hierarchical_clustermap_stratified_sindy_annotated.png"))
    assert os.path.exists(os.path.join(kinematics_dir, "hierarchical_clustermap_kinematic_balanced_sindy_annotated.png"))
