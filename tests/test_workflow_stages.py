import pytest
import os
import torch
import numpy as np
import anndata as ad
from pipeline.config import Config, StagesConfig
from pipeline.workflow import NeuralODEPipeline, fix_seeds

def test_stages_config_default():
    cfg = Config()
    assert isinstance(cfg.stages, StagesConfig)
    assert cfg.stages.train_models is True
    assert cfg.stages.run_inference is True
    assert cfg.stages.evaluate_metrics is True
    assert cfg.stages.downstream is True
    assert cfg.stages.clustering is True
    assert cfg.stages.sindy is True

def test_stage_flag_toggles():
    cfg = Config()
    # Test skipping a stage
    cfg.stages.train_models = False
    assert cfg.stages.train_models is False
    assert cfg.stages.clustering is True

    # Test only stages
    for stage_name in vars(cfg.stages).keys():
        setattr(cfg.stages, stage_name, stage_name in ["clustering", "visualization"])
    
    assert cfg.stages.train_models is False
    assert cfg.stages.clustering is True
    assert cfg.stages.visualization is True
    assert cfg.stages.sindy is False

def test_pipeline_dry_run_with_stage_flags(tmp_path):
    cfg = Config()
    cfg.output_dir = str(tmp_path / "test_run")
    cfg.device = "cpu"
    cfg.stages.train_models = False
    cfg.stages.run_inference = False
    cfg.stages.evaluate_metrics = False
    cfg.stages.downstream = False
    cfg.stages.clustering = False
    cfg.stages.sindy = False

    pipeline = NeuralODEPipeline(cfg)
    res = pipeline.run()
    assert res is None or isinstance(res, dict)

def test_pipeline_failfast_downstream_without_predictions(tmp_path):
    cfg = Config()
    cfg.output_dir = str(tmp_path / "test_failfast")
    cfg.device = "cpu"
    cfg.stages.train_models = False
    cfg.stages.run_inference = False
    cfg.stages.downstream = True
    cfg.model_load_dir = str(tmp_path / "non_existent_checkpoints")

    pipeline = NeuralODEPipeline(cfg)
    with pytest.raises(RuntimeError, match="No trajectory predictions available"):
        pipeline.run()

def test_pipeline_failfast_branched_mode_missing_branch1(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Save a mock single-branch checkpoint
    T, genes = 10, 20
    mock_data = {
        "pred_z_samples": torch.zeros(2, T, 5, 16),
        "mean_pred_x": torch.zeros(T, genes),
        "std_pred_x": torch.ones(T, genes),
        "pred_x_node": torch.zeros(T, 5, genes),
        "pred_x_samples_viz": torch.zeros(2, T, genes),
        "num_genes": genes,
        "mc_samples": 2,
    }
    torch.save(mock_data, checkpoint_dir / "pred_x_samples.pt")
    torch.save(torch.linspace(0, 10, T), checkpoint_dir / "t_continuous.pt")

    cfg = Config()
    cfg.output_dir = str(tmp_path / "test_branched_failfast")
    cfg.device = "cpu"
    cfg.stages.train_models = False
    cfg.stages.run_inference = False
    cfg.stages.downstream = False
    cfg.model_load_dir = str(checkpoint_dir)
    cfg.node.trajectory_mode = "branched_mixture"
    cfg.node.num_branches = 2

    pipeline = NeuralODEPipeline(cfg)
    with pytest.raises(RuntimeError, match="Branch 1 predictions"):
        pipeline.run()

