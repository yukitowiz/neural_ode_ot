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
    assert cfg.stages.clustering is True
    assert cfg.stages.sindy is True
    assert cfg.stages.grn is True
    assert cfg.stages.causal is True
    assert cfg.stages.visualization is True

def test_stage_flag_toggles():
    cfg = Config()
    # Test skipping a stage
    setattr(cfg.stages, "train_models", False)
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
    """
    Test that NeuralODEPipeline can be initialized and run with various stage configurations
    without NameError, UnboundLocalError, or missing variable definitions.
    """
    cfg = Config()
    cfg.output_dir = str(tmp_path / "test_run")
    cfg.device = "cpu"
    cfg.stages.train_models = False
    cfg.stages.run_inference = False
    cfg.stages.evaluate_metrics = False
    cfg.stages.clustering = False
    cfg.stages.sindy = False
    cfg.stages.grn = False
    cfg.stages.causal = False
    cfg.stages.visualization = False

    pipeline = NeuralODEPipeline(cfg)
    # Ensure pipeline runs cleanly with all stages disabled (data loading only)
    res = pipeline.run()
    assert res is not None
