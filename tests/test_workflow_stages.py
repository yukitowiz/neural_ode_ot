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
