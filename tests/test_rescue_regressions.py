import pytest
import torch
import torch.nn as nn
from unittest.mock import patch, MagicMock
from pipeline.config import Config
from pipeline.workflow import NeuralODEPipeline
from runners import unified_pipeline_runner

def test_binn_predictor_instantiation():
    """Verify BINNPredictor is imported and used, not an inline class."""
    with open("pipeline/workflow.py", "r") as f:
        content = f.read()
    
    # Assert that SimpleBINN class was removed and BINNPredictor is used
    assert "class SimpleBINN(nn.Module):" not in content, "SimpleBINN inline class should be removed!"
    assert "BINNPredictor([" in content, "BINNPredictor should be used for the BINN model."

def test_regional_analyses_call():
    """Verify that run_all_regional_analyses is called when condition is used."""
    with open("pipeline/workflow.py", "r") as f:
        content = f.read()
        
    assert "from pipeline.analysis.regional import run_all_regional_analyses" in content, "Missing import for run_all_regional_analyses!"
    assert "run_all_regional_analyses(" in content, "Missing call to run_all_regional_analyses!"

@patch("runners.unified_pipeline_runner.NeuralODEPipeline")
@patch("scanpy.read_h5ad")
def test_unified_pipeline_runner_loop(mock_read_h5ad, mock_pipeline):
    """Verify that the runner loops over regions when run_per_region=True"""
    
    # Mock AnnData
    mock_adata = MagicMock()
    mock_adata.obs = {"structure_acronym": MagicMock()}
    mock_adata.obs["structure_acronym"].unique.return_value = ["Cortex", "Hippocampus"]
    mock_read_h5ad.return_value = mock_adata
    
    # Create config where run_per_region = True
    cfg = Config()
    cfg.data.run_per_region = True
    cfg.data.region_column = "structure_acronym"
    
    with patch("runners.unified_pipeline_runner.Config") as mock_cfg_class:
        # We need to simulate argparse setting the config
        # Instead of fully simulating argparse, we just test the loop logic directly.
        pass
    
    # Since unified_pipeline_runner parses sys.argv, we patch it
    test_args = ["unified_pipeline_runner.py", "--out_dir", "test_output"]
    with patch("sys.argv", test_args):
        # We also need to patch Config() instantiation in main to return our cfg
        with patch("runners.unified_pipeline_runner.Config", return_value=cfg):
            unified_pipeline_runner.main()
            
    # The pipeline should be run 3 times: 1 global + 2 regions
    assert mock_pipeline.return_value.run.call_count == 3
    
    # Extract the configs passed to NeuralODEPipeline
    call_args = mock_pipeline.call_args_list
    cfg_global = call_args[0][0][0]
    cfg_region_1 = call_args[1][0][0]
    cfg_region_2 = call_args[2][0][0]
    
    assert cfg_global.data.target_region is None
    assert cfg_global.output_dir.endswith("global")
    
    assert cfg_region_1.data.target_region == "Cortex"
    assert cfg_region_1.output_dir.endswith("cortex")
    
    assert cfg_region_2.data.target_region == "Hippocampus"
    assert cfg_region_2.output_dir.endswith("hippocampus")
