import pytest
from pathlib import Path
from pipeline.config import Config

NEW_CONFIGS = [
    "exp_029_node_sde_improved.yaml",
    "exp_030_node_sde_strong_improved.yaml",
    "exp_031_streamlined_optimal_improved.yaml",
    "exp_032_global_base_improved.yaml",
    "exp_033_conditional_node_improved.yaml",
    "exp_suite1_ae_nocov_improved.yaml",
    "exp_suite2_ot_balanced_improved.yaml",
    "exp_suite3_node_notrapping_improved.yaml",
    "exp_suite5_ae_vae_improved.yaml",
]

@pytest.mark.parametrize("config_name", NEW_CONFIGS)
def test_new_config_loading(config_name):
    config_path = Path("experiments/configs") / config_name
    assert config_path.exists(), f"Config file {config_path} not found"
    
    cfg = Config.from_yaml(str(config_path))
    assert cfg is not None
    assert cfg.data.are_all_data_used_for_train is True
    assert cfg.ae.batch_size == 64
    assert cfg.node.batch_size == 64
