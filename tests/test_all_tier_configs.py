import pytest
from pathlib import Path
from pipeline.config import Config

TIER1_CONFIGS = [
    "exp_suite10_binn_reactome_improved.yaml",
    "exp_suite8_model_phoenix_improved.yaml",
    "exp_035_branched_mixture_improved.yaml",
    "exp_036_branched_sb_improved.yaml",
]

TIER2_CONFIGS = [
    "exp_000_gam_baseline_no_ae_improved.yaml",
    "exp_000_gam_baseline_with_ae_improved.yaml",
    "exp_000_gam_latent_spline_improved.yaml",
    "exp_000_gam_degree1_improved.yaml",
    "exp_000_gam_smooth_high_improved.yaml",
    "exp_suite4_sindy_degree1_improved.yaml",
    "exp_suite4_sindy_degree2_improved.yaml",
    "exp_suite7_ae_timeaware_improved.yaml",
    "exp_suite9_ot_smooth_improved.yaml",
    "exp_suite9_ot_standard_improved.yaml",
]

TIER3_CONFIGS = [
    "exp_015_node_covloss_0_1_improved.yaml",
    "exp_016_node_covloss_0_5_improved.yaml",
    "exp_017_ot_eps_0_05_improved.yaml",
    "exp_018_ot_eps_0_5_improved.yaml",
    "exp_019_node_mmd_0_1_improved.yaml",
    "exp_020_node_mmd_0_5_improved.yaml",
    "exp_021_node_swd_0_1_improved.yaml",
    "exp_022_node_swd_0_5_improved.yaml",
    "exp_023_node_swd_0_1_improved.yaml",
    "exp_024_node_swd_0_5_improved.yaml",
    "exp_025_unbalanced_ot_eps_0_05_improved.yaml",
    "exp_026_unbalanced_ot_eps_0_05_regm_2_improved.yaml",
    "exp_027_trapping_sindy_degree1_improved.yaml",
    "exp_028_trapping_sindy_degree2_improved.yaml",
]

ALL_28_CONFIGS = TIER1_CONFIGS + TIER2_CONFIGS + TIER3_CONFIGS


@pytest.mark.parametrize("config_name", ALL_28_CONFIGS)
def test_modernized_config_loading(config_name):
    config_path = Path("experiments/configs") / config_name
    assert config_path.exists(), f"Config file {config_path} not found"

    cfg = Config.from_yaml(str(config_path))
    assert cfg is not None
    assert cfg.data.are_all_data_used_for_train is True
    assert cfg.plots.hierarchical_clustermap_sindy_annotated is True

    # Check batch sizes
    if cfg.node.model_type != "gam":
        assert cfg.ae.batch_size == 64
        assert cfg.node.batch_size == 64
    else:
        assert cfg.node.model_type == "gam"
        assert cfg.gam.fit_space in ("gene", "latent")


def test_tier_file_lists():
    tier2_yaml = Path("configs/tier2.yaml")
    tier3_yaml = Path("configs/tier3.yaml")
    assert tier2_yaml.exists()
    assert tier3_yaml.exists()

    import yaml
    with open(tier2_yaml) as f:
        t2 = yaml.safe_load(f)
    assert len(t2["tier2_experiments"]) == 10

    with open(tier3_yaml) as f:
        t3 = yaml.safe_load(f)
    assert len(t3["tier3_experiments"]) == 14
