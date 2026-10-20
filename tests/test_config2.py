from pipeline.config import Config


def test_config_exp_032_loads():
    cfg = Config.from_yaml("experiments/configs/exp_032_global_base.yaml")
    assert cfg.stages.train_models is True
    assert cfg.data.global_model_regional_inference is True
