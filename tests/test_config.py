from pipeline.config import Config


def test_config_exp_031_loads():
    cfg = Config.from_yaml("experiments/configs/exp_031_streamlined_optimal.yaml")
    assert cfg.stages.train_models is True
    assert cfg.stages.run_inference is True
