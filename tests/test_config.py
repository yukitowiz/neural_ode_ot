from pipeline.config import Config
import yaml

cfg = Config.from_yaml("experiments/configs/exp_031_streamlined_optimal.yaml")
print(f"core: {cfg.stages.core}")
print(f"core: {cfg.stages.core}")
print(f"model_load_dir: {cfg.model_load_dir}")
print(f"global_model_regional_inference: {cfg.data.global_model_regional_inference}")
