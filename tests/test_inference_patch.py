import torch
import os
import sys
import copy
from pathlib import Path
from pipeline.config import Config
from pipeline.workflow import NeuralODEPipeline

cfg = Config.from_yaml("experiments/configs/exp_032_global_base.yaml")
cfg.output_dir = "./exp_032_global_base_20260907_171257_1900679_position_leiden_integrated/cbc"
cfg.data.target_region = "CBC"
cfg.stages.train_models = False

# We want to just see what exception happens when it reaches run_inference!
try:
    pipeline = NeuralODEPipeline(cfg)
    pipeline.run()
except Exception as e:
    print("CRASHED WITH:", repr(e))
    import traceback
    traceback.print_exc()

