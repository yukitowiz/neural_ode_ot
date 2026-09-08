import torch
from pipeline.config import Config
from pipeline.workflow import NeuralODEPipeline

cfg = Config.from_yaml("experiments/configs/exp_033_conditional_node.yaml")
cfg.output_dir = "./exp_033_conditional_node_20260907_171542_1909643_position_leiden_integrated/cbc"
cfg.data.target_region = "CBC"
cfg.stages.train_models = False

try:
    pipeline = NeuralODEPipeline(cfg)
    pipeline.run()
except Exception as e:
    print("CRASHED WITH:", repr(e))
    import traceback
    traceback.print_exc()

