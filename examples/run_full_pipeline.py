from pipeline.config import Config
from pipeline.workflow import NeuralODEPipeline


if __name__ == "__main__":
    cfg = Config()
    pipeline = NeuralODEPipeline(cfg)
    pipeline.run()
