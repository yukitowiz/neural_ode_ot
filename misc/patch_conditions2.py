with open("pipeline/workflow.py", "r") as f:
    content = f.read()

import re
old_block = """                # If we are doing regional zero-shot inference, we MUST fit the encoder on the FULL dataset
                # so the condition dimension matches the global model.
                if getattr(self.cfg.data, "target_region", None) is not None and not getattr(self.cfg.stages, "train_models", True):"""

new_block = """                # If we are doing regional zero-shot inference, we MUST fit the encoder on the FULL dataset
                # so the condition dimension matches the global model.
                if getattr(self.cfg.data, "target_region", None) is not None and not getattr(self.cfg.stages, "train_models", True) and getattr(self.cfg.data, "global_model_regional_inference", False):"""

content = content.replace(old_block, new_block)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
