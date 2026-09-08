with open("pipeline/workflow.py", "r") as f:
    content = f.read()

import re
old_block = """            t_continuous = torch.linspace(
                t_test.min().item() if 't_test' in locals() else t_train.min().item(),
                t_test.max().item() if 't_test' in locals() else t_train.max().item(),
                steps=self.cfg.node.inference_time_step,
            )"""

new_block = """            t_continuous = torch.linspace(
                t_train.min().item(),
                t_train.max().item(),
                steps=self.cfg.node.inference_time_step,
            )"""

content = content.replace(old_block, new_block)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
