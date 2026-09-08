with open("pipeline/workflow.py", "r") as f:
    content = f.read()

import re
old_line = "node_vf = ConditionedVectorFieldNet(latent_dim, conditions_train.shape[1], self.cfg.node.hidden_dim, self.cfg.node.dropout_p)"
new_line = "node_vf = ConditionedVectorFieldNet(latent_dim, conditions_train.shape[1], dropout_p=self.cfg.node.dropout_p)"

content = content.replace(old_line, new_line)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
