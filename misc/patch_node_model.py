with open("pipeline/workflow.py", "r") as f:
    content = f.read()

import re
old_block = """            if getattr(self.cfg.node, "use_condition", False) and conditions_train is not None:
                node_vf = ConditionedVectorFieldNet(latent_dim, conditions_train.shape[1], dropout_p=self.cfg.node.dropout_p)
                node_model = ConditionedODERunner(node_vf, conditions_train[0:1]) # Dummy condition, overridden later
            else:
                node_vf = VectorFieldNet(latent_dim, self.cfg.node.dropout_p)
                node_model = node_vf"""

new_block = """            if getattr(self.cfg.node, "use_condition", False) and conditions_train is not None:
                node_model = ConditionedVectorFieldNet(latent_dim, conditions_train.shape[1], dropout_p=self.cfg.node.dropout_p)
            else:
                node_model = VectorFieldNet(latent_dim, self.cfg.node.dropout_p)"""

content = content.replace(old_block, new_block)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
