with open("pipeline/workflow.py", "r") as f:
    content = f.read()

content = content.replace(
    'node_model = train_node(\n                ot_trajs, t_binned, self.cfg.node, self.cfg.device, conditions=c_binned_0\n            )',
    'node_model = train_node(\n                ot_trajs[0], t_binned, ot_trajs, self.cfg.node, self.cfg.device, conditions=c_binned_0\n            )'
)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
