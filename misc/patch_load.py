with open("pipeline/workflow.py", "r") as f:
    content = f.read()

content = content.replace(
    'ae_model.load_state_dict(torch.load(os.path.join(load_dir, "ae_model.pt"), map_location=self.cfg.device, weights_only=False))',
    'ae_pt = os.path.join(load_dir, "ae_model.pt")\n            if os.path.exists(ae_pt):\n                ae_model.load_state_dict(torch.load(ae_pt, map_location=self.cfg.device, weights_only=False))\n            else:\n                self.logger.warning(f"Could not find {ae_pt}")'
)

content = content.replace(
    'node_model.load_state_dict(torch.load(os.path.join(load_dir, "node_model.pt"), map_location=self.cfg.device, weights_only=False))',
    'node_pt = os.path.join(load_dir, "node_model.pt")\n            if os.path.exists(node_pt):\n                node_model.load_state_dict(torch.load(node_pt, map_location=self.cfg.device, weights_only=False))\n            else:\n                self.logger.warning(f"Could not find {node_pt}")'
)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
