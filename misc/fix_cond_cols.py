with open("pipeline/workflow.py", "r") as f:
    content = f.read()

old_cond = "            cond_cols = self.cfg.node.condition_columns"
new_cond = "            cond_cols = list(self.cfg.node.condition_columns)"
content = content.replace(old_cond, new_cond)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
