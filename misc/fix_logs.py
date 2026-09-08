import re

with open("pipeline/workflow.py", "r") as f:
    content = f.read()

content = re.sub(r"self\.logger\.info\(\n\s+f\"Computing \{distance_matrix_cache_pos_path\} for position\.\.\.\"\n\s+\)\n", "", content)
content = re.sub(r"self\.logger\.info\(\n\s+f\"Computing \{distance_matrix_cache_vel_path\} for velocity\.\.\.\"\n\s+\)\n", "", content)
content = re.sub(r"self\.logger\.info\(\n\s+f\"Computing \{distance_matrix_cache_acc_path\} for acceleration\.\.\.\"\n\s+\)\n", "", content)

# And also any inline ones:
content = re.sub(r"self\.logger\.info\(f\"Computing \{distance_matrix_cache_pos_path\} for position\.\.\.\"\)\n", "", content)
content = re.sub(r"self\.logger\.info\(f\"Computing \{distance_matrix_cache_vel_path\} for velocity\.\.\.\"\)\n", "", content)
content = re.sub(r"self\.logger\.info\(f\"Computing \{distance_matrix_cache_acc_path\} for acceleration\.\.\.\"\)\n", "", content)

# Also there's one for "Computing distance matrix for velocity..." that was duplicated:
content = re.sub(r"self\.logger\.info\(f\"Computing distance matrix for velocity\.\.\.\"\)\n\s+self\.logger\.info\(f\"Computing distance matrix for velocity\.\.\.\"\)", "self.logger.info(f\"Computing distance matrix for velocity...\")", content)
content = re.sub(r"self\.logger\.info\(f\"Computing distance matrix for acceleration\.\.\.\"\)\n\s+self\.logger\.info\(f\"Computing distance matrix for acceleration\.\.\.\"\)", "self.logger.info(f\"Computing distance matrix for acceleration...\")", content)

with open("pipeline/workflow.py", "w") as f:
    f.write(content)
