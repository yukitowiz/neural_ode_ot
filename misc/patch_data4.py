with open("pipeline/config.py", "r") as f:
    config_content = f.read()

import re
config_content = config_content.replace(
    "filter_low_variance: bool = True\n    variance_percentile: float = 30.0",
    "filter_low_variance: bool = True\n    variance_percentile: float = 30.0\n    filter_mitochondrial_genes: bool = True"
)

with open("pipeline/config.py", "w") as f:
    f.write(config_content)


with open("pipeline/core/data.py", "r") as f:
    data_content = f.read()

mt_filter_block = """            
        if getattr(cfg.filtering, "filter_mitochondrial_genes", True):
            print("Filtering mitochondrial genes (MT-) BEFORE ComBat...")
            mt_mask = ~adata_brain.var_names.str.startswith('MT-')
            adata_brain = adata_brain[:, mt_mask].copy()
"""

# Insert MT filter after protein coding filter
target_line = """        if getattr(cfg.filtering, "filter_low_variance", True):"""
data_content = data_content.replace(target_line, mt_filter_block + "\n" + target_line)

with open("pipeline/core/data.py", "w") as f:
    f.write(data_content)
