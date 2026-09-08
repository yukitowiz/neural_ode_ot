import re

with open("pipeline/core/data.py", "r") as f:
    content = f.read()

# 1. Remove the subsetting block from inside the else
subset_block = r"""        # \[NEW\] Subset by target_region if specified
        if getattr\(cfg, "target_region", None\) is not None:
            region_col = getattr\(cfg, "region_column", "structure_acronym"\)
            print\(f"Subsetting data for region: \{cfg.target_region\}"\)
            mask = adata_brain.obs\[region_col\] == cfg.target_region
            adata_brain = adata_brain\[mask\].copy\(\)
            if len\(adata_brain\) == 0:
                print\(f"Warning: No data found for region \{cfg.target_region\}"\)

"""

content = re.sub(subset_block, "", content)

# 2. Add it right before Train / Test split
split_marker = "    # --- Train / Test 分割 ---"
new_subset_block = """
    # [FIX] Subset by target_region if specified (Moved outside cache block)
    if getattr(cfg, "target_region", None) is not None:
        region_col = getattr(cfg, "region_column", "structure_acronym")
        print(f"Subsetting data for region: {cfg.target_region}")
        mask = adata_brain.obs[region_col] == cfg.target_region
        adata_brain = adata_brain[mask].copy()
        if len(adata_brain) == 0:
            print(f"Warning: No data found for region {cfg.target_region}")

    # --- Train / Test 分割 ---"""

content = content.replace(split_marker, new_subset_block)

with open("pipeline/core/data.py", "w") as f:
    f.write(content)
