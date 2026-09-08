with open("pipeline/core/data.py", "r") as f:
    content = f.read()

import re

# We need to swap the filter blocks and batch correction blocks.
# Let's extract the raw code blocks.

# The filtering block:
filter_block = """        # 3. タンパク質コード遺伝子フィルタリング
        if cfg.filtering.filter_protein_coding_genes_file_path:
            adata_brain = filter_protein_coding_genes(adata_brain, cfg.filtering.filter_protein_coding_genes_file_path)
            
        # 4. 低分散遺伝子の除外（データ全体で実行）
        if cfg.filtering.filter_low_variance:
            x_np = adata_brain.X.toarray() if hasattr(adata_brain.X, "toarray") else adata_brain.X
            mask, _ = filter_low_variance_genes(x_np, cfg.filtering.variance_percentile)
            adata_brain = adata_brain[:, mask].copy()"""

# We need to delete the above from its current location
content = content.replace(filter_block, "")

# Delete the age_group binning
age_group_block = """        # (事前準備) age_group 共変量の作成
        if "age_group" in getattr(cfg, "combat_covariates", []):
            import pandas as pd
            bins = [-2.0, 2.0, 12.0, 20.0, 40.0, 60.0, 150.0]
            labels = ['infant', 'child', 'teen', 'young_adult', 'adult', 'senior']
            adata_brain.obs['age_group'] = pd.cut(adata_brain.obs['age_numerical'], bins=bins, labels=labels)
            if adata_brain.obs['age_group'].isna().any():
                adata_brain.obs['age_group'] = adata_brain.obs['age_group'].cat.add_categories(['unknown']).fillna('unknown')"""

content = content.replace(age_group_block, "")

# Prepare the new filter block that will go before batch correction.
# We will insert it just before "        # 共通領野（GTExとBrainSpan両方に存在する領野）のみに絞り込む"
new_filter_block = """        # === 1. 事前フィルタリング ===
        if getattr(cfg.filtering, "filter_protein_coding_genes_file_path", None):
            print("Filtering protein coding genes BEFORE ComBat...")
            adata_brain = filter_protein_coding_genes(adata_brain, cfg.filtering.filter_protein_coding_genes_file_path)
            
        if getattr(cfg.filtering, "filter_low_variance", True):
            print("Filtering low variance genes BEFORE ComBat...")
            x_np = adata_brain.X.toarray() if hasattr(adata_brain.X, "toarray") else adata_brain.X
            mask, _ = filter_low_variance_genes(x_np, cfg.filtering.variance_percentile)
            adata_brain = adata_brain[:, mask].copy()

"""

target = "        # 共通領野（GTExとBrainSpan両方に存在する領野）のみに絞り込む"
content = content.replace(target, new_filter_block + target)

with open("pipeline/core/data.py", "w") as f:
    f.write(content)

with open("run_combat_eval2.py", "w") as f:
    f.write("""
import sys
import os
sys.path.append(os.getcwd())

from pipeline.config import Config
from pipeline.core.data import load_data

patterns = [
    {"scope": "global", "covs": []},
    {"scope": "global", "covs": ["age_numerical", "structure_acronym"]},
    {"scope": "regional", "covs": []},
    {"scope": "regional", "covs": ["age_numerical"]}
]

for p in patterns:
    print(f"\\n======================================")
    print(f"RUNNING PATTERN: Scope={p['scope']}, Covs={p['covs']}")
    print(f"======================================")
    
    cfg = Config()
    cfg.data.use_integrated_data = True
    cfg.data.are_all_data_used_for_train = True
    cfg.data.batch_correction_method = "combat"
    cfg.data.batch_correction_scope = p['scope']
    cfg.data.combat_covariates = p['covs']
    
    filtered_path = cfg.data.h5ad_path
    if os.path.exists(filtered_path):
        os.remove(filtered_path)
        
    try:
        load_data(cfg.data)
        print(f"SUCCESS for pattern: {p}")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"FAILED for pattern: {p}")
        
print("\\nAll evaluations complete!")
""")
