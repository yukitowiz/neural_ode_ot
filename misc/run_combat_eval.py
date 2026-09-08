import sys
import os
sys.path.append(os.getcwd())

from pipeline.config import Config
from pipeline.core.data import load_data

patterns = [
    {"scope": "global", "covs": []},
    {"scope": "global", "covs": ["age_group", "structure_acronym"]},
    {"scope": "regional", "covs": []},
    {"scope": "regional", "covs": ["age_group"]}
]

for p in patterns:
    print(f"\n======================================")
    print(f"RUNNING PATTERN: Scope={p['scope']}, Covs={p['covs']}")
    print(f"======================================")
    
    cfg = Config()
    cfg.data.use_integrated_data = True
    cfg.data.are_all_data_used_for_train = True
    cfg.data.batch_correction_method = "combat"
    cfg.data.batch_correction_scope = p['scope']
    cfg.data.combat_covariates = p['covs']
    
    # Force rerun of caching by removing the filtered file if it exists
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
        
print("\nAll evaluations complete!")
