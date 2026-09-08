with open("runners/unified_pipeline_runner.py", "r") as f:
    content = f.read()

import re
old_block = """            cfg_region = copy.deepcopy(cfg)
            cfg_region.output_dir = os.path.join(base_out_dir, safe_region)
            cfg_region.data.target_region = region
            print(f"\\n{'='*50}\\n[INFO] Starting Analysis for REGION: {region}\\n{'='*50}")"""

new_block = """            cfg_region = copy.deepcopy(cfg)
            cfg_region.output_dir = os.path.join(base_out_dir, safe_region)
            cfg_region.data.target_region = region
            
            # For zero-shot inference, explicitly load the global models
            cfg_region.model_load_dir = os.path.join(base_out_dir, "global", "checkpoints")
            
            print(f"\\n{'='*50}\\n[INFO] Starting Analysis for REGION: {region}\\n{'='*50}")"""

# We have two regional loops in the file (one for global_model_regional_inference, one for per-region looping)
# We only want to patch the global_model_regional_inference one!
# Actually, the user is using `exp_032` which uses `global_model_regional_inference`.
# Let's find exactly where it is.
