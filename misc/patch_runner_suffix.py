with open("runners/unified_pipeline_runner.py", "r") as f:
    content = f.read()

import re
# Find the suffix appending logic
old_block = """    # Pre-append the model and data suffix to base_out_dir so that regional subfolders are created inside it
    suffix = f"_{cfg.target_name}_{cfg.method_name}"
    if cfg.data.use_integrated_data:
        suffix += "_integrated"
    
    cfg.output_dir += suffix"""

new_block = """    # Pre-append the model and data suffix to base_out_dir so that regional subfolders are created inside it
    if not args.out_dir:
        suffix = f"_{cfg.target_name}_{cfg.method_name}"
        if cfg.data.use_integrated_data:
            suffix += "_integrated"
        cfg.output_dir += suffix"""

content = content.replace(old_block, new_block)
with open("runners/unified_pipeline_runner.py", "w") as f:
    f.write(content)
