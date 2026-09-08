import re

with open("pipeline/config.py", "r") as f:
    content = f.read()

# Add run_inference to StageConfig
content = re.sub(
    r"class StageConfig:\n\s+data_loading: bool = True\n\s+preprocessing: bool = True\n\s+train_models: bool = True",
    "class StageConfig:\n    data_loading: bool = True\n    preprocessing: bool = True\n    train_models: bool = True\n    run_inference: bool = True",
    content
)

# Add model_load_dir to Config
content = re.sub(
    r"output_dir: str = \"./results\"\n\s+device: str = \"cuda\"",
    "output_dir: str = \"./results\"\n    model_load_dir: str | None = None\n    device: str = \"cuda\"",
    content
)

# Add global_model_regional_inference to DataConfig
content = re.sub(
    r"run_per_region: bool = False\n",
    "run_per_region: bool = False\n    global_model_regional_inference: bool = False\n",
    content
)

with open("pipeline/config.py", "w") as f:
    f.write(content)
