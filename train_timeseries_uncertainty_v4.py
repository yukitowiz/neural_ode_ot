# %% [markdown]
# # ヒト脳遺伝子発現データの時系列ダイナミクス推定と因果探索 (v4)
# 変更点: unified_pipeline_runner.py への移行。

# %%
import argparse
from datetime import datetime
from unified_pipeline_runner import run_standard_pipeline
from modules import io, config

V4_CONFIG_OVERRIDE = {
    "name": "v4_transformer_ae",
    "training": {
        "ot_num_bins": 5,
        "ae_pretrain_epochs": 500,
        "node_train_epochs": 500,
        "mc_samples": 100
    }
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()
    
    cfg = io.load_config(args.config, config.DEFAULT_CONFIG)
    for k, v in V4_CONFIG_OVERRIDE.items():
        if isinstance(v, dict) and k in cfg: cfg[k].update(v)
        else: cfg[k] = v
            
    out_dir = args.out_dir if args.out_dir else f"./results_v4_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_standard_pipeline("v4", cfg, out_dir)
