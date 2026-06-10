# %% [markdown]
# # ヒト脳遺伝子発現データの時系列ダイナミクス推定と因果探索 (v10)
# 変更点: unified_pipeline_runner.py への移行。

# %%
import argparse
from datetime import datetime
from unified_pipeline_runner import run_standard_pipeline
from modules import io, config

V10_CONFIG_OVERRIDE = {
    "name": "v10_causal_sctram",
    "training": {
        "ot_num_bins": 5,
        "ae_pretrain_epochs": 50,
        "node_train_epochs": 100,
        "mc_samples": 30
    },
    "sindy": {
        "threshold": 0.001,
        "degree": 1
    }
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()
    
    cfg = io.load_config(args.config, config.DEFAULT_CONFIG)
    for k, v in V10_CONFIG_OVERRIDE.items():
        if isinstance(v, dict) and k in cfg: cfg[k].update(v)
        else: cfg[k] = v
            
    out_dir = args.out_dir if args.out_dir else f"./results_v10_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_standard_pipeline("v10", cfg, out_dir)
