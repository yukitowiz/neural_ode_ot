# %% [markdown]
# # ヒト脳遺伝子発現データの時系列ダイナミクス推定と因果探索 (v12)
# このファイルは unified_pipeline_runner を使用するようにリファクタリングされました。

# %%
import argparse
from datetime import datetime
from unified_pipeline_runner import run_standard_pipeline
from modules import io, config

V12_CONFIG_OVERRIDE = {
    "name": "v12_sde_initial",
    "training": {
        "ot_num_bins": 10,
        "ae_pretrain_epochs": 80,
        "node_train_epochs": 200
    },
    "node": {
        "model_type": "node"
    }
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()
    
    full_cfg = config.DEFAULT_CONFIG.copy()
    for k, v in V12_CONFIG_OVERRIDE.items():
        if isinstance(v, dict) and k in full_cfg: full_cfg[k].update(v)
        else: full_cfg[k] = v
    
    final_cfg = io.load_config(args.config, full_cfg)
            
    out_dir = args.out_dir if args.out_dir else f"./results_v12_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_standard_pipeline("v12", final_cfg, out_dir)
