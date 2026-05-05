# %% [markdown]
# # ヒト脳遺伝子発現データの時系列ダイナミクス推定と因果探索 (v13)
# このファイルは unified_pipeline_runner を使用するようにリファクタリングされました。

# %%
import argparse
from datetime import datetime
from unified_pipeline_runner import run_standard_pipeline
from modules import io, config

# v13 固有の「歴史的デフォルト設定」
V13_CONFIG_OVERRIDE = {
    "name": "v13_causal_discovery",
    "training": {
        "ot_num_bins": 30,
        "ae_pretrain_epochs": 100,
        "ae_finetune_epochs": 100,
        "node_train_epochs": 300,
        "mc_samples": 50
    },
    "node": {
        "model_type": "sde",
        "use_covariance_loss": True
    }
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()
    
    # 1. まずシステム全体の標準デフォルトをロード
    full_cfg = config.DEFAULT_CONFIG.copy()
    
    # 2. 次にこのバージョン固有の歴史的な数値を反映 (これが新たなデフォルトになる)
    for k, v in V13_CONFIG_OVERRIDE.items():
        if isinstance(v, dict) and k in full_cfg: full_cfg[k].update(v)
        else: full_cfg[k] = v
    
    # 3. 最後にユーザーが指定した外部 Config で上書き (これが最優先)
    final_cfg = io.load_config(args.config, full_cfg)
            
    out_dir = args.out_dir if args.out_dir else f"./results_v13_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    run_standard_pipeline("v13", final_cfg, out_dir)
