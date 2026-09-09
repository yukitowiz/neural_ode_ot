import argparse
import os
import sys
import copy
import scanpy as sc
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline.config import Config
from pipeline.workflow import NeuralODEPipeline


def main():
    parser = argparse.ArgumentParser(
        description="Unified Pipeline Runner (Refactored to use 'pipeline' framework)"
    )
    parser.add_argument(
        "--version",
        type=str,
        default="v13",
        help="Legacy version name (for backward compatibility)",
    )
    parser.add_argument("--config", type=str, default=None, help="YAML config file")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory")
    parser.add_argument(
        "--target_name",
        type=str,
        default="",
        choices=(
            "x_gene_features",
            "NODE_trajectory",
            "position",
            "velocity",
            "acceleration",
            "integrated",
            "dynamic_features",
        ),
        help="Target name to run",
    )
    parser.add_argument(
        "--skip_stages",
        nargs="+",
        default=[],
        help="List of stages to skip (e.g. train_models sindy)",
    )
    parser.add_argument(
        "--only_stages",
        nargs="+",
        default=[],
        help="List of stages to run exclusively (all others will be skipped)",
    )
    args = parser.parse_args()

    # Load config with legacy support
    if args.config:
        cfg = Config.from_yaml(args.config)
        if args.target_name:
            cfg.target_name = args.target_name
    else:
        cfg = Config()

    # Apply stage toggles
    if args.only_stages:
        for stage_name in vars(cfg.stages).keys():
            setattr(cfg.stages, stage_name, stage_name in args.only_stages)
    for skip_stage in args.skip_stages:
        if hasattr(cfg.stages, skip_stage):
            setattr(cfg.stages, skip_stage, False)
        else:
            print(f"Warning: Unknown stage '{skip_stage}' in --skip_stages")

    # Setup output directory (use modules naming convention: exp_NAME_YYYYMMDD_HHMMSS_PID)
    if args.out_dir:
        cfg.output_dir = args.out_dir
    else:
        config_name = (
            os.path.basename(args.config).replace(".yaml", "") if args.config else "exp"
        )
        pid = os.getpid()
        cfg.output_dir = (
            f"./{config_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{pid}"
        )

    # Pre-append the model and data suffix to base_out_dir so that regional subfolders are created inside it
    if not args.out_dir:
        suffix = f"_{cfg.target_name}_{cfg.method_name}"
        if cfg.data.use_integrated_data:
            suffix += "_integrated"
        cfg.output_dir += suffix
    base_out_dir = cfg.output_dir
    print(f"[INFO] Base output directory will be: {os.path.abspath(base_out_dir)}")

    if getattr(cfg.data, "global_model_regional_inference", False):
        # 1. Run Global Training
        cfg_global = copy.deepcopy(cfg)
        cfg_global.output_dir = os.path.join(base_out_dir, "global")
        cfg_global.data.target_region = None
        cfg_global.stages.train_models = cfg.stages.train_models
        cfg_global.stages.run_inference = True
        print(f"\n{'=' * 50}\n[INFO] Starting GLOBAL Model Training\n{'=' * 50}")
        NeuralODEPipeline(cfg_global).run()

        # 2. Run Regional Inference
        print(
            "[INFO] Extracting unique regions for region-specific zero-shot inference..."
        )
        h5ad_path = (
            cfg.data.brain_integrated_h5ad
            if cfg.data.use_integrated_data
            else cfg.data.gtex_brain_h5ad
        )
        adata_tmp = sc.read_h5ad(h5ad_path, backed="r")
        regions = [
            r
            for r in adata_tmp.obs[cfg.data.region_column].unique()
            if str(r).lower() != "nan" and r is not None
        ]

        for region in regions:
            safe_region = (
                str(region)
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("/", "_")
                .lower()
            )
            cfg_region = copy.deepcopy(cfg)
            cfg_region.output_dir = os.path.join(base_out_dir, safe_region)
            cfg_region.data.target_region = region
            cfg_region.stages.train_models = False
            cfg_region.stages.run_inference = True
            cfg_region.model_load_dir = os.path.join(
                cfg_global.output_dir, "checkpoints"
            )

            print(
                f"\n{'=' * 50}\n[INFO] Starting Zero-Shot Inference for REGION: {region}\n{'=' * 50}"
            )
            try:
                NeuralODEPipeline(cfg_region).run()
            except Exception as e:
                print(f"[ERROR] Inference failed for region {region}: {e}")

    elif getattr(cfg.data, "run_per_region", False):
        # 1. Run Global
        cfg_global = copy.deepcopy(cfg)
        cfg_global.output_dir = os.path.join(base_out_dir, "global")
        cfg_global.data.target_region = None
        print(f"\n{'=' * 50}\n[INFO] Starting GLOBAL Analysis\n{'=' * 50}")
        NeuralODEPipeline(cfg_global).run()

        # 2. Extract regions dynamically from the AnnData
        print("[INFO] Extracting unique regions for region-specific runs...")
        h5ad_path = (
            cfg.data.brain_integrated_h5ad
            if cfg.data.use_integrated_data
            else cfg.data.gtex_brain_h5ad
        )
        adata_tmp = sc.read_h5ad(h5ad_path, backed="r")
        regions = [
            r
            for r in adata_tmp.obs[cfg.data.region_column].unique()
            if str(r).lower() != "nan" and r is not None
        ]

        for region in regions:
            safe_region = (
                str(region)
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("/", "_")
                .lower()
            )
            cfg_region = copy.deepcopy(cfg)
            cfg_region.output_dir = os.path.join(base_out_dir, safe_region)
            cfg_region.data.target_region = region
            print(
                f"\n{'=' * 50}\n[INFO] Starting Analysis for REGION: {region}\n{'=' * 50}"
            )
            try:
                NeuralODEPipeline(cfg_region).run()
            except Exception as e:
                print(f"[ERROR] Pipeline failed for region {region}: {e}")
    else:
        # Standard run
        cfg.output_dir = base_out_dir
        NeuralODEPipeline(cfg).run()


if __name__ == "__main__":
    main()
