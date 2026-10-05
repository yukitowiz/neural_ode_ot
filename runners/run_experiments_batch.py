import argparse
import os
import sys
import time
import subprocess
from datetime import datetime
from pathlib import Path

DEFAULT_CONFIGS = [
    "experiments/configs/exp_033_conditional_node_improved.yaml",
    "experiments/configs/exp_032_global_base_improved.yaml",
    "experiments/configs/exp_031_streamlined_optimal_improved.yaml",
    "experiments/configs/exp_029_node_sde_improved.yaml",
    "experiments/configs/exp_030_node_sde_strong_improved.yaml",
    "experiments/configs/exp_suite1_ae_nocov_improved.yaml",
    "experiments/configs/exp_suite2_ot_balanced_improved.yaml",
    "experiments/configs/exp_suite3_node_notrapping_improved.yaml",
    "experiments/configs/exp_suite5_ae_vae_improved.yaml",
]

CORE_CONFIGS = [
    "experiments/configs/exp_033_conditional_node_improved.yaml",
    "experiments/configs/exp_032_global_base_improved.yaml",
    "experiments/configs/exp_031_streamlined_optimal_improved.yaml",
]

TIER1_CONFIGS = [
    "experiments/configs/exp_suite10_binn_reactome_improved.yaml",
    "experiments/configs/exp_suite8_model_phoenix_improved.yaml",
    "experiments/configs/exp_035_branched_mixture_improved.yaml",
    "experiments/configs/exp_036_branched_sb_improved.yaml",
]

GAM_CONFIGS = [
    "experiments/configs/exp_000_gam_baseline_no_ae_improved.yaml",
    "experiments/configs/exp_000_gam_baseline_with_ae_improved.yaml",
    "experiments/configs/exp_000_gam_latent_spline_improved.yaml",
    "experiments/configs/exp_000_gam_degree1_improved.yaml",
    "experiments/configs/exp_000_gam_smooth_high_improved.yaml",
]

TIER2_CONFIGS = [
    "experiments/configs/exp_000_gam_baseline_no_ae_improved.yaml",
    "experiments/configs/exp_000_gam_baseline_with_ae_improved.yaml",
    "experiments/configs/exp_000_gam_latent_spline_improved.yaml",
    "experiments/configs/exp_000_gam_degree1_improved.yaml",
    "experiments/configs/exp_000_gam_smooth_high_improved.yaml",
    "experiments/configs/exp_suite4_sindy_degree1_improved.yaml",
    "experiments/configs/exp_suite4_sindy_degree2_improved.yaml",
    "experiments/configs/exp_suite7_ae_timeaware_improved.yaml",
    "experiments/configs/exp_suite9_ot_smooth_improved.yaml",
    "experiments/configs/exp_suite9_ot_standard_improved.yaml",
]

TIER3_CONFIGS = [
    "experiments/configs/exp_015_node_covloss_0_1_improved.yaml",
    "experiments/configs/exp_016_node_covloss_0_5_improved.yaml",
    "experiments/configs/exp_017_ot_eps_0_05_improved.yaml",
    "experiments/configs/exp_018_ot_eps_0_5_improved.yaml",
    "experiments/configs/exp_019_node_mmd_0_1_improved.yaml",
    "experiments/configs/exp_020_node_mmd_0_5_improved.yaml",
    "experiments/configs/exp_021_node_swd_0_1_improved.yaml",
    "experiments/configs/exp_022_node_swd_0_5_improved.yaml",
    "experiments/configs/exp_023_node_swd_0_1_improved.yaml",
    "experiments/configs/exp_024_node_swd_0_5_improved.yaml",
    "experiments/configs/exp_025_unbalanced_ot_eps_0_05_improved.yaml",
    "experiments/configs/exp_026_unbalanced_ot_eps_0_05_regm_2_improved.yaml",
    "experiments/configs/exp_027_trapping_sindy_degree1_improved.yaml",
    "experiments/configs/exp_028_trapping_sindy_degree2_improved.yaml",
]

PARADIGMS_MATRIX_CONFIGS = [
    # Paradigm 1: Per-region individual retraining
    "experiments/configs/exp_032_global_base_per_region.yaml",
    "experiments/configs/exp_034_flow_matching_per_region.yaml",
    "experiments/configs/exp_035_branched_mixture_per_region.yaml",
    "experiments/configs/exp_036_branched_sb_per_region.yaml",
    # Paradigm 2: Zero-shot regional inference
    "experiments/configs/exp_032_global_base_improved.yaml",
    "experiments/configs/exp_034_flow_matching_improved.yaml",
    "experiments/configs/exp_035_branched_mixture_improved.yaml",
    "experiments/configs/exp_036_branched_sb_improved.yaml",
    # Paradigm 3: Region-conditioned models (OT-CFM & Conditional Branched)
    "experiments/configs/exp_033_conditional_node_improved.yaml",
    "experiments/configs/exp_037_conditional_flow_matching_improved.yaml",
    "experiments/configs/exp_038_conditional_branched_mixture_improved.yaml",
    "experiments/configs/exp_039_conditional_branched_sb_improved.yaml",
]

MODERN_ALL_CONFIGS = TIER1_CONFIGS + TIER2_CONFIGS + TIER3_CONFIGS

PHASE_CONFIG_MAP = {
    "core": CORE_CONFIGS,
    "plan_a": DEFAULT_CONFIGS,
    "all": DEFAULT_CONFIGS,
    "tier1": TIER1_CONFIGS,
    "tier2": TIER2_CONFIGS,
    "tier3": TIER3_CONFIGS,
    "gam": GAM_CONFIGS,
    "modern_all": MODERN_ALL_CONFIGS,
    "paradigms_matrix": PARADIGMS_MATRIX_CONFIGS,
    "all_suites": DEFAULT_CONFIGS + [c for c in MODERN_ALL_CONFIGS if c not in DEFAULT_CONFIGS],
}

def parse_args():
    parser = argparse.ArgumentParser(description="Sequential Batch Experiment Runner")
    parser.add_argument("--configs", nargs="+", default=None, help="List of YAML config paths")
    parser.add_argument(
        "--phase",
        choices=["core", "plan_a", "all", "tier1", "tier2", "tier3", "gam", "modern_all", "paradigms_matrix", "all_suites"],
        default="core",
        help="Execution phase (e.g. tier1, tier2, tier3, gam, modern_all, paradigms_matrix, plan_a)"
    )
    parser.add_argument("--dry_run", action="store_true", help="Print plan and exit without executing")
    parser.add_argument("--log_dir", type=str, default="batch_logs", help="Directory to save batch execution logs")
    return parser.parse_args()

def main():
    args = parse_args()

    if args.configs:
        config_list = args.configs
    else:
        config_list = PHASE_CONFIG_MAP.get(args.phase, DEFAULT_CONFIGS)

    # Validate configs exist
    missing = [c for c in config_list if not os.path.exists(c)]
    if missing:
        print(f"[ERROR] The following config files were not found: {missing}")
        sys.exit(1)

    print("=" * 60)
    print("SEQUENTIAL BATCH EXPERIMENT RUNNER")
    print(f"Total experiments to run: {len(config_list)}")
    for i, c in enumerate(config_list, 1):
        print(f"  [{i}/{len(config_list)}] {c}")
    print("=" * 60)

    if args.dry_run:
        print("[INFO] Dry run complete. All config files verified.")
        return

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    summary_file = log_dir / f"batch_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"

    results = []
    total_start = time.time()

    for idx, cfg_path in enumerate(config_list, 1):
        exp_name = Path(cfg_path).stem
        print(f"\n{'#' * 60}")
        print(f"[START {idx}/{len(config_list)}] Running: {cfg_path}")
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'#' * 60}\n")

        exp_start = time.time()
        cmd = ["pixi", "run", "python", "runners/unified_pipeline_runner.py", "--config", cfg_path]

        log_path = log_dir / f"{exp_name}.log"
        with open(log_path, "w") as log_file:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            # Stream output to console and log file
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_file.write(line)
                log_file.flush()

            process.wait()
            exit_code = process.returncode

        duration = time.time() - exp_start
        status_str = "SUCCESS" if exit_code == 0 else f"FAILED (Exit {exit_code})"
        print(f"\n[DONE {idx}/{len(config_list)}] {exp_name} finished with status: {status_str} (Duration: {duration/60:.1f} min)")

        # Attempt to discover and load metrics.json
        exp_metrics = {}
        try:
            # Check log for output directory or search matching directories
            with open(cfg_path, "r") as cf:
                import yaml
                raw_cfg = yaml.safe_load(cf)
                base_out_dir = raw_cfg.get("output_dir", f"./{exp_name}")
            
            # Find candidate metrics.json files
            candidate_metrics = list(Path(".").glob(f"{Path(base_out_dir).name}*/**/metrics.json"))
            if not candidate_metrics:
                candidate_metrics = list(Path(".").glob(f"**/{exp_name}*/**/metrics.json"))
            
            if candidate_metrics:
                # Pick the most recently modified metrics.json
                latest_metric_file = max(candidate_metrics, key=lambda p: p.stat().st_mtime)
                import json
                with open(latest_metric_file, "r") as mf:
                    exp_metrics = json.load(mf)
                print(f"[INFO] Loaded metrics from: {latest_metric_file}")
        except Exception as me:
            print(f"[DEBUG] Could not load metrics for {exp_name}: {me}")

        result_entry = {
            "index": idx,
            "config": cfg_path,
            "status": status_str,
            "duration_min": f"{duration/60:.1f}",
            "log": str(log_path),
            "emd": f"{exp_metrics.get('emd', float('nan')):.4f}" if "emd" in exp_metrics else "-",
            "smoothness": f"{exp_metrics.get('smoothness', float('nan')):.4f}" if "smoothness" in exp_metrics else "-",
            "continuity": f"{exp_metrics.get('continuity', float('nan')):.4f}" if "continuity" in exp_metrics else "-",
            "local_continuity": f"{exp_metrics.get('local_continuity', float('nan')):.4f}" if "local_continuity" in exp_metrics else "-",
            "pca_pc1": f"{exp_metrics.get('pca_pc1_variance', float('nan')):.4f}" if "pca_pc1_variance" in exp_metrics else "-",
        }
        results.append(result_entry)

        # Append to markdown summary file after each run
        with open(summary_file, "w") as sf:
            sf.write(f"# Batch Experiment Execution Summary\n\n")
            sf.write(f"Started: {datetime.fromtimestamp(total_start).strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            sf.write("| # | Config | Status | Duration (min) | EMD | Smoothness | Continuity | Local Cont. | PC1 Var | Log |\n")
            sf.write("|---|---|---|---|---|---|---|---|---|---|\n")
            for r in results:
                sf.write(f"| {r['index']} | `{r['config']}` | **{r['status']}** | {r['duration_min']} | {r['emd']} | {r['smoothness']} | {r['continuity']} | {r['local_continuity']} | {r['pca_pc1']} | `{r['log']}` |\n")

        # Also write / update benchmark CSV summary
        csv_summary = log_dir / "benchmark_comparison_summary.csv"
        try:
            import pandas as pd
            df_results = pd.DataFrame(results)
            df_results.to_csv(csv_summary, index=False)
        except Exception as ce:
            print(f"[WARNING] Could not save benchmark CSV summary: {ce}")

    total_duration = time.time() - total_start
    print("\n" + "=" * 60)
    print(f"ALL EXPERIMENTS COMPLETE in {total_duration/60:.1f} min")
    print(f"Markdown Summary saved to: {summary_file}")
    print(f"CSV Summary saved to: {log_dir / 'benchmark_comparison_summary.csv'}")
    print("=" * 60)

if __name__ == "__main__":
    main()
