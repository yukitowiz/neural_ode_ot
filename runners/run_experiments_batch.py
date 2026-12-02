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

        # Attempt to discover and load metrics (Global vs Regional separation)
        global_metrics = {}
        ocx_metrics = {}
        regional_metrics_list = []
        try:
            # Check log for output directory or search matching directories
            with open(cfg_path, "r") as cf:
                import yaml
                raw_cfg = yaml.safe_load(cf)
                base_out_dir = raw_cfg.get("output_dir", f"./{exp_name}")
            
            # Find matching experiment directories
            target_stem = Path(base_out_dir).name
            candidate_dirs = list(Path(".").glob(f"{target_stem}*"))
            if not candidate_dirs:
                candidate_dirs = list(Path(".").glob(f"**/{exp_name}*"))
            candidate_dirs = [d for d in candidate_dirs if d.is_dir()]

            if candidate_dirs:
                # Pick the most recently modified directory for this experiment
                latest_exp_dir = max(candidate_dirs, key=lambda p: p.stat().st_mtime)
                import json

                # 1. Look for global metrics first, with fallback to root metrics.json
                global_metrics_file = latest_exp_dir / "global" / "metrics.json"
                if not global_metrics_file.exists():
                    global_metrics_file = latest_exp_dir / "metrics.json"
                
                if global_metrics_file.exists():
                    with open(global_metrics_file, "r") as gf:
                        global_metrics = json.load(gf)
                    print(f"[INFO] Loaded global metrics from: {global_metrics_file}")
                
                # 2. Look for regional metrics across all 8 evaluated regions
                eval_regions = ["amy", "cb", "cbc", "dfc", "hip", "mfc", "ocx", "str"]
                reg_metrics_dict = {}
                for r in eval_regions:
                    rf = latest_exp_dir / r / "metrics.json"
                    if rf.exists():
                        try:
                            with open(rf, "r") as rfp:
                                rm = json.load(rfp)
                            reg_metrics_dict[r] = rm
                            if "emd" in rm:
                                regional_metrics_list.append(rm)
                        except Exception as exc:
                            print(f"[STATUS: DEGRADED] Failed to load regional metrics from {rf}: {exc}", file=sys.stderr)
                if "ocx" in reg_metrics_dict:
                    ocx_metrics = reg_metrics_dict["ocx"]
                    print(f"[INFO] Loaded OCX regional metrics from: {latest_exp_dir / 'ocx' / 'metrics.json'}")
        except Exception as me:
            print(f"[DEBUG] Could not load metrics for {exp_name}: {me}")

        reg_emds = [m["emd"] for m in regional_metrics_list if "emd" in m]
        reg_mean_emd_val = sum(reg_emds) / len(reg_emds) if reg_emds else float("nan")

        result_entry = {
            "index": idx,
            "config": cfg_path,
            "status": status_str,
            "duration_min": f"{duration/60:.1f}",
            "global_emd": f"{global_metrics.get('emd', float('nan')):.4f}" if "emd" in global_metrics else "-",
            "global_smoothness": f"{global_metrics.get('smoothness', float('nan')):.4f}" if "smoothness" in global_metrics else "-",
            "reg_mean_emd": f"{reg_mean_emd_val:.4f}" if reg_emds else "-",
            "ocx_emd": f"{ocx_metrics.get('emd', float('nan')):.4f}" if "emd" in ocx_metrics else "-",
            "ocx_smoothness": f"{ocx_metrics.get('smoothness', float('nan')):.4f}" if "smoothness" in ocx_metrics else "-",
        }
        # Add all 8 brain regions
        for r in eval_regions:
            rm = reg_metrics_dict.get(r, {})
            result_entry[f"{r}_emd"] = f"{rm.get('emd', float('nan')):.4f}" if "emd" in rm else "-"
            result_entry[f"{r}_smooth"] = f"{rm.get('smoothness', float('nan')):.4f}" if "smoothness" in rm else "-"

        result_entry["continuity"] = f"{global_metrics.get('continuity', float('nan')):.4f}" if "continuity" in global_metrics else "-"
        result_entry["log"] = str(log_path)
        results.append(result_entry)

        # Also compute reg_mean_smooth if available
        reg_sms = [m["smoothness"] for m in regional_metrics_list if "smoothness" in m]
        reg_mean_sm_val = sum(reg_sms) / len(reg_sms) if reg_sms else float("nan")
        result_entry["reg_mean_smoothness"] = f"{reg_mean_sm_val:.4f}" if reg_sms else "-"

        # Append to markdown summary file after each run
        with open(summary_file, "w") as sf:
            sf.write(f"# Batch Experiment Execution Summary\n\n")
            sf.write(f"Started: {datetime.fromtimestamp(total_start).strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            sf.write(f"### 1. Global & Regional Mean Overview\n\n")
            sf.write("| # | Config | Status | Dur (min) | Global EMD | Global Smooth | Reg Mean EMD | Reg Mean Smooth | Log |\n")
            sf.write("|---|---|---|---|---|---|---|---|---|\n")
            for r in results:
                sf.write(f"| {r['index']} | `{r['config']}` | **{r['status']}** | {r['duration_min']} | {r['global_emd']} | {r['global_smoothness']} | {r['reg_mean_emd']} | {r['reg_mean_smoothness']} | `{r['log']}` |\n")

            sf.write(f"\n### 2. Spatial Breakdown across All 8 Brain Regions (EMD ↓)\n\n")
            sf.write("| # | Config | DFC | MFC | OCX | STR | HIP | AMY | CBC | CB | Reg Mean |\n")
            sf.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
            for r in results:
                sf.write(f"| {r['index']} | `{r['config']}` | {r.get('dfc_emd', '-')} | {r.get('mfc_emd', '-')} | {r.get('ocx_emd', '-')} | {r.get('str_emd', '-')} | {r.get('hip_emd', '-')} | {r.get('amy_emd', '-')} | {r.get('cbc_emd', '-')} | {r.get('cb_emd', '-')} | {r.get('reg_mean_emd', '-')} |\n")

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
