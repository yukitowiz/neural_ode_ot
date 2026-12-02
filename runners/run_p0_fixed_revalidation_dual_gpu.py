#!/usr/bin/env python3
"""
Phase 2 Dual-GPU Revalidation Runner (Post-P0 Bug Fixes).
Re-runs all affected real-data ablations, flagship models (M1 unbranched exp_037 &
M2 branched exp_039/035/036), and scale-aligned + bifurcating simulation benchmarks
across GPU 0 and GPU 1 in parallel with full metric logging.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

WORKSPACE_ROOT = Path("/home/yamamoto/workspace/brain/neural_ode_ot")
PYTHON_BIN = WORKSPACE_ROOT / ".pixi" / "envs" / "default" / "bin" / "python"
RUNNER_SCRIPT = WORKSPACE_ROOT / "runners" / "unified_pipeline_runner.py"
LOG_DIR = WORKSPACE_ROOT / "batch_logs"
P0_STATE_FILE = LOG_DIR / "p0_revalidation_completed.json"

QUEUES = {
    0: [
        ("experiments/configs/exp_048_ablation_late_life_holdout_65y.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_047_ablation_random_subsample_50pct.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_041a_ablation_gap_12_25y_ot_cfm_sb.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_041b_ablation_gap_12_25y_gam_pspline.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_040_ablation_donor_holdout_20pct.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_042_ablation_midlife_38_52y_holdout.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_037_conditional_flow_matching_improved.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_039_conditional_branched_sb_norm_improved.yaml", ["downstream", "clustering", "grn", "causal"]),
    ],
    1: [
        ("experiments/configs/exp_sim_04_bifurcating_ground_truth.yaml", []),
        ("experiments/configs/exp_sim_00_node_unbranched_baseline.yaml", ["downstream", "clustering", "grn", "causal", "sindy"]),
        ("experiments/configs/exp_sim_01_branched_ot_cfm_sb_ground_truth.yaml", ["downstream", "clustering", "grn", "causal", "sindy"]),
        ("experiments/configs/exp_sim_02_gap_robustness_central_gap_ground_truth.yaml", ["downstream", "clustering", "grn", "causal", "sindy"]),
        ("experiments/configs/exp_sim_03_random_subsample_50pct_ground_truth.yaml", ["downstream", "clustering", "grn", "causal", "sindy"]),
        ("experiments/configs/exp_035_branched_mixture_improved.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_036_branched_sb_norm_improved.yaml", ["downstream", "clustering", "grn", "causal"]),
    ],
}


def find_latest_metrics(exp_prefix: str, min_mtime: float) -> tuple[Path | None, dict]:
    dirs = sorted(glob.glob(str(WORKSPACE_ROOT / f"{exp_prefix}_*")), reverse=True)
    for d in dirs:
        for mf in (Path(d) / "global" / "metrics.json", Path(d) / "metrics.json"):
            if mf.exists() and mf.stat().st_mtime >= min_mtime:
                try:
                    with open(mf, "r") as f:
                        return mf, json.load(f)
                except Exception as exc:
                    print(f"[STATUS: DEGRADED] Failed to read metrics {mf}: {exc}", file=sys.stderr)
    return None, {}


def update_state(gpu_id: int, exp_name: str, entry: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    gpu_state_file = LOG_DIR / f"p0_revalidation_gpu{gpu_id}.json"
    state = {}
    if gpu_state_file.exists():
        try:
            state = json.loads(gpu_state_file.read_text())
        except Exception as exc:
            print(f"[STATUS: DEGRADED] Failed to parse GPU state {gpu_state_file}: {exc}; resetting state", file=sys.stderr)
            state = {}
    state[exp_name] = entry
    gpu_state_file.write_text(json.dumps(state, indent=2))


def run_queue(gpu_id: int) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    items = QUEUES[gpu_id]
    print(f"[P0-REVAL GPU {gpu_id}] Starting {len(items)} configs.", flush=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = str(WORKSPACE_ROOT)

    for idx, (cfg_rel, skip_stages) in enumerate(items, 1):
        cfg_path = WORKSPACE_ROOT / cfg_rel
        exp_name = cfg_path.stem
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = LOG_DIR / f"p0_{exp_name}_gpu{gpu_id}_{ts}.log"

        cmd = [
            str(PYTHON_BIN),
            str(RUNNER_SCRIPT),
            "--config",
            str(cfg_path),
            "--device",
            "cuda",
        ]
        if skip_stages:
            cmd.extend(["--skip_stages", *skip_stages])

        print(f"\n{'='*70}\n[P0-REVAL GPU {gpu_id}] [{idx}/{len(items)}] {exp_name} ({datetime.now().strftime('%H:%M:%S')})\n{'='*70}", flush=True)
        t0 = time.time()
        with open(log_file, "w") as fh:
            rc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(WORKSPACE_ROOT), env=env).wait()
        elapsed = time.time() - t0

        if rc == 0:
            mf, metrics = find_latest_metrics(exp_name, t0 - 10)
            entry = {
                "status": "COMPLETED",
                "gpu": gpu_id,
                "elapsed_sec": round(elapsed, 1),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "metrics_path": str(mf) if mf else None,
                "log": str(log_file),
                "emd": metrics.get("mixture_emd", metrics.get("emd")),
                "r_binned_median": metrics.get("mixture_r_binned_median", metrics.get("r_binned_median")),
                "r2_binned_median": metrics.get("mixture_r2_binned_median", metrics.get("r2_binned_median")),
                "branch_age_learned": metrics.get("branch_age_learned"),
                "bifurcation_detected": metrics.get("bifurcation_detected"),
                "branch_age_hit_upper_clamp": metrics.get("branch_age_hit_upper_clamp"),
                "mean_ISE": metrics.get("mean_ISE"),
                "truth_scale_aligned": metrics.get("truth_scale_aligned"),
                "branch_matched_mean_ISE": metrics.get("branch_matched_mean_ISE"),
                "true_branch_age_error": metrics.get("true_branch_age_error"),
                "test_gene_w1": metrics.get("test_gene_w1"),
                "test_gene_w1_calibrated": metrics.get("test_gene_w1_calibrated"),
                "test_cov_corr": metrics.get("test_cov_corr"),
                "donor_overlap_count": metrics.get("donor_overlap_count"),
            }
            print(f"[SUCCESS GPU {gpu_id}] {exp_name} ({elapsed:.1f}s): b_age={entry['branch_age_learned']}, bif={entry['bifurcation_detected']}, ISE={entry['mean_ISE']}, w1_cal={entry['test_gene_w1_calibrated']}, cov_corr={entry['test_cov_corr']}", flush=True)
        else:
            entry = {
                "status": "FAILED",
                "gpu": gpu_id,
                "elapsed_sec": round(elapsed, 1),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "error_code": rc,
                "log": str(log_file),
            }
            print(f"[FAILED GPU {gpu_id}] {exp_name} (rc={rc}, {elapsed:.1f}s). Log: {log_file}", flush=True)
        update_state(gpu_id, exp_name, entry)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, choices=[0, 1], required=True)
    args = p.parse_args()
    run_queue(args.gpu)


if __name__ == "__main__":
    main()
