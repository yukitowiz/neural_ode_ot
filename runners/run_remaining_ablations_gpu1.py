#!/usr/bin/env python3
"""
Runs remaining ablations (exp_040, exp_042, exp_044) on GPU 1.
"""

import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from runners.run_remaining_benchmarks_and_ablations import (
    LOG_DIR,
    PYTHON_BIN,
    RUNNER_SCRIPT,
    WORKSPACE_ROOT,
    find_latest_metrics,
    load_state,
    save_state,
    update_summary_md,
)

ABLATION_CONFIGS = [
    "experiments/configs/exp_040_ablation_donor_holdout_20pct.yaml",
    "experiments/configs/exp_042_ablation_midlife_38_52y_holdout.yaml",
    "experiments/configs/exp_044_ablation_celltype_conditioned_counterfactual.yaml",
]


def main():
    gpu_id = 1
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = str(WORKSPACE_ROOT)

    for idx, cfg_rel in enumerate(ABLATION_CONFIGS, 1):
        cfg_path = WORKSPACE_ROOT / cfg_rel
        exp_name = cfg_path.stem
        state = load_state()
        if state.get(exp_name, {}).get("status") == "COMPLETED":
            print(f"[WORKER GPU 1 ABLATION] [{idx}/{len(ABLATION_CONFIGS)}] Skipping {exp_name} (already COMPLETED).")
            continue

        print(f"\n{'='*70}")
        print(f"[WORKER GPU 1 ABLATION] [{idx}/{len(ABLATION_CONFIGS)}] Launching {exp_name}")
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*70}\n")

        log_file = LOG_DIR / f"{exp_name}_gpu{gpu_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        start_time = time.time()

        cmd = [
            str(PYTHON_BIN),
            str(RUNNER_SCRIPT),
            "--config",
            str(cfg_path),
            "--device",
            "cuda",
        ]

        with open(log_file, "w") as log_fh:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                cwd=str(WORKSPACE_ROOT),
                env=env,
            )
            returncode = proc.wait()

        elapsed = time.time() - start_time
        print(f"[WORKER GPU 1 ABLATION] {exp_name} finished in {elapsed:.1f}s with code {returncode}.")

        state = load_state()
        if returncode == 0:
            mf_path, metrics = find_latest_metrics(exp_name, start_time - 10)
            exp_data = {
                "status": "COMPLETED",
                "gpu": gpu_id,
                "elapsed_sec": round(elapsed, 1),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "log": str(log_file),
                "metrics_path": str(mf_path) if mf_path else None,
                "emd": metrics.get("mixture_emd", metrics.get("emd", None)),
                "r_binned_median": metrics.get("mixture_r_binned_median", metrics.get("r_binned_median", None)),
                "r2_binned_median": metrics.get("mixture_r2_binned_median", metrics.get("r2_binned_median", None)),
                "branch_age_learned": metrics.get("branch_age_learned", None),
                "branch_divergence_mean": metrics.get("branch_divergence_mean", None),
                "post_branch_gene_w1": metrics.get("post_branch_gene_w1", None),
                "test_gene_w1": metrics.get("test_gene_w1", None),
                "all_metrics": metrics,
            }
            state[exp_name] = exp_data
            print(f"[SUCCESS] {exp_name}: EMD={exp_data['emd']}, r2={exp_data['r2_binned_median']}")
        else:
            state[exp_name] = {
                "status": "FAILED",
                "gpu": gpu_id,
                "elapsed_sec": round(elapsed, 1),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "log": str(log_file),
                "error_code": returncode,
            }
            print(f"[FAILED] {exp_name} exited with code {returncode}. Check {log_file}")

        save_state(state)
        update_summary_md(state)


if __name__ == "__main__":
    main()
