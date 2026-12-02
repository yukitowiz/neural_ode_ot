#!/usr/bin/env python3
"""
Remaining Benchmarks and Ablation Suite Runner.
Manages GPU 0 and GPU 1 worker queues with progress logging and metrics extraction.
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
STATE_FILE = LOG_DIR / "experiments_completed.json"
SUMMARY_MD = LOG_DIR / "live_benchmark_summary.md"

GPU_CONFIGS = {
    0: [
        "experiments/configs/exp_038_conditional_branched_mixture_improved.yaml",
        "experiments/configs/exp_034_flow_matching_logage_improved.yaml",
        "experiments/configs/exp_suite5_ae_vae_improved.yaml",
        "experiments/configs/exp_029_node_sde_improved.yaml",
        "experiments/configs/exp_040_ablation_donor_holdout_20pct.yaml",
        "experiments/configs/exp_042_ablation_midlife_38_52y_holdout.yaml",
        "experiments/configs/exp_044_ablation_celltype_conditioned_counterfactual.yaml",
    ],
    1: [
        "experiments/configs/exp_039_conditional_branched_sb_norm_improved.yaml",
        "experiments/configs/exp_036_branched_sb_logage_improved.yaml",
        "experiments/configs/exp_000_gam_pspline_improved.yaml",
        "experiments/configs/exp_041a_ablation_gap_12_25y_ot_cfm_sb.yaml",
        "experiments/configs/exp_041b_ablation_gap_12_25y_gam_pspline.yaml",
        "experiments/configs/exp_043_ablation_celltype_intrinsic_residualized.yaml",
        "experiments/configs/exp_045_ablation_phoenix_prior_masked.yaml",
        "experiments/configs/exp_046_ablation_regulatory_audit_and_perturbation.yaml",
    ],
}


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception as exc:
            print(f"[STATUS: DEGRADED] Failed to load state file {STATE_FILE}: {exc}", file=sys.stderr)
            return {}
    return {}


def save_state(state: dict):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def update_summary_md(state: dict):
    lines = [
        "# Live Benchmark & Ablation Execution Summary",
        f"**Last Updated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "| Experiment | Status | EMD (Mixture/Global) | $r_{\\text{bin}}$ (Median) | $R^2_{\\text{bin}}$ (Median) | Learned Branch Age | Branch Divergence | Notes |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for exp_name, data in sorted(state.items()):
        status = data.get("status", "UNKNOWN")
        emd = data.get("emd", "N/A")
        r_bin = data.get("r_binned_median", "N/A")
        r2_bin = data.get("r2_binned_median", "N/A")
        b_age = data.get("branch_age_learned", "N/A")
        b_div = data.get("branch_divergence_mean", "N/A")
        notes = data.get("notes", "")
        if isinstance(emd, float):
            emd = f"{emd:.4f}"
        if isinstance(r_bin, float):
            r_bin = f"{r_bin:.4f}"
        if isinstance(r2_bin, float):
            r2_bin = f"{r2_bin:.4f}"
        if isinstance(b_age, float):
            b_age = f"{b_age:.2f} y"
        if isinstance(b_div, float):
            b_div = f"{b_div:.2f}"
        lines.append(
            f"| **{exp_name}** | {status} | {emd} | {r_bin} | {r2_bin} | {b_age} | {b_div} | {notes} |"
        )
    lines.append("")
    with open(SUMMARY_MD, "w") as f:
        f.write("\n".join(lines))


def find_latest_metrics(exp_prefix: str, min_mtime: float) -> tuple[Path | None, dict]:
    dirs = sorted(glob.glob(str(WORKSPACE_ROOT / f"{exp_prefix}_*")), reverse=True)
    for d in dirs:
        mf = Path(d) / "global" / "metrics.json"
        if not mf.exists():
            mf = Path(d) / "metrics.json"
        if mf.exists():
            if mf.stat().st_mtime >= min_mtime:
                try:
                    with open(mf, "r") as f:
                        return mf, json.load(f)
                except Exception as exc:
                    print(f"[STATUS: DEGRADED] Failed to read metrics {mf}: {exc}", file=sys.stderr)
    return None, {}


def run_worker(gpu_id: int):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    configs = GPU_CONFIGS.get(gpu_id, [])
    print(f"[WORKER GPU {gpu_id}] Starting queue with {len(configs)} configs.")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = str(WORKSPACE_ROOT)

    for idx, cfg_rel in enumerate(configs, 1):
        cfg_path = WORKSPACE_ROOT / cfg_rel
        exp_name = cfg_path.stem
        state = load_state()
        if state.get(exp_name, {}).get("status") == "COMPLETED":
            print(f"[WORKER GPU {gpu_id}] [{idx}/{len(configs)}] Skipping {exp_name} (already COMPLETED).")
            continue

        print(f"\n{'='*70}")
        print(f"[WORKER GPU {gpu_id}] [{idx}/{len(configs)}] Launching {exp_name}")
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
        print(f"[WORKER GPU {gpu_id}] {exp_name} finished in {elapsed:.1f}s with code {returncode}.")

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
                "all_metrics": metrics,
            }
            state[exp_name] = exp_data
            print(f"[SUCCESS] {exp_name}: EMD={exp_data['emd']}, r2={exp_data['r2_binned_median']}, b_age={exp_data['branch_age_learned']}")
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, choices=[0, 1], required=True, help="GPU worker ID (0 or 1)")
    args = parser.parse_args()
    run_worker(args.gpu)


if __name__ == "__main__":
    main()
