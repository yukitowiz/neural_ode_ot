#!/usr/bin/env python3
"""
Robustness and Simulation Ground Truth Suite Runner.
Executes real-data ablations (exp_047, exp_048) and synthetic ground-truth benchmarks
(exp_sim_01, exp_sim_02, exp_sim_03) sequentially on GPU 1.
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

SUITE_CONFIGS = [
    "experiments/configs/exp_047_ablation_random_subsample_50pct.yaml",
    "experiments/configs/exp_048_ablation_late_life_holdout_65y.yaml",
    "experiments/configs/exp_sim_01_branched_ot_cfm_sb_ground_truth.yaml",
    "experiments/configs/exp_sim_02_gap_robustness_central_gap_ground_truth.yaml",
    "experiments/configs/exp_sim_03_random_subsample_50pct_ground_truth.yaml",
]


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
        "### Real-Data Benchmarks & Ablations",
        "| Experiment | Status | EMD (Mixture/Global) | $r_{\\text{bin}}$ (Median) | $R^2_{\\text{bin}}$ (Median) | Learned Branch Age | Branch Divergence | Notes |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    sim_lines = [
        "",
        "### Simulation Ground Truth Benchmarks",
        "| Experiment | Status | Mean ISE | Median ISE | Mean GapISE | Peak Age Error | Error-Uncertainty Corr | Notes |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    has_sim = False
    for exp_name, data in sorted(state.items()):
        status = data.get("status", "UNKNOWN")
        notes = data.get("notes", "")

        if "exp_sim" in exp_name or "simulation" in exp_name:
            has_sim = True
            mean_ise = data.get("mean_ISE", "N/A")
            med_ise = data.get("median_ISE", "N/A")
            mean_gap_ise = data.get("mean_GapISE", "N/A")
            peak_err = data.get("mean_peak_age_error", "N/A")
            corr = data.get("mean_error_uncertainty_corr", "N/A")

            if isinstance(mean_ise, float):
                mean_ise = f"{mean_ise:.4f}"
            if isinstance(med_ise, float):
                med_ise = f"{med_ise:.4f}"
            if isinstance(mean_gap_ise, float):
                mean_gap_ise = f"{mean_gap_ise:.4f}" if not str(mean_gap_ise) == "nan" else "N/A"
            if isinstance(peak_err, float):
                peak_err = f"{peak_err:.4f}"
            if isinstance(corr, float):
                corr = f"{corr:.4f}"

            sim_lines.append(
                f"| **{exp_name}** | {status} | {mean_ise} | {med_ise} | {mean_gap_ise} | {peak_err} | {corr} | {notes} |"
            )
        else:
            emd = data.get("emd", "N/A")
            r_bin = data.get("r_binned_median", "N/A")
            r2_bin = data.get("r2_binned_median", "N/A")
            b_age = data.get("branch_age_learned", "N/A")
            b_div = data.get("branch_divergence_mean", "N/A")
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

    if has_sim:
        lines.extend(sim_lines)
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


def run_suite(gpu_id: int = 1):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[WORKER GPU {gpu_id}] Starting Robustness & Simulation Suite with {len(SUITE_CONFIGS)} configs.")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = str(WORKSPACE_ROOT)

    for idx, cfg_rel in enumerate(SUITE_CONFIGS, 1):
        cfg_path = WORKSPACE_ROOT / cfg_rel
        exp_name = cfg_path.stem
        state = load_state()
        if state.get(exp_name, {}).get("status") == "COMPLETED":
            print(f"[WORKER GPU {gpu_id}] [{idx}/{len(SUITE_CONFIGS)}] Skipping {exp_name} (already COMPLETED).")
            continue

        print(f"\n{'='*70}")
        print(f"[WORKER GPU {gpu_id}] [{idx}/{len(SUITE_CONFIGS)}] Launching {exp_name}")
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
                # Ground truth simulation metrics
                "mean_ISE": metrics.get("mean_ISE", None),
                "median_ISE": metrics.get("median_ISE", None),
                "mean_GapISE": metrics.get("mean_GapISE", None),
                "median_GapISE": metrics.get("median_GapISE", None),
                "mean_DISE": metrics.get("mean_DISE", None),
                "mean_peak_age_error": metrics.get("mean_peak_age_error", None),
                "mean_error_uncertainty_corr": metrics.get("mean_error_uncertainty_corr", None),
                "all_metrics": metrics,
            }
            state[exp_name] = exp_data
            if "exp_sim" in exp_name:
                print(f"[SUCCESS] {exp_name}: Mean ISE={exp_data['mean_ISE']}, PeakAgeErr={exp_data['mean_peak_age_error']}, GapISE={exp_data['mean_GapISE']}")
            else:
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
    parser.add_argument("--gpu", type=int, default=1, help="GPU worker ID (default: 1)")
    args = parser.parse_args()
    run_suite(args.gpu)


if __name__ == "__main__":
    main()
