#!/usr/bin/env python3
"""
Dual-GPU Flagship Cond-OT-NODE (exp_033 backbone) & Nature2026 Poly2 Gap Ablation Runner.
Executes matched Cond-OT-NODE real-data ablations, exp_041c Nature2026 poly2 gap baseline,
and unbranched NODE simulation ground-truth benchmarks across GPU 0 and GPU 1 in parallel.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

WORKSPACE_ROOT = Path("/home/yamamoto/workspace/brain/neural_ode_ot")
PYTHON_BIN = WORKSPACE_ROOT / ".pixi" / "envs" / "default" / "bin" / "python"
RUNNER_SCRIPT = WORKSPACE_ROOT / "runners" / "unified_pipeline_runner.py"
LOG_DIR = WORKSPACE_ROOT / "batch_logs"

METRIC_KEYS = [
    "emd",
    "r_binned_median",
    "r2_binned_median",
    "donor_overlap_count",
    "test_gene_w1",
    "test_gene_w1_calibrated",
    "holdout_mean_abs_error",
    "test_rmse",
    "test_cov_corr",
    "test_cov_frobenius_rel",
    "test_swd_top_genes",
    "holdout_coverage_95",
    "mean_ISE",
    "mean_GapISE",
    "compositional_variance_fraction",
    "intrinsic_plasticity_slope_retention",
    "intrinsic_trajectory_concordance",
]

QUEUES = {
    0: [
        ("experiments/configs/exp_041c_gap_12_25y_nature2026_poly2.yaml", []),
        ("experiments/configs/exp_041a_node_gap_12_25y.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_040_node_donor_holdout_20pct.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_042_node_midlife_38_52y_holdout.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_047_node_random_subsample_50pct.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_048_node_late_life_holdout_65y.yaml", ["downstream", "clustering", "grn", "causal"]),
    ],
    1: [
        ("experiments/configs/exp_043_node_celltype_intrinsic_residualized.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_044_node_celltype_conditioned_counterfactual.yaml", ["downstream", "clustering", "grn", "causal"]),
        ("experiments/configs/exp_sim_02_node_central_gap_ground_truth.yaml", ["downstream", "clustering", "grn", "causal", "sindy"]),
        ("experiments/configs/exp_sim_03_node_random_subsample_50pct_ground_truth.yaml", ["downstream", "clustering", "grn", "causal", "sindy"]),
    ],
}


def find_latest_metrics(exp_prefix: str, min_mtime: float) -> tuple[Path | None, Path | None, dict]:
    dirs = sorted(glob.glob(str(WORKSPACE_ROOT / f"{exp_prefix}_*")), reverse=True)
    for d in dirs:
        d_path = Path(d)
        for mf in (d_path / "global" / "metrics.json", d_path / "metrics.json"):
            if mf.exists() and mf.stat().st_mtime >= min_mtime:
                try:
                    with open(mf, "r") as f:
                        return d_path, mf, json.load(f)
                except Exception as exc:
                    print(f"[STATUS: DEGRADED] Failed to read metrics {mf}: {exc}", file=sys.stderr)
    return None, None, {}


def update_state(gpu_id: int, exp_name: str, entry: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    gpu_state_file = LOG_DIR / f"flagship_node_ablations_gpu{gpu_id}.json"
    state = {}
    if gpu_state_file.exists():
        try:
            state = json.loads(gpu_state_file.read_text())
        except Exception as exc:
            print(f"[STATUS: DEGRADED] Failed to parse GPU state {gpu_state_file}: {exc}; resetting state", file=sys.stderr)
            state = {}
    state[exp_name] = entry
    gpu_state_file.write_text(json.dumps(state, indent=2))


def run_queue(gpu_id: int, include_dreamlet: bool = False) -> bool:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    items = list(QUEUES[gpu_id])
    if gpu_id == 1 and include_dreamlet:
        items.append(("experiments/configs/exp_000_nature2026_dreamlet_baseline.yaml", []))

    print(f"[FLAGSHIP-NODE GPU {gpu_id}] Starting {len(items)} configs.", flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = str(WORKSPACE_ROOT)

    all_ok = True
    for idx, (cfg_rel, skip_stages) in enumerate(items, 1):
        cfg_path = WORKSPACE_ROOT / cfg_rel
        exp_name = cfg_path.stem
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = LOG_DIR / f"flagship_node_{exp_name}_gpu{gpu_id}_{ts}.log"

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

        print(
            f"\n{'='*70}\n[FLAGSHIP-NODE GPU {gpu_id}] [{idx}/{len(items)}] {exp_name} ({datetime.now().strftime('%H:%M:%S')})\n{'='*70}",
            flush=True,
        )
        t0 = time.time()
        with open(log_file, "w") as fh:
            rc = subprocess.Popen(
                cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(WORKSPACE_ROOT), env=env
            ).wait()
        elapsed = time.time() - t0

        if rc == 0:
            out_dir, mf, metrics = find_latest_metrics(exp_name, t0 - 10)
            entry = {
                "status": "COMPLETED",
                "gpu": gpu_id,
                "elapsed_sec": round(elapsed, 1),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "output_dir": str(out_dir) if out_dir else None,
                "metrics_path": str(mf) if mf else None,
                "log": str(log_file),
            }
            for k in METRIC_KEYS:
                if k == "emd":
                    entry[k] = metrics.get("mixture_emd", metrics.get("emd"))
                elif k == "r_binned_median":
                    entry[k] = metrics.get("mixture_r_binned_median", metrics.get("r_binned_median"))
                elif k == "r2_binned_median":
                    entry[k] = metrics.get("mixture_r2_binned_median", metrics.get("r2_binned_median"))
                else:
                    entry[k] = metrics.get(k)
            print(
                f"[SUCCESS GPU {gpu_id}] {exp_name} ({elapsed:.1f}s): "
                f"emd={entry['emd']}, w1_cal={entry['test_gene_w1_calibrated']}, "
                f"cov_corr={entry['test_cov_corr']}, ISE={entry['mean_ISE']}, GapISE={entry['mean_GapISE']}",
                flush=True,
            )
        else:
            all_ok = False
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

    return all_ok


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=str, choices=["0", "1", "both"], default="both")
    p.add_argument("--include_dreamlet", action="store_true")
    args = p.parse_args()

    if args.gpu in ("0", "1"):
        ok = run_queue(int(args.gpu), include_dreamlet=args.include_dreamlet)
        sys.exit(0 if ok else 1)

    results: dict[int, bool] = {}

    def _worker(gid: int) -> None:
        results[gid] = run_queue(gid, include_dreamlet=args.include_dreamlet)

    threads = [threading.Thread(target=_worker, args=(g,)) for g in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if not all(results.get(g, False) for g in (0, 1)):
        sys.exit(1)


if __name__ == "__main__":
    main()
