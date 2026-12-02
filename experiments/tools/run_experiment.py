#!/usr/bin/env python3
"""
Lightweight experiment runner.

Usage examples:
  python experiments/tools/run_experiment.py --config experiments/configs/exp_001_baseline.yaml
  python experiments/tools/run_experiment.py --config experiments/configs/exp_002_sindy_smoothed_diff.yaml --name exp_002_test

What it does:
 - Loads a YAML/JSON config (optional; if omitted, still creates a run directory).
 - Creates a timestamped run directory under `experiments/runs/`.
 - Copies the config into the run dir.
 - Attempts to snapshot the training entry script into the run dir.
 - Attempts to record git HEAD hash and uncommitted files into git_info.json.
 - Launches the training script (entry script) as a subprocess, passing along `--config` and `--out_dir`.
 - Captures stdout/stderr to `run.log` and `run.err.log`.
 - On completion, prints basic info and returns non-zero exit code if subprocess fails.

Notes:
 - This runner intentionally keeps things simple and portable.
 - The training script is expected to accept `--config <path>` and `--out_dir <dir>` CLI args,
   and to write `metrics.json` and other outputs into the provided out_dir.
"""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys

# optional imports
try:
    import yaml
except Exception:  # NO-SILENT-FALLBACK-EXEMPT: deferred optional import (PyYAML); load_config falls back to JSON/raw text
    yaml = None

RUNS_ROOT_DEFAULT = os.path.join("experiments", "runs")
ENTRY_SCRIPT_DEFAULT = "train_timeseries_uncertainty_v11.py"


def now_timestamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def load_config(path):
    if path is None:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext in (".yml", ".yaml") and yaml is not None:
        with open(path, "r") as fh:
            return yaml.safe_load(fh)
    # try json fallback
    with open(path, "r") as fh:
        try:
            return json.load(fh)
        except Exception as exc:
            print(f"[STATUS: DEGRADED] Failed to parse config {path} as JSON ({exc}); returning raw text", file=sys.stderr)
            # as last resort, return raw text
            return fh.read()


def prepare_run_dir(runs_root, name=None, config_path=None):
    ts = now_timestamp()
    base_name = name or "exp"
    run_name = f"{base_name}_{ts}"
    run_dir = os.path.join(runs_root, run_name)
    os.makedirs(run_dir, exist_ok=False)
    # copy config file if provided
    if config_path is not None:
        try:
            shutil.copy(config_path, os.path.join(run_dir, os.path.basename(config_path)))
        except Exception as exc:
            print(f"[STATUS: DEGRADED] Failed to copy config {config_path} ({exc}); writing config_copy.txt", file=sys.stderr)
            # fallback: write raw content into config.txt
            try:
                with open(config_path, "r") as src, open(os.path.join(run_dir, "config_copy.txt"), "w") as dst:
                    dst.write(src.read())
            except Exception as exc2:
                print(f"[STATUS: DEGRADED] Failed to write config_copy.txt from {config_path}: {exc2}", file=sys.stderr)
    return run_dir


def snapshot_entry_script(entry_script, out_dir):
    """Copy the entry script into out_dir for reproducibility."""
    try:
        if os.path.exists(entry_script):
            shutil.copy(entry_script, os.path.join(out_dir, os.path.basename(entry_script)))
            return True
    except Exception as exc:
        print(f"[STATUS: DEGRADED] Failed to snapshot entry script {entry_script}: {exc}", file=sys.stderr)
    return False


def capture_git_info(out_dir):
    info = {}
    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        info["git_head"] = git_rev
        # list of modified/uncommitted files
        diff_files = subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL).decode().splitlines()
        info["git_status_porcelain"] = diff_files
    except Exception as exc:
        print(f"[STATUS: DEGRADED] Git metadata unavailable: {exc}", file=sys.stderr)
        info["git_head"] = None
        info["git_status_porcelain"] = None
    try:
        with open(os.path.join(out_dir, "git_info.json"), "w") as fh:
            json.dump(info, fh, indent=2)
    except Exception as exc:
        print(f"[STATUS: DEGRADED] Failed to write git_info.json: {exc}", file=sys.stderr)
    return info


def run_entry_script(entry_script, config_path, out_dir, extra_args=None, timeout=None):
    """
    Run the entry script as subprocess.
    - entry_script: path to python script
    - config_path: path passed to --config
    - out_dir: path passed to --out_dir
    - extra_args: list of additional strings to append
    - timeout: seconds or None
    Returns: subprocess.CompletedProcess
    """
    cmd = [sys.executable, entry_script]
    if config_path:
        cmd += ["--config", config_path]
    cmd += ["--out_dir", out_dir]
    if extra_args:
        cmd += list(extra_args)

    # prepare log files
    run_log = os.path.join(out_dir, "run.log")
    err_log = os.path.join(out_dir, "run.err.log")
    with open(run_log, "wb") as out_f, open(err_log, "wb") as err_f:
        try:
            proc = subprocess.run(cmd, stdout=out_f, stderr=err_f, timeout=timeout)
            return proc
        except subprocess.TimeoutExpired as te:
            # write timeout message
            msg = f"Process timed out after {timeout} seconds\n"
            print(f"[STATUS: FAILED] {msg.strip()}", file=sys.stderr)
            err_f.write(msg.encode())
            return subprocess.CompletedProcess(cmd, returncode=124)
        except Exception as e:
            print(f"[STATUS: FAILED] Subprocess execution error: {e}", file=sys.stderr)
            err_f.write(str(e).encode())
            return subprocess.CompletedProcess(cmd, returncode=1)


def summarize_metrics(run_dir):
    metrics_path = os.path.join(run_dir, "metrics.json")
    if not os.path.exists(metrics_path):
        print("No metrics.json found in run dir.")
        return None
    try:
        with open(metrics_path, "r") as fh:
            metrics = json.load(fh)
        print("Metrics summary:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        return metrics
    except Exception as e:
        print("Failed to read metrics.json:", e)
        return None


def parse_args():
    p = argparse.ArgumentParser(description="Lightweight experiment runner for neural_ode_ot")
    p.add_argument("--config", type=str, default=None, help="Path to YAML/JSON config file (optional).")
    p.add_argument("--name", type=str, default=None, help="Short name for the experiment (used in run dir).")
    p.add_argument("--runs_root", type=str, default=RUNS_ROOT_DEFAULT, help="Root directory for runs.")
    p.add_argument("--entry", type=str, default=ENTRY_SCRIPT_DEFAULT, help="Entry training script path to execute.")
    p.add_argument("--timeout", type=float, default=None, help="Timeout in seconds for the training process (optional).")
    p.add_argument("--extra_args", type=str, nargs="*", default=None, help="Extra args forwarded to entry script.")
    return p.parse_args()


def main():
    args = parse_args()

    # ensure runs_root exists
    os.makedirs(args.runs_root, exist_ok=True)

    # prepare run dir and copy config
    try:
        run_dir = prepare_run_dir(args.runs_root, name=args.name, config_path=args.config)
    except FileExistsError:
        print("Run dir already exists (unexpected). Aborting.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print("Failed to prepare run dir:", e, file=sys.stderr)
        sys.exit(1)

    # snapshot entry script
    snapshot_entry_script(args.entry, run_dir)

    # capture git info
    capture_git_info(run_dir)

    # launch the training entry
    print(f"Launching entry script: {args.entry}")
    print(f"Config: {args.config}")
    print(f"Outputs will be written to: {run_dir}")

    proc = run_entry_script(args.entry, args.config, run_dir, extra_args=args.extra_args, timeout=args.timeout)

    if proc.returncode == 0:
        print("Entry script finished successfully.")
        summarize_metrics(run_dir)
    else:
        print(f"Entry script failed or exited with code {proc.returncode}.", file=sys.stderr)
        err_log = os.path.join(run_dir, "run.err.log")
        print(f"See error log: {err_log}", file=sys.stderr)
        # try to print a short tail of the error log for convenience
        try:
            with open(err_log, "r", errors="ignore") as fh:
                lines = fh.readlines()
                tail = lines[-30:] if len(lines) > 30 else lines
                print("\n==== tail of run.err.log ====")
                for L in tail:
                    print(L.rstrip())
                print("==== end log tail ====\n")
        except Exception as exc:
            print(f"[STATUS: DEGRADED] Failed to read {err_log}: {exc}", file=sys.stderr)
        sys.exit(proc.returncode or 1)


if __name__ == "__main__":
    main()
