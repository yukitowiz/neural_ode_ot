import json
import os
import shutil
import subprocess
import sys

import numpy as np


def log(msg):
    print(msg)


def run_safe_step(error_prefix, func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except Exception as e:
        print(f"{error_prefix} ({func.__name__}): {e}", file=sys.stderr)
    return None


def filter_low_variance_genes(X_scaled, variance_percentile=30, min_var_threshold=None):
    variances = np.var(X_scaled, axis=0)
    if min_var_threshold is not None:
        gene_mask = variances >= min_var_threshold
    else:
        threshold = np.percentile(variances, variance_percentile)
        gene_mask = variances >= threshold
    n_removed = (~gene_mask).sum()
    n_kept = gene_mask.sum()
    print(f"Gene filtering: Removed {n_removed} low-variance genes, kept {n_kept}")
    return gene_mask, variances


def evaluate_forward_stability(model_sindy, module_traj_std, t_eval, max_steps=100, blowup_threshold=1e3):
    """
    Simulate a fitted SINDy model forward and report whether trajectories stay bounded.

    Returns a dict with:
    - forward_simulation_bounded (bool)
    - forward_simulation_max_abs (float|None)
    - forward_simulation_reason (str)
    """
    result = {
        "forward_simulation_bounded": False,
        "forward_simulation_max_abs": None,
        "forward_simulation_reason": "",
    }
    try:
        t_eval = np.asarray(t_eval, dtype=float)
        if t_eval.size < 2:
            result["forward_simulation_reason"] = "insufficient_time_grid"
            return result
        t_dense = np.linspace(float(t_eval.min()), float(t_eval.max()), num=int(max_steps))
        x0 = np.asarray(module_traj_std[0], dtype=float)
        pred = np.asarray(model_sindy.simulate(x0, t_dense))
        max_abs = float(np.max(np.abs(pred)))
        result["forward_simulation_max_abs"] = max_abs
        result["forward_simulation_bounded"] = bool(np.isfinite(max_abs) and max_abs < blowup_threshold)
        if not np.all(np.isfinite(pred)):
            result["forward_simulation_bounded"] = False
            result["forward_simulation_reason"] = "non_finite_values"
        elif max_abs >= blowup_threshold:
            result["forward_simulation_reason"] = "blowup_threshold_exceeded"
        else:
            result["forward_simulation_reason"] = "stable"
    except Exception as e:
        result["forward_simulation_bounded"] = False
        result["forward_simulation_reason"] = str(e)
    return result


def save_text(out_dir, fname, text):
    try:
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as fh:
            fh.write(text)
    except Exception:
        print(f"Failed to write {fname}", file=sys.stderr)


def write_metrics(out_dir, metrics):
    try:
        with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
    except Exception as e:
        print(f"Failed to write metrics.json: {e}", file=sys.stderr)


def snapshot_code_and_git(out_dir, entry_script_path):
    info = {}
    try:
        os.makedirs(out_dir, exist_ok=True)
        shutil.copy(entry_script_path, os.path.join(out_dir, os.path.basename(entry_script_path)))
    except Exception:
        pass
    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
        git_diff = subprocess.check_output(["git", "diff", "--name-only"]).decode().splitlines()
        info["git_hash"] = git_hash
        info["git_uncommitted_files"] = git_diff
    except Exception:
        info["git_hash"] = None
        info["git_uncommitted_files"] = None
    try:
        with open(os.path.join(out_dir, "git_info.json"), "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=2)
    except Exception:
        pass
    return info
