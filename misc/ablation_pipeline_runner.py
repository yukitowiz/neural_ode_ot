#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
neural_ode_ot/ablation_pipeline_runner.py

A lightweight ablation runner that uses variables and utilities from
`train_timeseries_uncertainty_merged.py` when available.

Usage:
    python ablation_pipeline_runner.py            # run default ablation configs
    python ablation_pipeline_runner.py --outdir my_ablation_results
    python ablation_pipeline_runner.py --list     # show planned configs without running

Notes:
- This script expects that `train_timeseries_uncertainty_merged.py` has been executed
  or is importable from the same package and defines relevant variables such as:
    - selected_traj (numpy array [T, genes])
    - tvals (1D numpy array of timepoints)
    - adata_train (AnnData)
    - validate_sindy_by_integration(...) function (optional but recommended)
    - save_sindy_model / load_sindy_model (optional)
  If these are not present, the script will abort with guidance.
- The pipeline implemented here only re-fits SINDy on `selected_traj` with
  configurable settings (diff method, threshold, scaling, degree) and then
  runs an integration-based validation to compute a simulated-trajectory R^2.
- Results are saved per-run under the outdir and a summary JSON is produced.
"""

from __future__ import annotations

import os
import sys
import json
import time
import argparse
from datetime import datetime
from typing import Any, Dict, List

import numpy as np

# Try to import the merged script module
try:
    import train_timeseries_uncertainty_merged as merged
except Exception as e:
    print("ERROR: Failed to import `train_timeseries_uncertainty_merged` module.")
    print("Please ensure the merged script is on PYTHONPATH and can be imported.")
    print("Import error:", e)
    sys.exit(1)

# Check required items in merged module
MISSING = []
if not hasattr(merged, "selected_traj"):
    MISSING.append("selected_traj")
if not hasattr(merged, "tvals"):
    MISSING.append("tvals")
if not hasattr(merged, "adata_train"):
    MISSING.append("adata_train")
if MISSING:
    print("ERROR: The merged module is missing required variables:", MISSING)
    print("Please run the merged pipeline (train_timeseries_uncertainty_merged.py) first,")
    print("so that `selected_traj`, `tvals`, and `adata_train` are available in the module scope.")
    sys.exit(1)

# Acquire references
selected_traj = getattr(merged, "selected_traj")
tvals = getattr(merged, "tvals")
adata_train = getattr(merged, "adata_train")
selected_gene_count = getattr(merged, "selected_gene_count", selected_traj.shape[1])

# Prefers validate_sindy_by_integration from merged if available
if hasattr(merged, "validate_sindy_by_integration"):
    validate_fn = getattr(merged, "validate_sindy_by_integration")
else:
    # Provide a fallback validation integration function (simple)
    def validate_fn(model_sindy, X0, t_vals, true_traj, out_dir: str, name: str = "sindy_validation"):
        """
        Fallback integration: integrate using scipy. This simple fallback assumes model_sindy.predict exists.
        Saves plots and metrics similar to merged.validate_sindy_by_integration.
        """
        try:
            from scipy.integrate import odeint as sp_odeint
            import matplotlib.pyplot as plt
        except Exception as e:
            return {"error": f"Fallback validate requires scipy/matplotlib: {e}"}

        X0 = np.array(X0).ravel()
        t_vals = np.array(t_vals)
        true_traj = np.array(true_traj)

        def f(x, t):
            x_row = x.reshape(1, -1)
            dx = model_sindy.predict(x_row)
            return dx.ravel()

        try:
            sim = sp_odeint(f, X0, t_vals)
        except Exception as e:
            return {"error": f"integration failed: {e}"}

        mse = float(np.mean((sim - true_traj) ** 2))
        ss_res = float(np.sum((true_traj - sim) ** 2))
        ss_tot = float(np.sum((true_traj - np.mean(true_traj, axis=0)) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot

        os.makedirs(out_dir, exist_ok=True)
        nvars = true_traj.shape[1]
        for i in range(nvars):
            try:
                plt.figure(figsize=(6, 3))
                plt.plot(t_vals, true_traj[:, i], label="true", linewidth=2)
                plt.plot(t_vals, sim[:, i], label="sindy_sim", linestyle="--", linewidth=1)
                plt.title(f"{name}_var{i}")
                plt.legend()
                p = os.path.join(out_dir, f"{name}_var{i}.png")
                plt.savefig(p, dpi=150, bbox_inches='tight')
                plt.close()
            except Exception:
                pass

        metrics = {"mse": mse, "r2": r2}
        with open(os.path.join(out_dir, f"{name}_metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
        return {"mse": mse, "r2": r2, "simulated": sim}

# Try to import pysindy
try:
    import pysindy as ps
except Exception as e:
    print("ERROR: pysindy is required for this ablation runner. Install pysindy and retry.")
    print("Import error:", e)
    sys.exit(1)

# Utilities
def save_json(obj: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)

def timestamp_str() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

# Pipeline function: fits SINDy with given config and validates integration
def pipeline_fn(config: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    """
    Minimal pipeline that:
      - fits a pysindy model on selected_traj with given config
      - attempts to compute SINDy score on the fit data
      - runs integration validation and records mse/r2
    Expected config keys:
      - name: str
      - diff: one of {"smoothed", "finite"}
      - threshold: float
      - scale: bool
      - degree: int
    """
    os.makedirs(out_dir, exist_ok=True)
    result: Dict[str, Any] = {"config": config}
    try:
        diff = config.get("diff", "smoothed")
        threshold = float(config.get("threshold", 1e-4))
        scale_flag = bool(config.get("scale", False))
        degree = int(config.get("degree", 1))
        alpha = float(config.get("alpha", 0.05))
        name = config.get("name", f"run_{timestamp_str()}")

        # choose differentiation method
        if diff == "smoothed":
            diff_method = ps.SmoothedFiniteDifference()
        else:
            diff_method = ps.FiniteDifference()

        optimizer = ps.STLSQ(threshold=threshold, alpha=alpha)
        poly_lib = ps.PolynomialLibrary(degree=degree, include_interaction=False)
        model = ps.SINDy(optimizer=optimizer, feature_library=poly_lib, differentiation_method=diff_method)

        X_input = np.array(selected_traj)
        if scale_flag:
            # standardize per-feature (column-wise)
            mean = X_input.mean(axis=0)
            std = X_input.std(axis=0) + 1e-12
            X_input = (X_input - mean) / std
            result["scale_mean"] = mean.tolist()
            result["scale_std"] = std.tolist()

        # fit
        model.fit(X_input, t=tvals)
        # compute SINDy "score" on the training input if possible
        try:
            r2_sindy = float(model.score(X_input, t=tvals))
        except Exception:
            r2_sindy = None

        result["sindy_r2_train"] = r2_sindy

        # coefficients summary
        try:
            coefs = np.array(model.coefficients())
            result["coef_max_abs"] = float(np.abs(coefs).max())
            result["coef_nonzero_count"] = int(np.sum(~np.isclose(coefs, 0.0, atol=1e-9)))
        except Exception:
            coefs = None

        # save the model if merged.save_sindy_model exists, otherwise attempt local pickle
        model_save_path = os.path.join(out_dir, f"{name}_sindy_model.pkl")
        saved = False
        if hasattr(merged, "save_sindy_model"):
            try:
                merged.save_sindy_model(model, model_save_path)
                saved = True
            except Exception:
                saved = False
        if not saved:
            import pickle
            try:
                with open(model_save_path, "wb") as fh:
                    pickle.dump(model, fh)
                saved = True
            except Exception:
                saved = False
        result["model_saved"] = saved
        result["model_path"] = model_save_path if saved else None

        # integration validation
        X0 = selected_traj[0:1, :]
        val = validate_fn(model, X0, tvals, selected_traj, out_dir=out_dir, name=name)
        if isinstance(val, dict):
            # merge validation metrics
            for k, v in val.items():
                # skip large simulated arrays in the top-level metadata; store simulated path separately if present
                if k == "simulated":
                    try:
                        sim_path = os.path.join(out_dir, f"{name}_simulated.npy")
                        np.save(sim_path, np.array(v))
                        result["simulated_path"] = sim_path
                    except Exception:
                        pass
                else:
                    result[f"validate_{k}"] = v
        else:
            result["validate_result"] = str(val)

        # save run metadata
        save_json(result, os.path.join(out_dir, f"{name}_metrics.json"))
        return result

    except Exception as e:
        return {"config": config, "error": str(e)}

# Default ablation configs (small set to start with)
def build_default_configs() -> List[Dict[str, Any]]:
    cfgs: List[Dict[str, Any]] = []
    thresholds = [1e-2, 1e-3, 1e-4]
    diffs = ["smoothed", "finite"]
    scales = [True, False]
    degrees = [1, 2]

    # we construct a reasonable small cross of params (not full Cartesian to save time)
    for thr in thresholds:
        for diff in diffs:
            for scale in scales:
                cfgs.append({
                    "name": f"deg1_{diff}_t{thr}_s{int(scale)}",
                    "diff": diff,
                    "threshold": thr,
                    "scale": scale,
                    "degree": 1
                })
    # add few degree=2 configs
    for thr in [1e-3, 1e-4]:
        cfgs.append({
            "name": f"deg2_smoothed_t{thr}_s0",
            "diff": "smoothed",
            "threshold": thr,
            "scale": False,
            "degree": 2
        })
    # variance filter ablations (these control whether user will manually exclude low-variance genes)
    # Note: this pipeline does not automatically drop genes; include these as metadata for user to try manual filtering.
    return cfgs

def run_ablation(out_base: str, configs: List[Dict[str, Any]], parallel: bool = False) -> List[Dict[str, Any]]:
    """
    Run the ablation experiments sequentially (parallel disabled by default).
    Each run gets its own subdirectory under out_base.
    """
    os.makedirs(out_base, exist_ok=True)
    results = []
    for i, cfg in enumerate(configs):
        run_name = cfg.get("name", f"run_{i}")
        out_dir = os.path.join(out_base, run_name)
        print(f"[{i+1}/{len(configs)}] Running config: {run_name} -> {out_dir}")
        res = pipeline_fn(cfg, out_dir)
        results.append({"config": cfg, "result": res, "out_dir": out_dir})
    # save summary
    summary_path = os.path.join(out_base, "summary_ablation.json")
    save_json(results, summary_path)
    print(f"Ablation completed. Summary saved to {summary_path}")
    return results

def main():
    parser = argparse.ArgumentParser(description="Ablation pipeline runner for SINDy configs (uses merged script variables).")
    parser.add_argument("--outdir", type=str, default=f"results_ablation_{timestamp_str()}", help="Base output directory for ablation runs")
    parser.add_argument("--list", action="store_true", help="Only list planned configs and exit")
    parser.add_argument("--runs", type=int, default=0, help="Limit number of configs to run (0 = all)")
    parser.add_argument("--config-json", type=str, default=None, help="Path to JSON file with a list of configs to run (overrides defaults)")
    args = parser.parse_args()

    if args.config_json:
        if not os.path.exists(args.config_json):
            print("Provided config JSON not found:", args.config_json)
            sys.exit(1)
        with open(args.config_json, "r", encoding="utf-8") as fh:
            configs = json.load(fh)
    else:
        configs = build_default_configs()

    if args.runs > 0:
        configs = configs[: args.runs]

    print("Planned ablation configs (count={}):".format(len(configs)))
    for c in configs:
        print(" -", c.get("name", str(c)))

    if args.list:
        print("Listing only; exiting.")
        return

    out_base = args.outdir
    print("Running ablation experiments -> out base:", out_base)
    results = run_ablation(out_base, configs, parallel=False)
    print("Done. Example metric of first run:", results[0]["result"] if results else "none")

if __name__ == "__main__":
    main()
