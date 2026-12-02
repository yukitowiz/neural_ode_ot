"""
Shared comparison helpers for baseline and ODE experiment runs.

This module centralizes the pieces that must be identical across models when
comparing a GAM/GLM baseline against Neural ODE + OT runs:

- config handling
- real-data loading
- age-based train/test splitting
- train-only scaling
- low-variance gene filtering
- metric serialization
- run summaries and reproducibility metadata

The goal is to keep the comparison contract strict and explicit so that the
baseline and the ODE pipeline can be evaluated on the same footing.

This file is intentionally model-agnostic. Both baseline and ODE runners should
import these helpers rather than duplicating logic.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


try:
    import yaml
except Exception:  # pragma: no cover  # NO-SILENT-FALLBACK-EXEMPT: deferred optional import (PyYAML); falls back to _simple_yaml_load
    yaml = None


# -----------------------------------------------------------------------------
# Logging / reproducibility
# -----------------------------------------------------------------------------

def log(msg: str) -> None:
    """Small shared logger used by comparison runners."""
    print(msg)


def now_timestamp() -> str:
    """Return a compact timestamp suitable for run directories."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: str) -> str:
    """Create a directory if needed and return it."""
    os.makedirs(path, exist_ok=True)
    return path


def write_text(path: str, text: str) -> None:
    """Write text atomically enough for small run artifacts."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def write_json(path: str, obj: Any) -> None:
    """Write JSON with consistent formatting."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def snapshot_code_and_git(out_dir: str, entry_script_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Snapshot reproducibility metadata.

    Copies the entry script if provided, and records git HEAD / dirty status.
    """
    ensure_dir(out_dir)
    info: Dict[str, Any] = {}

    if entry_script_path is not None and os.path.exists(entry_script_path):
        try:
            shutil.copy(entry_script_path, os.path.join(out_dir, os.path.basename(entry_script_path)))
        except Exception as exc:
            print(f"[STATUS: DEGRADED] Failed to snapshot entry script {entry_script_path}: {exc}", file=sys.stderr)

    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        git_status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
        ).decode().splitlines()
        info["git_head"] = git_head
        info["git_status_porcelain"] = git_status
    except Exception as exc:
        print(f"[STATUS: DEGRADED] Git metadata unavailable: {exc}", file=sys.stderr)
        info["git_head"] = None
        info["git_status_porcelain"] = None

    write_json(os.path.join(out_dir, "git_info.json"), info)
    return info


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

def _parse_scalar(value: str) -> Any:
    """Parse a scalar from the fallback config loader."""
    value = value.strip()
    if value in ("true", "True"):
        return True
    if value in ("false", "False"):
        return False
    if value in ("null", "Null", "None", "~"):
        return None
    try:
        if "." in value or "e" in value.lower():
            return float(value)
        return int(value)
    except Exception:  # NO-SILENT-FALLBACK-EXEMPT: benign scalar parser probing numeric types before string fallback
        pass
    if (value.startswith("'") and value.endswith("'")) or (value.startswith('"') and value.endswith('"')):
        return value[1:-1]
    return value


def _simple_yaml_load(text: str) -> Dict[str, Any]:
    """
    Minimal YAML loader for simple nested mappings/lists.

    This is intentionally conservative; if full YAML is available it should be
    preferred. The fallback is enough for the experiment configs used here.
    """
    lines: List[str] = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        if raw.lstrip().startswith("#"):
            continue
        if "#" in raw:
            raw = raw.split("#", 1)[0].rstrip()
        if raw.strip():
            lines.append(raw.rstrip())

    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Any]] = [(0, root)]

    def current_container(indent: int) -> Any:
        while len(stack) > 1 and indent < stack[-1][0]:
            stack.pop()
        return stack[-1][1]

    i = 0
    while i < len(lines):
        line = lines[i]
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        container = current_container(indent)

        if stripped.startswith("- "):
            item = _parse_scalar(stripped[2:])
            if not isinstance(container, list):
                raise ValueError("Unsupported YAML structure in fallback parser")
            container.append(item)
            i += 1
            continue

        if ":" not in stripped:
            i += 1
            continue

        key, val = stripped.split(":", 1)
        key = key.strip()
        val = val.strip()

        if val == "":
            j = i + 1
            next_is_list = False
            while j < len(lines):
                nxt = lines[j]
                if not nxt.strip():
                    j += 1
                    continue
                next_indent = len(nxt) - len(nxt.lstrip(" "))
                next_stripped = nxt.strip()
                next_is_list = next_indent > indent and next_stripped.startswith("- ")
                break
            container[key] = [] if next_is_list else {}
            stack.append((indent + 1, container[key]))
        else:
            if val.startswith("[") and val.endswith("]"):
                inner = val[1:-1].strip()
                if not inner:
                    container[key] = []
                else:
                    container[key] = [_parse_scalar(x.strip()) for x in inner.split(",")]
            else:
                container[key] = _parse_scalar(val)

        i += 1

    return root


def load_config(path: Optional[str], default_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Load a YAML/JSON config file and merge it into defaults.

    Parameters
    ----------
    path:
        Path to YAML/JSON config.
    default_config:
        Optional defaults to merge into. If omitted, returns the parsed config.
    """
    import copy

    if path is None:
        return copy.deepcopy(default_config) if default_config is not None else {}

    with open(path, "r", encoding="utf-8") as fh:
        raw = fh.read()

    if yaml is not None:
        cfg = yaml.safe_load(raw)
    else:
        cfg = _simple_yaml_load(raw)

    if default_config is None:
        return cfg

    merged = copy.deepcopy(default_config)
    for k, v in cfg.items():
        if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
            merged[k] = {**merged[k], **v}
        else:
            merged[k] = v
    return merged


# -----------------------------------------------------------------------------
# Comparison contract / output helpers
# -----------------------------------------------------------------------------

def write_metrics(out_dir: str, metrics: Dict[str, Any]) -> None:
    """Write metrics.json to the run directory."""
    write_json(os.path.join(out_dir, "metrics.json"), metrics)


def ensure_plot_dir(out_dir: str, plot_dir_name: str = "plots") -> str:
    """Ensure the plot directory exists."""
    return ensure_dir(os.path.join(out_dir, plot_dir_name))


def save_summary(out_dir: str, text: str, filename: str = "summary.txt") -> str:
    """Write a summary text file and return the path."""
    path = os.path.join(out_dir, filename)
    write_text(path, text)
    return path


def save_evaluation_summary(out_dir: str, metrics: Dict[str, Any], filename: str = "evaluation_summary.txt") -> str:
    """Write a compact key/value evaluation summary."""
    lines = ["Evaluation summary"]
    for k, v in metrics.items():
        if isinstance(v, float):
            lines.append(f"{k}: {v:.6f}")
        else:
            lines.append(f"{k}: {v}")
    path = os.path.join(out_dir, filename)
    write_text(path, "\n".join(lines) + "\n")
    return path


def save_gene_rank_table(out_dir: str, rows: Sequence[Dict[str, Any]], filename: str = "gene_ranks.csv") -> str:
    """Save a ranking table in CSV form."""
    path = os.path.join(out_dir, filename)
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["gene", "score", "rank"])
        return path

    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def make_summary_lines(title: str, lines: Sequence[str]) -> str:
    """Format a simple multi-line summary block."""
    out = [title]
    out.extend(lines)
    return "\n".join(out) + "\n"


# -----------------------------------------------------------------------------
# Shared data loading / preprocessing
# -----------------------------------------------------------------------------

@dataclass
class SplitData:
    """Container for train/test split artifacts."""
    adata_train: Any
    adata_test: Any
    x_train_raw: np.ndarray
    x_test_raw: np.ndarray
    x_train_scaled: np.ndarray
    x_test_scaled: np.ndarray
    t_train: np.ndarray
    t_test: np.ndarray
    scaler: StandardScaler
    gene_mask: Optional[np.ndarray] = None


def _to_dense_matrix(X: Any) -> np.ndarray:
    """Convert dense/sparse matrix to a NumPy array."""
    if hasattr(X, "toarray"):
        return X.toarray()
    return np.asarray(X)


def load_anndata_pair(gtex_all_h5ad: str, gtex_brain_h5ad: str):
    """
    Load the paired GTEx AnnData inputs used by the comparison pipeline.
    """
    import anndata as ad

    if not os.path.exists(gtex_all_h5ad):
        raise FileNotFoundError(f"Required H5AD file not found: {gtex_all_h5ad}")
    if not os.path.exists(gtex_brain_h5ad):
        raise FileNotFoundError(f"Required H5AD file not found: {gtex_brain_h5ad}")

    adata_all = ad.read_h5ad(gtex_all_h5ad)
    adata_brain = ad.read_h5ad(gtex_brain_h5ad)
    return adata_all, adata_brain


def sort_adata_by_age(adata: Any, age_column: str = "age_numerical"):
    """Return a copy sorted by age."""
    order = adata.obs.sort_values(age_column).index
    return adata[order].copy()


def make_age_holdout_mask(
    adata: Any,
    age_column: str = "age_numerical",
    holdout_min: float = 30.0,
    holdout_max: float = 40.0,
) -> np.ndarray:
    """Boolean mask for the holdout interval."""
    ages = np.asarray(adata.obs[age_column].values, dtype=float)
    return (ages >= holdout_min) & (ages <= holdout_max)


def filter_low_variance_genes(X_scaled: np.ndarray, variance_percentile: int = 30, min_var_threshold: Optional[float] = None):
    """
    Filter out low-variance genes based on variance percentile or threshold.

    Returns
    -------
    gene_mask: boolean array with shape (n_genes,)
    variances: variance of each gene
    """
    variances = np.var(X_scaled, axis=0)

    if min_var_threshold is not None:
        gene_mask = variances >= min_var_threshold
    else:
        threshold = np.percentile(variances, variance_percentile)
        gene_mask = variances >= threshold

    n_removed = int((~gene_mask).sum())
    n_kept = int(gene_mask.sum())
    log(f"Gene filtering: removed {n_removed} low-variance genes, kept {n_kept}")
    return gene_mask, variances


def prepare_train_test_split(
    adata: Any,
    age_column: str = "age_numerical",
    holdout_min: float = 30.0,
    holdout_max: float = 40.0,
    sort_by_age: bool = True,
):
    """
    Split brain AnnData into train/test sets using a shared age-based holdout.
    """
    if sort_by_age:
        adata = sort_adata_by_age(adata, age_column=age_column)

    test_mask = make_age_holdout_mask(
        adata,
        age_column=age_column,
        holdout_min=holdout_min,
        holdout_max=holdout_max,
    )
    train_mask = ~test_mask

    # Use observation-only indexing so the split semantics stay aligned with
    # standard AnnData behavior and with the lightweight test fixture.
    adata_train = adata[train_mask].copy()
    adata_test = adata[test_mask].copy()
    return adata_train, adata_test, test_mask


def standardize_train_only(x_train_raw: np.ndarray, x_test_raw: np.ndarray, x_all_raw: Optional[np.ndarray] = None):
    """
    Fit a StandardScaler on train only and transform train/test/all.

    Returns
    -------
    x_train_scaled, x_test_scaled, scaler, x_all_scaled
    """
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_raw)
    x_test_scaled = scaler.transform(x_test_raw)
    x_all_scaled = scaler.transform(x_all_raw) if x_all_raw is not None else None
    return x_train_scaled, x_test_scaled, scaler, x_all_scaled


def apply_gene_mask_to_adata(adata: Any, gene_mask: np.ndarray):
    """Subset AnnData by a gene mask."""
    return adata[:, gene_mask].copy()


def build_split_data(
    adata_all: Any,
    adata_brain: Any,
    age_column: str = "age_numerical",
    holdout_min: float = 30.0,
    holdout_max: float = 40.0,
    filter_low_variance_flag: bool = False,
    variance_percentile: int = 30,
):
    """
    Canonical split + scaling pipeline shared by GAM and ODE runs.
    """
    adata_train, adata_test, _ = prepare_train_test_split(
        adata_brain,
        age_column=age_column,
        holdout_min=holdout_min,
        holdout_max=holdout_max,
        sort_by_age=True,
    )

    x_train_raw = _to_dense_matrix(adata_train.X)
    x_test_raw = _to_dense_matrix(adata_test.X)
    x_all_raw = _to_dense_matrix(adata_all.X)

    gene_mask = None
    if filter_low_variance_flag:
        x_train_scaled_tmp, _, _, _ = standardize_train_only(x_train_raw, x_test_raw, x_all_raw)
        gene_mask, _ = filter_low_variance_genes(x_train_scaled_tmp, variance_percentile=variance_percentile)
        x_train_raw = x_train_raw[:, gene_mask]
        x_test_raw = x_test_raw[:, gene_mask]
        x_all_raw = x_all_raw[:, gene_mask]
        adata_train = apply_gene_mask_to_adata(adata_train, gene_mask)
        adata_test = apply_gene_mask_to_adata(adata_test, gene_mask)
        adata_all = apply_gene_mask_to_adata(adata_all, gene_mask)

    x_train_scaled, x_test_scaled, scaler, x_all_scaled = standardize_train_only(x_train_raw, x_test_raw, x_all_raw)

    t_train = np.asarray(adata_train.obs[age_column].values, dtype=float)
    t_test = np.asarray(adata_test.obs[age_column].values, dtype=float)

    # Keep the shared contract strict: return a split that is already train-only standardized.
    return SplitData(
        adata_train=adata_train,
        adata_test=adata_test,
        x_train_raw=x_train_raw,
        x_test_raw=x_test_raw,
        x_train_scaled=x_train_scaled,
        x_test_scaled=x_test_scaled,
        t_train=t_train,
        t_test=t_test,
        scaler=scaler,
        gene_mask=gene_mask,
    )


# -----------------------------------------------------------------------------
# Metrics helpers
# -----------------------------------------------------------------------------

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def safe_spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman correlation with NaN safety."""
    from scipy.stats import spearmanr

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return float("nan")
    corr, _ = spearmanr(x[mask], y[mask])
    return float(corr) if corr is not None else float("nan")


def ci_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Coverage rate for prediction intervals."""
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(lower) & np.isfinite(upper)
    if mask.sum() == 0:
        return float("nan")
    in_ci = (y_true[mask] >= lower[mask]) & (y_true[mask] <= upper[mask])
    return float(np.mean(in_ci))


def mean_ci_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean width of a prediction interval."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    mask = np.isfinite(lower) & np.isfinite(upper)
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(upper[mask] - lower[mask]))


def compute_common_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute the common metric bundle shared by baseline and ODE runs.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    out: Dict[str, float] = {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
    }

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() >= 2:
        yt = y_true[mask]
        yp = y_pred[mask]
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        out["r2"] = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
        out["spearman_corr"] = safe_spearman_corr(yt, yp)
    else:
        out["r2"] = float("nan")
        out["spearman_corr"] = float("nan")

    if lower is not None and upper is not None:
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        ci_mask = np.isfinite(y_true) & np.isfinite(lower) & np.isfinite(upper)
        if ci_mask.sum() > 0:
            out["coverage_95"] = ci_coverage(y_true[ci_mask], lower[ci_mask], upper[ci_mask])
            out["ci_width_mean"] = mean_ci_width(lower[ci_mask], upper[ci_mask])
        else:
            out["coverage_95"] = float("nan")
            out["ci_width_mean"] = float("nan")
    else:
        out["coverage_95"] = float("nan")
        out["ci_width_mean"] = float("nan")

    # Ensure the core error metrics are finite whenever at least one valid pair exists.
    valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid_mask.sum() > 0:
        yt = y_true[valid_mask]
        yp = y_pred[valid_mask]
        out["rmse"] = rmse(yt, yp)
        out["mae"] = mae(yt, yp)
    else:
        out["rmse"] = float("nan")
        out["mae"] = float("nan")

    return out


# -----------------------------------------------------------------------------
# Ranking helpers
# -----------------------------------------------------------------------------

def rank_genes_by_score(gene_scores: Dict[str, float], reverse: bool = True) -> List[Dict[str, Any]]:
    """Convert gene-score mapping to a sorted ranking table."""
    items = sorted(gene_scores.items(), key=lambda kv: kv[1], reverse=reverse)
    rows: List[Dict[str, Any]] = []
    for idx, (gene, score) in enumerate(items, start=1):
        rows.append({"rank": idx, "gene": gene, "score": float(score)})
    return rows


def merge_metric_tables(base: pd.DataFrame, other: pd.DataFrame, on: str = "gene", suffixes: Tuple[str, str] = ("_base", "_other")) -> pd.DataFrame:
    """Merge two per-gene metric tables."""
    return base.merge(other, on=on, suffixes=suffixes)


def summarize_metric_series(values: Sequence[float]) -> Dict[str, float]:
    """Compute common summary statistics for a numeric series."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


# -----------------------------------------------------------------------------
# Experiment directory helpers
# -----------------------------------------------------------------------------

def prepare_run_dir(runs_root: str, name: Optional[str] = None, config_path: Optional[str] = None) -> str:
    """
    Create a timestamped run directory and optionally copy the config there.
    """
    ensure_dir(runs_root)
    ts = now_timestamp()
    base_name = name or "exp"
    run_name = f"{base_name}_{ts}"
    run_dir = os.path.join(runs_root, run_name)
    os.makedirs(run_dir, exist_ok=False)

    if config_path is not None:
        try:
            shutil.copy(config_path, os.path.join(run_dir, os.path.basename(config_path)))
        except Exception as exc:
            print(f"[STATUS: DEGRADED] Failed to copy config {config_path} into {run_dir}: {exc}", file=sys.stderr)

    return run_dir


def load_json_if_exists(path: str, default: Optional[Any] = None) -> Any:
    """Load a JSON file if present, otherwise return a default."""
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_dataframe_csv(df: pd.DataFrame, path: str) -> str:
    """Save a dataframe to CSV and return the path."""
    df.to_csv(path, index=False)
    return path


def make_metric_row(run_name: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a run-level metrics dictionary into a CSV-friendly row."""
    row = {"run": run_name}
    for k, v in metrics.items():
        if isinstance(v, (dict, list)):
            row[k] = json.dumps(v, ensure_ascii=False)
        else:
            row[k] = v
    return row
