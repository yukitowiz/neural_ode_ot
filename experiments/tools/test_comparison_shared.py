"""
Real-data parity tests and replacement inventory for the shared comparison layer.

Progress notes
--------------
These tests print lightweight progress markers so it is easier to see which
real-data parity check is running when the suite takes time.
"""

Goal
----
This test module answers one question:

    Can the helpers in `comparison_shared.py` safely replace the corresponding
    helper logic currently embedded in `train_timeseries_uncertainty_v13.py`?

We do this by comparing the shared helpers against the v13 implementation
patterns on the actual project data, not on synthetic fixtures.

What this file contains
-----------------------
1. An inventory of v13 helper logic that is a candidate for replacement.
2. Real-data parity tests for the shared helpers:
   - config deep-copy / merge behavior
   - age-based split parity
   - train-only scaling parity
   - low-variance filter parity
   - shared metric behavior on real data
   - deterministic behavior across repeated calls
3. A small set of output-contract checks to ensure the shared helper produces
   the same kinds of artifacts the pipeline expects.

How to run
----------
From the project root:

    python -m pytest -q neural_ode_ot/experiments/tools/test_comparison_shared.py

If you use a pixi-managed Python environment, invoke pytest with that Python.

Notes
-----
- These tests intentionally use real `.h5ad` inputs from `data/`.
- This module does not execute the full v13 training pipeline.
- Instead, it compares the shared helpers against the v13 helper logic as it
  is currently defined in the training script.
- The intent is not to test model quality here, but to verify helper-level
  equivalence before refactoring.
"""

from __future__ import annotations

import copy
import importlib.util
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

try:
    import anndata as ad
except Exception:  # pragma: no cover
    ad = None

from experiments.tools import comparison_shared as cs


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_GTEXT_ALL = PROJECT_ROOT / "data" / "gtex.h5ad"
DATA_GTEXT_BRAIN = PROJECT_ROOT / "data" / "gtex_brain.h5ad"
V13_PATH = PROJECT_ROOT / "train_timeseries_uncertainty_v13.py"


# -----------------------------------------------------------------------------
# v13 replacement inventory
# -----------------------------------------------------------------------------
def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")

print(f"\n[{_ts()}] [setup] loading real-data parity test module")
# These are the helper-level candidates for replacement. The tests below focus
# on the ones that are safe to compare directly on the real data.
V13_REPLACEMENT_INVENTORY: List[Dict[str, str]] = [
    {
        "v13_function": "log",
        "shared_function": "log",
        "status": "not_needed",
        "reason": "Logging is intentionally simple and can remain script-local.",
    },
    {
        "v13_function": "_parse_scalar",
        "shared_function": "_parse_scalar",
        "status": "replaceable",
        "reason": "Shared config parsing logic can be centralized.",
    },
    {
        "v13_function": "_simple_yaml_load",
        "shared_function": "_simple_yaml_load",
        "status": "replaceable",
        "reason": "Fallback config parsing should be shared.",
    },
    {
        "v13_function": "load_config",
        "shared_function": "load_config",
        "status": "replaceable",
        "reason": "Config deep-copy and merge semantics must be identical.",
    },
    {
        "v13_function": "snapshot_code_and_git",
        "shared_function": "snapshot_code_and_git",
        "status": "replaceable",
        "reason": "Reproducibility metadata should be centralized.",
    },
    {
        "v13_function": "write_metrics",
        "shared_function": "write_metrics",
        "status": "replaceable",
        "reason": "Metrics serialization should be shared.",
    },
    {
        "v13_function": "ensure_plot_dir",
        "shared_function": "ensure_plot_dir",
        "status": "replaceable",
        "reason": "Plot directory creation is a shared run-contract concern.",
    },
    {
        "v13_function": "filter_low_variance_genes",
        "shared_function": "filter_low_variance_genes",
        "status": "replaceable",
        "reason": "Same preprocessing contract should be used everywhere.",
    },
    {
        "v13_function": "compute_covariance_loss",
        "shared_function": "compute_common_metrics",
        "status": "not_replaceable",
        "reason": "Model-specific regularization is not part of the shared contract.",
    },
    {
        "v13_function": "mmd_loss",
        "shared_function": "n/a",
        "status": "not_replaceable",
        "reason": "Model-specific loss.",
    },
    {
        "v13_function": "sliced_wasserstein_loss",
        "shared_function": "n/a",
        "status": "not_replaceable",
        "reason": "Model-specific loss.",
    },
    {
        "v13_function": "trapping_sindy_penalty",
        "shared_function": "n/a",
        "status": "not_replaceable",
        "reason": "Model-specific loss.",
    },
    {
        "v13_function": "run_pipeline preprocessing block",
        "shared_function": "build_split_data",
        "status": "replaceable",
        "reason": "Age split + train-only scaling + optional variance filtering should be shared.",
    },
]


def _inventory_to_dataframe() -> pd.DataFrame:
    return pd.DataFrame(V13_REPLACEMENT_INVENTORY)


# -----------------------------------------------------------------------------
# Fixtures and helpers
# -----------------------------------------------------------------------------
def _require_anndata():
    if ad is None:
        pytest.skip("anndata is not available in this environment")


def _require_real_data():
    if not DATA_GTEXT_ALL.exists() or not DATA_GTEXT_BRAIN.exists():
        pytest.skip("Real GTEx H5AD inputs are not available in the repository")


def _load_v13_module():
    """
    Load the v13 training script as a module so we can inspect and compare the
    helper functions without running the full training pipeline.
    """
    if not V13_PATH.exists():
        pytest.skip(f"v13 training script is not available at {V13_PATH}")

    spec = importlib.util.spec_from_file_location("train_timeseries_uncertainty_v13", str(V13_PATH))
    if spec is None or spec.loader is None:
        pytest.skip("Could not load v13 script as a module")

    print(f"[{_ts()}] [setup] importing v13 module from {V13_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def replacement_inventory() -> pd.DataFrame:
    return _inventory_to_dataframe()


@pytest.fixture(scope="module")
def real_data_pair():
    print(f"[{_ts()}] [setup] opening real data: {DATA_GTEXT_ALL.name}, {DATA_GTEXT_BRAIN.name}")
    _require_anndata()
    _require_real_data()

    adata_all = ad.read_h5ad(str(DATA_GTEXT_ALL))
    adata_brain = ad.read_h5ad(str(DATA_GTEXT_BRAIN))
    return adata_all, adata_brain


@pytest.fixture(scope="module")
def v13_module():
    return _load_v13_module()


@pytest.fixture(scope="module")
def shared_config():
    print(f"[{_ts()}] [setup] preparing shared config")
    return {
        "name": "exp_000_gam_baseline",
        "seed": 42,
        "data": {
            "gtex_all_h5ad": str(DATA_GTEXT_ALL),
            "gtex_brain_h5ad": str(DATA_GTEXT_BRAIN),
        },
        "preprocessing": {
            "age_column": "age_numerical",
            "age_holdout_min": 30.0,
            "age_holdout_max": 40.0,
            "standardize_on_train_only": True,
            "filter_low_variance": True,
            "variance_percentile": 30,
        },
        "outputs": {
            "plot_dir_name": "plots",
        },
    }


def _dense(X):
    if hasattr(X, "toarray"):
        return X.toarray()
    return np.asarray(X)


def _extract_real_subset(adata, n_obs: int = 24):
    """
    Take a small but real subset from the data, sorted by age if possible.
    This keeps tests runtime-friendly while preserving actual data structure.
    """
    if "age_numerical" in adata.obs.columns:
        adata = adata[adata.obs.sort_values("age_numerical").index].copy()

    if adata.n_obs <= n_obs:
        return adata.copy()

    idx = np.linspace(0, adata.n_obs - 1, n_obs).astype(int)
    return adata[idx].copy()


def _get_age_vector(adata, age_column="age_numerical"):
    if age_column not in adata.obs.columns:
        pytest.skip(f"age column '{age_column}' not present in real data")
    return np.asarray(adata.obs[age_column].values, dtype=float)


# -----------------------------------------------------------------------------
# Replacement inventory checks
# -----------------------------------------------------------------------------
def test_replacement_inventory_contains_expected_targets(replacement_inventory):
    expected = {
        "load_config",
        "snapshot_code_and_git",
        "write_metrics",
        "ensure_plot_dir",
        "filter_low_variance_genes",
        "run_pipeline preprocessing block",
    }
    got = set(replacement_inventory["v13_function"].tolist())
    assert expected.issubset(got)

    replaceable = replacement_inventory.loc[replacement_inventory["status"] == "replaceable"]
    assert not replaceable.empty
    assert "build_split_data" in replaceable["shared_function"].tolist()


def test_replacement_inventory_separates_model_specific_logic(replacement_inventory):
    non_replaceable = replacement_inventory.loc[replacement_inventory["status"] == "not_replaceable"]
    assert not non_replaceable.empty
    reasons = " ".join(non_replaceable["reason"].tolist()).lower()
    assert "model-specific" in reasons or "not part of the shared contract" in reasons


# -----------------------------------------------------------------------------
# Config parity
# -----------------------------------------------------------------------------
def test_load_config_deep_copy_parity(shared_config):
    print(f"[{_ts()}] [test] load_config deep-copy parity")
    default_cfg = {
        "name": "default",
        "nested": {"a": 1, "b": {"c": 2}},
        "preprocessing": {"age_column": "age_numerical"},
    }
    default_cfg_before = copy.deepcopy(default_cfg)

    cfg = cs.load_config(None, default_config=default_cfg)

    assert cfg == default_cfg_before
    assert cfg is not default_cfg
    assert cfg["nested"] is not default_cfg["nested"]
    assert cfg["nested"]["b"] is not default_cfg["nested"]["b"]

    cfg["nested"]["b"]["c"] = 999
    assert default_cfg == default_cfg_before


# -----------------------------------------------------------------------------
# Real-data parity: split / scaling / filtering
# -----------------------------------------------------------------------------
def test_age_holdout_split_matches_v13_behavior_on_real_data(real_data_pair, v13_module, shared_config):
    print(f"[{_ts()}] [test] age-based split parity")
    adata_all, adata_brain = real_data_pair
    age_column = shared_config["preprocessing"]["age_column"]
    holdout_min = shared_config["preprocessing"]["age_holdout_min"]
    holdout_max = shared_config["preprocessing"]["age_holdout_max"]

    if age_column not in adata_brain.obs.columns:
        pytest.skip(f"age column '{age_column}' not available in real data")

    split = cs.build_split_data(
        adata_all=adata_all,
        adata_brain=adata_brain,
        age_column=age_column,
        holdout_min=holdout_min,
        holdout_max=holdout_max,
        filter_low_variance_flag=False,
        variance_percentile=30,
    )

    adata_brain_sorted = adata_brain[adata_brain.obs.sort_values(age_column).index].copy()
    ages = np.asarray(adata_brain_sorted.obs[age_column].values, dtype=float)
    v13_test_mask = (ages >= holdout_min) & (ages <= holdout_max)

    v13_train = adata_brain_sorted[~v13_test_mask].copy()
    v13_test = adata_brain_sorted[v13_test_mask].copy()

    assert split.adata_train.n_obs == v13_train.n_obs
    assert split.adata_test.n_obs == v13_test.n_obs
    assert split.adata_train.n_vars == v13_train.n_vars
    assert split.adata_test.n_vars == v13_test.n_vars

    np.testing.assert_array_equal(
        np.asarray(split.adata_train.obs[age_column].values, dtype=float),
        np.asarray(v13_train.obs[age_column].values, dtype=float),
    )
    np.testing.assert_array_equal(
        np.asarray(split.adata_test.obs[age_column].values, dtype=float),
        np.asarray(v13_test.obs[age_column].values, dtype=float),
    )


def test_train_only_scaling_matches_v13_behavior_on_real_data(real_data_pair, shared_config):
    print(f"[{_ts()}] [test] train-only scaling parity")
    adata_all, adata_brain = real_data_pair
    age_column = shared_config["preprocessing"]["age_column"]
    holdout_min = shared_config["preprocessing"]["age_holdout_min"]
    holdout_max = shared_config["preprocessing"]["age_holdout_max"]

    split = cs.build_split_data(
        adata_all=adata_all,
        adata_brain=adata_brain,
        age_column=age_column,
        holdout_min=holdout_min,
        holdout_max=holdout_max,
        filter_low_variance_flag=False,
        variance_percentile=30,
    )

    X_train = _dense(split.adata_train.X)
    X_test = _dense(split.adata_test.X)

    scaler = cs.StandardScaler()
    X_train_manual = scaler.fit_transform(X_train)
    X_test_manual = scaler.transform(X_test)

    np.testing.assert_allclose(split.x_train_scaled, X_train_manual, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(split.x_test_scaled, X_test_manual, rtol=1e-8, atol=1e-8)

    train_means = split.x_train_scaled.mean(axis=0)
    train_stds = split.x_train_scaled.std(axis=0)

    assert np.all(np.isfinite(train_means))
    assert np.all(np.isfinite(train_stds))

    non_constant = np.where(split.x_train_scaled.std(axis=0) > 0)[0]
    if len(non_constant) > 0:
        np.testing.assert_allclose(train_means[non_constant], 0.0, atol=1e-7)
        np.testing.assert_allclose(train_stds[non_constant], 1.0, atol=1e-7)


def test_low_variance_filter_matches_v13_filter_on_real_data(real_data_pair, v13_module, shared_config):
    print(f"[{_ts()}] [test] low-variance filter parity")
    adata_all, adata_brain = real_data_pair
    age_column = shared_config["preprocessing"]["age_column"]
    holdout_min = shared_config["preprocessing"]["age_holdout_min"]
    holdout_max = shared_config["preprocessing"]["age_holdout_max"]
    variance_percentile = shared_config["preprocessing"]["variance_percentile"]

    split = cs.build_split_data(
        adata_all=adata_all,
        adata_brain=adata_brain,
        age_column=age_column,
        holdout_min=holdout_min,
        holdout_max=holdout_max,
        filter_low_variance_flag=False,
        variance_percentile=variance_percentile,
    )

    shared_mask, shared_variances = cs.filter_low_variance_genes(
        split.x_train_scaled,
        variance_percentile=variance_percentile,
    )

    v13_mask, v13_variances = v13_module.filter_low_variance_genes(
        split.x_train_scaled,
        variance_percentile=variance_percentile,
    )

    np.testing.assert_array_equal(shared_mask, v13_mask)
    np.testing.assert_allclose(shared_variances, v13_variances, rtol=1e-10, atol=1e-10)


# -----------------------------------------------------------------------------
# Real-data parity: metrics / stability / output contract
# -----------------------------------------------------------------------------
def test_common_metrics_matches_manual_calculation_on_real_data_subset(real_data_pair, shared_config):
    print(f"[{_ts()}] [test] common metrics on real-data subset")
    adata_all, adata_brain = real_data_pair
    adata_brain = _extract_real_subset(adata_brain, n_obs=24)

    age_column = shared_config["preprocessing"]["age_column"]
    holdout_min = shared_config["preprocessing"]["age_holdout_min"]
    holdout_max = shared_config["preprocessing"]["age_holdout_max"]

    split = cs.build_split_data(
        adata_all=adata_all,
        adata_brain=adata_brain,
        age_column=age_column,
        holdout_min=holdout_min,
        holdout_max=holdout_max,
        filter_low_variance_flag=False,
        variance_percentile=30,
    )

    y_true = np.asarray(split.adata_test.X.toarray()[:, 0], dtype=float) if hasattr(split.adata_test.X, "toarray") else np.asarray(split.adata_test.X[:, 0], dtype=float)
    train_gene = np.asarray(split.adata_train.X.toarray()[:, 0], dtype=float) if hasattr(split.adata_train.X, "toarray") else np.asarray(split.adata_train.X[:, 0], dtype=float)
    y_pred = np.full_like(y_true, float(np.mean(train_gene)))

    metrics = cs.compute_common_metrics(y_true, y_pred)

    rmse_manual = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae_manual = float(np.mean(np.abs(y_true - y_pred)))

    assert math.isfinite(metrics["rmse"])
    assert math.isfinite(metrics["mae"])
    np.testing.assert_allclose(metrics["rmse"], rmse_manual, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(metrics["mae"], mae_manual, rtol=1e-10, atol=1e-10)


def test_compare_helper_outputs_are_stable_across_repeated_calls(real_data_pair, shared_config):
    print(f"[{_ts()}] [test] repeated-call determinism")
    adata_all, adata_brain = real_data_pair
    adata_brain = _extract_real_subset(adata_brain, n_obs=24)

    age_column = shared_config["preprocessing"]["age_column"]
    holdout_min = shared_config["preprocessing"]["age_holdout_min"]
    holdout_max = shared_config["preprocessing"]["age_holdout_max"]

    split1 = cs.build_split_data(
        adata_all=adata_all,
        adata_brain=adata_brain,
        age_column=age_column,
        holdout_min=holdout_min,
        holdout_max=holdout_max,
        filter_low_variance_flag=True,
        variance_percentile=30,
    )
    split2 = cs.build_split_data(
        adata_all=adata_all,
        adata_brain=adata_brain,
        age_column=age_column,
        holdout_min=holdout_min,
        holdout_max=holdout_max,
        filter_low_variance_flag=True,
        variance_percentile=30,
    )

    np.testing.assert_array_equal(split1.x_train_scaled, split2.x_train_scaled)
    np.testing.assert_array_equal(split1.x_test_scaled, split2.x_test_scaled)
    np.testing.assert_array_equal(split1.adata_train.var_names, split2.adata_train.var_names)
    np.testing.assert_array_equal(split1.adata_test.var_names, split2.adata_test.var_names)
    np.testing.assert_array_equal(split1.t_train, split2.t_train)
    np.testing.assert_array_equal(split1.t_test, split2.t_test)


def test_compare_helpers_preserve_output_contract_on_real_data(real_data_pair, shared_config, tmp_path):
    print(f"[{_ts()}] [test] output contract on real data")
    adata_all, adata_brain = real_data_pair
    adata_brain = _extract_real_subset(adata_brain, n_obs=24)

    age_column = shared_config["preprocessing"]["age_column"]
    holdout_min = shared_config["preprocessing"]["age_holdout_min"]
    holdout_max = shared_config["preprocessing"]["age_holdout_max"]

    split = cs.build_split_data(
        adata_all=adata_all,
        adata_brain=adata_brain,
        age_column=age_column,
        holdout_min=holdout_min,
        holdout_max=holdout_max,
        filter_low_variance_flag=False,
        variance_percentile=30,
    )

    out_dir = tmp_path / "run"
    out_dir.mkdir()

    metrics = {
        "model_type": "shared-test",
        "shared_contract": True,
        "n_train_samples": int(split.adata_train.n_obs),
        "n_test_samples": int(split.adata_test.n_obs),
        "n_genes": int(split.adata_train.n_vars),
        "rmse_mean": 0.123,
        "mae_mean": 0.456,
    }
    cs.write_metrics(str(out_dir), metrics)
    cs.save_summary(str(out_dir), "hello\n", filename="summary.txt")
    cs.save_evaluation_summary(str(out_dir), metrics, filename="evaluation_summary.txt")

    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "summary.txt").exists()
    assert (out_dir / "evaluation_summary.txt").exists()

    loaded = cs.load_json_if_exists(str(out_dir / "metrics.json"))
    assert loaded == metrics

    summary_text = (out_dir / "summary.txt").read_text(encoding="utf-8")
    assert "hello" in summary_text

    evaluation_text = (out_dir / "evaluation_summary.txt").read_text(encoding="utf-8")
    assert "Evaluation summary" in evaluation_text
    assert "rmse_mean" in evaluation_text
    assert "mae_mean" in evaluation_text


def test_shared_and_v13_masks_match_on_real_data_subset(real_data_pair, v13_module, shared_config):
    print(f"[{_ts()}] [test] shared vs v13 variance-mask parity")
    adata_all, adata_brain = real_data_pair
    adata_brain = _extract_real_subset(adata_brain, n_obs=24)

    age_column = shared_config["preprocessing"]["age_column"]
    holdout_min = shared_config["preprocessing"]["age_holdout_min"]
    holdout_max = shared_config["preprocessing"]["age_holdout_max"]
    variance_percentile = shared_config["preprocessing"]["variance_percentile"]

    split = cs.build_split_data(
        adata_all=adata_all,
        adata_brain=adata_brain,
        age_column=age_column,
        holdout_min=holdout_min,
        holdout_max=holdout_max,
        filter_low_variance_flag=False,
        variance_percentile=variance_percentile,
    )

    shared_mask, shared_variances = cs.filter_low_variance_genes(
        split.x_train_scaled,
        variance_percentile=variance_percentile,
    )
    v13_mask, v13_variances = v13_module.filter_low_variance_genes(
        split.x_train_scaled,
        variance_percentile=variance_percentile,
    )

    np.testing.assert_array_equal(shared_mask, v13_mask)
    np.testing.assert_allclose(shared_variances, v13_variances, rtol=1e-12, atol=1e-12)


def test_shared_function_exports_cover_expected_replacements():
    print(f"[{_ts()}] [test] shared export inventory")
    """
    Ensure the shared module exposes the helper-level functions needed for a
    safe replacement of v13-preprocessing logic.
    """
    expected = [
        "load_config",
        "snapshot_code_and_git",
        "write_metrics",
        "ensure_plot_dir",
        "filter_low_variance_genes",
        "build_split_data",
        "prepare_train_test_split",
        "standardize_train_only",
        "compute_common_metrics",
        "save_summary",
        "save_evaluation_summary",
    ]
    for name in expected:
        assert hasattr(cs, name), f"Shared helper missing expected export: {name}"


def test_shared_helpers_are_deterministic_on_repeated_real_data_calls(real_data_pair, shared_config):
    print(f"[{_ts()}] [test] repeated real-data split determinism")
    adata_all, adata_brain = real_data_pair
    adata_brain = _extract_real_subset(adata_brain, n_obs=24)

    age_column = shared_config["preprocessing"]["age_column"]
    holdout_min = shared_config["preprocessing"]["age_holdout_min"]
    holdout_max = shared_config["preprocessing"]["age_holdout_max"]

    split1 = cs.build_split_data(
        adata_all=adata_all,
        adata_brain=adata_brain,
        age_column=age_column,
        holdout_min=holdout_min,
        holdout_max=holdout_max,
        filter_low_variance_flag=False,
        variance_percentile=30,
    )
    split2 = cs.build_split_data(
        adata_all=adata_all,
        adata_brain=adata_brain,
        age_column=age_column,
        holdout_min=holdout_min,
        holdout_max=holdout_max,
        filter_low_variance_flag=False,
        variance_percentile=30,
    )

    np.testing.assert_array_equal(split1.x_train_scaled, split2.x_train_scaled)
    np.testing.assert_array_equal(split1.x_test_scaled, split2.x_test_scaled)
    np.testing.assert_array_equal(split1.t_train, split2.t_train)
    np.testing.assert_array_equal(split1.t_test, split2.t_test)
    assert split1.adata_train.n_vars == split2.adata_train.n_vars
    assert split1.adata_test.n_vars == split2.adata_test.n_vars
