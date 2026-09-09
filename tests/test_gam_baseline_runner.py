"""
End-to-end output validation test for the GAM baseline runner.

This test verifies that the baseline runner writes the expected artifacts and
that the contents are structurally consistent.

The test is intentionally written to be lightweight and to run the real runner
against the repository's actual data/configuration.

Expected checked artifacts:
- config.yaml
- git_info.json
- metrics.json
- summary.txt
- evaluation_summary.txt
- predictions.csv
- gene_ranks.csv
- target_gene_ranks.csv
- comparison_summary.json

Run:
    python -m pytest -q neural_ode_ot/experiments/tools/test_gam_baseline_runner.py

If the test environment uses a pixi-managed Python interpreter, invoke pytest
with that interpreter instead.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = PROJECT_ROOT / "train_timeseries_gam_baseline.py"
CONFIG_PATH = PROJECT_ROOT / "experiments" / "configs" / "exp_000_gam_baseline.yaml"


def _require_runner_and_config():
    if not RUNNER_PATH.exists():
        pytest.skip(f"GAM baseline runner not found at {RUNNER_PATH}")
    if not CONFIG_PATH.exists():
        pytest.skip(f"Baseline config not found at {CONFIG_PATH}")


@pytest.mark.slow
def test_gam_baseline_runner_writes_expected_outputs(tmp_path):
    """
    Run the GAM baseline end-to-end on the real baseline config and verify that
    all expected output artifacts are written and structurally sane.
    """
    _require_runner_and_config()

    out_dir = tmp_path / "gam_baseline_run"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(RUNNER_PATH),
        "--config",
        str(CONFIG_PATH),
        "--out_dir",
        str(out_dir),
    ]

    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    if proc.returncode != 0:
        raise AssertionError(
            "Baseline runner failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"Return code: {proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}\n"
        )

    expected_files = [
        "config.yaml",
        "git_info.json",
        "metrics.json",
        "summary.txt",
        "evaluation_summary.txt",
        "predictions.csv",
        "gene_ranks.csv",
        "comparison_summary.json",
        "target_gene_ranks.csv",
    ]
    missing = [name for name in expected_files if not (out_dir / name).exists()]
    assert not missing, f"Missing expected outputs: {missing}"

    # Basic content checks for JSON outputs.
    metrics_path = out_dir / "metrics.json"
    comparison_path = out_dir / "comparison_summary.json"
    git_info_path = out_dir / "git_info.json"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    git_info = json.loads(git_info_path.read_text(encoding="utf-8"))

    assert metrics["model_type"] == "gam"
    assert metrics["shared_contract"] is True
    assert metrics["n_genes_total"] >= 1
    assert metrics["n_genes_success"] >= 1
    assert metrics["n_train_samples"] >= 1
    assert metrics["n_test_samples"] >= 1

    assert comparison["model_type"] == "gam"
    assert comparison["shared_contract"] is True
    assert comparison["n_genes"] == metrics["n_genes"]
    assert comparison["n_train_samples"] == metrics["n_train_samples"]
    assert comparison["n_test_samples"] == metrics["n_test_samples"]

    assert "git_head" in git_info
    assert "git_status_porcelain" in git_info

    # Text output checks.
    summary_text = (out_dir / "summary.txt").read_text(encoding="utf-8")
    evaluation_text = (out_dir / "evaluation_summary.txt").read_text(encoding="utf-8")
    assert "GAM baseline summary" in summary_text
    assert "Target markers present" in summary_text
    assert "Evaluation summary" in summary_text
    assert "rmse_mean" in evaluation_text
    assert "mae_mean" in evaluation_text
    assert "r2_mean" in evaluation_text

    # CSV output checks.
    predictions = pd.read_csv(out_dir / "predictions.csv")
    gene_ranks = pd.read_csv(out_dir / "gene_ranks.csv")
    target_gene_ranks = pd.read_csv(out_dir / "target_gene_ranks.csv")

    assert not predictions.empty
    assert not gene_ranks.empty
    assert "gene" in predictions.columns
    assert "age" in predictions.columns
    assert "pred_mean" in predictions.columns
    assert "pred_lower" in predictions.columns
    assert "pred_upper" in predictions.columns

    assert "gene" in gene_ranks.columns
    assert "rank_score" in gene_ranks.columns
    assert "rank" in gene_ranks.columns
    assert gene_ranks["rank"].min() == 1

    assert "gene" in target_gene_ranks.columns
    assert "rank_score" in target_gene_ranks.columns
    assert "group" in target_gene_ranks.columns

    # Sanity check: predictions should cover at least one gene and multiple ages.
    assert predictions["gene"].nunique() >= 1
    assert predictions["age"].nunique() >= 2

    # Ensure the runner actually wrote the artifact directory content and not
    # only an empty shell.
    produced_files = {p.name for p in out_dir.iterdir()}
    for name in expected_files:
        assert name in produced_files, f"Expected artifact not found in output dir: {name}"
