#!/usr/bin/env python3
"""
tests/test_paper_reproducibility_pipeline.py

Unit and integration tests for the reusable, swappable paper reproducibility
pipeline:
  - `pipeline/paper_manifest.py` + `experiments/paper_manifest.yaml`
  - Module 8 cell-type intrinsic audit parity in `scripts/run_flagship_exp033_biological_suite.py`
  - Registry, `--list`, `--only`, and provenance merge in `scripts/generate_m1_m2_publication_figures.py`
  - Master orchestrator `scripts/run_paper_pipeline.py` (`--list-stages`, `--stages preflight`, `--dry-run`)
  - Portable relative-link & internal figure-anchor hygiene (`scripts/sanitize_markdown_links.py`)
  - 24-figure coverage in `figures/paper/README_FIGURE_REPRODUCIBILITY.md`
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.paper_manifest import PaperManifest
from scripts.generate_m1_m2_publication_figures import FIGURE_REGISTRY, GROUP_ALIASES
from scripts.sanitize_markdown_links import audit_markdown_links


def test_paper_manifest_validates_all_runs_in_manifest_and_latest_modes():
    """All configured runs and canonical inputs resolve cleanly for BOTH v2 (default) and v1."""
    for man_path in (None, REPO_ROOT / "v1" / "paper_manifest.yaml"):
        m_pinned = PaperManifest.load(manifest_path=man_path, resolve_mode="manifest")
        rep_pinned = m_pinned.validate_all()
        assert rep_pinned["ok"] is True, f"Manifest validation failed ({man_path}): {rep_pinned}"
        assert rep_pinned["n_runs_resolved"] == rep_pinned["n_runs_configured"]
        assert rep_pinned["n_runs_configured"] >= 52

        m_latest = PaperManifest.load(manifest_path=man_path, resolve_mode="latest")
        rep_latest = m_latest.validate_all()
        assert rep_latest["ok"] is True, f"Latest validation failed ({man_path}): {rep_latest}"
        assert rep_latest["n_runs_resolved"] == rep_latest["n_runs_configured"]


def test_paper_manifest_cli_overrides_and_missing_run_diagnostics():
    """Verify `--set` overrides for paths/aliases/runs and clear missing-run errors."""
    m = PaperManifest.load(
        overrides=[
            "paths.figures_output_dir=figures/paper_sandbox_unit",
            "flagship_node=auto",
        ]
    )
    assert m.get_path("figures_output_dir") == REPO_ROOT / "figures" / "paper_sandbox_unit"
    resolved_flagship = m.resolve_run("flagship_node", require_ckpt=True, subdir="global")
    assert resolved_flagship.is_dir()
    assert (resolved_flagship / "global" / "checkpoints" / "pred_x_samples.pt").exists()

    # Invalid pinned run should raise a descriptive FileNotFoundError
    m_bad = PaperManifest.load(overrides=["runs.exp_033_conditional_node_improved=nonexistent_run_dir_xyz"])
    with pytest.raises(FileNotFoundError, match="nonexistent_run_dir_xyz"):
        m_bad.resolve_run("flagship_node")


def test_figure_registry_matches_all_31_disk_figures_and_provenance():
    """All 31 publication figures are registered, exist on disk, and appear in figure_provenance.json."""
    assert len(FIGURE_REGISTRY) == 31
    ids = [entry["id"] for entry in FIGURE_REGISTRY]
    assert len(set(ids)) == 31

    for alias in ("all", "m1", "m1_main", "m1_ed", "m2", "m2_main", "m2_ed", "options"):
        assert alias in GROUP_ALIASES

    for fig_root in (REPO_ROOT / "v2" / "figures" / "paper", REPO_ROOT / "v1" / "figures" / "paper"):
        prov_path = fig_root / "figure_provenance.json"
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        prov_ids = set(prov["figures"].keys())
        assert set(ids) == prov_ids, f"Figure ID mismatch in {prov_path}"

        for entry in FIGURE_REGISTRY:
            png_path = fig_root / entry["rel_path"]
            assert png_path.exists(), f"Missing registered figure on disk: {png_path}"
            assert png_path.stat().st_size > 10_000


def test_sandbox_partial_figure_rebuild_and_provenance_merge(tmp_path: Path):
    """Regenerating two individual figures into tmp_path merges figure_provenance.json cleanly."""
    fig_script = str(REPO_ROOT / "scripts" / "generate_m1_m2_publication_figures.py")
    r1 = subprocess.run(
        [sys.executable, fig_script, "--only", "M1_Fig1", "--out-dir", str(tmp_path), "--dpi", "90"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "M1_Fig1_Workflow_and_Paradigm_Architecture.png" in r1.stdout
    assert (tmp_path / "M1" / "M1_Fig1_Workflow_and_Paradigm_Architecture.png").exists()

    r2 = subprocess.run(
        [sys.executable, fig_script, "--only", "OptA", "--out-dir", str(tmp_path), "--dpi", "90"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OptA_KEGG_Empirical_LeadLag_and_Precedence.png" in r2.stdout
    assert (tmp_path / "options" / "OptA_KEGG_Empirical_LeadLag_and_Precedence.png").exists()
    # First figure must NOT have been deleted by second partial rebuild
    assert (tmp_path / "M1" / "M1_Fig1_Workflow_and_Paradigm_Architecture.png").exists()

    prov = json.loads((tmp_path / "figure_provenance.json").read_text(encoding="utf-8"))
    assert set(prov["figures"].keys()) == {"M1_Fig1", "OptA"}
    assert prov["resolve_mode"] == "manifest"


def test_module8_celltype_intrinsic_audit_exact_parity(tmp_path: Path):
    """Module 8 reproduces outputs/flagship_exp033/celltype_intrinsic_node_audit.json identically."""
    bio_script = str(REPO_ROOT / "scripts" / "run_flagship_exp033_biological_suite.py")
    subprocess.run(
        [sys.executable, bio_script, "--modules", "8", "--out-dir", str(tmp_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    new_audit = json.loads((tmp_path / "celltype_intrinsic_node_audit.json").read_text(encoding="utf-8"))
    ref_audit = json.loads(
        (REPO_ROOT / "v2" / "outputs" / "flagship_exp033" / "celltype_intrinsic_node_audit.json").read_text(encoding="utf-8")
    )
    assert new_audit["reference_run_dir"] == ref_audit["reference_run_dir"]
    assert set(new_audit["comparisons"].keys()) == set(ref_audit["comparisons"].keys())
    for k, ref_vals in ref_audit["comparisons"].items():
        new_vals = new_audit["comparisons"][k]
        for mk, rv in ref_vals.items():
            nv = new_vals[mk]
            if isinstance(rv, float):
                assert nv == pytest.approx(rv, abs=1e-10)
            else:
                assert nv == rv


def test_pillar1_qualitative_audit_exact_parity(tmp_path: Path):
    """generate_qualitative_and_holdout_audits.py --only pillar1 reproduces the 63x22 CSV identically."""
    import numpy as np
    import pandas as pd

    audit_script = str(REPO_ROOT / "scripts" / "generate_qualitative_and_holdout_audits.py")
    subprocess.run(
        [sys.executable, audit_script, "--only", "pillar1", "--out-dir", str(tmp_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    ref_df = pd.read_csv(
        REPO_ROOT / "v2" / "outputs" / "flagship_exp033" / "pillar1_qualitative_and_metric_validity_audit.csv"
    )
    new_df = pd.read_csv(tmp_path / "pillar1_qualitative_and_metric_validity_audit.csv")
    assert list(ref_df.columns) == list(new_df.columns)
    assert ref_df.shape == new_df.shape == (63, 22)
    for col in ref_df.columns:
        if pd.api.types.is_numeric_dtype(ref_df[col]):
            diff = float(np.max(np.abs(ref_df[col].to_numpy(dtype=np.float64) - new_df[col].to_numpy(dtype=np.float64))))
            assert diff <= 1e-12, f"Column {col} mismatch: max_abs_diff={diff}"
        else:
            assert (ref_df[col].astype(str) == new_df[col].astype(str)).all()


def test_master_pipeline_orchestrator_preflight_and_dry_run(tmp_path: Path):
    """Master pipeline orchestrator passes preflight and dry-run in latest mode without mutating outputs."""
    orch = str(REPO_ROOT / "scripts" / "run_paper_pipeline.py")
    res_stages = subprocess.run(
        [sys.executable, orch, "--list-stages"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    for stage in (
        "preflight",
        "bimodality",
        "bio",
        "gap",
        "audits",
        "reg_audit",
        "discovery",
        "kegg",
        "granger",
        "collectri",
        "tf_perturbation",
        "aux_audits",
        "catalog",
        "figures",
        "verify",
    ):
        assert stage in res_stages.stdout

    rec_path = tmp_path / "preflight_record.json"
    res_pre = subprocess.run(
        [sys.executable, orch, "--only", "preflight", "--record-json", str(rec_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Status        : PASS" in res_pre.stdout
    assert rec_path.exists()
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec["overall_exit_code"] == 0

    res_dry = subprocess.run(
        [sys.executable, orch, "--dry-run", "--resolve-mode", "latest"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    for expected_script in (
        "generate_qualitative_and_holdout_audits.py",
        "run_exp033_regulatory_audit_and_tf_perturbation.py",
        "run_systematic_plasticity_discovery.py",
        "run_kegg_comprehensive_experiments.py",
        "run_granger_surrogate_and_flow_audit.py",
        "run_collectri_regulatory_audit.py",
        "run_tf_perturbation_sensitivity_audit.py",
        "generate_m1_m2_publication_figures.py",
        "verify_manuscript_provenance.py",
    ):
        assert expected_script in res_dry.stdout


def test_markdown_link_hygiene_and_readme_24_figure_coverage():
    """Zero file:// URIs, zero broken links, and full figure coverage in the reproducibility README."""
    targets = [
        REPO_ROOT / "v2" / "docs" / "manuscript" / "M1_manuscript_core_lifelong_dynamics.md",
        REPO_ROOT / "v2" / "docs" / "manuscript" / "M2_manuscript_branched_bifurcation_extension.md",
        REPO_ROOT / "v2" / "docs" / "paper_storyline_and_yaml_positioning_blueprint.md",
        REPO_ROOT / "plans" / "20261227_110000_OPEN_ISSUES_AND_REMAINING_ITEMS.md",
        REPO_ROOT / "plans" / "20261227_110000_REEXPERIMENTS_AND_VALIDATION_BACKLOG.md",
        REPO_ROOT / "v2" / "figures" / "paper" / "README_FIGURE_REPRODUCIBILITY.md",
        REPO_ROOT / "v1" / "figures" / "paper" / "README_FIGURE_REPRODUCIBILITY.md",
    ]
    for p in targets:
        errs = audit_markdown_links(p, REPO_ROOT)
        assert errs == [], f"Markdown link errors in {p}: {errs}"

    for readme_path in (
        REPO_ROOT / "v2" / "figures" / "paper" / "README_FIGURE_REPRODUCIBILITY.md",
        REPO_ROOT / "v1" / "figures" / "paper" / "README_FIGURE_REPRODUCIBILITY.md",
    ):
        readme_text = readme_path.read_text(encoding="utf-8")
        for entry in FIGURE_REGISTRY:
            assert entry["id"] in readme_text, f"Missing figure ID {entry['id']} in {readme_path}"
            assert entry["rel_path"] in readme_text, f"Missing figure path {entry['rel_path']} in {readme_path}"
