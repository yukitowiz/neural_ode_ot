from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pipeline.visualization import phase_space

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_plot_phase_portrait_timepoint_count_and_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify plot_phase_portrait runs PCA across T=50 timepoints (not G=200 genes)."""
    rng = np.random.default_rng(42)
    T, M, G = 50, 10, 200
    t_vals = np.linspace(-0.5, 74.5, T)
    # Smooth trajectory across T with diverse gene loadings + zero-variance gene check
    base = np.column_stack([np.sin(np.linspace(0, 3.0, T)), np.cos(np.linspace(0, 2.0, T))])
    loadings = rng.normal(size=(2, G))
    mean_traj = base @ loadings
    pred_x_node = mean_traj[:, None, :] + 0.05 * rng.normal(size=(T, M, G))
    pred_x_node[:, :, 0] = 1.25  # zero-variance gene across timepoints

    captured: dict[str, Any] = {}
    orig_subplots = plt.subplots

    def spy_subplots(*args: Any, **kwargs: Any):
        fig, ax = orig_subplots(*args, **kwargs)
        captured["fig"] = fig
        captured["ax"] = ax
        return fig, ax

    def spy_save_plot(fig: plt.Figure, path: str, dpi: int = 300, close: bool = True) -> None:
        # Inspect scatter collections before figure is closed
        ax = captured["ax"]
        offset_counts = [len(col.get_offsets()) for col in ax.collections]
        captured["offset_counts"] = offset_counts
        captured["xlabel"] = ax.get_xlabel()
        captured["ylabel"] = ax.get_ylabel()
        captured["title"] = ax.get_title()
        captured["cbar_labels"] = [a.get_ylabel() for a in fig.axes if a is not ax]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        if close:
            plt.close(fig)

    monkeypatch.setattr(plt, "subplots", spy_subplots)
    monkeypatch.setattr(phase_space, "save_plot", spy_save_plot)

    phase_space.plot_phase_portrait(pred_x_node, str(tmp_path), t_continuous=t_vals)

    out_png = tmp_path / "phase_portrait.png"
    assert out_png.exists()
    assert out_png.stat().st_size > 1000

    # Must have a scatter collection of length T=50, NOT G=200!
    assert 50 in captured["offset_counts"], f"Expected 50 timepoint offsets, got {captured['offset_counts']}"
    assert 200 not in captured["offset_counts"], f"Transpose bug: found 200 gene offsets in {captured['offset_counts']}"
    assert "Age (Years)" in captured["cbar_labels"]


def test_plot_phase_portrait_backward_compat_and_edge_cases(tmp_path: Path) -> None:
    """Verify backward-compatible 2-arg call and safe handling of degenerate inputs."""
    rng = np.random.default_rng(7)
    pred_x_node = rng.normal(size=(20, 4, 30))
    phase_space.plot_phase_portrait(pred_x_node, str(tmp_path))
    out_png = tmp_path / "phase_portrait.png"
    assert out_png.exists() and out_png.stat().st_size > 1000

    # Degenerate T < 2 or G < 2 should return cleanly without raising
    edge_dir = tmp_path / "edge"
    edge_dir.mkdir()
    phase_space.plot_phase_portrait(np.zeros((1, 4, 10)), str(edge_dir))
    phase_space.plot_phase_portrait(np.zeros((10, 4, 1)), str(edge_dir))
    assert not (edge_dir / "phase_portrait.png").exists()


def test_yaml_catalog_zero_phantom_filenames_and_exact_count() -> None:
    """Verify every backticked *.yaml in YAML_CATALOG_AND_PAPER_POSITIONING.md exists on disk and total matches."""
    catalog_path = REPO_ROOT / "YAML_CATALOG_AND_PAPER_POSITIONING.md"
    assert catalog_path.exists(), "YAML_CATALOG_AND_PAPER_POSITIONING.md is missing"
    text = catalog_path.read_text(encoding="utf-8")

    config_root = REPO_ROOT / "experiments" / "configs"
    disk_yamls = sorted(config_root.rglob("*.yaml"))
    disk_rel = {str(p.relative_to(config_root)) for p in disk_yamls}
    disk_names = {p.name for p in disk_yamls}

    backticked_yamls = re.findall(r"`([^`\n]+\.yaml)`", text)
    assert len(backticked_yamls) >= len(disk_yamls)

    missing = [
        fn
        for fn in backticked_yamls
        if fn not in disk_rel and Path(fn).name not in disk_names
    ]
    assert not missing, f"Phantom YAML filenames found in catalog: {missing}"

    # Verify stated total YAML count matches disk
    m = re.search(r"\*\*Total YAML Configurations on Disk\*\*:\s*\*\*(\d+)\*\*", text)
    assert m is not None, "Could not find Total YAML Configurations count in catalog"
    assert int(m.group(1)) == len(disk_yamls)

    # Verify every YAML file on disk appears in the catalog
    for rel in disk_rel:
        assert f"`{rel}`" in text, f"Disk YAML {rel} missing from YAML_CATALOG_AND_PAPER_POSITIONING.md"

    # Verify all 10 new flagship NODE/Poly2 configs are categorized in Tier 1
    t1_section = text.split("## 2. Tier 1:", 1)[1].split("## 3. Tier 2:", 1)[0]
    for cfg in [
        "exp_040_node_donor_holdout_20pct.yaml",
        "exp_041a_node_gap_12_25y.yaml",
        "exp_041c_gap_12_25y_nature2026_poly2.yaml",
        "exp_042_node_midlife_38_52y_holdout.yaml",
        "exp_043_node_celltype_intrinsic_residualized.yaml",
        "exp_044_node_celltype_conditioned_counterfactual.yaml",
        "exp_047_node_random_subsample_50pct.yaml",
        "exp_048_node_late_life_holdout_65y.yaml",
        "exp_sim_02_node_central_gap_ground_truth.yaml",
        "exp_sim_03_node_random_subsample_50pct_ground_truth.yaml",
    ]:
        assert f"`{cfg}`" in t1_section, f"Expected {cfg} in Tier 1 section of catalog"


def _iter_provenance_records(obj: Any):
    """Yield every provenance record dict containing value, source_file, source_key, run_dir."""
    if isinstance(obj, dict):
        if {"value", "source_file", "source_key", "run_dir"}.issubset(obj.keys()):
            yield obj
        else:
            for v in obj.values():
                yield from _iter_provenance_records(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_provenance_records(item)


def _lookup_json(data: dict[str, Any], dotted_key: str) -> tuple[bool, Any]:
    cur: Any = data
    for part in dotted_key.split("."):
        m = re.fullmatch(r"(.+)\[(\d+)\]", part)
        if m:
            key_name, idx = m.group(1), int(m.group(2))
            if isinstance(cur, dict) and key_name in cur and isinstance(cur[key_name], list):
                lst = cur[key_name]
                if 0 <= idx < len(lst):
                    cur = lst[idx]
                    continue
            return False, None
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def test_provenance_tables_exact_numerical_equality() -> None:
    """Re-open every source_file in provenance_tables.json and assert exact match with disk."""
    prov_path = REPO_ROOT / "docs" / "manuscript" / "provenance_tables.json"
    tables_md_path = REPO_ROOT / "docs" / "manuscript" / "auto_generated_tables.md"
    assert prov_path.exists(), "docs/manuscript/provenance_tables.json is missing"
    assert tables_md_path.exists(), "docs/manuscript/auto_generated_tables.md is missing"

    md_text = tables_md_path.read_text(encoding="utf-8")
    for required_heading in [
        "Table M1-1A",
        "Table M1-1B",
        "Table M1-1C",
        "Table M1-2",
        "Table M1-3A",
        "Table M1-3B",
        "Table M1-4A",
        "Table M1-4B",
        "Table M1-4C",
        "Table M1-4D",
        "Table M1-5",
        "Table M1-5B",
        "Table M1-6A",
        "Table M1-6B",
        "Table M1-7A",
        "Table M1-7B",
        "Table M2-1",
        "Table M2-2",
        "Table M2-2C",
        "Table M2-3",
        "Provenance Map",
    ]:
        assert required_heading in md_text

    prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
    records = list(_iter_provenance_records(prov_data))
    assert len(records) > 50, "Expected at least 50 provenance metric records"

    # Verify flagship biological suite & live Oct 20 exp_033 + live R dreamlet (20261122_014405)
    assert "flagship_exp033_biological_suite" in prov_data
    suite = prov_data["flagship_exp033_biological_suite"]
    assert suite["status"] == "COMPLETED"
    for mod_key in [
        "pillar1_9scope_benchmark",
        "pillar2_single_cell_deconvolution",
        "pillar3_disease_gwas_mapping",
        "regional_heterochrony",
        "kegg_deep_analysis",
        "co_dynamic_discovery",
        "leiden_sindy_go",
        "celltype_intrinsic_node_audit",
    ]:
        assert mod_key in suite, f"Missing module {mod_key} in flagship_exp033_biological_suite"

    assert (
        suite["manifest"]["flagship_exp033_dir"]["value"]
        == "exp_033_conditional_node_improved_20261020_115218_821396_position_leiden_integrated"
    )
    m1_1 = prov_data["tables"]["M1_1_core_models_and_ablations"]
    assert (
        m1_1["exp_033_conditional_node_improved"]["run_dir"]
        == "exp_033_conditional_node_improved_20261020_115218_821396_position_leiden_integrated"
    )
    assert (
        m1_1["exp_000_nature2026_dreamlet_baseline"]["run_dir"]
        == "exp_000_nature2026_dreamlet_baseline_20261122_014405_843056_position_leiden_integrated"
    )

    # Verify Phase 2 P0 gate audit fixes & legacy labels
    m2_1 = prov_data["tables"]["M2_1_branched_and_bifurcation_audit"]
    logage_gate = m2_1["exp_036_branched_sb_logage_improved"]["gate_audit"]
    assert np.isclose(logage_gate["clamp_hi"], 52.7896, atol=1e-4)
    assert logage_gate["pegged_at_clamp_hi"] is True
    assert logage_gate["bifurcation_detected"] is False
    assert "(Legacy pre-fix Oct 20)" in m2_1["exp_036_branched_sb_improved"]["label"]
    assert "(Legacy pre-fix Oct 20)" in m2_1["exp_039_conditional_branched_sb_improved"]["label"]
    assert "exp_sim_04_bifurcating_ground_truth" in m2_1
    assert "exp_sim_04_bifurcating_ground_truth" in prov_data["tables"]["M1_2_simulation_ground_truth"]
    assert prov_data["tables"]["M2_2_bimodality_regional_module_audit"]["status"] == "COMPLETED"

    json_cache: dict[Path, dict[str, Any]] = {}
    csv_cache: dict[Path, list[dict[str, str]]] = {}

    for rec in records:
        src_rel = rec["source_file"]
        src_key = rec["source_key"]
        run_dir = rec["run_dir"]
        val = rec["value"]

        src_path = REPO_ROOT / src_rel
        assert src_path.exists(), f"Missing source_file: {src_rel}"
        assert run_dir in src_rel, f"run_dir {run_dir} does not match source_file {src_rel}"

        if src_path.suffix == ".json":
            if src_path not in json_cache:
                json_cache[src_path] = json.loads(src_path.read_text(encoding="utf-8"))
            found, disk_val = _lookup_json(json_cache[src_path], src_key)
            if val is None:
                assert (not found) or (disk_val is None) or (
                    isinstance(disk_val, float) and math.isnan(disk_val)
                ), f"Expected None/NaN for {src_rel}:{src_key}, got {disk_val}"
            else:
                assert found, f"Key {src_key} missing in {src_rel}"
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    assert np.isclose(float(val), float(disk_val), rtol=1e-12, atol=1e-12), (
                        f"Mismatch at {src_rel}:{src_key}: table={val} vs disk={disk_val}"
                    )
                else:
                    assert val == disk_val
        elif src_path.suffix == ".csv":
            if src_path not in csv_cache:
                with src_path.open("r", encoding="utf-8", newline="") as f:
                    csv_cache[src_path] = list(csv.DictReader(f))
            m = re.fullmatch(r"row\[(\d+)\]\.(.+)", src_key)
            assert m is not None, f"Unexpected CSV source_key format: {src_key}"
            row_idx, col = int(m.group(1)), m.group(2)
            rows = csv_cache[src_path]
            assert row_idx < len(rows) and col in rows[row_idx]
            raw_disk = rows[row_idx][col]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                assert np.isclose(float(val), float(raw_disk), rtol=1e-12, atol=1e-12)
            else:
                assert str(val) == raw_disk
        else:
            pytest.fail(f"Unsupported source_file suffix: {src_path}")


def test_verify_manuscript_provenance_passes_on_generated_tables() -> None:
    """verify_manuscript_provenance.py must pass cleanly on auto_generated_tables.md + catalog + JSON."""
    from scripts import verify_manuscript_provenance as vmp

    code, errors, stats = vmp.verify_all(
        manuscript_paths=[REPO_ROOT / "docs" / "manuscript" / "auto_generated_tables.md"],
        repo_root=REPO_ROOT,
        catalog_path=REPO_ROOT / "YAML_CATALOG_AND_PAPER_POSITIONING.md",
        provenance_json_path=REPO_ROOT / "docs" / "manuscript" / "provenance_tables.json",
    )
    assert code == 0, f"Expected pass, got errors: {errors}"
    assert errors == []
    assert stats["provenance_records"] > 50


def test_verify_manuscript_provenance_catches_phantom_yaml_and_banned_claims(tmp_path: Path) -> None:
    """Verify phantom YAMLs and debunked legacy errors are caught with exact file:line diagnostics."""
    from scripts import verify_manuscript_provenance as vmp

    bad_md = tmp_path / "bad_manuscript.md"
    bad_md.write_text(
        "\n".join(
            [
                "# Synthetic Bad Manuscript",
                "We used `exp_999_phantom_config.yaml` for validation.",
                "Top TFs were JUN, CREB1, FOS with 41.5% reduction and 99.8% coverage.",
                "Also 6.5035 and 0.22% and Lyapunov exponent and discrete late-life transcriptomic bifurcation at 70.75.",
                "Legacy artifacts: 95.83%, 16D FiLM, and 20261006_185924.",
            ]
        ),
        encoding="utf-8",
    )

    code, errors, _ = vmp.verify_all(
        manuscript_paths=[bad_md],
        repo_root=REPO_ROOT,
    )
    assert code != 0
    joined = "\n".join(errors)
    assert "exp_999_phantom_config.yaml" in joined
    for pat in [
        "JUN, CREB1, FOS",
        "41.5%",
        "99.8%",
        "6.5035",
        "0.22%",
        "Lyapunov exponent",
        "discrete late-life transcriptomic bifurcation at 70.75",
        "95.83%",
        "16D FiLM",
        "20261006_185924",
    ]:
        assert pat in joined

    # Explicitly annotated Correction/Debunked warning block should be permitted
    annotated_md = tmp_path / "annotated_correction.md"
    annotated_md.write_text(
        "\n".join(
            [
                "# Annotated Correction Note",
                "> [!WARNING] Correction / Debunked Legacy Claims",
                "> Earlier drafts erroneously reported JUN, CREB1, FOS, 41.5%, 6.5035, 0.22%,",
                "> Lyapunov exponent, discrete late-life transcriptomic bifurcation at 70.75, 99.8%,",
                "> 95.83%, 16D FiLM, and 20261006_185924.",
            ]
        ),
        encoding="utf-8",
    )
    code_ok, errors_ok, _ = vmp.verify_all(
        manuscript_paths=[annotated_md],
        repo_root=REPO_ROOT,
    )
    assert code_ok == 0, f"Correction/Debunked warning block should pass, got: {errors_ok}"


def test_verify_manuscript_provenance_catches_wrong_table_numbers(tmp_path: Path) -> None:
    """Verify Markdown table numeric verification passes rounded valid metrics and rejects wrong numbers."""
    from scripts import verify_manuscript_provenance as vmp

    prov_data = json.loads(
        (REPO_ROOT / "docs" / "manuscript" / "provenance_tables.json").read_text(encoding="utf-8")
    )
    m40 = prov_data["tables"]["M1_1_core_models_and_ablations"]["exp_040_ablation_donor_holdout_20pct"]["metrics"]
    emd_rounded = f"{m40['emd']['value']:.2f}"
    cov_rounded = f"{100.0 * m40['holdout_coverage_95']['value']:.2f}%"

    good_table = tmp_path / "good_table.md"
    good_table.write_text(
        "\n".join(
            [
                "| Experiment ID | Label | EMD | Cov |",
                "| :--- | :--- | :---: | :---: |",
                f"| `exp_040_ablation_donor_holdout_20pct` | 20% Donor Holdout | {emd_rounded} | {cov_rounded} |",
            ]
        ),
        encoding="utf-8",
    )
    code_good, errs_good, _ = vmp.verify_all(manuscript_paths=[good_table], repo_root=REPO_ROOT)
    assert code_good == 0, f"Expected valid rounded table to pass, got: {errs_good}"

    bad_table = tmp_path / "bad_table.md"
    bad_table.write_text(
        "\n".join(
            [
                "| Experiment ID | Label | EMD | Cov |",
                "| :--- | :--- | :---: | :---: |",
                "| `exp_040_ablation_donor_holdout_20pct` | 20% Donor Holdout | 0.9999 | 88.88% |",
            ]
        ),
        encoding="utf-8",
    )
    code_bad, errs_bad, _ = vmp.verify_all(manuscript_paths=[bad_table], repo_root=REPO_ROOT)
    assert code_bad != 0
    joined_bad = "\n".join(errs_bad)
    assert "0.9999" in joined_bad
    assert "88.88%" in joined_bad

    # Verify biological suite table verification catches wrong numbers in Pillar 1 / Leiden+SINDy
    bad_suite_table = tmp_path / "bad_suite_table.md"
    bad_suite_table.write_text(
        "\n".join(
            [
                "## Table M1-1B: Pillar 1 Complete 9-Scope Zero-Shot vs. Per-Region Refit Benchmark",
                "| Model (Scope Mode) | `GLOBAL` | `DFC` | `CB` | 8-Reg Mean EMD |",
                "| :--- | :---: | :---: | :---: | :---: |",
                "| `Cond-OT-NODE (exp_033, Zero-Shot)` | 0.1234 | 0.3358 | 0.2645 | 0.3266 |",
            ]
        ),
        encoding="utf-8",
    )
    code_suite_bad, errs_suite_bad, _ = vmp.verify_all(manuscript_paths=[bad_suite_table], repo_root=REPO_ROOT)
    assert code_suite_bad != 0
    assert "0.1234" in "\n".join(errs_suite_bad)


def test_verify_manuscript_provenance_missing_files_flag(tmp_path: Path) -> None:
    """Missing manuscript fails by default, but is skipped cleanly with --allow-missing."""
    from scripts import verify_manuscript_provenance as vmp

    missing = tmp_path / "does_not_exist.md"
    code_strict, errs_strict, _ = vmp.verify_all(
        manuscript_paths=[missing],
        repo_root=REPO_ROOT,
        allow_missing=False,
    )
    assert code_strict != 0
    assert any("does not exist" in e for e in errs_strict)

    code_allow, errs_allow, _ = vmp.verify_all(
        manuscript_paths=[missing],
        repo_root=REPO_ROOT,
        allow_missing=True,
    )
    assert code_allow == 0, f"Expected allow_missing=True to pass, got: {errs_allow}"


def test_gap_closure_suite_and_suite7810_provenance(tmp_path: Path) -> None:
    """Verify gap_closure_suite & Suite 7/8/10 ablations exist in provenance_tables.json and are strictly verified."""
    from scripts import verify_manuscript_provenance as vmp

    prov_data = json.loads(
        (REPO_ROOT / "docs" / "manuscript" / "provenance_tables.json").read_text(encoding="utf-8")
    )

    # 1. Verify all 4 Suite 7/8/10 architecture ablations in M1-1A & provenance_map
    expected_suite_dirs = {
        "exp_suite7_ae_timeaware_improved": "exp_suite7_ae_timeaware_improved_20261020_151029_889240_position_leiden_integrated",
        "exp_suite7_ae_timeaware_mlp_improved": "exp_suite7_ae_timeaware_mlp_improved_20261020_210204_989491_position_leiden_integrated",
        "exp_suite8_model_phoenix_improved": "exp_suite8_model_phoenix_improved_20261011_213444_2391520_position_leiden_integrated",
        "exp_suite10_binn_reactome_improved": "exp_suite10_binn_reactome_improved_20261012_034340_2485757_position_leiden_integrated",
    }
    m1_1 = prov_data["tables"]["M1_1_core_models_and_ablations"]
    pmap = prov_data["provenance_map"]
    for exp_id, expected_dir in expected_suite_dirs.items():
        assert exp_id in m1_1 and m1_1[exp_id]["status"] == "COMPLETED"
        assert m1_1[exp_id]["run_dir"] == expected_dir
        assert exp_id in pmap and pmap[exp_id]["run_dir"] == expected_dir

    # 2. Verify gap_closure_suite modules and key facts
    assert "gap_closure_suite" in prov_data
    gc = prov_data["gap_closure_suite"]
    assert gc["status"] == "COMPLETED"
    for mod in [
        "regional_mse_trap",
        "kegg_4pattern",
        "leiden_vs_kmeans_umap",
        "multimetric_clustermap",
        "go_enrichment",
        "legacy_reconciliation",
    ]:
        assert mod in gc, f"Missing module {mod} in gap_closure_suite"

    assert gc["kegg_4pattern"]["late_life_rebound_audit"]["positive_mean_rebound_pathway_scope_count"]["value"] == 0
    assert gc["kegg_4pattern"]["late_life_rebound_audit"]["positive_mean_rebound_ieg_scope_count"]["value"] == 14
    lp2 = gc["legacy_reconciliation"]["legacy_part2_bimodality_reconciliation"]
    assert lp2["n_reg_resid_significant_bimodal"]["value"] == 0
    assert len(lp2["records"]) == 10
    assert all(r["reg_resid_significant_bimodal"]["value"] is False for r in lp2["records"])

    # 3. Verify Stage 4 catches wrong numbers in M1-1C, M1-4D, M1-5B, M2-2C
    bad_gc = tmp_path / "bad_gap_closure.md"
    bad_gc.write_text(
        "\n".join(
            [
                "## Table M1-1C: Regional MSE vs. Global EMD \"Cerebellar Bias Trap\" Matrix",
                "| Model | Global EMD | Global Smoothness |",
                "| :--- | :---: | :---: |",
                "| `Cond-OT-NODE (exp_033)` | 0.9999 | 5.7270 |",
                "",
                "## Table M1-4D: Honest Late-Life Rebound Audit",
                "| Scope | Pathway | 45-55y Mean |",
                "| :---: | :--- | :---: |",
                "| `GLOBAL` | `long_term_potentiation` | 0.8888 |",
                "",
                "### M1-5B(i): Leiden 14 vs. K-means 14 Manifold Ablation",
                "| Partition | Clusters (K) | Silhouette (L1 3k) | Calinski-Harabasz (3k) |",
                "| :--- | :---: | :---: | :---: |",
                "| `Leiden 14` | 14 | 0.7777 | 1039.61 |",
                "",
                "### Table M2-2C: Legacy Part 2 Gene-Level Bimodality Reconciliation",
                "| Gene | Age Cutoff | n | Raw BC | Reg-Resid BC |",
                "| :--- | :---: | :---: | :---: | :---: |",
                "| `PDE4B` | >=45y | 1816 | 0.3098 | 0.6666 |",
            ]
        ),
        encoding="utf-8",
    )
    code_bad, errs_bad, _ = vmp.verify_all(manuscript_paths=[bad_gc], repo_root=REPO_ROOT)
    assert code_bad != 0
    joined = "\n".join(errs_bad)
    for fake in ("0.9999", "0.8888", "0.7777", "0.6666"):
        assert fake in joined, f"Expected fake number {fake} to be caught, got: {joined}"


