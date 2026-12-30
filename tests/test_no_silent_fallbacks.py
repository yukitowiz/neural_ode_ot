from __future__ import annotations

import ast
import json
import logging
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_ROOT = REPO_ROOT / "pipeline"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
RUNNERS_ROOT = REPO_ROOT / "runners"
TOOLS_ROOT = REPO_ROOT / "experiments" / "tools"

LEGACY_ARCHIVAL_SCRIPTS = {
    "apply_slide_generator_enhancements.py",
    "export_all_regions_summary.py",
    "fix_en_v5_report.py",
    "fix_kmeans_umap_overlay.py",
    "generate_batch_markdown_summary.py",
    "generate_nature2026_integrated_report.py",
    "generate_v5_marp_slides.py",
    "generate_v5_marp_slides_comprehensive.py",
    "generate_v5_report.py",
    "patch_report_umap_kmeans_comparison.py",
    "patch_report_umap_kmeans_comparison_en.py",
    "patch_slide_generator_v5.py",
    "regenerate_kinematic_umap_overlays.py",
    "run_celltype_deconvolution.py",
    "run_disease_risk_mapping.py",
    "update_report_v5_sindy_discovery_go.py",
    "update_report_v5_sindy_discovery_go_en.py",
    "update_slide_generator_v5_full.py",
    "update_v5_report_paradigms.py",
}


def _iter_non_viz_pipeline_files() -> list[Path]:
    return sorted(
        p for p in PIPELINE_ROOT.rglob("*.py")
        if "visualization" not in p.parts
    )


def _iter_active_script_files() -> list[Path]:
    return sorted(
        p for p in SCRIPTS_ROOT.glob("*.py")
        if p.name not in LEGACY_ARCHIVAL_SCRIPTS
    )


def _iter_runner_files() -> list[Path]:
    return sorted(RUNNERS_ROOT.rglob("*.py"))


def _iter_tool_files() -> list[Path]:
    return sorted(TOOLS_ROOT.rglob("*.py"))


def _handler_has_exempt_comment(lines: list[str], handler: ast.ExceptHandler) -> bool:
    start = max(0, handler.lineno - 1)
    end = min(len(lines), getattr(handler, "end_lineno", handler.lineno))
    return any("NO-SILENT-FALLBACK-EXEMPT:" in lines[i] for i in range(start, end))


def _handler_is_trivially_silent(body: list[ast.stmt]) -> bool:
    if len(body) == 1:
        stmt = body[0]
        if isinstance(stmt, (ast.Pass, ast.Continue)):
            return True
        if isinstance(stmt, ast.Return):
            val = stmt.value
            if val is None or isinstance(val, ast.Constant):
                return True
    return False


def _handler_has_loud_action(body: list[ast.stmt]) -> bool:
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Raise):
                return True
            if isinstance(node, ast.Call):
                func = node.func
                attr_name = ""
                if isinstance(func, ast.Name):
                    attr_name = func.id
                elif isinstance(func, ast.Attribute):
                    attr_name = func.attr
                if attr_name in {
                    "report_status",
                    "print",
                    "warn",
                    "info",
                    "warning",
                    "error",
                    "exception",
                    "critical",
                }:
                    return True
    return False


def _scan_files_for_silent_except_handlers(files: list[Path]) -> list[str]:
    violations: list[str] = []
    for py_file in files:
        src = py_file.read_text(encoding="utf-8")
        lines = src.splitlines()
        tree = ast.parse(src, filename=str(py_file))
        rel = py_file.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if node.type is None:
                violations.append(f"{rel}:{node.lineno}: bare 'except:' is forbidden")
                continue
            if _handler_has_exempt_comment(lines, node):
                continue
            if _handler_is_trivially_silent(node.body):
                violations.append(
                    f"{rel}:{node.lineno}: except block is trivially silent (pass/continue/return const)"
                )
                continue
            if not _handler_has_loud_action(node.body):
                violations.append(
                    f"{rel}:{node.lineno}: except block has no logger/warnings/print/report_status/raise"
                )
    return violations


def test_ast_no_silent_except_handlers_in_pipeline():
    """Static AST guardrail banning bare or silent except blocks in non-viz pipeline/."""
    pipeline_files = _iter_non_viz_pipeline_files()
    assert len(pipeline_files) >= 35, f"Expected >=35 non-viz pipeline files, found {len(pipeline_files)}"
    violations = _scan_files_for_silent_except_handlers(pipeline_files)
    assert not violations, "Silent except handlers found:\n" + "\n".join(violations)


def test_ast_no_silent_except_handlers_in_active_scripts():
    """Static AST guardrail banning bare or silent except blocks in all active scripts/."""
    active_scripts = _iter_active_script_files()
    assert len(active_scripts) >= 30, f"Expected >=30 active scripts, found {len(active_scripts)}"
    violations = _scan_files_for_silent_except_handlers(active_scripts)
    assert not violations, "Silent except handlers found in active scripts:\n" + "\n".join(violations)


def test_ast_no_silent_except_handlers_in_runners_and_tools():
    """Static AST guardrail banning bare or silent except blocks in runners/ and experiments/tools/."""
    runner_files = _iter_runner_files()
    tool_files = _iter_tool_files()
    assert len(runner_files) >= 10, f"Expected >=10 runner files, found {len(runner_files)}"
    assert len(tool_files) >= 17, f"Expected >=17 tool files, found {len(tool_files)}"
    violations = _scan_files_for_silent_except_handlers(runner_files + tool_files)
    assert not violations, "Silent except handlers found in runners/tools:\n" + "\n".join(violations)


def test_regulatory_priors_no_silent_all_tf_fallback(caplog):
    from pipeline.analysis.perturbation import (
        evaluate_regulatory_prior_enrichment,
        load_curated_regulatory_priors,
    )

    caplog.set_level(logging.INFO)

    # 1. Normal path with curated TF -> target matches
    genes_ok = ["CREB1", "BDNF", "ARC", "EGR1", "SYN1"]
    caplog.clear()
    prior_ok = load_curated_regulatory_priors(genes_ok, tf_list_path="nonexistent_tf.txt")
    assert prior_ok["status"] == "NORMAL"
    assert prior_ok["fallback_used"] is False
    assert prior_ok["n_prior_edges"] > 0
    assert "[STATUS: NORMAL]" in caplog.text

    # 2. Zero-hit curated/pathway genes (TF present, but 0 matched edges)
    genes_zero = ["CREB1", "SOX11", "HLF", "DCX", "CDK5R2"]
    caplog.clear()
    prior_empty = load_curated_regulatory_priors(genes_zero, tf_list_path="nonexistent_tf.txt")
    assert prior_empty["prior_adj"].sum() == 0.0
    assert prior_empty["fallback_used"] is False
    assert prior_empty["status"] == "EMPTY_PRIOR"
    assert "[STATUS: DEGRADED]" in caplog.text

    score_mat = np.ones((len(genes_zero), len(genes_zero)), dtype=np.float64)
    caplog.clear()
    enr_skip = evaluate_regulatory_prior_enrichment(
        score_mat, genes_zero, tf_list_path="nonexistent_tf.txt", n_permutations=20
    )
    assert enr_skip["status"] == "SKIPPED"
    assert enr_skip["fallback_used"] is False
    assert np.isnan(enr_skip["prior_fold_enrichment"])
    assert np.isnan(enr_skip["prior_precision_at_k"])
    assert "[STATUS: SKIPPED]" in caplog.text

    # 3. Explicit opt-in all-TF fallback
    caplog.clear()
    prior_optin = load_curated_regulatory_priors(
        genes_zero,
        tf_list_path="nonexistent_tf.txt",
        allow_tf_all_targets_fallback=True,
    )
    assert prior_optin["fallback_used"] is True
    assert prior_optin["status"] == "DEGRADED"
    assert prior_optin["prior_mode"] == "fallback_tf_all_targets"
    assert prior_optin["prior_adj"].sum() > 0.0
    assert "[STATUS: DEGRADED | FALLBACK]" in caplog.text


def test_insilico_tf_perturbation_refuses_silent_non_tf_substitution(caplog):
    from pipeline.analysis.perturbation import run_insilico_tf_perturbation
    from pipeline.core.models import VectorFieldNet

    caplog.set_level(logging.INFO)
    torch.manual_seed(0)
    vf = VectorFieldNet(dim=4)
    x_obs = torch.randn(12, 4)
    t_obs = torch.linspace(20.0, 60.0, 12)
    t_cont = torch.linspace(20.0, 60.0, 10)
    non_tf_genes = ["NON_TF_A", "NON_TF_B", "NON_TF_C", "NON_TF_D"]

    with pytest.raises(ValueError, match="No known TFs matched"):
        run_insilico_tf_perturbation(
            ae_model=None,
            node_model=vf,
            x_obs=x_obs,
            t_obs=t_obs,
            t_continuous=t_cont,
            gene_names=non_tf_genes,
            tf_list_path="nonexistent_tf.txt",
        )

    caplog.clear()
    res_optin = run_insilico_tf_perturbation(
        ae_model=None,
        node_model=vf,
        x_obs=x_obs,
        t_obs=t_obs,
        t_continuous=t_cont,
        gene_names=non_tf_genes,
        tf_list_path="nonexistent_tf.txt",
        allow_non_tf_fallback=True,
        top_n_tfs=2,
    )
    assert res_optin["fallback_used"] is True
    assert res_optin["candidate_selection_mode"] == "fallback_top_aging_genes"
    assert all(row["is_tf"] is False for row in res_optin["ranking"])
    assert "[STATUS: DEGRADED | FALLBACK]" in caplog.text


def test_deconvolution_no_silent_uniform_or_fake_retention(caplog):
    from pipeline.core.deconvolution import (
        estimate_celltype_proportions,
        evaluate_intrinsic_plasticity_retention,
    )

    caplog.set_level(logging.INFO)
    expr = np.random.RandomState(0).randn(10, 4)

    # Zero matched markers -> raises ValueError by default
    with pytest.raises(ValueError, match="0 cell-type marker genes matched"):
        estimate_celltype_proportions(expr, ["G0", "G1", "G2", "G3"])

    # Normal markers -> [STATUS: NORMAL]
    caplog.clear()
    markers = {"Excitatory": ["G0", "G1"], "Astrocyte": ["G2", "G3"]}
    props, names = estimate_celltype_proportions(expr, ["G0", "G1", "G2", "G3"], markers=markers)
    assert props.shape == (10, 2)
    assert names == ["Excitatory", "Astrocyte"]
    assert "[STATUS: NORMAL]" in caplog.text

    # Constant / zero-slope signals -> NaN (never 1.0) + [STATUS: DEGRADED]
    caplog.clear()
    t_grid = np.linspace(0.0, 60.0, 10)
    const_traj = np.ones((10, 3), dtype=np.float64)
    ret = evaluate_intrinsic_plasticity_retention(
        raw_traj=const_traj,
        intrinsic_traj=const_traj,
        t_grid=t_grid,
        gene_names=["BDNF", "ARC", "GRIN1"],
        pathways={"ltp": {"genes": ["BDNF", "ARC"]}},
    )
    assert np.isnan(ret["intrinsic_plasticity_slope_retention"])
    assert np.isnan(ret["intrinsic_trajectory_concordance"])
    assert "[STATUS: DEGRADED" in caplog.text


def test_binned_metrics_insufficient_bins_returns_nan(caplog):
    from pipeline.core.evaluation import compute_binned_trajectory_metrics

    caplog.set_level(logging.INFO)
    caplog.clear()
    res = compute_binned_trajectory_metrics(
        mean_pred_x=np.array([[1.0, 2.0], [1.5, 2.5]]),
        t_continuous=np.array([20.0, 40.0]),
        x_obs=np.array([[1.0, 2.0], [1.1, 2.1]]),
        t_obs=np.array([30.0, 30.0]),
        num_bins=10,
    )
    assert res["status"] == "INSUFFICIENT_BINS"
    assert np.isnan(res["mse_binned"])
    assert np.isnan(res["r_binned_median"])
    assert np.isnan(res["r2_binned_median"])
    assert "[STATUS: DEGRADED" in caplog.text


def test_ablation_splits_preserves_nan_never_coerces_to_zero(caplog):
    from pipeline.core.ablation_splits import evaluate_holdout_and_uncertainty_calibration

    caplog.set_level(logging.INFO)
    caplog.clear()
    res = evaluate_holdout_and_uncertainty_calibration(
        mean_pred_x=np.array([[1.0, np.nan], [1.0, 2.0]]),
        std_pred_x=np.array([[0.1, 0.1], [0.1, 0.1]]),
        t_continuous=np.array([20.0, 40.0]),
        x_train=np.array([[1.0, 2.0], [1.1, 2.1]]),
        t_train=np.array([20.0, 25.0]),
        x_test=np.array([[1.2, 2.2], [0.9, 1.9]]),
        t_test=np.array([30.0, 30.0]),
        num_bins=10,
        pred_x_node=np.array([[[1.0, np.nan]], [[1.0, 2.0]]]),
    )
    assert np.isnan(res["test_cov_corr"])
    assert np.isnan(res["test_cov_frobenius_rel"])
    assert np.isnan(res["test_rmse"])
    assert np.isnan(res["test_mse_binned"])
    assert np.isnan(res["uncertainty_design_dist_spearman"])
    assert "[STATUS: DEGRADED" in caplog.text


def test_gam_zeroshot_missing_gene_raises_keyerror():
    from pipeline.models.gam import GAMModel

    rng = np.random.RandomState(42)
    t = np.linspace(0.0, 50.0, 30)
    x = rng.randn(30, 3)
    t_grid = np.linspace(0.0, 50.0, 20)

    model = GAMModel(fit_space="gene", spline_degree=2, spline_df=3)
    model.fit_and_predict(x, t, t_grid, gene_names=["G0", "G1", "G2"], refit=True)

    with pytest.raises(KeyError, match="absent from fitted GAM model"):
        model.fit_and_predict(
            x[:, :2],
            t,
            t_grid,
            gene_names=["G0", "MISSING_GENE"],
            refit=False,
        )


def test_tca_unavailable_rpy2_raises_by_default(monkeypatch, caplog):
    import pipeline.analysis.tca as tca_mod

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(tca_mod, "ro", None)
    expr_df = pd.DataFrame(np.ones((3, 4)), index=["G1", "G2", "G3"], columns=["S1", "S2", "S3", "S4"])
    w_df = pd.DataFrame(np.full((2, 4), 0.5), index=["Exc", "Ast"], columns=["S1", "S2", "S3", "S4"])

    with pytest.raises(RuntimeError, match="rpy2 is not installed"):
        tca_mod.run_tca_analysis(expr_df, w_df)

    caplog.clear()
    res = tca_mod.run_tca_analysis(expr_df, w_df, allow_passthrough_fallback=True)
    assert res.attrs["tca_status"] == "DEGRADED"
    assert "[STATUS: DEGRADED | FALLBACK]" in caplog.text


def test_pathway_kinematics_zero_matched_genes_returns_nan(caplog):
    from pipeline.analysis.pathway_plasticity import compute_pathway_kinematics

    caplog.set_level(logging.INFO)
    caplog.clear()
    t_grid = np.linspace(0.0, 10.0, 8)
    v = np.ones((8, 3))
    a = np.ones((8, 3))
    res = compute_pathway_kinematics(
        v,
        a,
        gene_names=["UNMATCHED_1", "UNMATCHED_2", "UNMATCHED_3"],
        pathways={"ltp": {"genes": ["BDNF", "ARC"]}},
        t_grid=t_grid,
    )
    assert res["ltp"]["status"] == "NO_GENES_MATCHED"
    assert res["ltp"]["matched_genes_count"] == 0
    assert np.isnan(res["ltp"]["peak_velocity_age"])
    assert np.isnan(res["ltp"]["peak_acceleration_age"])
    assert np.isnan(res["ltp"]["aging_slope_adult"])
    assert "[STATUS: DEGRADED" in caplog.text


def test_sindy_aggregate_never_shifts_bias_column_onto_gene0(caplog):
    from pipeline.analysis.sindy import aggregate_cluster_sindy_matrix

    caplog.set_level(logging.INFO)

    # Case 1: Ambiguous higher-degree coefficients without model.get_feature_names() -> skipped cleanly
    caplog.clear()
    coeffs_deg2 = np.array(
        [
            [99.0, 0.5, -0.2, 0.1, 0.3, 0.4],
            [88.0, 0.7, 0.8, 0.2, 0.1, 0.0],
        ],
        dtype=np.float64,
    )
    mat_amb = aggregate_cluster_sindy_matrix(
        {0: {"coefficients": coeffs_deg2, "feature_names": ["G0", "G1"], "model": None}},
        gene_names=["G0", "G1"],
    )
    assert np.all(mat_amb == 0.0)
    assert "[STATUS: DEGRADED | FALLBACK]" in caplog.text

    # Case 2: Bias + linear layout (n_genes + 1 cols) without model -> col 0 ("1") is NOT mapped to G0
    coeffs_lin_bias = np.array(
        [
            [99.0, 0.25, -0.5],
            [88.0, 0.75, 0.10],
        ],
        dtype=np.float64,
    )
    mat_lin = aggregate_cluster_sindy_matrix(
        {0: {"coefficients": coeffs_lin_bias, "feature_names": ["G0", "G1"], "model": None}},
        gene_names=["G0", "G1"],
    )
    assert np.isclose(mat_lin[0, 0], 0.25)
    assert np.isclose(mat_lin[0, 1], -0.5)
    assert np.isclose(mat_lin[1, 0], 0.75)
    assert np.isclose(mat_lin[1, 1], 0.10)


def test_downstream_analysis_refuses_dummy_gene_names_by_default(tmp_path):
    from pipeline.core.downstream_analysis import run_downstream_analysis

    kin_dir = tmp_path / "plots" / "kinematics"
    kin_dir.mkdir(parents=True)
    with open(kin_dir / "cluster_labels_dyn_position_l1.pkl", "wb") as fh:
        pickle.dump(np.array([0, 0, 1, 1]), fh)

    with pytest.raises(FileNotFoundError, match="allow_dummy_gene_names=True"):
        run_downstream_analysis(
            results_dir=str(tmp_path),
            adata_path=str(tmp_path / "missing.h5ad"),
            var_names=None,
        )


def test_systematic_evidence_classification_api_error_never_tier4_and_offline_missing_cache(
    tmp_path, monkeypatch
):
    import scripts.run_systematic_evidence_classification as sec_mod

    local_ann = {
        k: {}
        for k in (
            "kegg",
            "react_syn",
            "syngo",
            "go_syn",
            "go_dev",
            "react_dev",
            "react_all",
            "hgnc",
            "tf",
            "gwas",
            "celltype",
            "leiden",
        )
    }
    api_cache = {
        "string_edges": {},
        "string_queried_genes": ["CAND_X"],
        "failed_string_batches": [],
        "pubmed_counts": {
            "PAIR::ANCHOR_A::CAND_X": {"count": -1, "pmids": [], "api_status": "API_ERROR"},
            "SYN::CAND_X": {"count": -1, "pmids": [], "api_status": "API_ERROR"},
            "BRAIN::CAND_X": {"count": -1, "pmids": [], "api_status": "API_ERROR"},
            "TOTAL::CAND_X": {"count": -1, "pmids": [], "api_status": "API_ERROR"},
        },
        "pubmed_summaries": {},
    }
    row = sec_mod.classify_candidate_row(
        anchor="ANCHOR_A",
        cand="CAND_X",
        local_ann=local_ann,
        api_cache=api_cache,
        all_anchors=["ANCHOR_A"],
    )
    assert row["pubmed_api_status"] == "API_ERROR"
    assert row["evidence_tier_num"] == -1
    assert "Unverified" in row["evidence_tier"]
    assert "API_Error" in row["evidence_tier"]

    monkeypatch.setattr(sec_mod, "API_CACHE", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        sec_mod.load_api_cache(offline=True)


def test_systematic_plasticity_discovery_zero_queries_returns_degraded_nan():
    import scripts.run_systematic_plasticity_discovery as spd_mod

    res = spd_mod.evaluate_retrieval(
        sim_Q_G=np.zeros((2, 10), dtype=np.float64),
        query_genes=["Q1", "Q2"],
        q_indices=np.array([0, 1]),
        pos_sets_by_query={},
    )
    assert res["status"] == "NO_EVALUABLE_QUERIES"
    assert res["n_queries"] == 0
    assert np.isnan(res["auroc"])
    assert np.isnan(res["auprc"])
    assert np.isnan(res["top50_precision"])


def test_systematic_literature_mining_string_api_error_returns_unverified(monkeypatch):
    import scripts.systematic_literature_mining as slm_mod

    monkeypatch.setattr(slm_mod.time, "sleep", lambda _sec: None)
    monkeypatch.setattr(
        slm_mod,
        "fetch_gene_profile",
        lambda sym: {
            "symbol": sym,
            "name": "",
            "summary": "",
            "compartments": [],
            "api_status": "NORMAL",
        },
    )
    monkeypatch.setattr(slm_mod, "query_string_db", lambda _a, _b: (None, "API_ERROR"))
    monkeypatch.setattr(slm_mod, "search_pubmed", lambda _q, max_results=3: ([], "NORMAL"))

    res = slm_mod.audit_pair("GENEA", "GENEB", score=0.9)
    assert res["classification"] == "UNVERIFIED_API_ERROR"
    assert res["api_status"] == "API_ERROR"
    assert res["status"] == "DEGRADED"
    assert res["fallback_used"] is True


def test_qualitative_and_holdout_audits_cov_corr_nan_and_missing_metric_degraded(
    tmp_path, monkeypatch
):
    import scripts.generate_qualitative_and_holdout_audits as gqh_mod

    rng = np.random.RandomState(0)
    t_c = np.linspace(0.0, 10.0, 5)
    mean_const = np.ones((5, 200), dtype=np.float64)
    std_const = np.full((5, 200), 0.1, dtype=np.float64)
    x_tr = rng.randn(10, 200)
    t_tr = np.linspace(0.0, 10.0, 10)
    x_te = rng.randn(10, 200)
    t_te = np.linspace(0.0, 10.0, 10)

    ev = gqh_mod.fast_eval_holdout(mean_const, std_const, t_c, x_tr, t_tr, x_te, t_te)
    assert np.isnan(ev["test_cov_corr"])

    monkeypatch.setattr(
        gqh_mod,
        "HOLDOUT_REGIME_SPECS",
        [("test_reg", "Test Regime", "nd", "sb", "cfg.yaml", "gam", "poly")],
    )
    monkeypatch.setattr(
        gqh_mod,
        "_load_cfg_split",
        lambda _cfg: (x_tr, t_tr, x_te, t_te),
    )

    def _fake_load_metrics(run_dir: Path, subdir: str | None = None):
        metrics = {
            "n_train_samples": 10,
            "n_test_samples": 10,
            "n_train_donors": 5,
            "n_test_donors": 5,
            "donor_overlap_count": 0,
        }
        for k in gqh_mod.REQUIRED_HOLDOUT_METRIC_KEYS:
            if k != "test_rmse":
                metrics[k] = 0.25
        return metrics, run_dir / "metrics.json"

    monkeypatch.setattr(gqh_mod, "_load_metrics", _fake_load_metrics)
    fake_manifest = SimpleNamespace(resolve_run=lambda key: tmp_path / key)
    degraded_events: list[dict] = []

    rows = gqh_mod.compute_five_regime_holdout_benchmark(
        fake_manifest, degraded_events=degraded_events
    )
    assert len(rows) == 4
    assert all(np.isnan(r["test_rmse"]) for r in rows)
    assert len(degraded_events) == 4
    assert all(
        e["status"] == "DEGRADED"
        and e["fallback_used"] is True
        and "test_rmse" in e["missing_keys"]
        for e in degraded_events
    )


def test_validate_external_snrnaseq_atlas_load_gene_names_no_synthetic_by_default(
    tmp_path, monkeypatch
):
    import scripts.validate_external_snrnaseq_atlas as ves_mod

    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Gene names could not be identified"):
        ves_mod.load_gene_names(expected_count=5, allow_synthetic_genes=False)

    synth_genes = ves_mod.load_gene_names(expected_count=5, allow_synthetic_genes=True)
    assert synth_genes == ["GENE_0000", "GENE_0001", "GENE_0002", "GENE_0003", "GENE_0004"]


def test_generate_m1_m2_figures_require_metric_raises_keyerror():
    import scripts.generate_m1_m2_publication_figures as fig_mod

    with pytest.raises(KeyError, match="relative_rescue_pct"):
        fig_mod._require_metric({}, "relative_rescue_pct", "test")


def test_stage_g1_g3_master_json_contracts():
    json_names = [
        "granger_program_precedence_audit.json",
        "collectri_regulatory_prior_audit_v2.json",
        "tf_perturbation_sensitivity_audit_v2.json",
    ]
    for flagship_out in (
        REPO_ROOT / "v2" / "outputs" / "flagship_exp033",
        REPO_ROOT / "v1" / "outputs" / "flagship_exp033",
    ):
        loaded: dict[str, dict] = {}
        for name in json_names:
            path = flagship_out / name
            assert path.exists(), f"Missing Stage G1-G3 audit JSON: {path}"
            data = json.loads(path.read_text(encoding="utf-8"))
            assert data["status"] == "NORMAL"
            assert data["fallback_used"] is False
            loaded[name] = data

        collectri = loaded["collectri_regulatory_prior_audit_v2.json"]
        u1_status_records = [
            rec
            for rec in collectri["status_records"]
            if rec.get("component") == "collectri.Universe1_Top20_Variance"
        ]
        assert len(u1_status_records) == 1
        assert u1_status_records[0]["status"] == "SKIPPED"
        assert u1_status_records[0]["fallback_used"] is False
        assert u1_status_records[0]["fallback_reason"] == "ZERO_KNOWN_EDGES_IN_UNIVERSE"

        u1_cov = [
            row
            for row in collectri["sec6_1_coverage_audit"]
            if row.get("universe") == "Universe1_Top20_Variance"
        ]
        assert len(u1_cov) == 1
        assert u1_cov[0]["n_known"] == 0

        u1_enr = collectri["sec6_2_to_6_5_enrichment_and_dual_nulls"]["Universe1_Top20_Variance"]
        assert u1_enr["n_known"] == 0
        assert u1_enr["status"] == "ZERO_KNOWN_EDGES_IN_UNIVERSE"
