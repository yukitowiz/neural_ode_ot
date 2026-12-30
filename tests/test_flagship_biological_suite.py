#!/usr/bin/env python3
"""
tests/test_flagship_biological_suite.py

Unit & integrity tests for scripts/run_flagship_exp033_biological_suite.py
and outputs/flagship_exp033/.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_flagship_exp033_biological_suite import (
    EXP033_DIR,
    _mean_pairwise_corr_fast,
    compute_edge_leadlag,
    compute_kegg_crosscorr_leadlag,
    compute_kegg_peak_precedence,
    compute_module_coherence_permutation,
)

OUT_DIR = REPO_ROOT / "v2" / "outputs" / "flagship_exp033"
OPT_DIR = OUT_DIR / "options"


def test_kegg_precedence_and_leadlag_swap_sensitivity():
    """Swapping src/tgt flips strict precedence (when peaks differ) and negates tau*."""
    t_grid = np.linspace(0.0, 60.0, 121)  # dt = 0.5y
    # Source peaks at 10y, target is delayed by +5y (peaks at 15y)
    src_sig = np.exp(-0.5 * ((t_grid - 10.0) / 4.0) ** 2)
    tgt_sig = np.exp(-0.5 * ((t_grid - 15.0) / 4.0) ** 2)
    traj = np.column_stack([src_sig, tgt_sig])
    gene_to_idx = {"SRC": 0, "TGT": 1}

    df_fwd, sum_fwd = compute_kegg_peak_precedence(
        traj, t_grid, gene_to_idx, [("SRC", "TGT", "activation")], n_perm=50, seed=7
    )
    df_rev, sum_rev = compute_kegg_peak_precedence(
        traj, t_grid, gene_to_idx, [("TGT", "SRC", "activation")], n_perm=50, seed=7
    )
    assert bool(df_fwd.loc[0, "precedence_full"]) is True
    assert bool(df_rev.loc[0, "precedence_full"]) is False
    assert sum_fwd["forward_full_lifespan_rate"] == pytest.approx(1.0)
    assert sum_rev["forward_full_lifespan_rate"] == pytest.approx(0.0)

    tau_fwd, corr_fwd, _ = compute_edge_leadlag(src_sig, tgt_sig, t_grid, max_lag_years=15.0)
    tau_rev, corr_rev, _ = compute_edge_leadlag(tgt_sig, src_sig, t_grid, max_lag_years=15.0)
    assert tau_fwd == pytest.approx(5.0, abs=0.51)
    assert tau_rev == pytest.approx(-tau_fwd, abs=1e-9)
    assert corr_fwd > 0.99
    assert corr_rev == pytest.approx(corr_fwd, abs=1e-9)

    df_ll_fwd, _ = compute_kegg_crosscorr_leadlag(
        traj, t_grid, gene_to_idx, [("SRC", "TGT", "activation")], max_lag_years=15.0, n_perm=20, seed=7
    )
    df_ll_rev, _ = compute_kegg_crosscorr_leadlag(
        traj, t_grid, gene_to_idx, [("TGT", "SRC", "activation")], max_lag_years=15.0, n_perm=20, seed=7
    )
    assert df_ll_fwd.loc[0, "tau_star_years"] == pytest.approx(-df_ll_rev.loc[0, "tau_star_years"])


def test_module_coherence_permutation_detects_coherent_set():
    """Permutation test assigns p < 0.05 to a strongly co-dynamic synthetic pathway."""
    rng = np.random.default_rng(123)
    t_grid = np.linspace(0.0, 75.0, 100)
    n_genes = 200
    # Background independent random smooth oscillations
    phases = rng.uniform(0, 2 * np.pi, size=n_genes)
    freqs = rng.uniform(0.05, 0.25, size=n_genes)
    traj = np.sin(t_grid[:, None] * freqs[None, :] + phases[None, :]) + 0.1 * rng.normal(size=(100, n_genes))

    # Plant a strongly coherent pathway in genes 0..14
    shared = np.cos(0.08 * t_grid)[:, None]
    traj[:, :15] = shared + 0.01 * rng.normal(size=(100, 15))
    gene_names = [f"G{i}" for i in range(n_genes)]

    # Verify fast pairwise correlation helper matches explicit np.corrcoef upper triangle
    sub = traj[:, :15]
    cmat = np.corrcoef(sub, rowvar=False)
    iu = np.triu_indices(15, k=1)
    assert _mean_pairwise_corr_fast(sub) == pytest.approx(float(np.mean(cmat[iu])), abs=1e-10)

    df = compute_module_coherence_permutation(
        traj,
        t_grid,
        gene_names,
        {"coherent_pw": gene_names[:15], "random_pw": gene_names[50:65]},
        n_perm=200,
        seed=42,
    )
    coh_row = df[df["pathway"] == "coherent_pw"].iloc[0]
    rnd_row = df[df["pathway"] == "random_pw"].iloc[0]
    assert coh_row["obs_mean_traj_r"] > 0.9
    assert coh_row["obs_mean_vel_r"] > 0.8
    assert coh_row["traj_perm_p"] < 0.05
    assert coh_row["vel_perm_p"] < 0.05
    assert coh_row["traj_z_score"] > 3.0
    assert rnd_row["obs_mean_traj_r"] < 0.5


def test_flagship_outputs_exist_and_valid():
    """Verify manifest, all 7 module outputs, 4 KEGG option CSVs, and zero Oct 06 exp033 refs."""
    manifest_path = OUT_DIR / "manifest.json"
    assert manifest_path.exists(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["flagship_exp033_dir"] == EXP033_DIR

    expected_files = [
        OUT_DIR / "pillar1_9scope_benchmark.csv",
        OUT_DIR / "pillar1_9scope_benchmark.json",
        OUT_DIR / "pillar2_cluster_celltype_ulm.csv",
        OUT_DIR / "pillar2_cluster_celltype_fdr.csv",
        OUT_DIR / "pillar2_lifespan_celltype_global.csv",
        OUT_DIR / "pillar2_lifespan_celltype_dfc.csv",
        OUT_DIR / "pillar2_lifespan_celltype_hip.csv",
        OUT_DIR / "pillar2_lifespan_celltype_ocx.csv",
        OUT_DIR / "pillar2_lifespan_celltype_cb.csv",
        OUT_DIR / "pillar2_summary.json",
        OUT_DIR / "pillar3_disease_trajectories.csv",
        OUT_DIR / "pillar3_disease_peaks.csv",
        OUT_DIR / "pillar3_cross_domain_coupling.csv",
        OUT_DIR / "pillar3_summary.json",
        OUT_DIR / "regional_heterochrony_trajectories.csv",
        OUT_DIR / "regional_heterochrony_metrics.csv",
        OUT_DIR / "regional_heterochrony_summary.json",
        OUT_DIR / "kegg_deep_analysis.json",
        OPT_DIR / "kegg_opt1_peak_precedence.csv",
        OPT_DIR / "kegg_opt2_crosscorr_leadlag.csv",
        OPT_DIR / "kegg_opt3_module_coherence_perm.csv",
        OPT_DIR / "kegg_opt4_velocity_accel_hubs.csv",
        OUT_DIR / "co_dynamic_discovery_summary.json",
        OUT_DIR / "similar_to_positive_controls.csv",
        OUT_DIR / "novel_dtw_pairs_verified.csv",
        OUT_DIR / "leiden_sindy_go_summary.csv",
        OUT_DIR / "leiden_sindy_go_summary.json",
    ]
    oct06_exp033 = "exp_033_conditional_node_improved_20261006_185924_1620341"

    for p in expected_files:
        assert p.exists(), f"Missing output file: {p}"
        assert p.stat().st_size > 0, f"Empty output file: {p}"
        text = p.read_text(encoding="utf-8")
        assert oct06_exp033 not in text, f"Forbidden deleted Oct 06 exp_033 reference in {p}"

    # Numeric sanity checks on key outputs
    p1 = pd.read_csv(OUT_DIR / "pillar1_9scope_benchmark.csv")
    assert len(p1) >= 90
    assert (p1["pca_manifold_dist_mean"] > 0).all()
    assert p1["top200_gene_cov_corr"].between(-1.0, 1.0).all()

    p2_fdr = pd.read_csv(OUT_DIR / "pillar2_cluster_celltype_fdr.csv", index_col=0)
    n_leiden = len(p2_fdr)
    assert n_leiden >= 14 and p2_fdr.shape == (n_leiden, 13)
    assert (p2_fdr.values >= 0.0).all() and (p2_fdr.values <= 1.0).all()

    p3_peaks = pd.read_csv(OUT_DIR / "pillar3_disease_peaks.csv")
    assert p3_peaks["peak_age_years"].between(-0.5, 74.5).all()

    opt1 = pd.read_csv(OPT_DIR / "kegg_opt1_peak_precedence.csv")
    assert len(opt1) == 24
    assert (opt1["is_forward"].sum()) == 23

    opt3 = pd.read_csv(OPT_DIR / "kegg_opt3_module_coherence_perm.csv")
    assert len(opt3) == 5
    assert opt3["traj_perm_p"].between(0.0, 1.0).all()

    m7 = pd.read_csv(OUT_DIR / "leiden_sindy_go_summary.csv")
    assert len(m7) == n_leiden
    assert m7["size"].sum() == 11735
    assert m7["traj_pc1_var_ratio"].between(0.0, 1.0).all()


def test_gap_closure_outputs_exist_nonempty_and_finite():
    """Verify all 11 gap_closure_* artifacts (G1-G5) exist, are non-empty, and contain valid finite metrics."""
    expected_gap_files = [
        OUT_DIR / "gap_closure_leiden_vs_kmeans_umap.json",
        OUT_DIR / "gap_closure_umap_coords.csv",
        OUT_DIR / "gap_closure_multimetric_clustermap.json",
        OUT_DIR / "gap_closure_stratified_140genes.csv",
        OUT_DIR / "gap_closure_go_enrichment.csv",
        OUT_DIR / "gap_closure_go_enrichment.json",
        OUT_DIR / "gap_closure_kegg_4pattern.json",
        OUT_DIR / "gap_closure_kegg_23genes_matrix.csv",
        OUT_DIR / "gap_closure_kegg_hub_edges.csv",
        OUT_DIR / "gap_closure_legacy_reconciliation.json",
        OUT_DIR / "gap_closure_regional_mse_trap.csv",
    ]
    oct06_exp033 = "exp_033_conditional_node_improved_20261006_185924_1620341"

    for p in expected_gap_files:
        assert p.exists(), f"Missing gap-closure file: {p}"
        assert p.stat().st_size > 0, f"Empty gap-closure file: {p}"
        text = p.read_text(encoding="utf-8")
        assert oct06_exp033 not in text, f"Forbidden deleted Oct 06 exp_033 reference in {p}"

    # G1 checks
    g1_json = json.loads((OUT_DIR / "gap_closure_leiden_vs_kmeans_umap.json").read_text())
    assert g1_json["n_genes"] == 11735
    assert g1_json["n_timepoints"] == 100
    assert np.isfinite(g1_json["ablation_metrics"]["silhouette_l1_3k_stratified_leiden"])
    assert np.isfinite(g1_json["ablation_metrics"]["calinski_harabasz_full_leiden"])
    assert g1_json["psd_ltp_complex_preservation"]["leiden_clusters_spanned"] >= 1
    g1_csv = pd.read_csv(OUT_DIR / "gap_closure_umap_coords.csv")
    assert len(g1_csv) == 11735
    assert np.isfinite(g1_csv[["leiden_u1", "leiden_u2", "kmeans_u1", "kmeans_u2", "mean_expr", "peak_age", "decay_slope"]].to_numpy()).all()

    # G2 checks
    g2_json = json.loads((OUT_DIR / "gap_closure_multimetric_clustermap.json").read_text())
    g3_json = json.loads((OUT_DIR / "gap_closure_go_enrichment.json").read_text())
    n_leiden = int(g3_json["n_clusters"])
    assert n_leiden >= 14
    assert g2_json["total_genes"] == 10 * n_leiden
    assert len(g2_json["cophenetic_correlations"]) == 4
    assert all(np.isfinite(v) and 0.0 < v <= 1.0 for v in g2_json["cophenetic_correlations"].values())
    assert len(g2_json["pairwise_2clade_ari"]) == 6
    assert np.isfinite(g2_json["mean_pairwise_ari"])
    g2_csv = pd.read_csv(OUT_DIR / "gap_closure_stratified_140genes.csv")
    assert len(g2_csv) == 10 * n_leiden
    assert (g2_csv.groupby("leiden_cluster").size() == 10).all()

    # G3 checks
    assert len(g3_json["grn_overall_top15_go_bp"]) == 15
    g3_csv = pd.read_csv(OUT_DIR / "gap_closure_go_enrichment.csv")
    assert (g3_csv["Cluster"] >= 0).sum() == 5 * n_leiden  # K clusters x top 5 GO_BP terms
    assert (g3_csv["Cluster"] == -1).sum() == 15  # top 15 GRN overall GO_BP terms
    assert np.isfinite(g3_csv[["P_Value", "Adjusted_P_Value", "Combined_Score"]].to_numpy()).all()


def test_gap_closure_kegg_and_reconciliation_invariants():
    """Verify G4 KEGG 4-pattern live invariants and G5 suite/trap/legacy reconciliation metrics."""
    # G4 checks
    g4_json = json.loads((OUT_DIR / "gap_closure_kegg_4pattern.json").read_text())
    p1 = g4_json["pattern1_4tier_hierarchical_dag"]
    assert p1["n_canonical_genes"] == 23
    assert p1["n_edges"] == 24
    assert p1["n_forward_edges"] == 23
    assert len(g4_json["pattern3_5pathway_composite_kinematics"]["by_scope"]) == 9
    assert g4_json["pattern4_cross_pathway_hubs"]["total_shared_hub_genes_ge2_pathways"] >= 25
    assert len(g4_json["pattern4_cross_pathway_hubs"]["top25_hub_nodes"]) == 25

    g4_mat = pd.read_csv(OUT_DIR / "gap_closure_kegg_23genes_matrix.csv")
    assert len(g4_mat) == 23
    t_cols = [c for c in g4_mat.columns if c.startswith("t_")]
    assert len(t_cols) == 100
    assert np.isfinite(g4_mat[t_cols].to_numpy()).all()

    g4_hubs = pd.read_csv(OUT_DIR / "gap_closure_kegg_hub_edges.csv")
    assert g4_hubs["gene"].nunique() == 25
    assert (g4_hubs["n_pathways"] >= 2).all()
    assert np.isfinite(g4_hubs[["degree", "betweenness", "peak_age", "peak_speed"]].to_numpy()).all()

    # G5 checks
    g5_json = json.loads((OUT_DIR / "gap_closure_legacy_reconciliation.json").read_text())
    assert len(g5_json["suite_7_8_10_ablations"]["global_comparison"]) == 7
    assert len(g5_json["cerebellar_bias_trap"]["highlights"]) == 6
    leg = g5_json["legacy_part2_bimodality_reconciliation"]
    assert len(leg["records"]) == 10  # 5 genes x 2 age cutoffs (>=45y, >=55y)
    assert leg["n_reg_resid_significant_bimodal"] == 0
    for rec in leg["records"]:
        assert np.isfinite(rec["raw_BC"]) and np.isfinite(rec["reg_resid_BC"])
        assert np.isfinite(rec["raw_eta"]) and np.isfinite(rec["reg_resid_eta"])

    g5_trap = pd.read_csv(OUT_DIR / "gap_closure_regional_mse_trap.csv")
    assert len(g5_trap) == 54  # 6 models x 9 scopes
    assert np.isfinite(g5_trap[["mse", "emd", "smoothness", "r_binned_median", "r2_binned_median"]].to_numpy()).all()

