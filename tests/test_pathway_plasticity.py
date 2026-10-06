import os
import tempfile
import numpy as np
import pandas as pd
import pytest

from pipeline.analysis.pathway_plasticity import (
    load_kegg_neuroplasticity_pathways,
    compute_pathway_activity_trajectories,
    compute_pathway_kinematics,
    evaluate_cascade_temporal_ordering,
    evaluate_sindy_kegg_sign_concordance,
    evaluate_regional_plasticity_profile,
    identify_plasticity_bifurcation_drivers,
    discover_novel_plasticity_partners,
    evaluate_neuroplasticity_consistency_and_novelty,
)
from pipeline.visualization.plasticity_viz import (
    plot_pathway_lifelong_dynamics,
    plot_pathway_regional_heterochrony,
    plot_pathway_bifurcation_divergence,
    plot_pathway_cascade_network,
)


@pytest.fixture
def mock_kegg_data():
    return load_kegg_neuroplasticity_pathways()


@pytest.fixture
def mock_gene_space():
    genes = [
        "BDNF", "NTRK2", "GRIN1", "GRIN2A", "GRIA1", "GRIA2",
        "CAMK2A", "MAPK1", "CREB1", "FOS", "ARC", "PRKCA",
        "DRD1", "DRD2", "PLCB1", "PPP1CA", "NOVEL1", "NOVEL2"
    ]
    return genes


def test_load_kegg_pathways(mock_kegg_data):
    assert "pathways" in mock_kegg_data
    assert "cascade_layers" in mock_kegg_data
    assert "expected_interactions" in mock_kegg_data

    pathways = mock_kegg_data["pathways"]
    assert "long_term_potentiation" in pathways
    assert "neurotrophin_signaling" in pathways
    assert "long_term_depression" in pathways
    assert "glutamatergic_synapse" in pathways
    assert "dopaminergic_synapse" in pathways


def test_activity_and_kinematics(mock_kegg_data, mock_gene_space):
    T = 50
    N = len(mock_gene_space)
    t_grid = np.linspace(0.0, 1.0, T)
    traj = np.sin(np.outer(t_grid, np.linspace(1, 3, N)))

    act_res = compute_pathway_activity_trajectories(traj, mock_gene_space, mock_kegg_data["pathways"])
    assert len(act_res) == 5
    for p_res in act_res.values():
        assert len(p_res["norm_activity"]) == T
        assert 0.0 <= np.max(p_res["norm_activity"]) <= 1.0
        assert p_res["coverage_ratio"] > 0.0

    v = np.gradient(traj, t_grid, axis=0)
    a = np.gradient(v, t_grid, axis=0)
    kin_res = compute_pathway_kinematics(v, a, mock_gene_space, mock_kegg_data["pathways"], t_grid)
    for k_res in kin_res.values():
        assert len(k_res["mean_velocity"]) == T
        assert 0.0 <= k_res["peak_velocity_age"] <= 1.0


def test_cascade_temporal_ordering(mock_kegg_data, mock_gene_space):
    T = 100
    t_grid = np.linspace(0.0, 1.0, T)
    N = len(mock_gene_space)
    gene_to_idx = {g: i for i, g in enumerate(mock_gene_space)}

    # Construct synthetic trajectories where upstream peaks early (t=0.2), kinases peak middle (t=0.5), effectors peak late (t=0.8)
    v = np.zeros((T, N))
    a = np.zeros((T, N))

    for g in ["NTRK2", "GRIN1"]:
        if g in gene_to_idx:
            idx = gene_to_idx[g]
            v[:, idx] = np.exp(-0.5 * ((t_grid - 0.2) / 0.05) ** 2)

    for g in ["CAMK2A", "MAPK1"]:
        if g in gene_to_idx:
            idx = gene_to_idx[g]
            v[:, idx] = np.exp(-0.5 * ((t_grid - 0.5) / 0.05) ** 2)

    for g in ["CREB1", "ARC", "FOS"]:
        if g in gene_to_idx:
            idx = gene_to_idx[g]
            v[:, idx] = np.exp(-0.5 * ((t_grid - 0.8) / 0.05) ** 2)

    res = evaluate_cascade_temporal_ordering(v, a, mock_gene_space, mock_kegg_data["cascade_layers"], t_grid)
    assert res["is_cascade_ordered"] is True
    assert res["temporal_precedence_rate"] >= 0.8


def test_sindy_sign_concordance(mock_kegg_data, mock_gene_space):
    N = len(mock_gene_space)
    gene_to_idx = {g: i for i, g in enumerate(mock_gene_space)}
    sindy_mat = np.zeros((N, N))

    # Set expected concordant interactions
    # BDNF -> NTRK2 (+1)
    sindy_mat[gene_to_idx["NTRK2"], gene_to_idx["BDNF"]] = 0.85
    # CAMK2A -> GRIA1 (+1)
    sindy_mat[gene_to_idx["GRIA1"], gene_to_idx["CAMK2A"]] = 0.65
    # PRKCA -> GRIA2 (-1)
    sindy_mat[gene_to_idx["GRIA2"], gene_to_idx["PRKCA"]] = -0.70

    res = evaluate_sindy_kegg_sign_concordance(
        sindy_mat, mock_gene_space, mock_kegg_data["expected_interactions"]
    )
    assert res["concordant_count"] >= 3
    assert res["concordance_rate"] > 0.0


def test_regional_plasticity_profile(mock_kegg_data, mock_gene_space):
    T = 20
    t_grid = np.linspace(0.0, 1.0, T)
    N = len(mock_gene_space)
    gene_to_idx = {g: i for i, g in enumerate(mock_gene_space)}

    # HIP: high BDNF/LTP
    hip_traj = np.ones((T, N)) * 0.5
    hip_traj[:, gene_to_idx["BDNF"]] = 2.5
    hip_traj[:, gene_to_idx["GRIN1"]] = 2.0

    # CBC: high LTD (PRKCA, GRM1)
    cbc_traj = np.ones((T, N)) * 0.5
    cbc_traj[:, gene_to_idx["PRKCA"]] = 2.5
    cbc_traj[:, gene_to_idx["BDNF"]] = 0.2

    # DFC: high DRD1/DRD2
    dfc_traj = np.ones((T, N)) * 0.5
    dfc_traj[:, gene_to_idx["DRD1"]] = 2.5
    dfc_traj[:, gene_to_idx["DRD2"]] = 2.0

    reg_trajs = {"HIP": hip_traj, "CBC": cbc_traj, "DFC": dfc_traj}
    res = evaluate_regional_plasticity_profile(reg_trajs, mock_gene_space, mock_kegg_data["pathways"])
    hyp = res["hypotheses_validation"]
    assert "hip_ltp_greater_than_cbc" in hyp
    assert "cbc_ltd_prominent_relative_to_ltp" in hyp


def test_bifurcation_drivers(mock_kegg_data, mock_gene_space):
    T = 30
    t_grid = np.linspace(0.0, 1.0, T)
    N = len(mock_gene_space)
    b0 = np.ones((T, N))
    b1 = np.ones((T, N))

    # Introduce divergence after t=0.5 for BDNF and CAMK2A
    gene_to_idx = {g: i for i, g in enumerate(mock_gene_space)}
    b1[15:, gene_to_idx["BDNF"]] = 0.2
    b1[15:, gene_to_idx["CAMK2A"]] = 0.1

    df_genes, pw_div = identify_plasticity_bifurcation_drivers(
        b0, b1, mock_gene_space, mock_kegg_data["pathways"], t_grid, divergence_threshold=0.2
    )
    assert not df_genes.empty
    assert "BDNF" in df_genes["gene"].values
    assert df_genes.iloc[0]["max_divergence_magnitude"] > 0.5


def test_novel_discovery_partners(mock_kegg_data):
    df_disc = pd.DataFrame([
        {
            "gene_i": "BDNF",
            "gene_j": "NOVEL1",
            "residual_corr": 0.05,
            "dtw_distance": 0.02,
            "discovery_score": 0.93,
        },
        {
            "gene_i": "CAMK2A",
            "gene_j": "NOVEL2",
            "residual_corr": -0.02,
            "dtw_distance": 0.04,
            "discovery_score": 0.91,
        },
        {
            "gene_i": "BDNF",
            "gene_j": "NTRK2",  # Both known, should be excluded from novel candidates
            "residual_corr": 0.10,
            "dtw_distance": 0.03,
            "discovery_score": 0.88,
        },
    ])

    df_novel = discover_novel_plasticity_partners(df_disc, mock_kegg_data["pathways"])
    assert len(df_novel) == 2
    assert "NOVEL1" in df_novel["novel_candidate_regulator"].values
    assert "NOVEL2" in df_novel["novel_candidate_regulator"].values


def test_visualization_suite(mock_kegg_data, mock_gene_space):
    T = 25
    t_grid = np.linspace(0.0, 1.0, T)
    N = len(mock_gene_space)
    traj = np.random.rand(T, N)
    v = np.gradient(traj, t_grid, axis=0)
    a = np.gradient(v, t_grid, axis=0)

    act_res = compute_pathway_activity_trajectories(traj, mock_gene_space, mock_kegg_data["pathways"])
    kin_res = compute_pathway_kinematics(v, a, mock_gene_space, mock_kegg_data["pathways"], t_grid)

    with tempfile.TemporaryDirectory() as tmp_dir:
        # 1. Lifelong dynamics
        f1 = os.path.join(tmp_dir, "f1.png")
        plot_pathway_lifelong_dynamics(act_res, kin_res, t_grid, f1)
        assert os.path.exists(f1) and os.path.getsize(f1) > 0

        # 2. Regional heterochrony
        f2 = os.path.join(tmp_dir, "f2.png")
        reg_sc = {"HIP": {"long_term_potentiation": 0.8}, "CBC": {"long_term_potentiation": 0.4}}
        plot_pathway_regional_heterochrony(reg_sc, mock_kegg_data["pathways"], f2)
        assert os.path.exists(f2) and os.path.getsize(f2) > 0

        # 3. Bifurcation divergence
        f3 = os.path.join(tmp_dir, "f3.png")
        df_div = pd.DataFrame([{"gene": "BDNF", "earliest_divergence_age": 0.45, "max_divergence_magnitude": 0.8}])
        pw_div = {"long_term_potentiation": {"earliest_divergence_age": 0.45, "max_divergence_magnitude": 0.8}}
        plot_pathway_bifurcation_divergence(df_div, pw_div, f3)
        assert os.path.exists(f3) and os.path.getsize(f3) > 0

        # 4. Cascade network
        f4 = os.path.join(tmp_dir, "f4.png")
        detailed_pairs = [{"source": "BDNF", "target": "NTRK2", "is_concordant": True, "sindy_weight": 0.5}]
        plot_pathway_cascade_network(detailed_pairs, f4)
        assert os.path.exists(f4) and os.path.getsize(f4) > 0
