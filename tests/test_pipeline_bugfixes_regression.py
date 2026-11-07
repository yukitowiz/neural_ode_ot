from __future__ import annotations

import tempfile
import numpy as np
import torch

from pipeline.config import AutoencoderConfig, NodeConfig
from pipeline.core.ot import (
    _compute_smart_age_bins,
    build_ot_trajectory_highres,
    compute_binned_ot_couplings,
)
from pipeline.core.losses import diversity_loss, trapping_sindy_penalty
from pipeline.core.models import (
    BranchedVectorFieldNet,
    ConditionedVectorFieldNet,
    VectorFieldNet,
    train_autoencoder,
    train_flow_matching,
    train_node,
)
from pipeline.core.evaluation import compute_binned_trajectory_metrics
from pipeline.analysis.dim_reduction_validation import evaluate_dimension_reduction


def test_smart_age_bins_no_prenatal_mixing_or_bottlenecks():
    """Verify prenatal (t < 0) is strictly separated and histogram edges are clean."""
    rng = np.random.RandomState(42)
    t_prenatal = np.full(88, -0.5)
    t_infancy = rng.uniform(0.1, 4.0, size=38)
    t_youth = rng.uniform(8.0, 22.0, size=60)
    t_25 = np.full(44, 24.5)
    t_30_sparse = np.full(6, 30.0)
    t_35 = np.full(90, 34.5)
    t_40_sparse = np.full(5, 40.0)
    t_45 = np.full(180, 44.5)
    t_55 = np.full(400, 54.5)
    t_65 = np.full(700, 64.5)
    t_75 = np.full(85, 74.5)         # Right edge of histogram

    t_all = np.concatenate(
        [t_prenatal, t_infancy, t_youth, t_25, t_30_sparse, t_35, t_40_sparse, t_45, t_55, t_65, t_75]
    )
    age_bins = _compute_smart_age_bins(t_all, num_bins=15)
    unique_bins = [b for b in np.unique(age_bins) if np.any(age_bins == b)]
    bins = [np.where(age_bins == b)[0] for b in unique_bins]
    t_means = np.array([float(t_all[idx].mean()) for idx in bins])

    # 1. Bin 0 must be 100% prenatal (t < 0), and no postnatal bin may contain t < 0
    assert np.all(t_all[bins[0]] < 0.0), "Bin 0 mixed prenatal and postnatal cells!"
    assert len(bins[0]) == 88
    for b in bins[1:]:
        assert np.all(t_all[b] >= 0.0), "Postnatal bin contained prenatal cells!"

    # 2. Mean ages must be strictly increasing
    assert np.all(np.diff(t_means) > 0), f"Bin mean ages are not strictly increasing: {t_means}"


def test_conditional_ot_zero_cross_region_leakage():
    """Verify per-region block OT prevents cross-region mass leakage and preserves region means."""
    rng = np.random.RandomState(7)
    n_per_bin = 40
    t_list = []
    z_list = []
    c_list = []

    for age in [-0.5, 10.0, 25.0, 45.0, 65.0]:
        for reg_idx, reg_offset in enumerate([-5.0, 5.0]):
            n_reg = n_per_bin // 2
            t_list.append(np.full(n_reg, age))
            # Region 0 is centered around -5 + 0.05*age, Region 1 around +5 - 0.05*age
            trend = (0.05 * age) if reg_idx == 0 else (-0.05 * age)
            z_reg = rng.normal(loc=reg_offset + trend, scale=0.2, size=(n_reg, 8))
            z_list.append(z_reg)
            c_reg = np.zeros((n_reg, 2), dtype=np.float32)
            c_reg[:, reg_idx] = 1.0
            c_list.append(c_reg)

    t_all = torch.tensor(np.concatenate(t_list), dtype=torch.float32)
    z_all = torch.tensor(np.vstack(z_list), dtype=torch.float32)
    c_all = torch.tensor(np.vstack(c_list), dtype=torch.float32)

    couplings, t_binned_c = compute_binned_ot_couplings(
        z_all, t_all, c=c_all, num_bins=5, sinkhorn_eps=0.05, unbalanced=True, reg_m=1.5
    )
    assert len(couplings) >= 4
    for z1, z2, t1, t2, P, c1, c2 in couplings:
        reg1 = np.argmax(c1, axis=1)
        reg2 = np.argmax(c2, axis=1)
        mismatch = reg1[:, None] != reg2[None, :]
        cross_region_mass = float(P[mismatch].sum())
        assert cross_region_mass == 0.0, f"Cross-region leakage detected: {cross_region_mass}"

    ot_trajs, t_binned, c_b0 = build_ot_trajectory_highres(
        z_all, t_all, c=c_all, num_bins=5, sinkhorn_eps=0.05, unbalanced=True, reg_m=1.5, smooth=False
    )
    reg0_mask = c_b0[:, 0] == 1.0
    reg1_mask = c_b0[:, 1] == 1.0
    # Final bin region 0 should still be near -5 + 0.05*65 = -1.75, region 1 near +5 - 0.05*65 = +1.75
    assert ot_trajs[-1, reg0_mask].mean().item() < -1.0
    assert ot_trajs[-1, reg1_mask].mean().item() > 1.0


def test_trapping_sindy_penalty_and_diversity_loss():
    """Verify trapping penalty does not crush normal trajectories and diversity_loss has gradient."""
    torch.manual_seed(42)
    normal_traj = torch.randn(10, 32, 64, requires_grad=True) * 0.8
    pen_normal = trapping_sindy_penalty(normal_traj, margin=0.0, weight=0.1)
    assert pen_normal.item() < 1e-3, f"Normal trajectory incurred huge trapping penalty: {pen_normal.item()}"

    exploded_traj = torch.randn(10, 32, 64, requires_grad=True) * 6.0
    pen_exploded = trapping_sindy_penalty(exploded_traj, margin=0.0, weight=0.1)
    assert pen_exploded.item() > 1.0, "Exploded trajectory should incur positive trapping penalty"

    # diversity_loss must be positive and have gradient when t >= 1 collapses
    z0 = torch.randn(32, 16)
    pred_z = torch.cat([z0.unsqueeze(0), (torch.randn(5, 32, 16) * 0.1)], dim=0).requires_grad_(True)
    d_loss = diversity_loss(pred_z, z0, weight=0.1)
    assert d_loss.item() > 0.01
    d_loss.backward()
    assert pred_z.grad is not None and torch.norm(pred_z.grad[1:]).item() > 0.0


def test_vector_fields_and_legacy_checkpoint_loading():
    """Verify VectorFieldNet, ConditionedVectorFieldNet, and BranchedVectorFieldNet operate correctly."""
    torch.manual_seed(0)
    vf = VectorFieldNet(dim=16)
    vf.eval()
    z = torch.randn(8, 16)
    v_out = vf(torch.tensor(10.0), z)
    assert v_out.shape == (8, 16)

    cvf = ConditionedVectorFieldNet(latent_dim=16, condition_dim=4)
    cvf.eval()
    c = torch.randn(8, 4)
    cv_out = cvf(torch.tensor(10.0), z, c)
    assert cv_out.shape == (8, 16)

    # Test legacy checkpoint compatibility
    legacy_vf_sd = {
        "net.0.weight": torch.randn(64, 16),
        "net.0.bias": torch.randn(64),
        "net.3.weight": torch.randn(16, 64),
        "net.3.bias": torch.randn(16),
    }
    vf_legacy = VectorFieldNet(dim=16)
    vf_legacy.load_state_dict(legacy_vf_sd)
    out_legacy = vf_legacy(torch.tensor(10.0), z)
    assert out_legacy.shape == (8, 16)

    # Test BranchedVectorFieldNet continuity and time dependency across branch_age
    bvf = BranchedVectorFieldNet(latent_dim=16, num_branches=2, branch_age=45.0, transition_width=5.0)
    bvf.eval()
    v_early = bvf(torch.tensor(10.0), z, branch_idx=1)
    v_late = bvf(torch.tensor(70.0), z, branch_idx=1)
    assert not torch.allclose(v_early, v_late), "BranchedVectorFieldNet should vary across time!"
    v_before = bvf(torch.tensor(44.999), z, branch_idx=1)
    v_after = bvf(torch.tensor(45.001), z, branch_idx=1)
    jump = torch.max(torch.abs(v_after - v_before)).item()
    assert jump < 1e-2, f"Discontinuous jump at branch_age: {jump}"


def test_time_aware_autoencoder_minibatch_convergence():
    """Verify TimeAwareAutoencoder trains with mini-batches and converges cleanly on structured data."""
    torch.manual_seed(42)
    t = torch.linspace(-0.5, 74.5, 128)
    latent_factors = torch.stack([torch.sin(t * 0.05), torch.cos(t * 0.05), t / 75.0], dim=1)
    proj = torch.randn(3, 40)
    x = latent_factors @ proj + 0.05 * torch.randn(128, 40)
    cfg = AutoencoderConfig(
        model_type="time_aware",
        hidden_dim=16,
        batch_size=32,
        lr=0.003,
        ae_pretrain_epochs=0,
        ae_finetune_epochs=25,
        use_covariance_loss=True,
        cov_loss_weight=0.05,
    )
    model, z_train, history = train_autoencoder(x, t, cfg, device="cpu", return_history=True)
    assert z_train.shape == (128, 16)
    assert history["finetune_recon"][-1] < history["finetune_recon"][0] * 0.4


def test_binned_trajectory_metrics_and_dim_reduction_validation():
    """Verify compute_binned_trajectory_metrics and evaluate_dimension_reduction."""
    rng = np.random.RandomState(42)
    t_cont = np.linspace(-0.5, 74.5, 100)
    # 50 genes with smooth developmental curve
    freqs = rng.uniform(0.03, 0.08, size=(1, 50))
    phases = rng.uniform(0.0, 2.0, size=(1, 50))
    mean_pred_x = np.sin(t_cont[:, None] * freqs + phases)

    t_obs = rng.uniform(-0.5, 74.5, size=300)
    x_obs = np.sin(t_obs[:, None] * freqs + phases) + rng.normal(0, 0.15, size=(300, 50))

    metrics = compute_binned_trajectory_metrics(mean_pred_x, t_cont, x_obs, t_obs, num_bins=12)
    assert metrics["r_binned_median"] > 0.90
    assert metrics["r2_binned_median"] > 0.80

    with tempfile.TemporaryDirectory() as tmpdir:
        traj_mat = mean_pred_x.T  # [50, 100]
        gene_names = np.array([f"GENE_{i}" for i in range(50)])
        val_res = evaluate_dimension_reduction(
            dynamic_features=traj_mat[:, :10],
            trajectory_matrix=traj_mat,
            output_dir=tmpdir,
            gene_names=gene_names,
            n_dendrogram_clusters=4,
            umap_n_neighbors=10,
        )
        assert "pca_cumulative_variance" in val_res
        assert "cophenetic_corr_cosine" in val_res


def test_exact_dtw_and_no_adhoc_runner_shortcuts():
    """Verify fast_dtw_distance matches exact full-grid DP and runner has no ad-hoc config_name checks."""
    import os
    from pipeline.analysis.discovery import fast_dtw_distance

    rng = np.random.RandomState(7)
    s1 = rng.randn(101).astype(np.float64)
    s2 = np.roll(s1, 40) + 0.1 * rng.randn(101)  # large shift > 25 steps

    # Reference full-matrix DTW
    l1, l2 = len(s1), len(s2)
    dtw_ref = np.full((l1 + 1, l2 + 1), np.inf)
    dtw_ref[0, 0] = 0.0
    for i in range(1, l1 + 1):
        for j in range(1, l2 + 1):
            cost = abs(s1[i - 1] - s2[j - 1])
            dtw_ref[i, j] = cost + min(dtw_ref[i - 1, j], dtw_ref[i, j - 1], dtw_ref[i - 1, j - 1])

    val_fast = fast_dtw_distance(s1, s2)
    assert np.isclose(val_fast, dtw_ref[l1, l2], atol=1e-10), (
        f"fast_dtw_distance ({val_fast}) deviated from exact full-grid DTW ({dtw_ref[l1, l2]})"
    )

    runner_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "runners", "unified_pipeline_runner.py"
    )
    with open(runner_path, encoding="utf-8") as f:
        runner_src = f.read()
    assert "exp_033" not in runner_src, "Ad-hoc config_name check found in unified_pipeline_runner.py"


def test_sindy_forward_stability_blowup_termination():
    """Verify evaluate_forward_stability terminates cleanly without overflow on divergent ODEs."""
    import time
    import warnings
    import pysindy as ps
    from pipeline.analysis.sindy import evaluate_forward_stability

    t = np.linspace(-0.6, 74.5, 100)
    rng = np.random.RandomState(0)
    X = np.sin(t[:, None] * np.linspace(0.1, 1.0, 20)) + 0.05 * rng.randn(100, 20)
    model = ps.SINDy(
        optimizer=ps.STLSQ(threshold=0.01, alpha=0.05),
        feature_library=ps.PolynomialLibrary(degree=2),
    )
    model.fit(X, t=t)

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        res = evaluate_forward_stability(model, X, t)
    elapsed = time.perf_counter() - t0
    overflow_warnings = [w for w in caught if "overflow" in str(w.message).lower()]

    assert res["forward_simulation_bounded"] is False
    assert elapsed < 3.0, f"Unbounded SINDy simulation took too long ({elapsed:.2f}s)"
    assert len(overflow_warnings) == 0, f"Overflow warnings emitted: {overflow_warnings}"


def test_dreamlet_donor_fusion_and_r_execution():
    """Verify donor fusion handles GTEx missing donor_id and R dreamlet fits without fallback."""
    from pipeline.models.nature2026 import Nature2026Model

    # 24 samples, 5 genes, 4 distinct donors
    rng = np.random.RandomState(42)
    x = rng.randn(24, 5).astype(np.float32)
    t = np.linspace(0.0, 70.0, 24).astype(np.float32)
    t_grid = np.linspace(0.0, 70.0, 10).astype(np.float32)

    # Simulate BrainSpan + GTEx donor format (some nan strings)
    donor_raw = ["BS01", "BS01", "BS02", "BS02", "nan", "nan", "nan", "nan"] + [f"D_{i % 4}" for i in range(16)]
    subject_raw = ["SUBJ_BS1", "SUBJ_BS1", "SUBJ_BS2", "SUBJ_BS2", "GTEX_01", "GTEX_01", "GTEX_02", "GTEX_02"] + [f"S_{i % 4}" for i in range(16)]

    donor_s = np.array(donor_raw)
    subj_s = np.array(subject_raw)
    donor_fused = np.where((donor_s != "nan") & (donor_s != "") & (donor_s != "None"), donor_s, subj_s)
    assert "nan" not in donor_fused
    assert donor_fused[4] == "GTEX_01"

    model = Nature2026Model(backend="dreamlet", degree=2)
    mean_pred, std_pred, pred_train, _ = model.fit_and_predict(
        x_train=x,
        t_train=t,
        t_continuous=t_grid,
        donor_ids=donor_fused,
    )
    assert mean_pred.shape == (10, 5)
    assert pred_train.shape == (24, 5)
    assert not np.allclose(mean_pred, 0.0)


def test_time_aware_mlp_autoencoder_architecture_and_training():
    """Verify TimeAwareMLPAutoencoder forward pass, FFN multiplier, and train_autoencoder compatibility."""
    from pipeline.core.models import (
        TimeAwareMLPAutoencoder,
        ConditionedTimeAwareMLPAutoencoder,
    )

    # 1. Unconditioned model
    ae = TimeAwareMLPAutoencoder(input_dim=50, hidden_dim=32, ffn_multiplier=4)
    assert ae.decoder[0].out_features == 128  # 32 * 4 = 128
    assert ae.decoder[3].out_features == 50
    x = torch.randn(16, 50)
    t = torch.randn(16, 1)
    z = ae.encode(x, t)
    assert z.shape == (16, 32)
    recon = ae.decode(z)
    assert recon.shape == (16, 50)

    # 2. Conditioned model
    cae = ConditionedTimeAwareMLPAutoencoder(input_dim=50, condition_dim=8, hidden_dim=32, ffn_multiplier=2)
    assert cae.decoder[0].out_features == 64  # 32 * 2 = 64
    c = torch.randn(16, 8)
    cz = cae.encode(x, t, c)
    assert cz.shape == (16, 32)
    crecon = cae.decode(cz, c)
    assert crecon.shape == (16, 50)

    # 3. train_autoencoder integration
    cfg = AutoencoderConfig(
        model_type="time_aware_mlp",
        hidden_dim=32,
        ffn_multiplier=4,
        epochs=1,
        batch_size=8,
        lr=1e-3,
        use_covariance_loss=False,
    )
    trained_model, z_train = train_autoencoder(x, t, cfg)
    assert isinstance(trained_model, TimeAwareMLPAutoencoder)
    assert z_train.shape == (16, 32)



def test_ot_config_max_cells_parameterization():
    """Verify OTConfig.max_cells controls high-res trajectory downsampling."""
    from pipeline.config import OTConfig

    cfg = OTConfig(max_cells=20)
    assert cfg.max_cells == 20

    # Create dummy data with 50 cells per bin across 3 bins
    n_per_bin = 50
    t_list = [np.full(n_per_bin, age) for age in [0.0, 10.0, 20.0]]
    z_list = [np.random.randn(n_per_bin, 4) for _ in range(3)]
    t_all = torch.tensor(np.concatenate(t_list), dtype=torch.float32)
    z_all = torch.tensor(np.vstack(z_list), dtype=torch.float32)

    # With max_cells=20
    traj_20, _, _ = build_ot_trajectory_highres(
        z_all, t_all, num_bins=3, normalize_cells=True, max_cells=20, smooth=False
    )
    assert traj_20.shape[1] == 20, f"Expected 20 cells per bin, got {traj_20.shape[1]}"

    # With max_cells=35
    traj_35, _, _ = build_ot_trajectory_highres(
        z_all, t_all, num_bins=3, normalize_cells=True, max_cells=35, smooth=False
    )
    assert traj_35.shape[1] == 35, f"Expected 35 cells per bin, got {traj_35.shape[1]}"

    # With max_cells=0 (disabled slicing)
    traj_all, _, _ = build_ot_trajectory_highres(
        z_all, t_all, num_bins=3, normalize_cells=True, max_cells=0, smooth=False
    )
    assert traj_all.shape[1] == n_per_bin


def test_node_lr_scheduler_integration():
    """Verify NodeConfig lr_scheduler (cosine and plateau) steps smoothly in train_node."""
    torch.manual_seed(42)
    z0 = torch.randn(20, 8)
    t_obs = torch.linspace(0.0, 10.0, 5)
    ot_trajs = torch.randn(5, 20, 8)

    # 1. Cosine Annealing scheduler
    cfg_cos = NodeConfig(
        epochs=5,
        lr=1e-2,
        lr_scheduler="cosine",
        lr_min=1e-4,
        trapping_enabled=False,
        use_diversity_loss=False,
    )
    model_cos, hist_cos = train_node(
        z0, t_obs, ot_trajs, cfg_cos, return_history=True
    )
    assert len(hist_cos["loss"]) == 5
    assert not np.isnan(hist_cos["loss"][-1])

    # 2. Plateau scheduler
    cfg_plat = NodeConfig(
        epochs=3,
        lr=1e-2,
        lr_scheduler="plateau",
        lr_min=1e-4,
        trapping_enabled=False,
        use_diversity_loss=False,
    )
    model_plat, hist_plat = train_node(
        z0, t_obs, ot_trajs, cfg_plat, return_history=True
    )
    assert len(hist_plat["loss"]) == 3
    assert not np.isnan(hist_plat["loss"][-1])


def test_normalized_brownian_bridge_math():
    """Verify train_flow_matching with normalized and unit Brownian Bridge does not blow up."""
    torch.manual_seed(42)
    z1 = np.random.randn(30, 8).astype(np.float32)
    z2 = np.random.randn(30, 8).astype(np.float32)
    P = np.ones((30, 30), dtype=np.float32) / 900.0
    couplings = [(z1, z2, 0.0, 25.0, P, None, None)]  # Large dt = 25.0

    # 1. Normalized Brownian bridge
    cfg_norm = NodeConfig(
        epochs=3,
        training_method="flow_matching",
        trajectory_mode="branched_sb",
        sb_diffusion_scale=0.05,
        sb_bridge_type="normalized",
        sb_bridge_dt_ref=4.0,
    )
    model_norm, hist_norm = train_flow_matching(
        couplings, cfg_norm, latent_dim=8, return_history=True
    )
    assert len(hist_norm["loss"]) == 3
    assert not np.isnan(hist_norm["loss"][-1])

    # 2. Unit Brownian bridge
    cfg_unit = NodeConfig(
        epochs=3,
        training_method="flow_matching",
        trajectory_mode="branched_sb",
        sb_diffusion_scale=0.05,
        sb_bridge_type="unit",
    )
    model_unit, hist_unit = train_flow_matching(
        couplings, cfg_unit, latent_dim=8, return_history=True
    )
    assert len(hist_unit["loss"]) == 3
    assert not np.isnan(hist_unit["loss"][-1])


def test_log_age_space_transform_and_ot():
    """Verify log-age space transformation and OT coupling in log space."""
    from pipeline.core.ot import transform_to_log_age, inverse_log_age

    # Test mathematical invertibility
    t_raw = np.array([-0.5, 0.0, 1.0, 10.0, 25.0, 70.0])
    t_log, t_min = transform_to_log_age(t_raw, offset=1.0)
    assert np.all(t_log >= 0.0)
    assert np.all(np.diff(t_log) > 0.0)

    t_rec = inverse_log_age(t_log, offset=1.0, t_min=t_min)
    np.testing.assert_allclose(t_raw, t_rec, rtol=1e-5, atol=1e-5)

    # Test OT coupling with time_space="log"
    z_dummy = np.random.randn(60, 4)
    t_dummy = np.repeat(t_raw, 10)
    couplings, t_binned = compute_binned_ot_couplings(
        z_dummy, t_dummy, num_bins=4, time_space="log", log_time_offset=1.0
    )
    assert len(couplings) >= 2
    # Check that t1 and t2 in couplings are ordered and non-negative
    for z1, z2, t1, t2, P, _, _ in couplings:
        assert t2 > t1
        assert t1 >= 0.0




