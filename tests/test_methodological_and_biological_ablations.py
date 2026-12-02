from __future__ import annotations

import glob
import numpy as np
import pandas as pd
import pytest
import torch

from pipeline.config import AutoencoderConfig, Config, NodeConfig
from pipeline.core.models import (
    BranchedVectorFieldNet,
    ConditionedAutoencoder,
    train_autoencoder,
)


def test_pillar_a_donor_holdout_zero_leakage_and_train_only_standardization():
    from pipeline.core.ablation_splits import (
        compute_ablation_test_mask,
        evaluate_holdout_and_uncertainty_calibration,
        resolve_unified_donor_ids,
        restandardize_train_test_arrays,
    )

    rng = np.random.RandomState(42)

    # 30 donors (12 BrainSpan with donor_id, 18 GTEx with subject_id), 3 brain regions each = 90 samples
    records = []
    idx_names = []
    for d_idx in range(12):
        age = float(np.linspace(-0.5, 18.0, 12)[d_idx])
        for reg in ("DFC", "HIP", "CBC"):
            records.append(
                {
                    "dataset": "BrainSpan",
                    "donor_id": f"BS_{d_idx:03d}",
                    "subject_id": np.nan,
                    "structure_acronym": reg,
                    "age_numerical": age,
                }
            )
            idx_names.append(f"BS_{d_idx:03d}_{reg}_{age:.1f}")
    for g_idx in range(18):
        age = float(np.linspace(21.0, 74.0, 18)[g_idx])
        subj = f"GTEX-{1000 + g_idx}"
        for r_i, reg in enumerate(("DFC", "HIP", "CBC")):
            records.append(
                {
                    "dataset": "GTEx",
                    "donor_id": np.nan,
                    "subject_id": subj,
                    "structure_acronym": reg,
                    "age_numerical": age,
                }
            )
            idx_names.append(f"{subj}-000{r_i}-SM-ABC")

    obs = pd.DataFrame(records, index=idx_names)
    unified_ids = resolve_unified_donor_ids(obs)
    assert len(unified_ids) == 90
    assert len(set(unified_ids)) == 30
    assert not any(
        s in ("", "nan", "None", "NA") or s.endswith(":nan") for s in unified_ids
    )

    # 1. Donor holdout: 0 donor overlap across multi-region samples
    mask_dh, info_dh = compute_ablation_test_mask(
        obs,
        split_strategy="donor_holdout",
        donor_holdout_frac=0.2,
        seed=42,
        are_all_data_used_for_train=False,
    )
    train_donors = set(unified_ids[~mask_dh])
    test_donors = set(unified_ids[mask_dh])
    assert len(test_donors) >= 4
    assert len(train_donors) >= 20
    assert train_donors.isdisjoint(test_donors), (
        f"Donor leakage detected: {train_donors & test_donors}"
    )
    assert info_dh["donor_overlap_count"] == 0

    # 2. Donor 5-fold CV: disjoint partition covering all 30 donors across the 5 folds
    fold_test_sets = []
    for f_idx in range(5):
        m_f, info_f = compute_ablation_test_mask(
            obs,
            split_strategy="donor_kfold",
            cv_n_folds=5,
            cv_fold_index=f_idx,
            seed=42,
            are_all_data_used_for_train=False,
        )
        assert info_f["donor_overlap_count"] == 0
        assert set(unified_ids[~m_f]).isdisjoint(set(unified_ids[m_f]))
        fold_test_sets.append(set(unified_ids[m_f]))
    assert set().union(*fold_test_sets) == set(unified_ids)

    # 3. Multi-window age-gap holdout
    mask_win, _ = compute_ablation_test_mask(
        obs,
        split_strategy="age_window",
        holdout_windows=[[12.0, 25.0], [50.0, 60.0]],
        are_all_data_used_for_train=False,
    )
    ages = obs["age_numerical"].to_numpy()
    expected_win = ((ages >= 12.0) & (ages <= 25.0)) | (
        (ages >= 50.0) & (ages <= 60.0)
    )
    assert np.array_equal(mask_win, expected_win)

    # 3b. Random subsample & donor_subsample: donor-grouped ~50% random holdout with ZERO donor leakage
    mask_rand, info_rand = compute_ablation_test_mask(
        obs,
        split_strategy="random_subsample",
        random_holdout_frac=0.5,
        seed=42,
        are_all_data_used_for_train=False,
    )
    assert info_rand["donor_overlap_count"] == 0
    assert set(unified_ids[~mask_rand]).isdisjoint(set(unified_ids[mask_rand]))
    assert abs((mask_rand.sum() / len(obs)) - 0.5) < 0.05
    assert info_rand["n_train_donors"] == 15
    assert info_rand["n_test_donors"] == 15
    assert info_rand["n_train_samples"] + info_rand["n_test_samples"] == len(obs)

    mask_ds, info_ds = compute_ablation_test_mask(
        obs,
        split_strategy="donor_subsample",
        random_holdout_frac=0.5,
        seed=42,
        are_all_data_used_for_train=False,
    )
    assert np.array_equal(mask_ds, mask_rand)
    assert info_ds["donor_overlap_count"] == 0

    # 4. Train-only standardization: injecting +500 outlier shift in test set must NOT contaminate train scaling
    G = 8
    x_base = rng.normal(2.0, 3.0, size=(90, G)).astype(np.float32)
    x_contaminated = x_base.copy()
    x_contaminated[mask_dh] += 500.0
    x_tr_1, _, mu_1, sd_1 = restandardize_train_test_arrays(
        x_base, ~mask_dh, scale_max_value=None
    )
    x_tr_2, x_te_2, mu_2, sd_2 = restandardize_train_test_arrays(
        x_contaminated, ~mask_dh, scale_max_value=None
    )
    assert np.allclose(x_tr_1, x_tr_2, atol=1e-6)
    assert np.allclose(mu_1, mu_2, atol=1e-6)
    assert np.allclose(sd_1, sd_2, atol=1e-6)
    assert np.allclose(x_tr_2.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(x_tr_2.std(axis=0, ddof=1), 1.0, atol=1e-5)
    assert x_te_2.mean() > 100.0

    # 5. Uncertainty vs design-gap calibration & holdout binned metrics
    t_cont = np.linspace(0.0, 74.0, 75)
    t_tr = ages[~mask_win]
    t_te = ages[mask_win]
    true_curve = np.column_stack([np.sin(0.08 * t_cont + g * 0.3) for g in range(G)])
    d_design = np.min(np.abs(t_cont[:, None] - t_tr[None, :]), axis=1)
    std_pred = np.tile((0.05 + 0.04 * d_design)[:, None], (1, G))
    x_tr_obs = np.column_stack([np.sin(0.08 * t_tr + g * 0.3) for g in range(G)]) + rng.normal(
        0.0, 0.05, size=(len(t_tr), G)
    )
    x_te_obs = np.column_stack([np.sin(0.08 * t_te + g * 0.3) for g in range(G)]) + rng.normal(
        0.0, 0.05, size=(len(t_te), G)
    )

    cal = evaluate_holdout_and_uncertainty_calibration(
        mean_pred_x=true_curve,
        std_pred_x=std_pred,
        t_continuous=t_cont,
        x_train=x_tr_obs,
        t_train=t_tr,
        x_test=x_te_obs,
        t_test=t_te,
        num_bins=8,
    )
    assert cal["uncertainty_design_dist_spearman"] > 0.85
    assert cal["test_r_binned_median"] > 0.85
    assert cal["test_r2_binned_median"] > 0.70
    assert cal["holdout_coverage_95"] > 0.80
    assert cal["test_n_effective_bins"] >= 2.0
    assert all(np.isfinite(v) for v in cal.values())


def test_random_subsample_donor_grouping_and_unique_donor_edge_cases():
    from pipeline.core.ablation_splits import compute_ablation_test_mask

    # Multi-sample donors with unequal sample counts -> 0 donor overlap and ~50% holdout
    records = []
    for d_idx in range(40):
        n_rep = 1 + (d_idx % 4)
        for r in range(n_rep):
            records.append(
                {
                    "donor_id": f"D_{d_idx:03d}",
                    "age_numerical": float(d_idx),
                    "sample_tag": f"D_{d_idx:03d}_{r}",
                }
            )
    obs_multi = pd.DataFrame(records)
    m_multi, info_multi = compute_ablation_test_mask(
        obs_multi,
        split_strategy="random_subsample",
        random_holdout_frac=0.5,
        seed=7,
        are_all_data_used_for_train=False,
    )
    assert info_multi["donor_overlap_count"] == 0
    assert info_multi["n_test_donors"] == 20
    assert info_multi["n_train_donors"] == 20
    assert 0.35 <= (m_multi.sum() / len(obs_multi)) <= 0.65

    # Unique donor per sample (simulated data) -> holds out round(N * frac) samples, 0 overlap
    obs_uniq = pd.DataFrame(
        {
            "donor_id": [f"SIM_{i:03d}" for i in range(50)],
            "age_numerical": np.linspace(0.0, 50.0, 50),
        }
    )
    m_uniq, info_uniq = compute_ablation_test_mask(
        obs_uniq,
        split_strategy="random_subsample",
        random_holdout_frac=0.5,
        seed=123,
        are_all_data_used_for_train=False,
    )
    assert info_uniq["donor_overlap_count"] == 0
    assert info_uniq["n_test_samples"] == 25
    assert info_uniq["n_train_samples"] == 25

    # Single unique donor edge case -> safe empty test mask, 0 overlap
    obs_one = pd.DataFrame(
        {
            "donor_id": ["ONLY_DONOR"] * 4,
            "age_numerical": [10.0, 12.0, 14.0, 16.0],
        }
    )
    m_one, info_one = compute_ablation_test_mask(
        obs_one,
        split_strategy="random_subsample",
        random_holdout_frac=0.5,
        seed=42,
        are_all_data_used_for_train=False,
    )
    assert not np.any(m_one)
    assert info_one["donor_overlap_count"] == 0


def test_holdout_calibrated_w1_and_multivariate_covariance_metrics():
    from pipeline.core.ablation_splits import evaluate_holdout_and_uncertainty_calibration

    rng = np.random.RandomState(42)
    G = 24
    T = 40
    t_cont = np.linspace(0.0, 60.0, T)

    # Correlated gene covariance structure across donors (block-correlated modules)
    L = np.zeros((G, G), dtype=np.float64)
    for g in range(G):
        L[g, g] = 0.45
        block = (g // 6) * 6
        for b_j in range(block, min(block + 6, G)):
            if b_j <= g:
                L[g, b_j] = 0.65
    cov_true = L @ L.T

    phases = rng.uniform(0.0, 2.0 * np.pi, size=G)

    def true_mean_fn(t_arr: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [0.3 * np.sin(0.08 * t_arr + phases[g]) for g in range(G)]
        )

    n_train = 180
    n_test = 180
    t_tr = rng.uniform(0.0, 60.0, size=n_train)
    t_te = rng.uniform(0.0, 60.0, size=n_test)
    x_tr = true_mean_fn(t_tr) + rng.multivariate_normal(np.zeros(G), cov_true, size=n_train)
    x_te = true_mean_fn(t_te) + rng.multivariate_normal(np.zeros(G), cov_true, size=n_test)

    true_curve = true_mean_fn(t_cont)

    # 1. Deterministic mean-only baseline (shape (T, 1, G), zero cross-cell spread)
    det_nodes = true_curve[:, None, :]
    det_std = np.zeros_like(true_curve)
    res_det = evaluate_holdout_and_uncertainty_calibration(
        mean_pred_x=true_curve,
        std_pred_x=det_std,
        t_continuous=t_cont,
        x_train=x_tr,
        t_train=t_tr,
        x_test=x_te,
        t_test=t_te,
        num_bins=10,
        pred_x_node=det_nodes,
    )

    # 2. Multivariate correlated generative sampler matching x_test's covariance
    n_cells = 60
    gen_corr_nodes = np.empty((T, n_cells, G), dtype=np.float64)
    for ti in range(T):
        gen_corr_nodes[ti] = true_curve[ti][None, :] + rng.multivariate_normal(
            np.zeros(G), cov_true, size=n_cells
        )
    gen_corr_mean = gen_corr_nodes.mean(axis=1)
    # Epistemic std of mean (~small), matching fair calibrated comparison
    gen_corr_std = np.full_like(gen_corr_mean, 0.05)
    res_corr = evaluate_holdout_and_uncertainty_calibration(
        mean_pred_x=gen_corr_mean,
        std_pred_x=gen_corr_std,
        t_continuous=t_cont,
        x_train=x_tr,
        t_train=t_tr,
        x_test=x_te,
        t_test=t_te,
        num_bins=10,
        pred_x_node=gen_corr_nodes,
    )

    # 3. Independent-gene (univariate diagonal) noisy sampler (no cross-gene covariance)
    diag_stds = np.sqrt(np.diag(cov_true))
    gen_indep_nodes = true_curve[:, None, :] + rng.normal(
        0.0, 1.0, size=(T, n_cells, G)
    ) * diag_stds[None, None, :]
    res_indep = evaluate_holdout_and_uncertainty_calibration(
        mean_pred_x=gen_indep_nodes.mean(axis=1),
        std_pred_x=np.full_like(true_curve, 0.05),
        t_continuous=t_cont,
        x_train=x_tr,
        t_train=t_tr,
        x_test=x_te,
        t_test=t_te,
        num_bins=10,
        pred_x_node=gen_indep_nodes,
    )

    required_keys = (
        "test_gene_w1",
        "test_gene_w1_calibrated",
        "test_rmse",
        "holdout_mean_abs_error",
        "test_cov_corr",
        "test_cov_frobenius_rel",
        "test_swd_top_genes",
        "test_n_effective_bins",
    )
    for res_dict in (res_det, res_corr, res_indep):
        for k in required_keys:
            assert k in res_dict, f"Missing metric {k}"
            assert isinstance(res_dict[k], float)
            assert np.isfinite(res_dict[k]), f"Non-finite metric {k}: {res_dict[k]}"
        assert res_dict["test_n_effective_bins"] == 10.0

    # Raw test_gene_w1 unfairly penalizes zero-spread deterministic mean-only baseline;
    # test_gene_w1_calibrated brings the true-mean deterministic baseline into fair parity!
    assert res_det["test_gene_w1"] > 0.60
    assert res_det["test_gene_w1_calibrated"] < 0.20
    assert abs(res_det["test_gene_w1_calibrated"] - res_corr["test_gene_w1_calibrated"]) < 0.15

    # Correlated generative model decisively beats deterministic & independent baselines on covariance & SWD
    assert res_corr["test_cov_corr"] > 0.85
    assert res_corr["test_cov_corr"] > res_det["test_cov_corr"] + 0.50
    assert res_corr["test_cov_corr"] > res_indep["test_cov_corr"] + 0.50
    assert res_corr["test_cov_frobenius_rel"] < res_det["test_cov_frobenius_rel"] * 0.4
    assert res_corr["test_cov_frobenius_rel"] < res_indep["test_cov_frobenius_rel"] * 0.5
    assert res_corr["test_swd_top_genes"] < res_det["test_swd_top_genes"]
    assert res_corr["test_swd_top_genes"] < res_indep["test_swd_top_genes"]

    # Tiny synthetic edge-case fixtures (2 samples, single age bin, 1 gene) ->
    # computable point-error metrics remain finite while uncomputable <3-sample / <2-bin /
    # constant-uncertainty metrics are honestly NaN rather than silent 0.0.
    res_tiny = evaluate_holdout_and_uncertainty_calibration(
        mean_pred_x=np.array([[1.0], [1.0]]),
        std_pred_x=np.array([[0.1], [0.1]]),
        t_continuous=np.array([20.0, 40.0]),
        x_train=np.array([[1.0], [1.1]]),
        t_train=np.array([20.0, 25.0]),
        x_test=np.array([[1.2], [0.9]]),
        t_test=np.array([30.0, 30.0]),
        num_bins=10,
        pred_x_node=np.array([[[1.0]], [[1.0]]]),
    )
    assert res_tiny["test_n_effective_bins"] == 1.0
    for finite_key in ("test_rmse", "holdout_mean_abs_error", "test_gene_w1", "test_gene_w1_calibrated", "test_swd_top_genes"):
        assert np.isfinite(res_tiny[finite_key]), f"{finite_key} should be finite: {res_tiny[finite_key]}"
    for nan_key in ("test_cov_frobenius_rel", "test_cov_corr", "test_r_binned_median", "test_mse_binned", "uncertainty_design_dist_spearman"):
        assert np.isnan(res_tiny[nan_key]), f"{nan_key} should be NaN on <3 samples / <2 bins / constant std: {res_tiny[nan_key]}"


def test_pillar_b_within_age_bin_deconvolution_preserves_intrinsic_aging_and_bifurcation():
    from pipeline.core.deconvolution import (
        compute_counterfactual_clamped_conditions,
        estimate_celltype_proportions,
        evaluate_intrinsic_plasticity_retention,
        residualize_celltype_within_age_bins,
    )

    rng = np.random.RandomState(42)
    N = 240
    ages = np.linspace(0.0, 75.0, N)

    # True composition shift with age + within-age-bin donor variation
    noise_comp = rng.normal(0.0, 0.08, size=N)
    w_exc_true = np.clip(0.65 - 0.004 * ages + noise_comp, 0.10, 0.85)
    w_ast_true = 1.0 - w_exc_true
    W_true = np.column_stack([w_exc_true, w_ast_true])

    gene_names = [
        "SLC17A7",
        "CAMK2A",
        "NRGN",
        "AQP4",
        "GFAP",
        "ALDH1L1",
        "BDNF",
        "ARC",
        "GRIN1",
    ]
    markers = {
        "Excitatory": ["SLC17A7", "CAMK2A", "NRGN"],
        "Astrocyte": ["AQP4", "GFAP", "ALDH1L1"],
    }
    pathways = {
        "long_term_potentiation": {
            "title": "Long-term potentiation",
            "kegg_id": "hsa04720",
            "genes": ["CAMK2A", "BDNF", "ARC", "GRIN1"],
        }
    }

    # Marker genes reflect cell-type proportions; plasticity genes ALSO have a strong cell-intrinsic adult slope (-0.05/yr)
    comp_loadings = np.array(
        [
            [3.0, 2.5, 2.8, -2.5, -3.0, -2.6, 1.5, 1.2, 1.4],  # Excitatory
            [-2.5, -2.0, -2.2, 3.0, 3.2, 2.8, -1.0, -0.8, -1.1],  # Astrocyte
        ],
        dtype=np.float32,
    )
    adult_age = np.maximum(0.0, ages - 20.0)
    post_45 = np.maximum(0.0, ages - 45.0)
    signs = np.where(np.arange(N) % 2 == 0, 1.0, -1.0)

    intrinsic_signal = np.zeros((N, len(gene_names)), dtype=np.float32)
    for g_i in (1, 6, 7, 8):  # CAMK2A, BDNF, ARC, GRIN1 have true intrinsic decline & bifurcation
        intrinsic_signal[:, g_i] = -0.05 * adult_age + signs * 0.04 * post_45

    expr = (
        W_true @ comp_loadings
        + intrinsic_signal
        + rng.normal(0.0, 0.05, size=(N, len(gene_names)))
    ).astype(np.float32)

    W_est, ct_names = estimate_celltype_proportions(expr, gene_names, markers=markers)
    assert W_est.shape == (N, 2)
    assert ct_names == ["Excitatory", "Astrocyte"]
    assert np.all(W_est >= 0.0)
    assert np.allclose(W_est.sum(axis=1), 1.0, atol=1e-5)
    corr_exc = np.corrcoef(W_est[:, 0], w_exc_true)[0, 1]
    assert corr_exc > 0.90

    res = residualize_celltype_within_age_bins(
        expr, ages, W_est, num_bins=12, ref_age_window=(20.0, 30.0), ridge_alpha=0.1
    )
    expr_intr = res["expr_intrinsic"]
    assert expr_intr.shape == expr.shape
    assert 0.05 < res["compositional_variance_fraction"] < 0.99

    # True intrinsic adult slope on BDNF (idx 6) must be preserved (~ -0.05/yr), NOT wiped out!
    adult_mask = ages >= 20.0
    slope_intr_bdnf = np.polyfit(ages[adult_mask], expr_intr[adult_mask, 6], 1)[0]
    assert slope_intr_bdnf < -0.025, (
        f"Within-age-bin residualization erased true cell-intrinsic aging slope: {slope_intr_bdnf:.4f}"
    )

    # Counterfactual clamped conditions check
    reg_oh = np.eye(3, dtype=np.float32)[np.arange(N) % 3]
    c_obs, c_cf, w_ref = compute_counterfactual_clamped_conditions(
        reg_oh, W_est, ages, ref_age_window=(20.0, 30.0)
    )
    assert c_obs.shape == (N, 5)
    assert c_cf.shape == (N, 5)
    assert np.allclose(c_cf[:, :3], reg_oh)
    assert np.allclose(c_cf[:, 3:], w_ref[None, :], atol=1e-6)

    # Intrinsic plasticity & bifurcation retention metrics
    t_grid = np.linspace(0.0, 75.0, 76)
    raw_b0 = np.outer(-0.07 * np.maximum(0.0, t_grid - 20.0) + 0.04 * np.maximum(0.0, t_grid - 45.0), np.ones(len(gene_names)))
    raw_b1 = np.outer(-0.07 * np.maximum(0.0, t_grid - 20.0) - 0.04 * np.maximum(0.0, t_grid - 45.0), np.ones(len(gene_names)))
    intr_b0 = np.outer(-0.05 * np.maximum(0.0, t_grid - 20.0) + 0.035 * np.maximum(0.0, t_grid - 45.0), np.ones(len(gene_names)))
    intr_b1 = np.outer(-0.05 * np.maximum(0.0, t_grid - 20.0) - 0.035 * np.maximum(0.0, t_grid - 45.0), np.ones(len(gene_names)))
    ret = evaluate_intrinsic_plasticity_retention(
        raw_b0, intr_b0, t_grid, gene_names, pathways, raw_b1_traj=raw_b1, intrinsic_b1_traj=intr_b1, branch_age=45.0
    )
    assert 0.5 < ret["intrinsic_plasticity_slope_retention"] < 1.0
    assert 0.7 < ret["intrinsic_bifurcation_retention"] < 1.05


def test_pillar_c_regulatory_prior_enrichment_and_insilico_tf_perturbation():
    from pipeline.analysis.perturbation import (
        evaluate_regulatory_prior_enrichment,
        run_insilico_tf_perturbation,
    )

    rng = np.random.RandomState(42)
    eval_genes = [
        "CREB1",
        "EGR1",
        "NPAS4",
        "MEF2C",
        "BDNF",
        "ARC",
        "SYN1",
        "NPTX2",
        "HOMER1",
        "VGF",
        "GAD1",
        "GRIN2B",
        "GENE_NOISE1",
        "GENE_NOISE2",
        "GENE_NOISE3",
        "GENE_NOISE4",
    ]
    M = len(eval_genes)

    # 1. Planted true TF -> target edges achieve statistically significant fold enrichment
    score_true = rng.uniform(0.0, 0.05, size=(M, M))
    planted_edges = [
        ("CREB1", "BDNF"),
        ("CREB1", "ARC"),
        ("CREB1", "VGF"),
        ("CREB1", "SYN1"),
        ("CREB1", "GRIN2B"),
        ("EGR1", "ARC"),
        ("EGR1", "SYN1"),
        ("EGR1", "BDNF"),
        ("NPAS4", "BDNF"),
        ("NPAS4", "NPTX2"),
        ("NPAS4", "GAD1"),
        ("MEF2C", "ARC"),
        ("MEF2C", "HOMER1"),
    ]
    for src, dst in planted_edges:
        score_true[eval_genes.index(src), eval_genes.index(dst)] = 5.0

    enr_true = evaluate_regulatory_prior_enrichment(
        score_true, eval_genes, top_k=12, n_permutations=500, seed=42
    )
    assert enr_true["prior_precision_at_k"] > 0.75
    assert enr_true["prior_fold_enrichment"] > 2.0
    assert enr_true["prior_permutation_pvalue"] < 0.02
    assert enr_true["tf_source_fraction_top_k"] > 0.80

    # Pure random matrix has no spurious enrichment
    score_rand = rng.uniform(0.0, 1.0, size=(M, M))
    enr_rand = evaluate_regulatory_prior_enrichment(
        score_rand, eval_genes, top_k=12, n_permutations=300, seed=42
    )
    assert enr_rand["prior_permutation_pvalue"] > 0.05

    # 2. In-Silico TF clamp perturbation rollout on ConditionedAutoencoder + BranchedVectorFieldNet
    torch.manual_seed(42)
    N_cells = 64
    t_obs = torch.linspace(0.0, 75.0, N_cells)
    conds = torch.zeros(N_cells, 2)
    conds[:32, 0] = 1.0
    conds[32:, 1] = 1.0

    x_obs = torch.randn(N_cells, M) * 0.1
    # Make CREB1 (0), BDNF (4), ARC (5) decline strongly with age
    age_norm = (t_obs - 25.0) / 50.0
    x_obs[:, 0] = -1.5 * age_norm
    x_obs[:, 4] = -1.2 * age_norm
    x_obs[:, 5] = -1.0 * age_norm

    ae_cfg = AutoencoderConfig(
        model_type="robust",
        hidden_dim=8,
        ae_pretrain_epochs=8,
        ae_finetune_epochs=8,
        batch_size=32,
        lr=5e-3,
        use_condition=True,
    )
    ae_model, _, _ = train_autoencoder(
        x_obs, t_obs, ae_cfg, device="cpu", conditions=conds, return_history=True
    )
    vf_model = BranchedVectorFieldNet(
        latent_dim=8,
        num_branches=2,
        branch_age=45.0,
        learnable_branch_age=False,
        condition_dim=2,
        dropout_p=0.0,
    )
    t_cont = torch.linspace(0.0, 75.0, 31)
    pathways = {
        "long_term_potentiation": {
            "title": "LTP",
            "kegg_id": "hsa04720",
            "genes": ["BDNF", "ARC", "GRIN2B"],
        }
    }
    pert_res = run_insilico_tf_perturbation(
        ae_model=ae_model,
        node_model=vf_model,
        x_obs=x_obs,
        t_obs=t_obs,
        t_continuous=t_cont,
        gene_names=eval_genes,
        pathways=pathways,
        conditions=conds,
        perturbation_age=40.0,
        young_age_window=(18.0, 32.0),
        top_n_tfs=4,
        device="cpu",
    )
    summary = pert_res["summary_metrics"]
    assert summary["insilico_n_tested_tfs"] >= 1
    assert np.isfinite(summary["insilico_top_tf_rescue_score"])
    assert np.isfinite(summary["insilico_cocktail_rescue_score"])
    assert len(pert_res["ranking"]) >= 2


def test_all_new_ablation_yaml_configs_parse_cleanly():
    yaml_files = sorted(glob.glob("experiments/configs/exp_04*_ablation_*.yaml"))
    assert len(yaml_files) >= 8, f"Expected at least 8 exp_04* ablation YAMLs, found {yaml_files}"
    for ypath in yaml_files:
        cfg = Config.from_yaml(ypath)
        assert cfg is not None
