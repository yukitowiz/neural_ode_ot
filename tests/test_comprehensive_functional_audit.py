from __future__ import annotations

import inspect
import io
import numpy as np
import pytest
import torch

from pipeline.config import AutoencoderConfig, NodeConfig
from pipeline.core.ot import (
    _compute_smart_age_bins,
    compute_binned_ot_couplings,
    inverse_log_age,
    transform_to_log_age,
)
from pipeline.core.models import (
    BranchedVectorFieldNet,
    ConditionedTimeAwareAutoencoder,
    ConditionedTimeAwareMLPAutoencoder,
    ConditionedTimeAwareTransformer,
    NeuralSDE,
    TimeAwareAutoencoder,
    TimeAwareMLPAutoencoder,
    TimeAwareTransformer,
    VariationalAutoencoder,
    simulate_sde,
    train_autoencoder,
    train_flow_matching,
    train_node,
)
from pipeline.models.gam import GAMModel
from pipeline.analysis.pathway_plasticity import (
    compute_pathway_kinematics,
    evaluate_cascade_temporal_ordering,
    evaluate_regional_plasticity_profile,
    identify_plasticity_bifurcation_drivers,
)
from pipeline.analysis.theoretical_metrics import compute_sampling_geometry
from pipeline.analysis.clustering import compute_dynamic_features


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def _call_train_node(
    z0: torch.Tensor,
    t_obs: torch.Tensor,
    ot_trajs: torch.Tensor,
    cfg: NodeConfig,
    latent_dim: int,
    **kwargs,
):
    """Invoke train_node cleanly regardless of positional signature convention."""
    sig = inspect.signature(train_node)
    first_param = next(iter(sig.parameters))
    if first_param == "z0":
        return train_node(z0, t_obs, ot_trajs, cfg, **kwargs)
    return train_node(ot_trajs, t_obs, cfg, latent_dim, **kwargs)


def _make_paired_bifurcation_couplings(
    t_star: float | None,
    *,
    num_couplings: int = 15,
    n_per_bin: int = 64,
    latent_dim: int = 8,
    base_v: float = 0.05,
    split_amp: float = 0.4,
    v_true: np.ndarray | None = None,
    disp_jitter: float = 0.0,
    seed: int = 42,
):
    """Construct synthetic multi-bin couplings over [0.0, 75.0] with exact paired OT matrix."""
    rng = np.random.RandomState(seed)
    t_edges = np.linspace(0.0, 75.0, num_couplings + 1)
    half = n_per_bin // 2
    P = (np.eye(n_per_bin, dtype=np.float32) / float(n_per_bin)).astype(np.float32)

    base_vec = np.full(latent_dim, base_v, dtype=np.float32)
    if v_true is None:
        v_true = np.zeros(latent_dim, dtype=np.float32)
        v_true[:4] = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32) / 2.0
    else:
        v_true = np.asarray(v_true, dtype=np.float32)

    couplings = []
    for k in range(num_couplings):
        t1 = float(t_edges[k])
        t2 = float(t_edges[k + 1])
        dt = t2 - t1

        # Shared cell cloud so trunk alone cannot separate cohorts without branch gating
        z_half = rng.normal(0.0, 0.30, size=(half, latent_dim)).astype(np.float32)
        z1 = np.vstack([z_half, z_half]) + base_vec * t1

        if t_star is not None and t2 > t_star:
            active_frac = float(np.clip((t2 - t_star) / dt, 0.0, 1.0))
            v_pos = base_vec + (split_amp * active_frac) * v_true
            v_neg = base_vec - (split_amp * active_frac) * v_true
            z2 = np.vstack(
                [
                    z1[:half] + dt * v_pos,
                    z1[half:] + dt * v_neg,
                ]
            ).astype(np.float32)
        else:
            z2 = (z1 + dt * base_vec).astype(np.float32)

        if disp_jitter > 0.0:
            z2 = (z2 + rng.normal(0.0, disp_jitter, size=z2.shape)).astype(np.float32)

        couplings.append((z1, z2, t1, t2, P.copy(), None, None))

    return couplings


# ---------------------------------------------------------------------------
# 1. Learnable Branch Age Discovery (Early, Late, and Unimodal)
# ---------------------------------------------------------------------------
def test_learnable_branch_age_discovers_early_and_late_bifurcations():
    D = 8
    N = 64

    # Case A: Early bifurcation at t* = 25.0 (initialized at 45.0 -> moves down into [18, 32])
    torch.manual_seed(42)
    np.random.seed(42)
    couplings_early = _make_paired_bifurcation_couplings(
        t_star=25.0, num_couplings=15, n_per_bin=N, latent_dim=D, base_v=0.05, split_amp=0.4, seed=42
    )
    cfg_early = NodeConfig(
        training_method="flow_matching",
        trajectory_mode="branched_mixture",
        num_branches=2,
        branch_age=45.0,
        learnable_branch_age=True,
        epochs=100,
        lr=1e-3,
        fm_batch_size=256,
    )
    model_early = train_flow_matching(couplings_early, cfg_early, latent_dim=D, device="cpu")
    b_early = float(model_early.branch_age.item())
    assert 18.0 <= b_early <= 32.0, f"Expected early branch_age in [18.0, 32.0], got {b_early:.2f}"

    # Case B: Late bifurcation at t* = 60.0 (initialized at 45.0 -> moves up into [52, 66])
    torch.manual_seed(42)
    np.random.seed(42)
    couplings_late = _make_paired_bifurcation_couplings(
        t_star=60.0, num_couplings=15, n_per_bin=N, latent_dim=D, base_v=0.05, split_amp=0.4, seed=43
    )
    cfg_late = NodeConfig(
        training_method="flow_matching",
        trajectory_mode="branched_mixture",
        num_branches=2,
        branch_age=45.0,
        learnable_branch_age=True,
        epochs=100,
        lr=1e-3,
        fm_batch_size=256,
    )
    model_late = train_flow_matching(couplings_late, cfg_late, latent_dim=D, device="cpu")
    b_late = float(model_late.branch_age.item())
    assert 52.0 <= b_late <= 66.0, f"Expected late branch_age in [52.0, 66.0], got {b_late:.2f}"

    # Case C: Unimodal (no bifurcation anywhere -> gate pushed late > 55.0)
    torch.manual_seed(42)
    np.random.seed(42)
    couplings_unimodal = _make_paired_bifurcation_couplings(
        t_star=None, num_couplings=15, n_per_bin=N, latent_dim=D, base_v=0.05, split_amp=0.0, seed=44
    )
    cfg_unimodal = NodeConfig(
        training_method="flow_matching",
        trajectory_mode="branched_mixture",
        num_branches=2,
        branch_age=45.0,
        learnable_branch_age=True,
        epochs=100,
        lr=1e-3,
        fm_batch_size=256,
    )
    model_unimodal = train_flow_matching(couplings_unimodal, cfg_unimodal, latent_dim=D, device="cpu")
    b_unimodal = float(model_unimodal.branch_age.item())
    assert b_unimodal > 55.0, f"Expected unimodal branch_age > 55.0, got {b_unimodal:.2f}"


# ---------------------------------------------------------------------------
# 2. SVD Principal Axis Splitting & Cross-Bin Sign Alignment
# ---------------------------------------------------------------------------
def test_svd_principal_axis_splitting_and_sign_alignment():
    torch.manual_seed(42)
    np.random.seed(42)

    D = 8
    v_true = np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32) / np.sqrt(2.0)
    assert abs(float(np.dot(v_true, np.ones(D, dtype=np.float32)))) < 1e-6

    couplings = _make_paired_bifurcation_couplings(
        t_star=42.0,
        num_couplings=15,
        n_per_bin=64,
        latent_dim=D,
        base_v=0.05,
        split_amp=0.45,
        v_true=v_true,
        disp_jitter=0.005,
        seed=42,
    )

    cfg = NodeConfig(
        training_method="flow_matching",
        trajectory_mode="branched_mixture",
        num_branches=2,
        branch_age=45.0,
        learnable_branch_age=False,
        dropout_p=0.0,
        epochs=80,
        lr=2e-3,
        fm_batch_size=256,
    )
    model = train_flow_matching(couplings, cfg, latent_dim=D, device="cpu")
    assert isinstance(model, BranchedVectorFieldNet)
    model.eval()

    delta_vs: dict[float, np.ndarray] = {}
    with torch.no_grad():
        for t_val in (55.0, 65.0, 72.0):
            z_eval = torch.full((16, D), 0.05 * t_val, dtype=torch.float32)
            t_tensor = torch.tensor([t_val], dtype=torch.float32)
            v0 = model(t_tensor, z_eval, branch_idx=0)
            v1 = model(t_tensor, z_eval, branch_idx=1)
            dv = (v0 - v1).mean(dim=0).cpu().numpy()
            delta_vs[t_val] = dv
            cos_to_true = abs(_cosine_similarity(dv, v_true))
            assert cos_to_true > 0.92, (
                f"At age {t_val}, |cos(delta_v, v_true)| = {cos_to_true:.4f} <= 0.92"
            )

    sign_align_55_72 = _cosine_similarity(delta_vs[55.0], delta_vs[72.0])
    sign_align_55_65 = _cosine_similarity(delta_vs[55.0], delta_vs[65.0])
    assert sign_align_55_72 > 0.95, f"Branch sign flipped across bins: cos(55, 72)={sign_align_55_72:.4f}"
    assert sign_align_55_65 > 0.95, f"Branch sign flipped across bins: cos(55, 65)={sign_align_55_65:.4f}"


# ---------------------------------------------------------------------------
# 3. Log-Age End-to-End Prenatal Separation, Branching, and Inference
# ---------------------------------------------------------------------------
def test_log_age_end_to_end_prenatal_branching_and_inference():
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.RandomState(42)

    D = 6
    t_pre = np.full(20, -0.5, dtype=np.float32)
    log_stages = np.linspace(np.log2(0.1 + 1.5), np.log2(74.5 + 1.5), 11, dtype=np.float32)
    post_stages = inverse_log_age(log_stages, offset=1.0, t_min=-0.5).astype(np.float32)
    t_post = np.repeat(post_stages, 18)[:180]  # n=180 postnatal samples spanning [0.1, 74.5]
    signs_post = np.tile(np.array([1.0, -1.0], dtype=np.float32), 90)

    t_raw = np.concatenate([t_pre, t_post])
    signs_all = np.concatenate([np.zeros(20, dtype=np.float32), signs_post])

    u_base = np.array([1.0, -1.0, 0.5, -0.5, 0.0, 0.0], dtype=np.float32)
    u_base /= np.linalg.norm(u_base)
    u_split = np.array([0.0, 0.0, 0.0, 0.0, 1.0, -1.0], dtype=np.float32) / np.sqrt(2.0)

    t_log_np, t_min_emp = transform_to_log_age(t_raw, offset=1.0)
    assert t_min_emp == pytest.approx(-0.5)
    t_rec = inverse_log_age(t_log_np, offset=1.0, t_min=t_min_emp)
    np.testing.assert_allclose(t_rec, t_raw, atol=1e-4)

    # Verify smart age binning strictly isolates prenatal t_raw < 0 in Bin 1 even on log-transformed ages
    smart_bins = _compute_smart_age_bins(t_log_np, num_bins=12, raw_t=t_raw)
    assert np.all(smart_bins[t_raw < 0.0] == 1), "Prenatal samples must be 100% in Bin 1"
    assert np.all(smart_bins[t_raw >= 0.0] != 1), "Postnatal samples must have 0% presence in Bin 1"

    t_log_split = float(np.log2(45.0 - (-0.5) + 1.0))  # log2(46.5)
    z_clean = (
        0.5 * t_log_np[:, None] * u_base[None, :]
        + signs_all[:, None] * 1.0 * np.maximum(0.0, t_log_np - t_log_split)[:, None] * u_split[None, :]
    ).astype(np.float32)
    z_all = z_clean + 0.03 * rng.randn(len(t_raw), D).astype(np.float32)

    couplings, t_binned = compute_binned_ot_couplings(
        torch.from_numpy(z_all),
        torch.from_numpy(t_raw),
        num_bins=12,
        sinkhorn_eps=0.05,
        time_space="log",
        log_time_offset=1.0,
        t_min_ref=-0.5,
    )
    assert len(couplings) >= 8
    for _, _, t1, t2, _, _, _ in couplings:
        assert 0.0 <= t1 < t2 <= 6.4, f"Coupling times ({t1}, {t2}) not in log2 space [0, ~6.3]"
    t_binned_arr = np.asarray(t_binned, dtype=np.float64)
    assert t_binned_arr.min() == pytest.approx(0.0, abs=1e-4)
    assert 5.5 <= t_binned_arr.max() <= 6.4

    cfg_log_branched = NodeConfig(
        training_method="flow_matching",
        trajectory_mode="branched_mixture",
        num_branches=2,
        branch_age=45.0,
        learnable_branch_age=True,
        branch_transition_width=5.0,
        dropout_p=0.0,
        epochs=150,
        lr=5e-3,
        fm_batch_size=256,
        time_space="log",
        log_time_offset=1.0,
    )
    model, history = train_flow_matching(
        couplings,
        cfg_log_branched,
        latent_dim=D,
        device="cpu",
        return_history=True,
        t_min_ref=-0.5,
    )
    assert float(model._t_min_ref.item()) == pytest.approx(-0.5)
    b_hist_last = float(history["branch_age_history"][-1])
    assert 20.0 <= b_hist_last <= 68.0, (
        f"Expected branch_age_history in real years [20, 68], got {b_hist_last:.3f}"
    )

    model.eval()
    t_continuous = torch.linspace(-0.5, 70.0, 60)
    t_integ, _ = transform_to_log_age(t_continuous, offset=1.0, t_min=-0.5)
    z0_prenatal = torch.from_numpy(z_all[t_raw < 0.0])

    with torch.no_grad():
        traj_b0 = simulate_sde(
            model, z0_prenatal, t_integ, branch_idx=0, sigma=0.0, device="cpu", max_dt=0.05
        )
        traj_b1 = simulate_sde(
            model, z0_prenatal, t_integ, branch_idx=1, sigma=0.0, device="cpu", max_dt=0.05
        )

    mean_b0 = traj_b0.mean(dim=1).cpu().numpy()
    mean_b1 = traj_b1.mean(dim=1).cpu().numpy()
    div_at_70 = float(np.linalg.norm(mean_b0[-1] - mean_b1[-1]))
    assert div_at_70 > 0.25, f"Branches failed to diverge at 70y in log-age integration: {div_at_70:.4f}"

    pred_mean = 0.5 * (mean_b0 + mean_b1)
    gt_mean = 0.5 * t_integ.cpu().numpy()[:, None] * u_base[None, :]
    assert float(np.max(np.abs(pred_mean))) < 5.0, "Trajectory suffered blowup in log-age integration!"
    r_val = float(np.corrcoef(pred_mean.ravel(), gt_mean.ravel())[0, 1])
    assert r_val > 0.95, f"Expected R > 0.95 against ground truth mean trajectory, got {r_val:.4f}"


# ---------------------------------------------------------------------------
# 4. VariationalAutoencoder Reconstructs Negative and Positive Z-scores
# ---------------------------------------------------------------------------
def test_vae_reconstructs_negative_and_positive_zscores():
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.RandomState(42)

    N, G = 160, 24
    factors = rng.randn(N, 4).astype(np.float32)
    factors[0] = np.array([2.8, 2.2, -1.6, 1.2], dtype=np.float32)
    factors[1] = np.array([-2.8, -2.2, 1.6, -1.2], dtype=np.float32)
    loadings = rng.randn(4, G).astype(np.float32)
    X_raw = factors @ loadings
    X_np = (X_raw - X_raw.mean(axis=0, keepdims=True)) / (X_raw.std(axis=0, keepdims=True) + 1e-8)
    X_np = np.clip(X_np, -3.5, 3.5).astype(np.float32)

    X_tensor = torch.from_numpy(X_np)
    t_tensor = torch.linspace(0.0, 70.0, N)

    cfg = AutoencoderConfig(
        model_type="vae",
        hidden_dim=8,
        lr=3e-3,
        batch_size=32,
        epochs=120,
        ae_pretrain_epochs=0,
        ae_finetune_epochs=120,
        use_covariance_loss=False,
    )
    vae_model, _ = train_autoencoder(X_tensor, t_tensor, cfg, device="cpu")
    assert isinstance(vae_model, VariationalAutoencoder)
    vae_model.eval()

    with torch.no_grad():
        mu, _ = vae_model.encode(X_tensor)
        X_hat = vae_model.decode(mu).cpu().numpy()

    ss_res = float(np.sum((X_np - X_hat) ** 2))
    ss_tot = float(np.sum((X_np - X_np.mean()) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-12)

    assert float(X_hat.min()) < -1.5, f"Expected negative Z-score reconstruction < -1.5, got {X_hat.min():.3f}"
    assert float(X_hat.max()) > 1.5, f"Expected positive Z-score reconstruction > 1.5, got {X_hat.max():.3f}"
    assert r2 > 0.80, f"Expected overall R^2 > 0.80 on rank-4 Z-score data, got {r2:.4f}"


# ---------------------------------------------------------------------------
# 5. TimeAwareMLP Conditioned & Unconditioned Zero-Shot Reload (3D Pattern)
# ---------------------------------------------------------------------------
def test_timeaware_mlp_conditioned_and_unconditioned_zero_shot_reload():
    torch.manual_seed(42)
    np.random.seed(42)

    N, G, C = 12, 16, 4
    x = torch.randn(N, G)
    t = torch.linspace(-0.5, 74.5, N)
    c = torch.zeros(N, C)
    c[torch.arange(N), torch.arange(N) % C] = 1.0

    mlp_params = inspect.signature(TimeAwareMLPAutoencoder.__init__).parameters
    if "latent_dim" in mlp_params:
        z_dim = 6
        ae1 = TimeAwareMLPAutoencoder(input_dim=G, latent_dim=z_dim)
        cae1 = ConditionedTimeAwareMLPAutoencoder(input_dim=G, latent_dim=z_dim, condition_dim=C)
    else:
        z_dim = 8
        ae1 = TimeAwareMLPAutoencoder(input_dim=G, hidden_dim=z_dim)
        cae1 = ConditionedTimeAwareMLPAutoencoder(input_dim=G, condition_dim=C, hidden_dim=z_dim)

    ae1.eval()
    cae1.eval()

    transformer_types = (
        TimeAwareAutoencoder,
        TimeAwareTransformer,
        TimeAwareMLPAutoencoder,
        ConditionedTimeAwareAutoencoder,
        ConditionedTimeAwareTransformer,
        ConditionedTimeAwareMLPAutoencoder,
    )
    assert isinstance(ae1, transformer_types)
    assert isinstance(cae1, transformer_types)

    xt_3d = x.unsqueeze(0)
    tt_3d = t.unsqueeze(0).unsqueeze(-1)
    ct_3d = c.unsqueeze(0)

    with torch.no_grad():
        z_pre = ae1.encode(xt_3d, tt_3d).reshape(-1, z_dim)
        x_pre = ae1.decode(z_pre)
        cz_pre = cae1.encode(xt_3d, tt_3d, ct_3d).reshape(-1, z_dim)
        cx_pre = cae1.decode(cz_pre, c)

    buf_ae = io.BytesIO()
    torch.save(ae1.state_dict(), buf_ae)
    buf_ae.seek(0)

    buf_cae = io.BytesIO()
    torch.save(cae1.state_dict(), buf_cae)
    buf_cae.seek(0)

    if "latent_dim" in mlp_params:
        ae2 = TimeAwareMLPAutoencoder(input_dim=G, latent_dim=z_dim)
        cae2 = ConditionedTimeAwareMLPAutoencoder(input_dim=G, latent_dim=z_dim, condition_dim=C)
    else:
        ae2 = TimeAwareMLPAutoencoder(input_dim=G, hidden_dim=z_dim)
        cae2 = ConditionedTimeAwareMLPAutoencoder(input_dim=G, condition_dim=C, hidden_dim=z_dim)

    ae2.load_state_dict(torch.load(buf_ae, weights_only=False))
    cae2.load_state_dict(torch.load(buf_cae, weights_only=False))
    ae2.eval()
    cae2.eval()

    with torch.no_grad():
        z_post = ae2.encode(xt_3d, tt_3d).reshape(-1, z_dim)
        x_post = ae2.decode(z_post)
        cz_post = cae2.encode(xt_3d, tt_3d, ct_3d).reshape(-1, z_dim)
        cx_post = cae2.decode(cz_post, c)

    assert z_post.shape == (N, z_dim)
    assert x_post.shape == (N, G)
    assert cz_post.shape == (N, z_dim)
    assert cx_post.shape == (N, G)

    assert torch.max(torch.abs(z_post - z_pre)).item() < 1e-6
    assert torch.max(torch.abs(x_post - x_pre)).item() < 1e-6
    assert torch.max(torch.abs(cz_post - cz_pre)).item() < 1e-6
    assert torch.max(torch.abs(cx_post - cx_pre)).item() < 1e-6


# ---------------------------------------------------------------------------
# 6. Full-Batch NODE Loss Logging, Warmup, and Cosine LR Schedulers
# ---------------------------------------------------------------------------
def test_train_node_fullbatch_loss_warmup_and_fm_schedulers():
    torch.manual_seed(42)
    np.random.seed(42)

    N, T, D = 16, 6, 4
    t_obs = torch.linspace(0.0, 10.0, T)
    z0 = torch.randn(N, D)
    ot_trajs = torch.stack([z0 + 0.15 * float(t_val) for t_val in t_obs], dim=0)

    cfg_node = NodeConfig(
        model_type="node",
        batch_size=64,  # N=16 <= batch_size=64 exercises full-batch branch
        epochs=12,
        warmup_epochs=3,
        lr_scheduler="cosine",
        lr=1e-2,
        lr_min=1e-4,
        use_diversity_loss=False,
        trapping_enabled=False,
    )
    _, hist_node = _call_train_node(
        z0, t_obs, ot_trajs, cfg_node, latent_dim=D, device="cpu", return_history=True
    )

    assert len(hist_node["loss"]) == 12
    assert all(loss_val > 0.0 for loss_val in hist_node["loss"]), (
        f"Full-batch train_node logged zero/empty losses: {hist_node['loss']}"
    )
    lr_node = hist_node["lr"]
    assert len(lr_node) == 12
    assert lr_node[0] < lr_node[1] < lr_node[2] < lr_node[3], (
        f"Expected strictly increasing warmup LRs in train_node, got {lr_node[:4]}"
    )
    assert lr_node[-1] < lr_node[3], (
        f"Expected cosine decay after warmup in train_node, got {lr_node}"
    )

    # Flow Matching warmup + cosine decay
    P = np.ones((N, N), dtype=np.float32) / float(N * N)
    couplings = [
        (
            ot_trajs[k].numpy(),
            ot_trajs[k + 1].numpy(),
            float(t_obs[k].item()),
            float(t_obs[k + 1].item()),
            P,
            None,
            None,
        )
        for k in range(T - 1)
    ]
    cfg_fm = NodeConfig(
        training_method="flow_matching",
        trajectory_mode="single",
        epochs=12,
        warmup_epochs=3,
        lr_scheduler="cosine",
        lr=1e-2,
        lr_min=1e-4,
        fm_batch_size=64,
    )
    _, hist_fm = train_flow_matching(
        couplings, cfg_fm, latent_dim=D, device="cpu", return_history=True
    )
    lr_fm = hist_fm["lr"]
    assert len(lr_fm) == 12
    assert lr_fm[0] < lr_fm[1] < lr_fm[2] < lr_fm[3], (
        f"Expected strictly increasing warmup LRs in train_flow_matching, got {lr_fm[:4]}"
    )
    assert lr_fm[-1] < lr_fm[3], (
        f"Expected cosine decay after warmup in train_flow_matching, got {lr_fm}"
    )


# ---------------------------------------------------------------------------
# 7. NeuralSDE Learns Non-Zero Diffusion and Persists Checkpoint
# ---------------------------------------------------------------------------
def test_neural_sde_learns_nonzero_diffusion_and_persists_checkpoint():
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.RandomState(42)

    T, N, D = 8, 48, 4
    t_obs = torch.linspace(0.0, 1.0, T)
    dt = float(1.0 / (T - 1))

    # Tightly clustered at t=0 (std ~ 0.02), fanning out via Brownian increments to std ~ 0.50 at t=1
    z_curr = rng.normal(0.0, 0.02, size=(N, D)).astype(np.float32)
    traj_list = [z_curr.copy()]
    step_sigma = 0.50
    for _ in range(T - 1):
        z_curr = z_curr + rng.normal(0.0, step_sigma * np.sqrt(dt), size=(N, D)).astype(np.float32)
        traj_list.append(z_curr.copy())
    ot_trajs = torch.from_numpy(np.stack(traj_list, axis=0))
    z0 = ot_trajs[0]

    cfg_sde = NodeConfig(
        model_type="sde",
        dropout_p=0.0,
        epochs=60,
        lr=3e-3,
        batch_size=64,
        sde_num_samples=8,
        sde_diffusion_weight=0.5,
        use_diversity_loss=False,
        trapping_enabled=False,
    )
    sde_model, hist_sde = _call_train_node(
        z0, t_obs, ot_trajs, cfg_sde, latent_dim=D, device="cpu", return_history=True
    )
    assert isinstance(sde_model, NeuralSDE)
    assert len(hist_sde["loss"]) == 60

    buf = io.BytesIO()
    torch.save(sde_model.state_dict(), buf)
    buf.seek(0)

    reloaded_model = NeuralSDE(latent_dim=D, dropout_p=0.0)
    reloaded_model.load_state_dict(torch.load(buf, weights_only=False))
    reloaded_model.eval()

    z0_ident = torch.zeros(12, D)
    rollouts = []
    with torch.no_grad():
        for r in range(20):
            torch.manual_seed(100 + r)
            traj_r = simulate_sde(reloaded_model, z0_ident, t_obs, device="cpu")
            rollouts.append(traj_r[-1])  # [12, D]

    ensemble_final = torch.stack(rollouts, dim=0)  # [20, 12, D]
    ensemble_std = float(ensemble_final.std(dim=0).mean().item())
    assert ensemble_std > 0.08, (
        f"Expected ensemble_std > 0.08 from learned NeuralSDE diffusion, got {ensemble_std:.4f}"
    )


# ---------------------------------------------------------------------------
# 8. GAM Accepts donor_ids and Supports Zero-Shot Regional Inference
# ---------------------------------------------------------------------------
def test_gam_accepts_donor_ids_and_supports_zero_shot_inference():
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.RandomState(42)

    N, G = 120, 10
    t_train = np.linspace(-0.5, 74.5, N, dtype=np.float32)
    t_continuous = np.linspace(-0.5, 74.5, 80, dtype=np.float32)
    donor_ids = [f"D_{i // 3}" for i in range(N)]
    gene_names = [f"GENE_{g}" for g in range(G)]

    freqs = np.linspace(0.04, 0.10, G, dtype=np.float32)[None, :]
    quad = ((t_train[:, None] - 30.0) / 40.0) ** 2
    x_train = (np.sin(t_train[:, None] * freqs) + 0.5 * quad + 0.05 * rng.randn(N, G)).astype(np.float32)

    gam = GAMModel(fit_space="gene", spline_degree=3, spline_df=6, smoothing_alpha=0.1)
    pred_grid_1, std_grid_1, pred_train_1, _ = gam.fit_and_predict(
        x_train=x_train,
        t_train=t_train,
        t_continuous=t_continuous,
        gene_names=gene_names,
        donor_ids=donor_ids,
        refit=True,
    )
    assert pred_grid_1.shape == (80, G)
    assert pred_train_1.shape == (N, G)

    buf = io.BytesIO()
    torch.save(gam.state_dict(), buf)
    buf.seek(0)
    sd_loaded = torch.load(buf, weights_only=False)

    gam2 = GAMModel(fit_space="gene", spline_degree=3, spline_df=6, smoothing_alpha=0.1)
    gam2.load_state_dict(sd_loaded)

    x_other = x_train + 100.0
    pred_grid_2, _, _, _ = gam2.fit_and_predict(
        x_train=x_other,
        t_train=t_train,
        t_continuous=t_continuous,
        gene_names=gene_names,
        donor_ids=donor_ids,
        refit=False,
    )
    assert np.allclose(pred_grid_2, pred_grid_1, atol=1e-5), (
        "GAM zero-shot inference (refit=False) refitted to shifted regional data instead of preserving global spline!"
    )


# ---------------------------------------------------------------------------
# 9. Downstream Plasticity, Sampling Geometry, and Kinematic Time Units
# ---------------------------------------------------------------------------
def test_downstream_plasticity_geometry_and_kinematic_time_units():
    torch.manual_seed(42)
    np.random.seed(42)

    # Real-age grid [-0.5, 74.5] with dt = 0.5 years
    t_grid = np.linspace(-0.5, 74.5, 151)
    gene_names = ["BDNF", "NTRK2", "GRIN1", "CAMK2A", "ARC", "PRKCA", "DRD1"]
    pathways = {
        "long_term_potentiation": {
            "title": "Long-term potentiation",
            "kegg_id": "hsa04720",
            "genes": ["BDNF", "NTRK2", "GRIN1", "CAMK2A", "ARC"],
        },
        "long_term_depression": {
            "title": "Long-term depression",
            "kegg_id": "hsa04730",
            "genes": ["PRKCA"],
        },
        "dopaminergic_synapse": {
            "title": "Dopaminergic synapse",
            "kegg_id": "hsa04728",
            "genes": ["DRD1"],
        },
    }

    # (a) Infant/childhood surge (+2.0/yr on [-0.5, 15]) + steady adult decline (-0.1/yr on [20, 74.5])
    profile = np.zeros_like(t_grid)
    for idx, age in enumerate(t_grid):
        if age <= 15.0:
            profile[idx] = 2.0 * (age - (-0.5))
        elif age <= 20.0:
            peak_15 = 2.0 * 15.5
            # Smooth transition from +2.0 slope to -0.1 slope by age 20
            tau = (age - 15.0) / 5.0
            profile[idx] = peak_15 + (1.0 - tau) * 1.0 - 0.1 * (age - 15.0)
        else:
            val_20 = 2.0 * 15.5 - 0.1 * 5.0
            profile[idx] = val_20 - 0.1 * (age - 20.0)

    traj = np.tile(profile[:, None], (1, len(gene_names)))
    v_traj = np.gradient(traj, t_grid, axis=0)
    a_traj = np.gradient(v_traj, t_grid, axis=0)

    kin = compute_pathway_kinematics(v_traj, a_traj, gene_names, pathways, t_grid)
    adult_slope = float(kin["long_term_potentiation"]["aging_slope_adult"])
    assert adult_slope < 0.0 and adult_slope == pytest.approx(-0.1, abs=0.02), (
        f"Adult aging slope contaminated by infant surge: expected ~ -0.1, got {adult_slope:.4f}"
    )

    # Also verify cascade ordering & regional profile run cleanly on real-year grid
    cascade_layers = {
        "upstream_receptors": ["NTRK2", "GRIN1"],
        "intermediate_kinases": ["CAMK2A"],
        "downstream_effectors": ["ARC"],
    }
    v_casc = np.zeros_like(traj)
    v_casc[:, 1] = np.exp(-0.5 * ((t_grid - 5.0) / 2.0) ** 2)
    v_casc[:, 2] = np.exp(-0.5 * ((t_grid - 6.0) / 2.0) ** 2)
    v_casc[:, 3] = np.exp(-0.5 * ((t_grid - 20.0) / 2.0) ** 2)
    v_casc[:, 4] = np.exp(-0.5 * ((t_grid - 45.0) / 2.0) ** 2)
    casc_res = evaluate_cascade_temporal_ordering(v_casc, a_traj, gene_names, cascade_layers, t_grid)
    assert casc_res["is_cascade_ordered"] is True

    reg_res = evaluate_regional_plasticity_profile({"HIP": traj, "CBC": traj * 0.5}, gene_names, pathways)
    assert "regional_pathway_scores" in reg_res

    # (b) Pure amplitude acceleration after 40y between Branch 0 and Branch 1
    post_40 = np.maximum(0.0, t_grid - 40.0)
    b0_curve = 1.0 - 0.02 * post_40          # decays by 0.69 from 40y to 74.5y
    b1_curve = 1.0 - 0.06 * post_40          # decays 3x deeper (2.07) with identical pre-40y shape
    b0_traj = np.tile(b0_curve[:, None], (1, len(gene_names)))
    b1_traj = np.tile(b1_curve[:, None], (1, len(gene_names)))

    df_div, pw_div = identify_plasticity_bifurcation_drivers(
        b0_traj, b1_traj, gene_names, pathways, t_grid, divergence_threshold=0.15
    )
    ltp_div = pw_div["long_term_potentiation"]
    div_metric = max(
        float(ltp_div.get("late_life_gap", 0.0)),
        float(ltp_div.get("l2_divergence", 0.0)),
    )
    assert div_metric > 0.1, (
        f"Failed to detect pure amplitude acceleration divergence: {ltp_div}"
    )
    assert not df_div.empty

    # (c) Sampling geometry covers full [-0.5, 74.5] span without [0, 1] clipping
    obs_t = np.array([-0.5, 10.0, 40.0, 74.5])
    geom = compute_sampling_geometry(obs_t)
    # Internal gaps are [10.5, 30.0, 34.5] -> max_gap == 34.5, boundary gaps == 0.0 -> fill_distance == 17.25
    assert geom["max_gap"] == pytest.approx(34.5, abs=1e-5)
    assert geom["fill_distance"] == pytest.approx(17.25, abs=1e-5)
    assert geom["n_unique_times"] == 4.0

    # (d) Dynamic features velocity uses physical time units (3.0 / yr, NOT 1.5 / step)
    slopes = np.array([3.0, 3.0, -2.0, 1.5], dtype=np.float64)
    x_linear = t_grid[:, None] * slopes[None, :]  # [T=151, G=4], first two genes have x(t) = 3.0 * t
    _, v_dyn, a_dyn, _, _, _, _ = compute_dynamic_features(x_linear, t_grid=t_grid)
    assert np.allclose(v_dyn[0], 3.0, atol=1e-5), (
        f"Expected physical velocity 3.0/yr, got {v_dyn[0, :5]} (index-step derivative would be 1.5)"
    )
    assert np.allclose(a_dyn[0], 0.0, atol=1e-5)


# ---------------------------------------------------------------------------
# 10. Conditional Multi-Region Branched Flow Matching & Mixture Evaluation
# ---------------------------------------------------------------------------
def test_conditional_branched_within_region_centering_and_mixture_metrics():
    from pipeline.core.evaluation import compute_binned_trajectory_metrics

    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.RandomState(42)

    # 3 brain regions with strong childhood inter-regional velocity offsets (+3.0, -2.0, -1.0)
    # True within-region aging bifurcation (+/- 0.85 along v_axis) turns on ONLY at t >= 55.0y
    D, C = 4, 3
    n_per_reg = 12  # even split: 6 Branch A + 6 Branch B per region
    N = C * n_per_reg
    t_edges = np.linspace(0.0, 75.0, 11)  # 10 regular adjacent bins, dt = 7.5y
    reg_base_vel = np.array(
        [
            [3.0, 0.2, 0.0, 0.0],   # Region 0 (e.g. CBC)
            [-2.0, -0.1, 0.0, 0.0], # Region 1 (e.g. DFC)
            [-1.0, -0.1, 0.0, 0.0], # Region 2 (e.g. HIP)
        ],
        dtype=np.float32,
    )
    v_axis = np.array([0.0, 0.6, -0.8, 0.0], dtype=np.float32)

    c_bin = np.zeros((N, C), dtype=np.float32)
    for r in range(C):
        c_bin[r * n_per_reg : (r + 1) * n_per_reg, r] = 1.0

    couplings = []
    P_diag = np.eye(N, dtype=np.float32) / float(N)
    for k in range(len(t_edges) - 1):
        t0, t1 = float(t_edges[k]), float(t_edges[k + 1])
        dt = t1 - t0
        t_mid = 0.5 * (t0 + t1)
        z0 = rng.normal(0.0, 0.15, size=(N, D)).astype(np.float32)
        vel = np.zeros((N, D), dtype=np.float32)
        for r in range(C):
            sl = slice(r * n_per_reg, (r + 1) * n_per_reg)
            vel[sl] = reg_base_vel[r] + rng.normal(0.0, 0.03, size=(n_per_reg, D)).astype(np.float32)
            if t_mid >= 55.0:
                half = n_per_reg // 2
                vel[r * n_per_reg : r * n_per_reg + half] += 0.85 * v_axis
                vel[r * n_per_reg + half : (r + 1) * n_per_reg] -= 0.85 * v_axis
        z1 = (z0 + vel * dt).astype(np.float32)
        couplings.append((z0, z1, t0, t1, P_diag, c_bin, c_bin))

    # Append sparse cross-decade single-region bridge couplings (mimicking compute_binned_ot_couplings)
    P_bridge = np.eye(n_per_reg, dtype=np.float32) / float(n_per_reg)
    for r in range(C):
        c_single = np.zeros((n_per_reg, C), dtype=np.float32)
        c_single[:, r] = 1.0
        t0_b, t1_b = 5.0, 42.5
        dt_b = t1_b - t0_b
        z0_b = rng.normal(0.0, 0.15, size=(n_per_reg, D)).astype(np.float32)
        z1_b = (z0_b + reg_base_vel[r] * dt_b).astype(np.float32)
        couplings.append((z0_b, z1_b, t0_b, t1_b, P_bridge, c_single, c_single))

    cfg_cond_sb = NodeConfig(
        training_method="flow_matching",
        trajectory_mode="branched_sb",
        use_condition=True,
        num_branches=2,
        branch_age=45.0,
        learnable_branch_age=True,
        branch_transition_width=4.0,
        sb_diffusion_scale=0.02,
        sb_bridge_type="normalized",
        epochs=150,
        lr=8e-3,
        fm_batch_size=128,
        dropout_p=0.0,
    )
    model = train_flow_matching(
        couplings,
        cfg_cond_sb,
        latent_dim=D,
        conditions=torch.from_numpy(c_bin),
        device="cpu",
    )
    assert isinstance(model, BranchedVectorFieldNet)
    learned_b_age = float(model.branch_age.item())
    assert 47.0 <= learned_b_age <= 68.0, (
        f"Conditional multi-region branch_age collapsed to {learned_b_age:.2f} "
        "(expected upward convergence into [47.0, 68.0] toward true 55.0y bifurcation)"
    )

    # Every region must have well-calibrated Branch 0 and Branch 1 velocities (no region starvation)
    model.eval()
    t_post = torch.tensor(66.0, dtype=torch.float32)
    with torch.no_grad():
        for r in range(C):
            z_probe = torch.tensor(0.5 * reg_base_vel[r] * 7.5, dtype=torch.float32).unsqueeze(0).repeat(16, 1)
            c_probe = torch.zeros(16, C)
            c_probe[:, r] = 1.0
            v0 = model(t_post, z_probe, condition=c_probe, branch_idx=0).mean(0).numpy()
            v1 = model(t_post, z_probe, condition=c_probe, branch_idx=1).mean(0).numpy()
            assert np.all(np.isfinite(v0)) and np.all(np.isfinite(v1))
            v_mid = 0.5 * (v0 + v1)
            assert abs(float(v_mid[0]) - float(reg_base_vel[r, 0])) < 0.75, (
                f"Region {r} midpoint velocity {v_mid} drifted far from regional baseline {reg_base_vel[r]}"
            )
            cos_div = abs(_cosine_similarity(v0 - v1, v_axis))
            assert cos_div > 0.60, (
                f"Region {r} failed to learn within-region bifurcation axis: cos={cos_div:.3f}"
            )

    # Verify 2-branch mixture metrics outperform single-branch metrics on a post-45y bifurcating population
    t_cont = np.linspace(0.0, 75.0, 76)
    post_mask_cont = np.maximum(0.0, t_cont - 45.0)
    b0_traj = np.column_stack([0.05 * t_cont + 0.08 * post_mask_cont, -0.03 * t_cont + 0.06 * post_mask_cont])
    b1_traj = np.column_stack([0.05 * t_cont - 0.08 * post_mask_cont, -0.03 * t_cont - 0.06 * post_mask_cont])
    mix_traj = 0.5 * (b0_traj + b1_traj)

    t_obs_pop = np.repeat(np.linspace(2.0, 74.0, 15), 20)
    post_obs = np.maximum(0.0, t_obs_pop - 45.0)
    signs = np.tile(np.concatenate([np.ones(10), -np.ones(10)]), 15)
    x_obs_pop = np.column_stack(
        [
            0.05 * t_obs_pop + signs * 0.08 * post_obs,
            -0.03 * t_obs_pop + signs * 0.06 * post_obs,
        ]
    )
    b0_m = compute_binned_trajectory_metrics(b0_traj, t_cont, x_obs_pop, t_obs_pop, num_bins=10)
    mix_m = compute_binned_trajectory_metrics(mix_traj, t_cont, x_obs_pop, t_obs_pop, num_bins=10)
    assert mix_m["r2_binned_median"] > b0_m["r2_binned_median"] + 0.25

    q_grid = np.linspace(0.005, 0.995, 100)
    obs_post_q = np.quantile(x_obs_pop[t_obs_pop >= 45.0], q_grid, axis=0)
    b0_cells_post = b0_traj[t_cont >= 45.0][:, None, :] + rng.normal(0.0, 0.02, size=(31, 10, 2))
    b1_cells_post = b1_traj[t_cont >= 45.0][:, None, :] + rng.normal(0.0, 0.02, size=(31, 10, 2))
    mix_cells_post = np.concatenate([b0_cells_post, b1_cells_post], axis=1)
    w1_b0 = float(np.mean(np.abs(np.quantile(b0_cells_post.reshape(-1, 2), q_grid, axis=0) - obs_post_q)))
    w1_mix = float(np.mean(np.abs(np.quantile(mix_cells_post.reshape(-1, 2), q_grid, axis=0) - obs_post_q)))
    assert w1_mix < w1_b0 * 0.5

