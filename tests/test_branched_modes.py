import pytest
import numpy as np
import torch

from pipeline.config import NodeConfig
from pipeline.core.ot import compute_binned_ot_couplings
from pipeline.core.models import (
    BranchedVectorFieldNet,
    simulate_sde,
    train_flow_matching,
)


def test_branched_vector_field_net():
    latent_dim = 6
    net = BranchedVectorFieldNet(
        latent_dim=latent_dim,
        num_branches=2,
        branch_age=45.0,
        transition_width=2.0,
    )
    net.eval()

    z = torch.randn(4, latent_dim)

    # Before branch_age (e.g. t = 30.0), both branches must be identical
    t_young = torch.tensor([30.0])
    with torch.no_grad():
        v0_young = net(t_young, z, branch_idx=0)
        v1_young = net(t_young, z, branch_idx=1)
    assert torch.allclose(v0_young, v1_young, atol=1e-6)

    # After branch_age (e.g. t = 70.0), branches can differ
    # We alter one branch weight to ensure divergence is tested
    with torch.no_grad():
        net.branch_vfs[1].net[0].weight.add_(1.0)
        t_old = torch.tensor([70.0])
        v0_old = net(t_old, z, branch_idx=0)
        v1_old = net(t_old, z, branch_idx=1)
    assert not torch.allclose(v0_old, v1_old, atol=1e-3)


def test_simulate_sde():
    latent_dim = 4
    net = BranchedVectorFieldNet(latent_dim=latent_dim, branch_age=40.0)
    z0 = torch.randn(3, latent_dim)
    t_cont = torch.linspace(20, 60, steps=8)

    # SDE with diffusion noise
    traj_sde = simulate_sde(net, z0, t_cont, branch_idx=0, sigma=0.1, device="cpu")
    assert traj_sde.shape == (8, 3, latent_dim)
    assert not torch.isnan(traj_sde).any()
    assert not torch.isinf(traj_sde).any()

    # Compare two runs to ensure stochasticity
    traj_sde_2 = simulate_sde(net, z0, t_cont, branch_idx=0, sigma=0.1, device="cpu")
    assert not torch.allclose(traj_sde, traj_sde_2, atol=1e-4)


def test_train_flow_matching_branched_modes():
    n_samples = 40
    latent_dim = 4
    z = torch.randn(n_samples, latent_dim)
    t = torch.linspace(20, 80, n_samples)

    couplings, _ = compute_binned_ot_couplings(z, t, num_bins=3, sinkhorn_eps=0.1)

    # 1. Test Branched Mixture mode
    cfg_mixture = NodeConfig()
    cfg_mixture.epochs = 2
    cfg_mixture.training_method = "flow_matching"
    cfg_mixture.trajectory_mode = "branched_mixture"
    cfg_mixture.branch_age = 45.0

    model_mixture = train_flow_matching(couplings, cfg_mixture, latent_dim=latent_dim, device="cpu")
    assert isinstance(model_mixture, BranchedVectorFieldNet)

    # 2. Test Branched SB mode
    cfg_sb = NodeConfig()
    cfg_sb.epochs = 2
    cfg_sb.training_method = "flow_matching"
    cfg_sb.trajectory_mode = "branched_sb"
    cfg_sb.branch_age = 45.0
    cfg_sb.sb_diffusion_scale = 0.05

    model_sb = train_flow_matching(couplings, cfg_sb, latent_dim=latent_dim, device="cpu")
    assert isinstance(model_sb, BranchedVectorFieldNet)


def test_branch_gate_detects_bifurcation_without_clamp_collapse():
    """
    Regression test for degrees-of-freedom aware split-gain gate:
    1. Multi-region conditional data with 6 regions, 8 samples per region.
    2. Strongly anisotropic unimodal early developmental drift (large var_par, but Gaussian).
    3. True bifurcation turning on at age 50.0y.
    4. Model must converge towards the bifurcation without collapsing to the lower clamp floor.
    5. No-bifurcation control must NOT collapse to the lower clamp.
    """
    def make_dataset(has_bif=True, true_bif=50.0):
        rng = np.random.RandomState(42)
        C = 6
        n_per_reg = 8
        D = 4
        N = C * n_per_reg
        t_edges = np.linspace(0.0, 75.0, 9)
        v_early_dev = np.array([2.5, 0.0, 0.0, 0.0], dtype=np.float32)
        v_bif = np.array([0.0, 0.8, -0.6, 0.0], dtype=np.float32)
        c_bin = np.zeros((N, C), dtype=np.float32)
        for r in range(C):
            c_bin[r * n_per_reg : (r + 1) * n_per_reg, r] = 1.0

        couplings = []
        P_diag = np.eye(N, dtype=np.float32) / float(N)
        for k in range(len(t_edges) - 1):
            t0, t1 = float(t_edges[k]), float(t_edges[k + 1])
            dt = t1 - t0
            t_mid = 0.5 * (t0 + t1)
            z0 = rng.normal(0.0, 0.1, size=(N, D)).astype(np.float32)
            vel = np.zeros((N, D), dtype=np.float32)
            for r in range(C):
                sl = slice(r * n_per_reg, (r + 1) * n_per_reg)
                vel[sl] = v_early_dev * (1.0 + 0.1 * r) + rng.normal(0.0, 0.05, size=(n_per_reg, D)).astype(np.float32)
                if has_bif and t_mid >= true_bif:
                    half = n_per_reg // 2
                    vel[r * n_per_reg : r * n_per_reg + half] += 0.75 * v_bif
                    vel[r * n_per_reg + half : (r + 1) * n_per_reg] -= 0.75 * v_bif
            z1 = (z0 + vel * dt).astype(np.float32)
            couplings.append((z0, z1, t0, t1, P_diag, c_bin, c_bin))
        return couplings, c_bin

    couplings_bif, c_bin = make_dataset(has_bif=True, true_bif=50.0)
    cfg = NodeConfig(
        training_method="flow_matching",
        trajectory_mode="branched_mixture",
        use_condition=True,
        num_branches=2,
        branch_age=40.0,
        learnable_branch_age=True,
        branch_transition_width=4.0,
        epochs=100,
        lr=6e-3,
        fm_batch_size=128,
        dropout_p=0.0,
    )
    torch.manual_seed(42)
    np.random.seed(42)
    m_bif = train_flow_matching(couplings_bif, cfg, latent_dim=4, conditions=torch.from_numpy(c_bin), device="cpu")
    b_bif = float(m_bif.branch_age.item())
    assert 38.0 <= b_bif <= 60.0, f"Learned bifurcation age {b_bif} out of expected range [38.0, 60.0]"

    couplings_nobif, _ = make_dataset(has_bif=False)
    torch.manual_seed(42)
    np.random.seed(42)
    m_nobif = train_flow_matching(couplings_nobif, cfg, latent_dim=4, conditions=torch.from_numpy(c_bin), device="cpu")
    b_nobif = float(m_nobif.branch_age.item())
    assert b_nobif >= 38.0, f"Control branch age {b_nobif} unexpectedly collapsed below 38.0y"


def test_split_gain_ignores_small_subgroups_n_sub_2():
    """
    Small condition subgroups (n_sub == 2 or 3) must not inflate split-gain eta to 1.0
    on unimodal Gaussian noise; _compute_split_gain should fall back to pooled projection.
    """
    from pipeline.core.models import _compute_split_gain

    torch.manual_seed(0)
    # 12 subgroups of size 2 each; per-group centering produces symmetric pairs (x, -x)
    # which previously yielded eta == 1.0 for every group.
    n_groups = 12
    n_sub = 2
    cond = torch.zeros(n_groups * n_sub, n_groups)
    raw = torch.randn(n_groups * n_sub)
    proj = torch.empty_like(raw)
    for g in range(n_groups):
        sl = slice(g * n_sub, (g + 1) * n_sub)
        cond[sl, g] = 1.0
        proj[sl] = raw[sl] - raw[sl].mean()

    eta_cond = _compute_split_gain(proj, cond)
    eta_pooled = _compute_split_gain(proj, None)
    assert eta_cond < 0.85, f"Small-group eta inflated to {eta_cond}"
    assert np.isclose(eta_cond, eta_pooled, atol=1e-6)

    # Also test < 50% qualifying samples (2 groups of 4, 6 groups of 2 -> 8/20 < 50%)
    cond_mix = torch.zeros(20, 8)
    raw_mix = torch.randn(20)
    proj_mix = torch.empty_like(raw_mix)
    idx = 0
    for g, sz in enumerate([4, 4, 2, 2, 2, 2, 2, 2]):
        sl = slice(idx, idx + sz)
        cond_mix[sl, g] = 1.0
        proj_mix[sl] = raw_mix[sl] - raw_mix[sl].mean()
        idx += sz
    eta_mix = _compute_split_gain(proj_mix, cond_mix)
    eta_mix_pooled = _compute_split_gain(proj_mix, None)
    assert np.isclose(eta_mix, eta_mix_pooled, atol=1e-6)


def _make_span_couplings(has_bif: bool, true_bif: float = 50.0, seed: int = 42):
    rng = np.random.RandomState(seed)
    C = 4
    n_per_reg = 12
    D = 4
    N = C * n_per_reg
    t_edges = np.linspace(0.0, 80.0, 9)
    v_dev = np.array([1.2, 0.0, 0.0, 0.0], dtype=np.float32)
    v_bif = np.array([0.0, 1.5, -1.0, 0.0], dtype=np.float32)
    c_bin = np.zeros((N, C), dtype=np.float32)
    for r in range(C):
        c_bin[r * n_per_reg : (r + 1) * n_per_reg, r] = 1.0

    couplings = []
    P_diag = np.eye(N, dtype=np.float32) / float(N)
    for k in range(len(t_edges) - 1):
        t0, t1 = float(t_edges[k]), float(t_edges[k + 1])
        dt = t1 - t0
        t_mid = 0.5 * (t0 + t1)
        z0 = rng.normal(0.0, 0.1, size=(N, D)).astype(np.float32)
        vel = np.zeros((N, D), dtype=np.float32)
        for r in range(C):
            sl = slice(r * n_per_reg, (r + 1) * n_per_reg)
            vel[sl] = v_dev * (1.0 + 0.1 * r) + rng.normal(
                0.0, 0.15, size=(n_per_reg, D)
            ).astype(np.float32)
            if has_bif and t_mid >= true_bif:
                half = n_per_reg // 2
                vel[r * n_per_reg : r * n_per_reg + half] += v_bif
                vel[r * n_per_reg + half : (r + 1) * n_per_reg] -= v_bif
        z1 = (z0 + vel * dt).astype(np.float32)
        couplings.append((z0, z1, t0, t1, P_diag, c_bin, c_bin))
    return couplings, c_bin


def test_branch_gate_unimodal_control_hits_upper_clamp():
    """
    On a unimodal no-bifurcation control dataset, learnable branch_age must push
    to the upper clamp and report bifurcation_detected == False.
    """
    couplings_nobif, c_bin = _make_span_couplings(has_bif=False, seed=42)
    cfg = NodeConfig(
        training_method="flow_matching",
        trajectory_mode="branched_mixture",
        use_condition=True,
        num_branches=2,
        branch_age=40.0,
        learnable_branch_age=True,
        branch_transition_width=4.0,
        epochs=120,
        lr=8e-3,
        fm_batch_size=128,
        dropout_p=0.0,
    )
    torch.manual_seed(42)
    np.random.seed(42)
    _, history = train_flow_matching(
        couplings_nobif,
        cfg,
        latent_dim=4,
        conditions=torch.from_numpy(c_bin),
        return_history=True,
        device="cpu",
    )
    assert history["branch_age_hit_upper_clamp"] is True
    assert history["branch_age_hit_lower_clamp"] is False
    assert history["bifurcation_detected"] is False
    assert history["branch_age_clamp_lo"] == pytest.approx(8.0)
    assert history["branch_age_clamp_hi"] == pytest.approx(76.0)
    assert len(history["branch_gate_per_coupling_eta"]) == len(couplings_nobif)


def test_branch_gate_true_bifurcation_recovers_branch_age():
    """
    On a synthetic dataset with a true bifurcation at t=50.0 over span [0, 80],
    learnable branch_age initialized at 35.0 must converge within +-8y of 50.0
    without hitting either clamp and report bifurcation_detected == True.
    """
    couplings_bif, c_bin = _make_span_couplings(
        has_bif=True, true_bif=50.0, seed=42
    )
    cfg = NodeConfig(
        training_method="flow_matching",
        trajectory_mode="branched_mixture",
        use_condition=True,
        num_branches=2,
        branch_age=35.0,
        learnable_branch_age=True,
        branch_transition_width=4.0,
        epochs=120,
        lr=6e-3,
        fm_batch_size=128,
        dropout_p=0.0,
    )
    torch.manual_seed(42)
    np.random.seed(42)
    model, history = train_flow_matching(
        couplings_bif,
        cfg,
        latent_dim=4,
        conditions=torch.from_numpy(c_bin),
        return_history=True,
        device="cpu",
    )
    learned_b_age = float(model.branch_age.item())
    assert abs(learned_b_age - 50.0) <= 8.0, (
        f"Learned branch_age {learned_b_age:.2f} not within +-8y of 50.0"
    )
    assert history["branch_age_hit_upper_clamp"] is False
    assert history["branch_age_hit_lower_clamp"] is False
    assert history["bifurcation_detected"] is True


