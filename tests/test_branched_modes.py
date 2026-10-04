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
