import os
import pytest
import torch
import numpy as np

from pipeline.config import Config, NodeConfig
from pipeline.core.models import (
    VectorFieldNet,
    ConditionedVectorFieldNet,
    BranchedVectorFieldNet,
    simulate_sde,
    train_flow_matching,
)

ALL_12_CONFIGS = [
    # Vanilla NODE (P1, P2, P3)
    ("experiments/configs/exp_032_global_base_per_region.yaml", "Vanilla NODE", "P1_per_region"),
    ("experiments/configs/exp_032_global_base_improved.yaml", "Vanilla NODE", "P2_zero_shot"),
    ("experiments/configs/exp_033_conditional_node_improved.yaml", "Vanilla NODE", "P3_conditional"),
    # Flow Matching (P1, P2, P3)
    ("experiments/configs/exp_034_flow_matching_per_region.yaml", "Flow Matching", "P1_per_region"),
    ("experiments/configs/exp_034_flow_matching_improved.yaml", "Flow Matching", "P2_zero_shot"),
    ("experiments/configs/exp_037_conditional_flow_matching_improved.yaml", "Flow Matching", "P3_conditional"),
    # Branched Mixture (P1, P2, P3)
    ("experiments/configs/exp_035_branched_mixture_per_region.yaml", "Branched Mixture", "P1_per_region"),
    ("experiments/configs/exp_035_branched_mixture_improved.yaml", "Branched Mixture", "P2_zero_shot"),
    ("experiments/configs/exp_038_conditional_branched_mixture_improved.yaml", "Branched Mixture", "P3_conditional"),
    # Branched SB (P1, P2, P3)
    ("experiments/configs/exp_036_branched_sb_per_region.yaml", "Branched SB", "P1_per_region"),
    ("experiments/configs/exp_036_branched_sb_improved.yaml", "Branched SB", "P2_zero_shot"),
    ("experiments/configs/exp_039_conditional_branched_sb_improved.yaml", "Branched SB", "P3_conditional"),
]


@pytest.mark.parametrize("config_path,model_family,paradigm", ALL_12_CONFIGS)
def test_config_parsing_and_attributes(config_path, model_family, paradigm):
    """Verify that every config in the 12-pattern matrix exists and parses strictly."""
    assert os.path.exists(config_path), f"Config file not found: {config_path}"
    cfg = Config.from_yaml(config_path)

    # Paradigm specific validation
    if paradigm == "P1_per_region":
        assert cfg.data.run_per_region is True
        assert cfg.data.global_model_regional_inference is False
        assert cfg.node.use_condition is False
    elif paradigm == "P2_zero_shot":
        assert cfg.data.run_per_region is False
        assert cfg.data.global_model_regional_inference is True
        assert cfg.node.use_condition is False
    elif paradigm == "P3_conditional":
        assert cfg.node.use_condition is True
        assert "structure_acronym" in cfg.node.condition_columns

    # Model family validation
    if model_family == "Vanilla NODE":
        assert cfg.node.training_method == "trajectory_matching"
        assert cfg.node.trajectory_mode == "single"
    elif model_family == "Flow Matching":
        assert cfg.node.training_method == "flow_matching"
        assert cfg.node.trajectory_mode == "single"
    elif model_family == "Branched Mixture":
        assert cfg.node.training_method == "flow_matching"
        assert cfg.node.trajectory_mode == "branched_mixture"
        assert cfg.node.num_branches >= 2
    elif model_family == "Branched SB":
        assert cfg.node.training_method == "flow_matching"
        assert cfg.node.trajectory_mode == "branched_sb"
        assert cfg.node.num_branches >= 2
        assert cfg.node.sb_diffusion_scale > 0.0


def test_conditioned_and_unconditioned_model_forward():
    """Verify forward pass on all model architectures with and without condition vectors."""
    latent_dim = 16
    cond_dim = 13
    batch_size = 8
    t = torch.tensor([50.0])
    z = torch.randn(batch_size, latent_dim)
    cond = torch.randn(batch_size, cond_dim)

    # 1. Unconditioned VectorFieldNet
    net_vanilla = VectorFieldNet(dim=latent_dim)
    out_vanilla = net_vanilla(t, z)
    assert out_vanilla.shape == (batch_size, latent_dim)

    # 2. Conditioned VectorFieldNet
    net_cond = ConditionedVectorFieldNet(latent_dim=latent_dim, condition_dim=cond_dim)
    out_cond = net_cond(t, z, cond)
    assert out_cond.shape == (batch_size, latent_dim)

    # 3. Unconditioned BranchedVectorFieldNet
    branched_net = BranchedVectorFieldNet(
        latent_dim=latent_dim, num_branches=2, branch_age=45.0
    )
    out_b0 = branched_net(t, z, branch_idx=0)
    out_b1 = branched_net(t, z, branch_idx=1)
    assert out_b0.shape == (batch_size, latent_dim)
    assert out_b1.shape == (batch_size, latent_dim)

    # 4. Conditioned BranchedVectorFieldNet
    cond_branched_net = BranchedVectorFieldNet(
        latent_dim=latent_dim, num_branches=2, branch_age=45.0, condition_dim=cond_dim
    )
    out_cb0 = cond_branched_net(t, z, condition=cond, branch_idx=0)
    out_cb1 = cond_branched_net(t, z, condition=cond, branch_idx=1)
    assert out_cb0.shape == (batch_size, latent_dim)
    assert out_cb1.shape == (batch_size, latent_dim)


def test_simulate_sde_conditional():
    """Verify SDE numerical simulation with conditioned branched drift network."""
    latent_dim = 16
    cond_dim = 13
    n_cells = 5
    z0 = torch.randn(n_cells, latent_dim)
    cond = torch.randn(n_cells, cond_dim)
    t_cont = torch.linspace(20.0, 70.0, 10)

    cond_branched_net = BranchedVectorFieldNet(
        latent_dim=latent_dim, num_branches=2, branch_age=45.0, condition_dim=cond_dim
    )

    traj = simulate_sde(
        drift_fn=cond_branched_net,
        z0=z0,
        t_continuous=t_cont,
        branch_idx=1,
        sigma=0.05,
        condition=cond,
        device="cpu",
    )
    assert traj.shape == (10, n_cells, latent_dim)
    assert not torch.isnan(traj).any()


def test_train_flow_matching_matrix():
    """Verify OT-CFM and branched Flow Matching training routines."""
    latent_dim = 8
    cond_dim = 4
    n_samples_per_bin = 20

    # Build synthetic couplings for 2 bins
    z1 = np.random.randn(n_samples_per_bin, latent_dim).astype(np.float32)
    z2 = np.random.randn(n_samples_per_bin, latent_dim).astype(np.float32)
    t1, t2 = 30.0, 50.0
    P = (np.ones((n_samples_per_bin, n_samples_per_bin)) / (n_samples_per_bin * n_samples_per_bin)).astype(np.float32)
    c1 = np.eye(cond_dim)[np.random.choice(cond_dim, n_samples_per_bin)].astype(np.float32)
    c2 = np.eye(cond_dim)[np.random.choice(cond_dim, n_samples_per_bin)].astype(np.float32)

    couplings = [(z1, z2, t1, t2, P, c1, c2)]
    cond_tensor = torch.tensor(c1, dtype=torch.float32)

    # Test 1: OT-CFM (Conditioned Flow Matching, single trajectory)
    cfg_cfm = NodeConfig(
        epochs=2,
        lr=1e-3,
        training_method="flow_matching",
        trajectory_mode="single",
        use_condition=True,
        fm_batch_size=32,
    )
    model_cfm, hist_cfm = train_flow_matching(
        couplings, cfg_cfm, latent_dim=latent_dim, conditions=cond_tensor, return_history=True
    )
    assert isinstance(model_cfm, ConditionedVectorFieldNet)
    assert len(hist_cfm["loss"]) == 2

    # Test 2: Conditional Branched Mixture
    cfg_cbm = NodeConfig(
        epochs=2,
        lr=1e-3,
        training_method="flow_matching",
        trajectory_mode="branched_mixture",
        num_branches=2,
        branch_age=40.0,
        use_condition=True,
        fm_batch_size=32,
    )
    model_cbm, hist_cbm = train_flow_matching(
        couplings, cfg_cbm, latent_dim=latent_dim, conditions=cond_tensor, return_history=True
    )
    assert isinstance(model_cbm, BranchedVectorFieldNet)
    assert model_cbm.condition_dim == cond_dim
    assert len(hist_cbm["loss"]) == 2

    # Test 3: Conditional Branched Schrödinger Bridge
    cfg_csb = NodeConfig(
        epochs=2,
        lr=1e-3,
        training_method="flow_matching",
        trajectory_mode="branched_sb",
        num_branches=2,
        branch_age=40.0,
        sb_diffusion_scale=0.05,
        use_condition=True,
        fm_batch_size=32,
    )
    model_csb, hist_csb = train_flow_matching(
        couplings, cfg_csb, latent_dim=latent_dim, conditions=cond_tensor, return_history=True
    )
    assert isinstance(model_csb, BranchedVectorFieldNet)
    assert model_csb.condition_dim == cond_dim
    assert len(hist_csb["loss"]) == 2
