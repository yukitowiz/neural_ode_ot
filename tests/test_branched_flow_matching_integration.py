import os
import torch
import pytest
from pipeline.config import Config
from pipeline.core.models import BranchedVectorFieldNet


def test_branched_config_routing_and_weights_compatibility(tmp_path):
    # Test exp_035 config routing
    cfg_35 = Config.from_yaml("experiments/configs/exp_035_branched_mixture_improved.yaml")
    is_branched_35 = getattr(cfg_35.node, "trajectory_mode", "single") in (
        "branched_mixture",
        "branched_sb",
    )
    is_flow_matching_35 = (
        getattr(cfg_35.node, "training_method", "trajectory_matching") == "flow_matching"
        or is_branched_35
    )
    assert is_branched_35 is True
    assert is_flow_matching_35 is True
    assert cfg_35.node.training_method == "flow_matching"

    # Test exp_036 config routing
    cfg_36 = Config.from_yaml("experiments/configs/exp_036_branched_sb_improved.yaml")
    is_branched_36 = getattr(cfg_36.node, "trajectory_mode", "single") in (
        "branched_mixture",
        "branched_sb",
    )
    is_flow_matching_36 = (
        getattr(cfg_36.node, "training_method", "trajectory_matching") == "flow_matching"
        or is_branched_36
    )
    assert is_branched_36 is True
    assert is_flow_matching_36 is True
    assert cfg_36.node.training_method == "flow_matching"

    # Test model instantiation and checkpoint loading compatibility
    latent_dim = cfg_35.ae.hidden_dim
    model_train = BranchedVectorFieldNet(
        latent_dim=latent_dim,
        num_branches=cfg_35.node.num_branches,
        branch_age=cfg_35.node.branch_age,
        transition_width=cfg_35.node.branch_transition_width,
        dropout_p=cfg_35.node.dropout_p,
    )

    ckpt_path = tmp_path / "node_model.pt"
    torch.save(model_train.state_dict(), ckpt_path)

    # In zero-shot regional inference, workflow reconstructs BranchedVectorFieldNet:
    model_inference = BranchedVectorFieldNet(
        latent_dim=latent_dim,
        num_branches=cfg_35.node.num_branches,
        branch_age=cfg_35.node.branch_age,
        transition_width=cfg_35.node.branch_transition_width,
        dropout_p=cfg_35.node.dropout_p,
    )
    # This should load with ZERO Missing key(s) or Unexpected key(s)
    model_inference.load_state_dict(torch.load(ckpt_path, weights_only=False))
    model_inference.eval()

    # Forward check
    t = torch.tensor([0.5])
    z = torch.randn(4, latent_dim)
    out_b0 = model_inference(t, z, branch_idx=0)
    out_b1 = model_inference(t, z, branch_idx=1)
    assert out_b0.shape == (4, latent_dim)
    assert out_b1.shape == (4, latent_dim)
