import torch
import pytest
from pipeline.core.models import train_node
from pipeline.config import NodeConfig

def test_train_node_minibatch():
    # Setup dummy data
    N = 32
    D = 8
    T = 5
    z0 = torch.randn(N, D)
    t_obs = torch.linspace(0, 1, T)
    ot_trajs = torch.randn(T, N, D)

    # Test minibatch mode
    cfg = NodeConfig(
        epochs=3,
        lr=1e-3,
        batch_size=8,
        use_diversity_loss=False,
        trapping_enabled=False,
    )
    node_vf, history = train_node(z0, t_obs, ot_trajs, cfg, device="cpu", return_history=True)
    assert len(history["loss"]) == 3
    assert not torch.isnan(torch.tensor(history["loss"])).any()

def test_train_node_full_batch_backward_compat():
    # Setup dummy data
    N = 16
    D = 8
    T = 5
    z0 = torch.randn(N, D)
    t_obs = torch.linspace(0, 1, T)
    ot_trajs = [z0.numpy() for _ in range(T)]

    # Test full-batch mode (batch_size=None or batch_size >= N)
    cfg = NodeConfig(
        epochs=2,
        lr=1e-3,
        batch_size=None,
        use_diversity_loss=False,
        trapping_enabled=False,
    )
    node_vf, history = train_node(z0, t_obs, ot_trajs, cfg, device="cpu", return_history=True)
    assert len(history["loss"]) == 2
