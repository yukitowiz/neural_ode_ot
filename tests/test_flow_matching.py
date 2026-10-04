import pytest
import numpy as np
import torch
from torchdiffeq import odeint

from pipeline.config import NodeConfig
from pipeline.core.ot import compute_binned_ot_couplings
from pipeline.core.models import train_flow_matching


def test_compute_binned_ot_couplings():
    n_samples = 60
    latent_dim = 8
    z = torch.randn(n_samples, latent_dim)
    t = torch.linspace(20, 80, n_samples)

    couplings, t_binned = compute_binned_ot_couplings(
        z, t, num_bins=4, sinkhorn_eps=0.1
    )

    assert len(couplings) == len(t_binned) - 1
    for z1, z2, t1, t2, P, _, _ in couplings:
        assert z1.ndim == 2 and z2.ndim == 2
        assert z1.shape[1] == latent_dim and z2.shape[1] == latent_dim
        assert t1 < t2
        assert P.shape == (len(z1), len(z2))
        assert np.isclose(P.sum(), 1.0, atol=1e-4)
        assert np.all(P >= 0.0)


def test_train_flow_matching_and_inference():
    n_samples = 40
    latent_dim = 4
    z = torch.randn(n_samples, latent_dim)
    t = torch.linspace(20, 80, n_samples)

    couplings, t_binned = compute_binned_ot_couplings(
        z, t, num_bins=3, sinkhorn_eps=0.1
    )

    cfg = NodeConfig()
    cfg.epochs = 5
    cfg.lr = 0.01
    cfg.training_method = "flow_matching"
    cfg.trajectory_mode = "single"

    model = train_flow_matching(couplings, cfg, latent_dim=latent_dim, device="cpu")
    assert model is not None

    z0 = torch.randn(5, latent_dim)
    t_continuous = torch.linspace(20, 80, steps=10)
    with torch.no_grad():
        pred_z = odeint(model, z0, t_continuous, method="rk4")

    assert pred_z.shape == (10, 5, latent_dim)
    assert not torch.isnan(pred_z).any()
    assert not torch.isinf(pred_z).any()
