import numpy as np
import pytest
import torch
import torch.nn as nn

from pipeline.models.gam import (
    GAMModel,
    build_b_spline_basis,
    create_knot_sequence,
    fit_b_spline_ridge,
)


class DummyAE(nn.Module):
    def __init__(self, in_dim=10, latent_dim=4):
        super().__init__()
        self.encoder = nn.Linear(in_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, in_dim)

    def encode(self, x, t=None):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)


def test_fit_b_spline_ridge_tie_safety():
    """Verify that fit_b_spline_ridge handles massive duplicate time points (ties) without NaNs."""
    np.random.seed(42)
    # Simulate GTEx-like data: 500 samples distributed across only 5 distinct ages
    distinct_ages = np.array([20.0, 35.0, 50.0, 65.0, 75.0])
    t = np.random.choice(distinct_ages, size=500)
    X = np.sin(t[:, None] * 0.1) + np.random.normal(0, 0.1, size=(500, 20))
    t_grid = np.linspace(20.0, 75.0, 50)

    pred_grid, pred_eval, std_pred, W, t_knots = fit_b_spline_ridge(
        X=X,
        t=t,
        t_grid=t_grid,
        spline_degree=3,
        n_knots=4,
        alpha=1.0,
    )

    assert pred_grid.shape == (50, 20)
    assert pred_eval.shape == (500, 20)
    assert std_pred.shape == (50, 20)
    assert not np.isnan(pred_grid).any(), "pred_grid contains NaNs on tie data!"
    assert not np.isnan(pred_eval).any(), "pred_eval contains NaNs on tie data!"
    assert not np.isnan(W).any(), "Weights contain NaNs!"
    assert not np.isinf(pred_grid).any(), "pred_grid contains Infs!"


def test_gam_model_gene_space_and_single_gene_api():
    """Verify GAMModel in gene space and single gene prediction APIs."""
    np.random.seed(42)
    t = np.repeat([0.0, 10.0, 20.0, 40.0, 60.0, 80.0], 50)
    # 300 samples, 15 genes
    X = np.random.normal(0, 1.0, size=(len(t), 15))
    gene_names = [f"Gene_{i}" for i in range(15)]
    t_grid = np.linspace(0.0, 80.0, 100)

    model = GAMModel(fit_space="gene", spline_degree=3, smoothing_alpha=0.05)
    mean_pred_x, std_pred_x, pred_train, _ = model.fit_and_predict(
        x_train=X,
        t_train=t,
        t_continuous=t_grid,
        gene_names=gene_names,
    )

    assert mean_pred_x.shape == (100, 15)
    assert not np.isnan(mean_pred_x).any()
    assert not np.isnan(std_pred_x).any()
    assert not np.isnan(pred_train).any()

    # Test single gene prediction
    t_query = np.linspace(0, 80, 25)
    y_single = model.predict_gene("Gene_3", t_query)
    assert y_single.shape == (25,)
    assert not np.isnan(y_single).any()

    # By index
    y_idx = model.predict_gene(3, t_query)
    assert np.allclose(y_single, y_idx)

    # Test subset of genes
    y_sub = model.predict_genes(["Gene_1", "Gene_4"], t_query)
    assert y_sub.shape == (25, 2)
    assert not np.isnan(y_sub).any()

    # Test derivatives
    v, a = model.predict_derivatives("Gene_3", t_query)
    assert v.shape == (25,)
    assert a.shape == (25,)
    assert not np.isnan(v).any()
    assert not np.isnan(a).any()


def test_gam_model_latent_space():
    """Verify GAMModel in latent space using dummy AutoEncoder."""
    np.random.seed(42)
    t = np.repeat([1.0, 5.0, 10.0, 20.0], 25)
    X = np.random.normal(0, 1.0, size=(len(t), 10))
    t_grid = np.linspace(1.0, 20.0, 30)

    ae = DummyAE(in_dim=10, latent_dim=4)
    model = GAMModel(fit_space="latent", spline_degree=2, smoothing_alpha=0.05)
    mean_pred_x, std_pred_x, pred_train, pred_z = model.fit_and_predict(
        x_train=X,
        t_train=t,
        t_continuous=t_grid,
        ae_model=ae,
    )

    assert mean_pred_x.shape == (30, 10)
    assert pred_z is not None
    assert pred_z.shape == (1, 30, 1, 4)
    assert not np.isnan(mean_pred_x).any()
    assert not np.isnan(pred_z.numpy()).any()

    # Single gene prediction via latent space decode
    t_q = np.array([2.5, 7.5, 15.0])
    y_g = model.predict_gene(0, t_q)
    assert y_g.shape == (3,)
    assert not np.isnan(y_g).any()


def test_create_knot_sequence_uniform_vs_quantile():
    """Verify uniform knots are equidistant while quantile knots follow distribution."""
    # Highly skewed age distribution (like BrainSpan + GTEx)
    t = np.concatenate([np.linspace(0, 20, 20), np.linspace(50, 75, 200)])
    knots_uni = create_knot_sequence(t, degree=3, n_knots=5, strategy="uniform")
    knots_q = create_knot_sequence(t, degree=3, n_knots=5, strategy="quantile")

    # Interior knots for uniform should have equal step sizes
    interior_uni = knots_uni[4:-4]  # degree=3 clamped has 4 knots at start, 4 at end
    diffs = np.diff(interior_uni)
    assert np.allclose(diffs, diffs[0], atol=1e-5), f"Uniform knots not equidistant: {diffs}"

    # Interior knots for quantile should be clustered near the high-density range (50-75)
    interior_q = knots_q[4:-4]
    assert np.mean(interior_q) > np.mean(interior_uni)


def test_fit_b_spline_pspline_and_heavy_smooth():
    """Verify fit_b_spline_ridge works with P-spline penalty and heavy ridge."""
    np.random.seed(42)
    t = np.random.uniform(0, 80, size=200)
    X = np.sin(t[:, None] * 0.05) + np.random.normal(0, 0.2, size=(200, 5))
    t_grid = np.linspace(0, 80, 50)

    # P-spline
    pred_grid_ps, _, _, W_ps, _ = fit_b_spline_ridge(
        X=X,
        t=t,
        t_grid=t_grid,
        spline_degree=3,
        n_knots=6,
        alpha=0.5,
        knot_strategy="uniform",
        penalty_type="pspline",
    )
    assert pred_grid_ps.shape == (50, 5)
    assert not np.isnan(pred_grid_ps).any()
    assert not np.isnan(W_ps).any()

    # Heavy ridge
    pred_grid_heavy, _, _, W_heavy, _ = fit_b_spline_ridge(
        X=X,
        t=t,
        t_grid=t_grid,
        spline_degree=3,
        n_knots=6,
        alpha=5.0,
        knot_strategy="uniform",
        penalty_type="ridge",
    )
    assert pred_grid_heavy.shape == (50, 5)
    assert not np.isnan(pred_grid_heavy).any()


def test_gam_model_with_uniform_and_pspline():
    """Verify GAMModel end-to-end with knot_strategy='uniform' and penalty_type='pspline'."""
    np.random.seed(42)
    t = np.linspace(0, 80, 100)
    X = np.cos(t[:, None] * 0.1) + np.random.normal(0, 0.1, size=(100, 4))
    gene_names = [f"G_{i}" for i in range(4)]
    t_grid = np.linspace(0, 80, 50)

    model = GAMModel(
        fit_space="gene",
        spline_degree=3,
        spline_df=5,
        smoothing_alpha=0.5,
        knot_strategy="uniform",
        penalty_type="pspline",
    )
    mean_pred, std_pred, pred_train, _ = model.fit_and_predict(
        x_train=X,
        t_train=t,
        t_continuous=t_grid,
        gene_names=gene_names,
    )

    assert mean_pred.shape == (50, 4)
    assert not np.isnan(mean_pred).any()
    assert not np.isnan(std_pred).any()

    # Predict single gene
    y = model.predict_gene("G_1", np.array([10.0, 30.0, 50.0]))
    assert y.shape == (3,)
    assert not np.isnan(y).any()
