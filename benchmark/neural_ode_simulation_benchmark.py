#!/usr/bin/env python3
"""Simulation benchmark for lifelong transcriptome trajectory models.

What this script covers
-----------------------
S: ground-truth simulation
  - smooth, bump, piecewise, and ODE-like multi-gene trajectories
  - irregular and BrainSpan/GTEx-like sampling patterns
  - controllable gaps, heteroscedastic noise, and dataset offsets
  - ISE, GapISE, derivative ISE, peak-age and turning-point errors

U: uncertainty / stability
  - random-seed ensemble
  - donor/sample bootstrap
  - pointwise coverage and gap-specific coverage
  - trajectory disagreement and derivative disagreement

Models
------
  - cubic smoothing spline (per gene)
  - Matérn Gaussian process (per gene)
  - simple multi-output Neural ODE, if torch + torchdiffeq are installed
  - adapter hook for an existing project-specific Neural ODE

The included Neural ODE is intentionally small. For the main experiment, replace
`make_model()` with an adapter around the already-trained project model while
keeping the simulation and evaluation code unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.signal import find_peaks
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold

try:
    import torch
    from torch import nn
    from torchdiffeq import odeint
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    odeint = None
    TORCH_AVAILABLE = False

Array = np.ndarray


@dataclass
class SimulationConfig:
    n_genes: int = 24
    n_samples: int = 160
    trajectory_family: str = "mixed"  # smooth, bump, piecewise, ode, mixed
    sampling_design: str = "brainspan_gtex_like"  # uniform, clustered, brainspan_gtex_like
    gap_center: float = 0.48
    gap_width: float = 0.15
    noise_sd: float = 0.12
    heteroscedastic_strength: float = 0.80
    dataset_offset_sd: float = 0.15
    dataset_scale_sd: float = 0.05
    seed: int = 0


@dataclass
class BenchmarkConfig:
    dense_grid_size: int = 401
    n_seed_models: int = 10
    n_bootstrap_models: int = 20
    bootstrap_fraction: float = 1.0
    confidence_level: float = 0.95
    spline_s_grid: Tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0)
    gp_optimizer_restarts: int = 1
    neural_ode_epochs: int = 1200
    neural_ode_lr: float = 3e-3
    neural_ode_hidden: int = 64
    neural_ode_weight_decay: float = 1e-5


@dataclass
class SimulatedDataset:
    times: Array                  # [n_samples]
    values: Array                 # [n_samples, n_genes]
    true_on_samples: Array        # [n_samples, n_genes]
    dense_times: Array            # [n_grid]
    true_dense: Array             # [n_grid, n_genes]
    dataset_id: Array             # [n_samples], 0=BrainSpan-like, 1=GTEx-like
    gap: Tuple[float, float]
    metadata: Dict[str, object]


class TrajectoryModel(Protocol):
    name: str

    def fit(self, times: Array, values: Array, seed: int = 0) -> "TrajectoryModel": ...

    def predict(self, times: Array, return_std: bool = False) -> Tuple[Array, Optional[Array]]: ...


# -----------------------------------------------------------------------------
# 1. Ground-truth trajectory generation
# -----------------------------------------------------------------------------

def sigmoid(x: Array) -> Array:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def random_smooth_trajectory(t: Array, rng: np.random.Generator) -> Array:
    baseline = rng.normal(0.0, 0.3)
    direction = rng.choice([-1.0, 1.0])
    center = rng.uniform(0.10, 0.65)
    steepness = rng.uniform(5.0, 16.0)
    amplitude = rng.uniform(0.5, 1.5)
    aging = rng.normal(0.0, 0.35) * sigmoid((t - rng.uniform(0.68, 0.86)) * rng.uniform(7, 14))
    return baseline + direction * amplitude * sigmoid((t - center) * steepness) + aging


def random_bump_trajectory(t: Array, rng: np.random.Generator) -> Array:
    baseline = rng.normal(0.0, 0.25)
    center = rng.uniform(0.18, 0.82)
    width = rng.uniform(0.035, 0.16)
    amplitude = rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.5)
    trend = rng.normal(0.0, 0.35) * t
    return baseline + trend + amplitude * np.exp(-0.5 * ((t - center) / width) ** 2)


def random_piecewise_trajectory(t: Array, rng: np.random.Generator) -> Array:
    knot1 = rng.uniform(0.18, 0.35)
    knot2 = rng.uniform(0.60, 0.78)
    slope1 = rng.uniform(-2.0, 2.0)
    slope2 = rng.uniform(-0.5, 0.5)
    slope3 = rng.uniform(-1.5, 1.5)
    y = slope1 * np.minimum(t, knot1)
    y += slope2 * np.clip(t - knot1, 0.0, knot2 - knot1)
    y += slope3 * np.maximum(t - knot2, 0.0)
    # Smooth the sharp corners slightly so the truth remains differentiable.
    y += rng.normal(0.0, 0.2) * sigmoid((t - knot1) * 35.0)
    y += rng.normal(0.0, 0.2) * sigmoid((t - knot2) * 35.0)
    return y + rng.normal(0.0, 0.25)


def generate_ode_latent(t: Array, rng: np.random.Generator, latent_dim: int = 4) -> Array:
    """Integrate a stable nonlinear ODE with deterministic RK4."""
    a = rng.normal(0.0, 0.8, size=(latent_dim, latent_dim))
    eigmax = max(abs(np.linalg.eigvals(a)))
    a = a / max(float(eigmax), 1.0) - 0.8 * np.eye(latent_dim)
    forcing = rng.normal(0.0, 0.5, size=latent_dim)
    z = np.empty((len(t), latent_dim), dtype=float)
    z[0] = rng.normal(0.0, 0.5, size=latent_dim)

    def f(tt: float, zz: Array) -> Array:
        return np.tanh(a @ zz + forcing * math.sin(2.0 * math.pi * tt))

    for i in range(1, len(t)):
        h = float(t[i] - t[i - 1])
        tt = float(t[i - 1])
        zi = z[i - 1]
        k1 = f(tt, zi)
        k2 = f(tt + h / 2, zi + h * k1 / 2)
        k3 = f(tt + h / 2, zi + h * k2 / 2)
        k4 = f(tt + h, zi + h * k3)
        z[i] = zi + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return z


def generate_true_trajectories(
    dense_times: Array,
    n_genes: int,
    family: str,
    rng: np.random.Generator,
) -> Tuple[Array, List[str]]:
    curves: List[Array] = []
    labels: List[str] = []
    ode_latent = generate_ode_latent(dense_times, rng)
    ode_decoder = rng.normal(0.0, 0.7, size=(ode_latent.shape[1], n_genes))
    ode_curves = np.tanh(ode_latent @ ode_decoder)

    families = ["smooth", "bump", "piecewise", "ode"]
    for g in range(n_genes):
        fg = family if family != "mixed" else families[g % len(families)]
        if fg == "smooth":
            curve = random_smooth_trajectory(dense_times, rng)
        elif fg == "bump":
            curve = random_bump_trajectory(dense_times, rng)
        elif fg == "piecewise":
            curve = random_piecewise_trajectory(dense_times, rng)
        elif fg == "ode":
            curve = ode_curves[:, g]
        else:
            raise ValueError(f"Unknown trajectory family: {fg}")
        curve = (curve - curve.mean()) / max(curve.std(), 1e-8)
        curves.append(curve)
        labels.append(fg)
    return np.column_stack(curves), labels


def sample_times(config: SimulationConfig, rng: np.random.Generator) -> Tuple[Array, Array]:
    n = config.n_samples
    if config.sampling_design == "uniform":
        t = rng.uniform(0.0, 1.0, size=n)
        dataset_id = (t > 0.60).astype(int)
    elif config.sampling_design == "clustered":
        components = rng.choice(3, size=n, p=[0.35, 0.30, 0.35])
        centers = np.array([0.12, 0.48, 0.84])
        scales = np.array([0.07, 0.08, 0.08])
        t = rng.normal(centers[components], scales[components])
        t = np.clip(t, 0.0, 1.0)
        dataset_id = (t > 0.60).astype(int)
    elif config.sampling_design == "brainspan_gtex_like":
        # BrainSpan-like observations cover prenatal-to-young-adult ages;
        # GTEx-like observations dominate adult ages. A small overlap remains.
        n_bs = int(round(0.42 * n))
        n_gtex = n - n_bs
        early = rng.beta(0.8, 2.1, size=n_bs) * 0.72
        adult = 0.55 + rng.beta(2.0, 1.5, size=n_gtex) * 0.45
        t = np.concatenate([early, adult])
        dataset_id = np.concatenate([np.zeros(n_bs, dtype=int), np.ones(n_gtex, dtype=int)])
    else:
        raise ValueError(f"Unknown sampling design: {config.sampling_design}")

    lo = config.gap_center - config.gap_width / 2
    hi = config.gap_center + config.gap_width / 2
    keep = ~((t > lo) & (t < hi))
    # Replenish removed points from outside the gap to keep n approximately fixed.
    t, dataset_id = t[keep], dataset_id[keep]
    while len(t) < n:
        candidate, did = sample_times_no_gap(config, rng, n - len(t))
        keep2 = ~((candidate > lo) & (candidate < hi))
        t = np.concatenate([t, candidate[keep2]])
        dataset_id = np.concatenate([dataset_id, did[keep2]])
    order = np.argsort(t[:n])
    return t[:n][order], dataset_id[:n][order]


def sample_times_no_gap(config: SimulationConfig, rng: np.random.Generator, n: int) -> Tuple[Array, Array]:
    if config.sampling_design == "uniform":
        t = rng.uniform(0.0, 1.0, n)
        return t, (t > 0.60).astype(int)
    if config.sampling_design == "clustered":
        comp = rng.choice(3, size=n, p=[0.35, 0.30, 0.35])
        centers = np.array([0.12, 0.48, 0.84])
        scales = np.array([0.07, 0.08, 0.08])
        t = np.clip(rng.normal(centers[comp], scales[comp]), 0.0, 1.0)
        return t, (t > 0.60).astype(int)
    n_bs = int(round(0.42 * n))
    early = rng.beta(0.8, 2.1, size=n_bs) * 0.72
    adult = 0.55 + rng.beta(2.0, 1.5, size=n - n_bs) * 0.45
    return np.concatenate([early, adult]), np.concatenate([np.zeros(n_bs, int), np.ones(n - n_bs, int)])


def interpolate_truth(dense_t: Array, dense_y: Array, sample_t: Array) -> Array:
    return np.column_stack([np.interp(sample_t, dense_t, dense_y[:, g]) for g in range(dense_y.shape[1])])


def simulate_dataset(config: SimulationConfig, dense_grid_size: int = 401) -> SimulatedDataset:
    rng = np.random.default_rng(config.seed)
    dense_t = np.linspace(0.0, 1.0, dense_grid_size)
    true_dense, labels = generate_true_trajectories(dense_t, config.n_genes, config.trajectory_family, rng)
    t, dataset_id = sample_times(config, rng)
    true_samples = interpolate_truth(dense_t, true_dense, t)

    gene_offset = rng.normal(0.0, config.dataset_offset_sd, config.n_genes)
    gene_scale = np.exp(rng.normal(0.0, config.dataset_scale_sd, config.n_genes))
    observed_mean = true_samples.copy()
    observed_mean[dataset_id == 1] = observed_mean[dataset_id == 1] * gene_scale + gene_offset

    time_noise_factor = 1.0 + config.heteroscedastic_strength * np.abs(t - 0.5) * 2.0
    noise = rng.normal(0.0, config.noise_sd, size=observed_mean.shape) * time_noise_factor[:, None]
    values = observed_mean + noise
    gap = (config.gap_center - config.gap_width / 2, config.gap_center + config.gap_width / 2)
    metadata = {
        "trajectory_labels": labels,
        "gene_dataset_offset": gene_offset.tolist(),
        "gene_dataset_scale": gene_scale.tolist(),
    }
    return SimulatedDataset(t, values, true_samples, dense_t, true_dense, dataset_id, gap, metadata)


# -----------------------------------------------------------------------------
# 2. Baseline models
# -----------------------------------------------------------------------------

class SmoothingSplineModel:
    name = "smoothing_spline"

    def __init__(self, s_grid: Sequence[float] = (0.1, 0.3, 1.0, 3.0, 10.0)):
        self.s_grid = tuple(s_grid)
        self.models: List[UnivariateSpline] = []
        self.residual_sd: Optional[Array] = None

    def fit(self, times: Array, values: Array, seed: int = 0) -> "SmoothingSplineModel":
        order = np.argsort(times)
        x, y = np.asarray(times)[order], np.asarray(values)[order]
        self.models = []
        resid_sd = []
        for g in range(y.shape[1]):
            best_s = self._select_s(x, y[:, g], seed + g)
            model = UnivariateSpline(x, y[:, g], k=3, s=best_s * len(x), ext=3)
            self.models.append(model)
            residual = y[:, g] - model(x)
            resid_sd.append(max(float(np.sqrt(np.mean(residual ** 2))), 1e-4))
        self.residual_sd = np.asarray(resid_sd)
        return self

    def _select_s(self, x: Array, y: Array, seed: int) -> float:
        if len(x) < 12:
            return 1.0
        kf = KFold(n_splits=4, shuffle=True, random_state=seed)
        scores = []
        for s_mult in self.s_grid:
            fold = []
            for tr, va in kf.split(x):
                order = np.argsort(x[tr])
                try:
                    m = UnivariateSpline(x[tr][order], y[tr][order], k=3, s=s_mult * len(tr), ext=3)
                    fold.append(np.mean((m(x[va]) - y[va]) ** 2))
                except Exception:
                    fold.append(np.inf)
            scores.append(np.mean(fold))
        return float(self.s_grid[int(np.argmin(scores))])

    def predict(self, times: Array, return_std: bool = False) -> Tuple[Array, Optional[Array]]:
        mean = np.column_stack([m(times) for m in self.models])
        # Residual SD is not a principled pointwise confidence interval. It is
        # returned only as a deliberately weak baseline for calibration tests.
        std = None if not return_std else np.broadcast_to(self.residual_sd, mean.shape)
        return mean, std


class MaternGPModel:
    name = "matern_gp"

    def __init__(self, optimizer_restarts: int = 1):
        self.optimizer_restarts = optimizer_restarts
        self.models: List[GaussianProcessRegressor] = []

    def fit(self, times: Array, values: Array, seed: int = 0) -> "MaternGPModel":
        x = np.asarray(times)[:, None]
        y = np.asarray(values)
        self.models = []
        for g in range(y.shape[1]):
            kernel = (
                ConstantKernel(1.0, (1e-2, 1e2))
                * Matern(length_scale=0.15, length_scale_bounds=(0.01, 2.0), nu=2.5)
                + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 1.0))
            )
            gp = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                n_restarts_optimizer=self.optimizer_restarts,
                random_state=seed + g,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gp.fit(x, y[:, g])
            self.models.append(gp)
        return self

    def predict(self, times: Array, return_std: bool = False) -> Tuple[Array, Optional[Array]]:
        x = np.asarray(times)[:, None]
        means, stds = [], []
        for gp in self.models:
            if return_std:
                m, s = gp.predict(x, return_std=True)
                means.append(m); stds.append(s)
            else:
                means.append(gp.predict(x))
        mean = np.column_stack(means)
        return mean, np.column_stack(stds) if return_std else None


# -----------------------------------------------------------------------------
# 3. Minimal included Neural ODE and project adapter hook
# -----------------------------------------------------------------------------

if TORCH_AVAILABLE:
    class ODEFunc(nn.Module):
        def __init__(self, dim: int, hidden: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(dim + 1, hidden), nn.Tanh(),
                nn.Linear(hidden, hidden), nn.Tanh(),
                nn.Linear(hidden, dim),
            )
            for m in self.net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=0.05)
                    nn.init.zeros_(m.bias)

        def forward(self, t, y):
            tt = torch.ones_like(y[..., :1]) * t
            return self.net(torch.cat([y, tt], dim=-1))


    class DirectGeneNeuralODE(nn.Module):
        """Population mean trajectory: genes themselves form the ODE state."""
        name = "direct_gene_neural_ode"

        def __init__(self, n_genes: int, hidden: int = 64, epochs: int = 1200,
                     lr: float = 3e-3, weight_decay: float = 1e-5):
            super().__init__()
            self.y0 = nn.Parameter(torch.zeros(n_genes))
            self.func = ODEFunc(n_genes, hidden)
            self.epochs = epochs
            self.lr = lr
            self.weight_decay = weight_decay
            self.t_min = 0.0

        def trajectory(self, times_tensor):
            return odeint(self.func, self.y0, times_tensor, method="dopri5", rtol=1e-5, atol=1e-6)

        def fit(self, times: Array, values: Array, seed: int = 0) -> "DirectGeneNeuralODE":
            torch.manual_seed(seed)
            np.random.seed(seed)
            order = np.argsort(times)
            x = torch.tensor(np.asarray(times)[order], dtype=torch.float32)
            y = torch.tensor(np.asarray(values)[order], dtype=torch.float32)
            # odeint requires strictly increasing evaluation times. Merge duplicate ages.
            xu, inv = torch.unique(x, sorted=True, return_inverse=True)
            yu = torch.stack([y[inv == i].mean(0) for i in range(len(xu))])
            self.t_min = float(xu[0])
            # Integrate from the first observed time; y0 represents state there.
            self.y0.data.copy_(yu[0])
            opt = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            best = (float("inf"), None)
            for epoch in range(self.epochs):
                opt.zero_grad()
                pred = self.trajectory(xu)
                fit_loss = torch.mean((pred - yu) ** 2)
                smooth = torch.mean(self.func(xu[len(xu)//2], pred[len(xu)//2]) ** 2)
                loss = fit_loss + 1e-4 * smooth
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 5.0)
                opt.step()
                val = float(loss.detach())
                if val < best[0]:
                    best = (val, {k: v.detach().cpu().clone() for k, v in self.state_dict().items()})
            self.load_state_dict(best[1])
            return self

        @torch.no_grad()
        def predict(self, times: Array, return_std: bool = False) -> Tuple[Array, Optional[Array]]:
            query = np.asarray(times, dtype=float)
            # For this benchmark, query times should be >= first training time.
            if query.min() < self.t_min - 1e-8:
                raise ValueError("DirectGeneNeuralODE does not extrapolate before the first training time.")
            augmented = np.unique(np.concatenate([[self.t_min], query]))
            tt = torch.tensor(augmented, dtype=torch.float32)
            pred = self.trajectory(tt).cpu().numpy()
            mean = np.column_stack([np.interp(query, augmented, pred[:, g]) for g in range(pred.shape[1])])
            return mean, None
else:
    DirectGeneNeuralODE = None


class ExistingModelAdapter:
    """Template adapter for the user's existing Neural ODE.

    Replace the three TODO blocks with project-specific calls. The benchmark
    requires only `fit(times, values, seed)` and `predict(times)`.
    """
    name = "existing_neural_ode"

    def __init__(self, model_factory: Callable[[int, int], object]):
        self.model_factory = model_factory
        self.model = None

    def fit(self, times: Array, values: Array, seed: int = 0) -> "ExistingModelAdapter":
        n_genes = values.shape[1]
        self.model = self.model_factory(n_genes, seed)
        # TODO: call the existing training pipeline here.
        # self.model.fit(times=times, expression=values, seed=seed)
        raise NotImplementedError("Connect ExistingModelAdapter.fit to the project training pipeline.")

    def predict(self, times: Array, return_std: bool = False) -> Tuple[Array, Optional[Array]]:
        # TODO: return [n_times, n_genes].
        # mean = self.model.predict_trajectory(times)
        raise NotImplementedError("Connect ExistingModelAdapter.predict to the project inference pipeline.")


# -----------------------------------------------------------------------------
# 4. Metrics and uncertainty evaluation
# -----------------------------------------------------------------------------

def trapz_mean_squared_error(t: Array, pred: Array, truth: Array, mask: Optional[Array] = None) -> Array:
    if mask is None:
        mask = np.ones(len(t), dtype=bool)
    tt = t[mask]
    if len(tt) < 2:
        return np.full(pred.shape[1], np.nan)
    sq = (pred[mask] - truth[mask]) ** 2
    return np.trapz(sq, tt, axis=0) / max(float(tt[-1] - tt[0]), 1e-12)


def derivative_array(t: Array, y: Array) -> Array:
    return np.gradient(y, t, axis=0, edge_order=2)


def turning_points(t: Array, y: Array, prominence: float = 0.15) -> Array:
    scale = max(float(np.std(y)), 1e-8)
    maxima, _ = find_peaks(y, prominence=prominence * scale)
    minima, _ = find_peaks(-y, prominence=prominence * scale)
    return np.sort(np.concatenate([maxima, minima]))


def feature_errors(t: Array, pred: Array, truth: Array) -> pd.DataFrame:
    rows = []
    for g in range(pred.shape[1]):
        p, q = pred[:, g], truth[:, g]
        tp_p, tp_q = turning_points(t, p), turning_points(t, q)
        rows.append({
            "gene": g,
            "peak_age_error": abs(float(t[np.argmax(p)] - t[np.argmax(q)])),
            "turning_point_count_error": abs(len(tp_p) - len(tp_q)),
            "adult_slope_error": abs(float(np.mean(np.gradient(p, t)[t >= 0.70]) - np.mean(np.gradient(q, t)[t >= 0.70]))),
        })
    return pd.DataFrame(rows)


def evaluate_prediction(dataset: SimulatedDataset, pred: Array, model_name: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    t, truth = dataset.dense_times, dataset.true_dense
    gap_mask = (t >= dataset.gap[0]) & (t <= dataset.gap[1])
    ise = trapz_mean_squared_error(t, pred, truth)
    gap_ise = trapz_mean_squared_error(t, pred, truth, gap_mask)
    dise = trapz_mean_squared_error(t, derivative_array(t, pred), derivative_array(t, truth))
    metrics = pd.DataFrame({
        "model": model_name,
        "gene": np.arange(pred.shape[1]),
        "ISE": ise,
        "GapISE": gap_ise,
        "DISE": dise,
    })
    features = feature_errors(t, pred, truth)
    features.insert(0, "model", model_name)
    return metrics, features


def ensemble_summary(predictions: Array, confidence_level: float = 0.95) -> Dict[str, Array]:
    # predictions: [n_models, n_times, n_genes]
    alpha = 1.0 - confidence_level
    return {
        "mean": predictions.mean(axis=0),
        "std": predictions.std(axis=0, ddof=1),
        "lower": np.quantile(predictions, alpha / 2, axis=0),
        "upper": np.quantile(predictions, 1 - alpha / 2, axis=0),
    }


def coverage_metrics(dataset: SimulatedDataset, summary: Dict[str, Array], label: str) -> pd.DataFrame:
    truth, t = dataset.true_dense, dataset.dense_times
    covered = (truth >= summary["lower"]) & (truth <= summary["upper"])
    gap = (t >= dataset.gap[0]) & (t <= dataset.gap[1])
    error = np.abs(summary["mean"] - truth)
    uncertainty = summary["std"]
    rows = []
    for g in range(truth.shape[1]):
        corr = np.corrcoef(error[:, g], uncertainty[:, g])[0, 1]
        rows.append({
            "ensemble": label,
            "gene": g,
            "coverage": float(covered[:, g].mean()),
            "gap_coverage": float(covered[gap, g].mean()),
            "mean_width": float(np.mean(summary["upper"][:, g] - summary["lower"][:, g])),
            "gap_mean_width": float(np.mean(summary["upper"][gap, g] - summary["lower"][gap, g])),
            "error_uncertainty_corr": float(corr),
        })
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# 5. Benchmark runners
# -----------------------------------------------------------------------------

def make_model(name: str, n_genes: int, config: BenchmarkConfig) -> TrajectoryModel:
    if name == "spline":
        return SmoothingSplineModel(config.spline_s_grid)
    if name == "gp":
        return MaternGPModel(config.gp_optimizer_restarts)
    if name == "neural_ode":
        if not TORCH_AVAILABLE:
            raise RuntimeError("Install torch and torchdiffeq to use the included Neural ODE.")
        return DirectGeneNeuralODE(
            n_genes=n_genes,
            hidden=config.neural_ode_hidden,
            epochs=config.neural_ode_epochs,
            lr=config.neural_ode_lr,
            weight_decay=config.neural_ode_weight_decay,
        )
    raise ValueError(f"Unknown model: {name}")


def fit_predict_one(name: str, dataset: SimulatedDataset, config: BenchmarkConfig, seed: int,
                    times: Optional[Array] = None, values: Optional[Array] = None) -> Array:
    x = dataset.times if times is None else times
    y = dataset.values if values is None else values
    model = make_model(name, y.shape[1], config)
    model.fit(x, y, seed=seed)
    query = dataset.dense_times
    if name == "neural_ode" and query.min() < x.min():
        query = np.clip(query, x.min(), None)
    pred, _ = model.predict(query, return_std=False)
    return pred


def run_core_benchmark(dataset: SimulatedDataset, model_names: Sequence[str], config: BenchmarkConfig,
                       output_dir: Path) -> None:
    metric_frames, feature_frames = [], []
    predictions = {}
    for name in model_names:
        print(f"[core] fitting {name}")
        pred = fit_predict_one(name, dataset, config, seed=dataset.metadata.get("seed", 0))
        predictions[name] = pred
        m, f = evaluate_prediction(dataset, pred, name)
        metric_frames.append(m); feature_frames.append(f)
    pd.concat(metric_frames, ignore_index=True).to_csv(output_dir / "core_metrics.csv", index=False)
    pd.concat(feature_frames, ignore_index=True).to_csv(output_dir / "trajectory_feature_errors.csv", index=False)
    np.savez_compressed(output_dir / "core_predictions.npz", times=dataset.dense_times,
                        truth=dataset.true_dense, **predictions)


def run_seed_ensemble(dataset: SimulatedDataset, model_name: str, config: BenchmarkConfig,
                      output_dir: Path) -> None:
    preds = []
    for seed in range(config.n_seed_models):
        print(f"[seed ensemble] {model_name}, seed={seed}")
        preds.append(fit_predict_one(model_name, dataset, config, seed=seed))
    arr = np.stack(preds)
    summary = ensemble_summary(arr, config.confidence_level)
    coverage_metrics(dataset, summary, f"{model_name}_seed").to_csv(
        output_dir / f"{model_name}_seed_coverage.csv", index=False)
    np.savez_compressed(output_dir / f"{model_name}_seed_ensemble.npz", predictions=arr, **summary)


def run_bootstrap(dataset: SimulatedDataset, model_name: str, config: BenchmarkConfig,
                  output_dir: Path) -> None:
    rng = np.random.default_rng(8491)
    preds = []
    n = len(dataset.times)
    size = max(4, int(round(config.bootstrap_fraction * n)))
    for b in range(config.n_bootstrap_models):
        print(f"[bootstrap] {model_name}, replicate={b}")
        idx = rng.choice(n, size=size, replace=True)
        order = np.argsort(dataset.times[idx])
        preds.append(fit_predict_one(model_name, dataset, config, seed=10000 + b,
                                     times=dataset.times[idx][order], values=dataset.values[idx][order]))
    arr = np.stack(preds)
    summary = ensemble_summary(arr, config.confidence_level)
    coverage_metrics(dataset, summary, f"{model_name}_bootstrap").to_csv(
        output_dir / f"{model_name}_bootstrap_coverage.csv", index=False)
    np.savez_compressed(output_dir / f"{model_name}_bootstrap.npz", predictions=arr, **summary)


def run_gap_sweep(base_config: SimulationConfig, bench_config: BenchmarkConfig,
                  model_names: Sequence[str], gap_widths: Sequence[float], replicates: int,
                  output_dir: Path) -> None:
    rows = []
    for width in gap_widths:
        for rep in range(replicates):
            cfg = SimulationConfig(**{**asdict(base_config), "gap_width": width, "seed": base_config.seed + rep})
            data = simulate_dataset(cfg, bench_config.dense_grid_size)
            for name in model_names:
                print(f"[gap sweep] width={width:.3f}, rep={rep}, model={name}")
                pred = fit_predict_one(name, data, bench_config, seed=rep)
                metrics, _ = evaluate_prediction(data, pred, name)
                rows.append({
                    "gap_width": width,
                    "replicate": rep,
                    "model": name,
                    "mean_GapISE": float(metrics["GapISE"].mean()),
                    "median_GapISE": float(metrics["GapISE"].median()),
                    "mean_ISE": float(metrics["ISE"].mean()),
                })
    out = pd.DataFrame(rows)
    out.to_csv(output_dir / "gap_sweep.csv", index=False)
    slopes = []
    for name, group in out.groupby("model"):
        x = np.log(group["gap_width"].to_numpy())
        y = np.log(np.maximum(group["mean_GapISE"].to_numpy(), 1e-12))
        slope, intercept = np.polyfit(x, y, 1)
        slopes.append({"model": name, "empirical_gamma": slope, "intercept": intercept})
    pd.DataFrame(slopes).to_csv(output_dir / "gap_scaling_slopes.csv", index=False)


def save_dataset(dataset: SimulatedDataset, output_dir: Path, config: SimulationConfig) -> None:
    np.savez_compressed(
        output_dir / "simulated_dataset.npz",
        times=dataset.times,
        values=dataset.values,
        true_on_samples=dataset.true_on_samples,
        dense_times=dataset.dense_times,
        true_dense=dataset.true_dense,
        dataset_id=dataset.dataset_id,
        gap=np.asarray(dataset.gap),
    )
    (output_dir / "simulation_config.json").write_text(
        json.dumps({"simulation": asdict(config), "metadata": dataset.metadata}, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("simulation_results"))
    p.add_argument("--models", nargs="+", default=["spline", "gp"], choices=["spline", "gp", "neural_ode"])
    p.add_argument("--n-genes", type=int, default=24)
    p.add_argument("--n-samples", type=int, default=160)
    p.add_argument("--family", default="mixed", choices=["smooth", "bump", "piecewise", "ode", "mixed"])
    p.add_argument("--design", default="brainspan_gtex_like", choices=["uniform", "clustered", "brainspan_gtex_like"])
    p.add_argument("--gap-width", type=float, default=0.15)
    p.add_argument("--noise-sd", type=float, default=0.12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seed-ensemble-model", default=None, choices=[None, "spline", "gp", "neural_ode"])
    p.add_argument("--bootstrap-model", default=None, choices=[None, "spline", "gp", "neural_ode"])
    p.add_argument("--gap-sweep", action="store_true")
    p.add_argument("--gap-replicates", type=int, default=5)
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sim_cfg = SimulationConfig(
        n_genes=args.n_genes,
        n_samples=args.n_samples,
        trajectory_family=args.family,
        sampling_design=args.design,
        gap_width=args.gap_width,
        noise_sd=args.noise_sd,
        seed=args.seed,
    )
    bench_cfg = BenchmarkConfig()
    if args.quick:
        bench_cfg.n_seed_models = 3
        bench_cfg.n_bootstrap_models = 4
        bench_cfg.neural_ode_epochs = 120
        bench_cfg.gp_optimizer_restarts = 0

    dataset = simulate_dataset(sim_cfg, bench_cfg.dense_grid_size)
    dataset.metadata["seed"] = args.seed
    save_dataset(dataset, args.output, sim_cfg)
    run_core_benchmark(dataset, args.models, bench_cfg, args.output)

    if args.seed_ensemble_model:
        run_seed_ensemble(dataset, args.seed_ensemble_model, bench_cfg, args.output)
    if args.bootstrap_model:
        run_bootstrap(dataset, args.bootstrap_model, bench_cfg, args.output)
    if args.gap_sweep:
        run_gap_sweep(
            sim_cfg, bench_cfg, args.models,
            gap_widths=[0.03, 0.06, 0.10, 0.15, 0.22, 0.30],
            replicates=args.gap_replicates,
            output_dir=args.output,
        )
    print(f"Results written to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
