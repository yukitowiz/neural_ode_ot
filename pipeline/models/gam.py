from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from scipy.interpolate import UnivariateSpline


def _fit_single_feature_spline(
    y: np.ndarray,
    t: np.ndarray,
    t_grid: np.ndarray,
    t_eval: Optional[np.ndarray] = None,
    spline_degree: int = 3,
    spline_df: int = 5,
    smoothing_alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Fits a 1D B-spline for a single feature (gene or latent dimension) over time.
    Provides automated fallback: degree 3 -> 2 -> 1 -> linear regression -> constant.

    Returns:
        pred_grid: [T_grid]
        pred_eval: [N_eval] (predictions at t_eval or t)
        residual_std: float
    """
    if t_eval is None:
        t_eval = t

    sort_idx = np.argsort(t)
    t_sorted = t[sort_idx]
    y_sorted = y[sort_idx]

    y_var = float(np.var(y))
    if y_var < 1e-8 or len(t) < 4:
        mean_val = float(np.mean(y))
        return (
            np.full_like(t_grid, mean_val, dtype=np.float32),
            np.full_like(t_eval, mean_val, dtype=np.float32),
            0.0,
        )

    # Spline fitting with degree fallback
    target_k = min(max(1, spline_degree), 3)
    s = smoothing_alpha * len(t) * y_var
    spline = None
    for deg in range(target_k, 0, -1):
        try:
            spline = UnivariateSpline(t_sorted, y_sorted, k=deg, s=s)
            break
        except (ValueError, np.linalg.LinAlgError):
            continue

    if spline is not None:
        try:
            pred_grid = np.asarray(spline(t_grid), dtype=np.float32)
            pred_eval = np.asarray(spline(t_eval), dtype=np.float32)
            residuals = y - np.asarray(spline(t), dtype=np.float32)
            res_std = float(np.std(residuals))
            return pred_grid, pred_eval, res_std
        except (ValueError, np.linalg.LinAlgError):
            # If spline evaluation fails on grid/eval points, fall back to linear fit
            spline = None

    # Fallback to linear regression
    try:
        poly_coeffs = np.polyfit(t, y, deg=1)
        pred_grid = np.asarray(np.polyval(poly_coeffs, t_grid), dtype=np.float32)
        pred_eval = np.asarray(np.polyval(poly_coeffs, t_eval), dtype=np.float32)
        residuals = y - np.asarray(np.polyval(poly_coeffs, t), dtype=np.float32)
        res_std = float(np.std(residuals))
        return pred_grid, pred_eval, res_std
    except (ValueError, np.linalg.LinAlgError):
        mean_val = float(np.mean(y))
        return (
            np.full_like(t_grid, mean_val, dtype=np.float32),
            np.full_like(t_eval, mean_val, dtype=np.float32),
            float(np.std(y)),
        )


class GAMModel(nn.Module):
    """
    Generalized Additive Model (B-Splines) wrapper compatible with PyTorch workflows.
    Supports:
    - fit_space="gene": parallel B-splines directly on expression space [cells, genes]
    - fit_space="latent": parallel B-splines on latent space [cells, latent_dim]
    """

    def __init__(
        self,
        fit_space: str = "gene",
        spline_degree: int = 3,
        spline_df: int = 5,
        smoothing_alpha: float = 0.05,
        n_jobs: int = -1,
    ):
        super().__init__()
        self.fit_space = fit_space.lower()
        self.spline_degree = spline_degree
        self.spline_df = spline_df
        self.smoothing_alpha = smoothing_alpha
        self.n_jobs = n_jobs
        self.fitted = False

        # Dummy parameter to satisfy nn.Module requirements for state_dict serialization
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def fit_and_predict(
        self,
        x_train: torch.Tensor | np.ndarray,
        t_train: torch.Tensor | np.ndarray,
        t_continuous: torch.Tensor | np.ndarray,
        ae_model: Optional[nn.Module] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[torch.Tensor]]:
        """
        Fits splines and computes trajectories.

        Returns:
            mean_pred_x: np.ndarray [T_steps, genes]
            std_pred_x: np.ndarray [T_steps, genes]
            pred_x_at_train: np.ndarray [cells, genes]
            pred_z_samples: Optional[torch.Tensor] [1, T_steps, 1, latent_dim]
        """
        # Convert tensors to numpy
        if isinstance(x_train, torch.Tensor):
            x_np = x_train.detach().cpu().numpy()
        else:
            x_np = np.asarray(x_train)

        if isinstance(t_train, torch.Tensor):
            t_np = t_train.detach().cpu().numpy()
        else:
            t_np = np.asarray(t_train)

        if isinstance(t_continuous, torch.Tensor):
            t_grid_np = t_continuous.detach().cpu().numpy()
        else:
            t_grid_np = np.asarray(t_continuous)

        n_samples, n_features = x_np.shape

        if self.fit_space == "latent" and ae_model is not None:
            # Latent space spline fitting
            with torch.no_grad():
                x_tensor = torch.tensor(x_np, dtype=torch.float32).to(device)
                t_tensor_dev = torch.as_tensor(t_np, dtype=torch.float32, device=device).unsqueeze(-1)
                try:
                    z_encoded = ae_model.encode(x_tensor, t_tensor_dev)
                except TypeError:
                    z_encoded = ae_model.encode(x_tensor)
                if isinstance(z_encoded, tuple):
                    z_encoded = z_encoded[0]
                z_train = z_encoded.cpu().numpy()

            n_latent = z_train.shape[1]
            results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
                delayed(_fit_single_feature_spline)(
                    z_train[:, j],
                    t_np,
                    t_grid_np,
                    t_np,
                    self.spline_degree,
                    self.spline_df,
                    self.smoothing_alpha,
                )
                for j in range(n_latent)
            )

            pred_grid_z = np.column_stack([r[0] for r in results])  # [T, latent_dim]
            pred_eval_z = np.column_stack([r[1] for r in results])  # [cells, latent_dim]
            std_z = np.array([r[2] for r in results])  # [latent_dim]

            # Decode latent trajectories to expression space
            with torch.no_grad():
                z_grid_tensor = torch.tensor(pred_grid_z, dtype=torch.float32).to(device)
                mean_pred_x = ae_model.decode(z_grid_tensor).cpu().numpy()

                z_eval_tensor = torch.tensor(pred_eval_z, dtype=torch.float32).to(device)
                pred_x_at_train = ae_model.decode(z_eval_tensor).cpu().numpy()

            # Residual standard deviation in expression space
            residuals_x = x_np - pred_x_at_train
            std_pred_x = np.tile(np.std(residuals_x, axis=0, keepdims=True), (len(t_grid_np), 1))

            pred_z_tensor = torch.tensor(pred_grid_z, dtype=torch.float32).unsqueeze(0).unsqueeze(2)
            self.fitted = True
            return mean_pred_x, std_pred_x, pred_x_at_train, pred_z_tensor

        else:
            # Gene space spline fitting (Pure or with AE encoding)
            results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
                delayed(_fit_single_feature_spline)(
                    x_np[:, j],
                    t_np,
                    t_grid_np,
                    t_np,
                    self.spline_degree,
                    self.spline_df,
                    self.smoothing_alpha,
                )
                for j in range(n_features)
            )

            mean_pred_x = np.column_stack([r[0] for r in results])  # [T, genes]
            pred_x_at_train = np.column_stack([r[1] for r in results])  # [cells, genes]
            res_stds = np.array([r[2] for r in results], dtype=np.float32)  # [genes]
            std_pred_x = np.tile(res_stds[np.newaxis, :], (len(t_grid_np), 1))

            pred_z_samples = None
            if ae_model is not None and getattr(ae_model, "encode", None) is not None:
                try:
                    with torch.no_grad():
                        x_grid_tensor = torch.tensor(mean_pred_x, dtype=torch.float32).to(device)
                        t_grid_tensor = torch.as_tensor(t_grid_np, dtype=torch.float32, device=device).unsqueeze(-1)
                        try:
                            mean_pred_z = ae_model.encode(x_grid_tensor, t_grid_tensor)
                        except TypeError:
                            mean_pred_z = ae_model.encode(x_grid_tensor)
                        if isinstance(mean_pred_z, tuple):
                            mean_pred_z = mean_pred_z[0]
                        mean_pred_z = mean_pred_z.cpu()
                        # Shape: [n_samples=1, T, n_cells=1, latent_dim]
                        pred_z_samples = mean_pred_z.unsqueeze(0).unsqueeze(2)
                except Exception as e:
                    warnings.warn(f"Failed to encode GAM trajectory into latent space: {e}")

            self.fitted = True
            return mean_pred_x, std_pred_x, pred_x_at_train, pred_z_samples
