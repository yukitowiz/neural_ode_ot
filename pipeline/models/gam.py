from __future__ import annotations

import inspect
import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import BSpline

from pipeline.utils.status import (
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NORMAL,
    report_status,
)

logger = logging.getLogger(__name__)


def build_b_spline_basis(
    t: np.ndarray,
    t_knots: np.ndarray,
    degree: int = 3,
    derivative: int = 0,
) -> np.ndarray:
    """Build B-spline basis matrix of shape [len(t), n_basis]."""
    t_arr = np.asarray(t, dtype=np.float64).flatten()
    n_basis = len(t_knots) - degree - 1
    B = np.zeros((len(t_arr), n_basis), dtype=np.float32)

    for i in range(n_basis):
        c = np.zeros(n_basis, dtype=np.float64)
        c[i] = 1.0
        spl = BSpline(t_knots, c, degree)
        if derivative > 0:
            spl = spl.derivative(derivative)
        vals = spl(t_arr)
        if not np.all(np.isfinite(vals)):
            report_status(
                "gam.build_b_spline_basis",
                STATUS_DEGRADED,
                f"B-spline basis evaluation produced non-finite values for basis {i}; replacing with 0.0.",
                fallback_used=True,
                fallback_reason="nonfinite_bspline_basis",
                logger_obj=logger,
            )
        vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
        B[:, i] = vals.astype(np.float32)

    return B


def create_knot_sequence(
    t: np.ndarray,
    degree: int = 3,
    n_knots: int = 5,
    strategy: str = "quantile",
) -> np.ndarray:
    """Create clamped knot sequence using quantiles or uniform spacing of t."""
    t_min, t_max = float(np.min(t)), float(np.max(t))
    if t_max <= t_min:
        t_max = t_min + 1.0

    if strategy.lower() == "uniform":
        interior_knots = np.linspace(t_min, t_max, n_knots + 2)[1:-1]
    else:
        q_points = np.linspace(0.0, 1.0, n_knots + 2)[1:-1]
        interior_knots = np.quantile(t, q_points)

    t_knots = np.concatenate([
        np.full(degree, t_min),
        [t_min],
        interior_knots,
        [t_max],
        np.full(degree, t_max),
    ])
    return t_knots


def predict_b_spline_ridge(
    t_eval: np.ndarray,
    W: np.ndarray,
    t_knots: np.ndarray,
    degree: int = 3,
) -> np.ndarray:
    """Predict from fitted B-spline ridge regression weights W and knots."""
    t_arr = np.asarray(t_eval, dtype=np.float64).flatten()
    k = min(max(1, degree), 3)
    if len(t_knots) >= 2 * (k + 1):
        low = float(t_knots[k])
        high = float(t_knots[-k - 1])
        t_arr = np.clip(t_arr, low, high)
    B_eval = build_b_spline_basis(t_arr, t_knots, degree=k)
    pred_eval = B_eval @ W
    if np.isnan(pred_eval).any():
        report_status(
            "gam.predict_b_spline_ridge",
            STATUS_DEGRADED,
            "B-spline ridge prediction contained NaNs; replacing NaNs with 0.0.",
            fallback_used=True,
            fallback_reason="nan_prediction",
            logger_obj=logger,
        )
    pred_eval = np.nan_to_num(pred_eval, nan=0.0)
    return pred_eval.astype(np.float32)


def fit_b_spline_ridge(
    X: np.ndarray,
    t: np.ndarray,
    t_grid: np.ndarray,
    t_eval: Optional[np.ndarray] = None,
    spline_degree: int = 3,
    n_knots: int = 5,
    alpha: float = 1.0,
    knot_strategy: str = "quantile",
    penalty_type: str = "ridge",
    return_params: bool = False,
) -> Tuple[np.ndarray, ...]:
    """Robust, tie-safe, vectorized B-spline regression for all features simultaneously.
    Supports ridge (L2 on weights) and P-spline (2nd-order difference) penalties.
    """
    if t_eval is None:
        t_eval = t

    X_mat = np.asarray(X, dtype=np.float32)
    t_arr = np.asarray(t, dtype=np.float32).flatten()
    t_grid_arr = np.asarray(t_grid, dtype=np.float32).flatten()
    t_eval_arr = np.asarray(t_eval, dtype=np.float32).flatten()

    N_samples, N_features = X_mat.shape
    k = min(max(1, spline_degree), 3)

    t_knots = create_knot_sequence(t_arr, degree=k, n_knots=n_knots, strategy=knot_strategy)
    n_basis = len(t_knots) - k - 1

    B_train = build_b_spline_basis(t_arr, t_knots, degree=k)
    B_grid = build_b_spline_basis(t_grid_arr, t_knots, degree=k)
    B_eval = build_b_spline_basis(t_eval_arr, t_knots, degree=k)

    BtB = B_train.T @ B_train

    if penalty_type.lower() == "pspline" and n_basis > 2:
        I_n = np.eye(n_basis, dtype=np.float32)
        D2 = np.diff(I_n, n=2, axis=0)
        P = D2.T @ D2
        reg_mat = BtB + alpha * P + 1e-4 * np.eye(n_basis, dtype=np.float32)
    else:
        reg_mat = BtB + alpha * np.eye(n_basis, dtype=np.float32)

    BtX = B_train.T @ X_mat

    try:
        W = np.linalg.solve(reg_mat, BtX)
    except np.linalg.LinAlgError as err:
        report_status(
            "gam.fit_b_spline_ridge",
            STATUS_DEGRADED,
            f"Linear solve failed ({err}); falling back to pseudoinverse (np.linalg.pinv).",
            fallback_used=True,
            fallback_reason="lin_alg_pinv_fallback",
            logger_obj=logger,
        )
        W = np.linalg.pinv(reg_mat) @ BtX

    pred_grid = B_grid @ W
    pred_eval = B_eval @ W

    residuals = X_mat - pred_eval
    res_std = np.std(residuals, axis=0, keepdims=True)
    if np.isnan(res_std).any():
        report_status(
            "gam.fit_b_spline_ridge",
            STATUS_DEGRADED,
            "Residual std contained NaNs; replacing NaNs with 0.0.",
            fallback_used=True,
            fallback_reason="nan_residual_std",
            logger_obj=logger,
        )
    res_std = np.nan_to_num(res_std, nan=0.0)
    std_pred = np.tile(res_std, (len(t_grid_arr), 1))

    if np.isnan(pred_grid).any() or np.isnan(pred_eval).any():
        report_status(
            "gam.fit_b_spline_ridge",
            STATUS_DEGRADED,
            "B-spline predictions contained NaNs; replacing NaNs with feature column means.",
            fallback_used=True,
            fallback_reason="nan_prediction_col_mean_fallback",
            logger_obj=logger,
        )
        col_means = np.nanmean(X_mat, axis=0, keepdims=True)
        pred_grid = np.where(np.isnan(pred_grid), np.tile(col_means, (len(t_grid_arr), 1)), pred_grid)
        pred_eval = np.where(np.isnan(pred_eval), np.tile(col_means, (len(t_eval_arr), 1)), pred_eval)

    if return_params:
        return (
            pred_grid.astype(np.float32),
            pred_eval.astype(np.float32),
            std_pred.astype(np.float32),
            W.astype(np.float32),
            t_knots,
            res_std.astype(np.float32),
        )

    return (
        pred_grid.astype(np.float32),
        pred_eval.astype(np.float32),
        std_pred.astype(np.float32),
        W.astype(np.float32),
        t_knots,
    )


class GAMModel(nn.Module):
    """Generalized Additive Model (B-Splines) wrapper with full matrix vectorization,
    tie-safety, and single-gene evaluation API.
    """

    def __init__(
        self,
        fit_space: str = "gene",
        spline_degree: int = 3,
        spline_df: int = 5,
        smoothing_alpha: float = 0.05,
        n_jobs: int = -1,
        knot_strategy: str = "quantile",
        penalty_type: str = "ridge",
    ):
        super().__init__()
        self.fit_space = fit_space.lower()
        self.spline_degree = spline_degree
        self.spline_df = spline_df
        self.smoothing_alpha = smoothing_alpha
        self.n_jobs = n_jobs
        self.knot_strategy = knot_strategy.lower()
        self.penalty_type = penalty_type.lower()
        self.fitted = False

        self.W: Optional[np.ndarray] = None
        self.t_knots: Optional[np.ndarray] = None
        self.resid_std: Optional[np.ndarray] = None
        self.gene_names: Optional[List[str]] = None
        self.gene_to_idx: Optional[Dict[str, int]] = None
        self.ae_model: Optional[nn.Module] = None
        self.device: str = "cpu"

        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    @staticmethod
    def _encode_ae(ae_model: nn.Module, x_tensor: torch.Tensor, t_tensor: torch.Tensor) -> torch.Tensor:
        sig = inspect.signature(ae_model.encode)
        positional_params = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if has_varargs or len(positional_params) >= 2:
            z_encoded = ae_model.encode(x_tensor, t_tensor)
        else:
            z_encoded = ae_model.encode(x_tensor)
        if isinstance(z_encoded, tuple):
            z_encoded = z_encoded[0]
        return z_encoded

    def get_extra_state(self) -> Dict[str, Any]:
        """Persists fitted spline matrices inside PyTorch state_dict."""
        return {
            "fitted": self.fitted,
            "W": self.W,
            "t_knots": self.t_knots,
            "resid_std": self.resid_std,
            "gene_names": self.gene_names,
            "fit_space": self.fit_space,
            "spline_degree": self.spline_degree,
        }

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        """Restores fitted spline matrices from PyTorch state_dict."""
        if isinstance(state, dict):
            self.fitted = state.get("fitted", False)
            self.W = state.get("W", None)
            self.t_knots = state.get("t_knots", None)
            self.resid_std = state.get("resid_std", None)
            self.gene_names = state.get("gene_names", None)
            if "fit_space" in state and state["fit_space"] is not None:
                self.fit_space = state["fit_space"]
            if "spline_degree" in state and state["spline_degree"] is not None:
                self.spline_degree = state["spline_degree"]
            if self.gene_names is not None:
                self.gene_to_idx = {g: i for i, g in enumerate(self.gene_names)}

    def fit_and_predict(
        self,
        x_train: torch.Tensor | np.ndarray,
        t_train: torch.Tensor | np.ndarray,
        t_continuous: torch.Tensor | np.ndarray,
        ae_model: Optional[nn.Module] = None,
        device: Union[str, torch.device] = "cpu",
        gene_names: Optional[List[str]] = None,
        donor_ids: Any = None,
        refit: bool = True,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[torch.Tensor]]:
        """Fits splines across all features in vectorized matrix form, or predicts zero-shot if refit=False."""
        self.ae_model = ae_model
        self.device = str(device)
        if refit and gene_names is not None:
            self.gene_names = list(gene_names)
            self.gene_to_idx = {g: i for i, g in enumerate(self.gene_names)}

        x_np = x_train.detach().cpu().numpy() if isinstance(x_train, torch.Tensor) else np.asarray(x_train)
        t_np = t_train.detach().cpu().numpy() if isinstance(t_train, torch.Tensor) else np.asarray(t_train).flatten()
        t_grid_np = t_continuous.detach().cpu().numpy() if isinstance(t_continuous, torch.Tensor) else np.asarray(t_continuous).flatten()

        if not refit and self.fitted and self.W is not None and self.t_knots is not None:
            if self.fit_space == "latent" and ae_model is not None:
                pred_grid_z = predict_b_spline_ridge(t_grid_np, self.W, self.t_knots, degree=self.spline_degree)
                pred_eval_z = predict_b_spline_ridge(t_np, self.W, self.t_knots, degree=self.spline_degree)

                with torch.no_grad():
                    z_grid_tensor = torch.tensor(pred_grid_z, dtype=torch.float32).to(device)
                    mean_pred_x = ae_model.decode(z_grid_tensor).cpu().numpy()

                    z_eval_tensor = torch.tensor(pred_eval_z, dtype=torch.float32).to(device)
                    pred_x_at_train = ae_model.decode(z_eval_tensor).cpu().numpy()

                had_fallback = False
                if x_np is not None and x_np.shape == pred_x_at_train.shape:
                    residuals_x = x_np - pred_x_at_train
                    res_std = np.nan_to_num(np.std(residuals_x, axis=0, keepdims=True), nan=0.0)
                elif self.resid_std is not None:
                    res_std = self.resid_std
                else:
                    had_fallback = True
                    report_status(
                        "gam.fit_and_predict",
                        STATUS_DEGRADED,
                        "Zero-shot latent GAM missing resid_std and matching x_train; using zero std fallback.",
                        fallback_used=True,
                        fallback_reason="missing_resid_std_zero_fallback",
                        logger_obj=logger,
                    )
                    res_std = np.zeros((1, mean_pred_x.shape[1]), dtype=np.float32)
                std_pred_x = np.tile(res_std, (len(t_grid_np), 1))
                pred_z_tensor = torch.tensor(pred_grid_z, dtype=torch.float32).unsqueeze(0).unsqueeze(2)
                if not had_fallback:
                    report_status(
                        "gam.fit_and_predict",
                        STATUS_NORMAL,
                        f"Zero-shot latent GAM prediction completed across {len(t_grid_np)} grid points.",
                        logger_obj=logger,
                    )
                return (
                    mean_pred_x.astype(np.float32),
                    std_pred_x.astype(np.float32),
                    pred_x_at_train.astype(np.float32),
                    pred_z_tensor,
                )
            else:
                mean_pred_x = predict_b_spline_ridge(t_grid_np, self.W, self.t_knots, degree=self.spline_degree)
                pred_x_at_train = predict_b_spline_ridge(t_np, self.W, self.t_knots, degree=self.spline_degree)

                idx_map: Optional[List[int]] = None
                if gene_names is not None and self.gene_names is not None and list(gene_names) != self.gene_names:
                    missing_genes = [g for g in gene_names if self.gene_to_idx is None or g not in self.gene_to_idx]
                    if missing_genes:
                        report_status(
                            "gam.fit_and_predict",
                            STATUS_FAILED,
                            f"Zero-shot GAM prediction requested {len(missing_genes)} unknown gene(s): {missing_genes[:10]}",
                            fallback_used=False,
                            fallback_reason="missing_gene_names_zeroshot",
                            logger_obj=logger,
                        )
                        raise KeyError(
                            f"Requested gene_names contain gene(s) absent from fitted GAM model: {missing_genes[:10]}"
                        )
                    idx_map = [self.gene_to_idx[g] for g in gene_names]
                    mean_pred_x = mean_pred_x[:, idx_map]
                    pred_x_at_train = pred_x_at_train[:, idx_map]

                had_fallback = False
                if x_np is not None and x_np.shape == pred_x_at_train.shape:
                    residuals_x = x_np - pred_x_at_train
                    res_std = np.nan_to_num(np.std(residuals_x, axis=0, keepdims=True), nan=0.0)
                elif self.resid_std is not None:
                    res_std = self.resid_std
                    if idx_map is not None:
                        res_std = res_std[:, idx_map]
                else:
                    had_fallback = True
                    report_status(
                        "gam.fit_and_predict",
                        STATUS_DEGRADED,
                        "Zero-shot GAM missing resid_std and matching x_train; using zero std fallback.",
                        fallback_used=True,
                        fallback_reason="missing_resid_std_zero_fallback",
                        logger_obj=logger,
                    )
                    res_std = np.zeros((1, mean_pred_x.shape[1]), dtype=np.float32)
                std_pred_x = np.tile(res_std, (len(t_grid_np), 1))

                pred_z_samples = None
                if ae_model is not None and getattr(ae_model, "encode", None) is not None:
                    try:
                        with torch.no_grad():
                            x_grid_tensor = torch.tensor(mean_pred_x, dtype=torch.float32).to(device)
                            t_grid_tensor = torch.as_tensor(t_grid_np, dtype=torch.float32, device=device).unsqueeze(-1)
                            mean_pred_z = self._encode_ae(ae_model, x_grid_tensor, t_grid_tensor).cpu()
                            pred_z_samples = mean_pred_z.unsqueeze(0).unsqueeze(2)
                    except Exception as e:
                        had_fallback = True
                        report_status(
                            "gam.encode_latent",
                            STATUS_DEGRADED,
                            f"Failed to encode GAM trajectory into latent space: {e}",
                            fallback_used=True,
                            fallback_reason="ae_latent_encode_failed",
                            logger_obj=logger,
                        )

                if not had_fallback:
                    report_status(
                        "gam.fit_and_predict",
                        STATUS_NORMAL,
                        f"Zero-shot GAM prediction completed across {mean_pred_x.shape[1]} genes.",
                        logger_obj=logger,
                    )
                return (
                    mean_pred_x.astype(np.float32),
                    std_pred_x.astype(np.float32),
                    pred_x_at_train.astype(np.float32),
                    pred_z_samples,
                )

        if gene_names is not None:
            self.gene_names = list(gene_names)
            self.gene_to_idx = {g: i for i, g in enumerate(self.gene_names)}

        n_knots = max(3, self.spline_df)
        alpha = max(0.01, self.smoothing_alpha * 20.0)

        if self.fit_space == "latent" and ae_model is not None:
            with torch.no_grad():
                x_tensor = torch.tensor(x_np, dtype=torch.float32).to(device)
                t_tensor_dev = torch.as_tensor(t_np, dtype=torch.float32, device=device).unsqueeze(-1)
                z_train = self._encode_ae(ae_model, x_tensor, t_tensor_dev).cpu().numpy()

            pred_grid_z, pred_eval_z, _, self.W, self.t_knots, _ = fit_b_spline_ridge(
                X=z_train,
                t=t_np,
                t_grid=t_grid_np,
                t_eval=t_np,
                spline_degree=self.spline_degree,
                n_knots=n_knots,
                alpha=alpha,
                knot_strategy=self.knot_strategy,
                penalty_type=self.penalty_type,
                return_params=True,
            )

            with torch.no_grad():
                z_grid_tensor = torch.tensor(pred_grid_z, dtype=torch.float32).to(device)
                mean_pred_x = ae_model.decode(z_grid_tensor).cpu().numpy()

                z_eval_tensor = torch.tensor(pred_eval_z, dtype=torch.float32).to(device)
                pred_x_at_train = ae_model.decode(z_eval_tensor).cpu().numpy()

            residuals_x = x_np - pred_x_at_train
            res_std = np.std(residuals_x, axis=0, keepdims=True)
            if np.isnan(res_std).any():
                report_status(
                    "gam.fit_and_predict",
                    STATUS_DEGRADED,
                    "Latent GAM residual std contained NaNs; replacing NaNs with 0.0.",
                    fallback_used=True,
                    fallback_reason="nan_residual_std",
                    logger_obj=logger,
                )
            res_std = np.nan_to_num(res_std, nan=0.0)
            self.resid_std = res_std.astype(np.float32)
            std_pred_x = np.tile(res_std, (len(t_grid_np), 1))

            pred_z_tensor = torch.tensor(pred_grid_z, dtype=torch.float32).unsqueeze(0).unsqueeze(2)
            self.fitted = True
            report_status(
                "gam.fit_and_predict",
                STATUS_NORMAL,
                f"Fitted latent GAM model (n_knots={n_knots}, alpha={alpha:.3f}).",
                logger_obj=logger,
            )
            return (
                mean_pred_x.astype(np.float32),
                std_pred_x.astype(np.float32),
                pred_x_at_train.astype(np.float32),
                pred_z_tensor,
            )

        else:
            mean_pred_x, pred_x_at_train, std_pred_x, self.W, self.t_knots, self.resid_std = fit_b_spline_ridge(
                X=x_np,
                t=t_np,
                t_grid=t_grid_np,
                t_eval=t_np,
                spline_degree=self.spline_degree,
                n_knots=n_knots,
                alpha=alpha,
                knot_strategy=self.knot_strategy,
                penalty_type=self.penalty_type,
                return_params=True,
            )

            pred_z_samples = None
            had_encode_fallback = False
            if ae_model is not None and getattr(ae_model, "encode", None) is not None:
                try:
                    with torch.no_grad():
                        x_grid_tensor = torch.tensor(mean_pred_x, dtype=torch.float32).to(device)
                        t_grid_tensor = torch.as_tensor(t_grid_np, dtype=torch.float32, device=device).unsqueeze(-1)
                        mean_pred_z = self._encode_ae(ae_model, x_grid_tensor, t_grid_tensor).cpu()
                        pred_z_samples = mean_pred_z.unsqueeze(0).unsqueeze(2)
                except Exception as e:
                    had_encode_fallback = True
                    report_status(
                        "gam.encode_latent",
                        STATUS_DEGRADED,
                        f"Failed to encode GAM trajectory into latent space: {e}",
                        fallback_used=True,
                        fallback_reason="ae_latent_encode_failed",
                        logger_obj=logger,
                    )

            self.fitted = True
            if not had_encode_fallback:
                report_status(
                    "gam.fit_and_predict",
                    STATUS_NORMAL,
                    f"Fitted gene-space GAM model across {mean_pred_x.shape[1]} genes (n_knots={n_knots}, alpha={alpha:.3f}).",
                    logger_obj=logger,
                )
            return (
                mean_pred_x.astype(np.float32),
                std_pred_x.astype(np.float32),
                pred_x_at_train.astype(np.float32),
                pred_z_samples,
            )

    def _resolve_gene_idx(self, gene: Union[str, int]) -> int:
        if isinstance(gene, int):
            return gene
        if self.gene_to_idx is not None and gene in self.gene_to_idx:
            return self.gene_to_idx[gene]
        raise ValueError(f"Gene '{gene}' not found in model index.")

    def predict_gene(
        self,
        gene: Union[str, int],
        t_query: np.ndarray,
    ) -> np.ndarray:
        if not self.fitted or self.W is None or self.t_knots is None:
            raise RuntimeError("GAM model has not been fitted yet. Call fit_and_predict first.")

        t_query_arr = np.asarray(t_query, dtype=np.float32).flatten()
        k = min(max(1, self.spline_degree), 3)

        if self.fit_space == "latent" and self.ae_model is not None:
            B_query = build_b_spline_basis(t_query_arr, self.t_knots, degree=k)
            z_query = B_query @ self.W
            idx = self._resolve_gene_idx(gene)
            with torch.no_grad():
                z_tensor = torch.tensor(z_query, dtype=torch.float32).to(self.device)
                x_query = self.ae_model.decode(z_tensor).cpu().numpy()
            return x_query[:, idx].astype(np.float32)
        else:
            idx = self._resolve_gene_idx(gene)
            w_gene = self.W[:, idx]
            B_query = build_b_spline_basis(t_query_arr, self.t_knots, degree=k)
            return (B_query @ w_gene).astype(np.float32)

    def predict_genes(
        self,
        genes: List[Union[str, int]],
        t_query: np.ndarray,
    ) -> np.ndarray:
        if not self.fitted or self.W is None or self.t_knots is None:
            raise RuntimeError("GAM model has not been fitted yet. Call fit_and_predict first.")

        t_query_arr = np.asarray(t_query, dtype=np.float32).flatten()
        k = min(max(1, self.spline_degree), 3)
        indices = [self._resolve_gene_idx(g) for g in genes]

        if self.fit_space == "latent" and self.ae_model is not None:
            B_query = build_b_spline_basis(t_query_arr, self.t_knots, degree=k)
            z_query = B_query @ self.W
            with torch.no_grad():
                z_tensor = torch.tensor(z_query, dtype=torch.float32).to(self.device)
                x_query = self.ae_model.decode(z_tensor).cpu().numpy()
            return x_query[:, indices].astype(np.float32)
        else:
            w_subset = self.W[:, indices]
            B_query = build_b_spline_basis(t_query_arr, self.t_knots, degree=k)
            return (B_query @ w_subset).astype(np.float32)

    def predict_derivatives(
        self,
        gene: Union[str, int],
        t_query: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self.fitted or self.W is None or self.t_knots is None:
            raise RuntimeError("GAM model has not been fitted yet. Call fit_and_predict first.")

        t_query_arr = np.asarray(t_query, dtype=np.float32).flatten()
        k = min(max(1, self.spline_degree), 3)
        idx = self._resolve_gene_idx(gene)

        if self.fit_space == "latent":
            y = self.predict_gene(gene, t_query_arr)
            v = np.gradient(y, t_query_arr)
            a = np.gradient(v, t_query_arr)
            return v.astype(np.float32), a.astype(np.float32)
        else:
            w_gene = self.W[:, idx]
            B_v = build_b_spline_basis(t_query_arr, self.t_knots, degree=k, derivative=1)
            B_a = build_b_spline_basis(t_query_arr, self.t_knots, degree=k, derivative=2)
            v = B_v @ w_gene
            a = B_a @ w_gene
            return v.astype(np.float32), a.astype(np.float32)
