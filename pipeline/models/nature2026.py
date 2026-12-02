from __future__ import annotations

import inspect
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pipeline.utils.status import (
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NORMAL,
    report_status,
)

logger = logging.getLogger(__name__)


def build_polynomial_basis(
    u: np.ndarray,
    degree: int = 2,
    orthogonal: bool = True,
    qr_R: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Builds raw or orthogonal polynomial design matrix of shape [len(u), degree + 1].

    Parameters
    ----------
    u : np.ndarray
        Input coordinate vector (e.g., log2(age + 1) or age).
    degree : int
        Polynomial degree (default: 2, following Yang et al. Nature 2026).
    orthogonal : bool
        Whether to orthogonalize the polynomial columns via QR decomposition.
    qr_R : Optional[np.ndarray]
        If provided, projects new points u using existing training QR R-factor.

    Returns
    -------
    Phi : np.ndarray
        Design matrix of shape [N, degree + 1].
    R : Optional[np.ndarray]
        QR upper-triangular factor if training orthogonal basis.
    """
    u_arr = np.asarray(u, dtype=np.float64).flatten()
    cols = [np.ones_like(u_arr)]
    for d in range(1, degree + 1):
        cols.append(u_arr ** d)
    Phi_raw = np.column_stack(cols)

    if not orthogonal:
        return Phi_raw.astype(np.float32), None

    if qr_R is None:
        # Training time: compute QR decomposition
        Q, R = np.linalg.qr(Phi_raw)
        return Q.astype(np.float32), R.astype(np.float32)
    else:
        # Prediction time: project onto the orthogonal basis defined by qr_R
        # Phi_eval_orth = Phi_eval_raw @ inv(R)
        Phi_orth = np.linalg.solve(qr_R.T, Phi_raw.T).T
        return Phi_orth.astype(np.float32), qr_R


def fit_vectorized_log_poly(
    X: np.ndarray,
    t: np.ndarray,
    t_grid: np.ndarray,
    t_eval: Optional[np.ndarray] = None,
    degree: int = 2,
    log_transform: bool = True,
    smoothing_alpha: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast, tie-safe, vectorized 2nd-degree log-polynomial regression across all features.

    Parameters
    ----------
    X : np.ndarray, shape [N, G]
        Expression matrix (samples x genes or latent dimensions).
    t : np.ndarray, shape [N]
        Sample ages.
    t_grid : np.ndarray, shape [T]
        Continuous time grid for trajectory interpolation.
    t_eval : Optional[np.ndarray]
        Evaluation points (defaults to t).
    degree : int
        Polynomial degree (default: 2).
    log_transform : bool
        Whether to log2-transform age as log2(age + 1), following Yang et al. (2026).
    smoothing_alpha : float
        Ridge L2 penalty parameter for condition number stabilization.

    Returns
    -------
    pred_grid : np.ndarray, shape [T, G]
    pred_eval : np.ndarray, shape [N, G]
    std_pred : np.ndarray, shape [T, G]
    W : np.ndarray, shape [degree + 1, G]
    R : np.ndarray
    """
    if t_eval is None:
        t_eval = t

    X_mat = np.asarray(X, dtype=np.float32)
    t_arr = np.asarray(t, dtype=np.float32).flatten()
    t_grid_arr = np.asarray(t_grid, dtype=np.float32).flatten()
    t_eval_arr = np.asarray(t_eval, dtype=np.float32).flatten()

    if log_transform:
        u_train = np.log2(np.maximum(t_arr + 1.0, 1e-3))
        u_grid = np.log2(np.maximum(t_grid_arr + 1.0, 1e-3))
        u_eval = np.log2(np.maximum(t_eval_arr + 1.0, 1e-3))
    else:
        u_train = t_arr.copy()
        u_grid = t_grid_arr.copy()
        u_eval = t_eval_arr.copy()

    # Construct orthogonal polynomial basis
    Phi_train, R = build_polynomial_basis(u_train, degree=degree, orthogonal=True)
    Phi_grid, _ = build_polynomial_basis(u_grid, degree=degree, orthogonal=True, qr_R=R)
    Phi_eval, _ = build_polynomial_basis(u_eval, degree=degree, orthogonal=True, qr_R=R)

    # Solve Ridge: (Phi^T Phi + alpha * I) W = Phi^T X
    PtP = Phi_train.T @ Phi_train
    reg_mat = PtP + smoothing_alpha * np.eye(PtP.shape[0], dtype=np.float32)
    PtX = Phi_train.T @ X_mat

    try:
        W = np.linalg.solve(reg_mat, PtX)
    except np.linalg.LinAlgError as err:
        report_status(
            "nature2026.fit_vectorized_log_poly",
            STATUS_DEGRADED,
            f"Linear solve failed ({err}); falling back to pseudoinverse (np.linalg.pinv).",
            fallback_used=True,
            fallback_reason="lin_alg_pinv_fallback",
            logger_obj=logger,
        )
        W = np.linalg.pinv(reg_mat) @ PtX

    pred_grid = Phi_grid @ W
    pred_eval = Phi_eval @ W

    residuals = X_mat - pred_eval
    res_std = np.std(residuals, axis=0, keepdims=True)
    if np.isnan(res_std).any():
        report_status(
            "nature2026.fit_vectorized_log_poly",
            STATUS_DEGRADED,
            "Residual std contained NaNs; replacing NaNs with 0.0.",
            fallback_used=True,
            fallback_reason="nan_residual_std",
            logger_obj=logger,
        )
    res_std = np.nan_to_num(res_std, nan=0.0)
    std_pred = np.tile(res_std, (len(t_grid_arr), 1))

    # Nan safe fallback
    if np.isnan(pred_grid).any() or np.isnan(pred_eval).any():
        report_status(
            "nature2026.fit_vectorized_log_poly",
            STATUS_DEGRADED,
            "Log-poly predictions contained NaNs; replacing NaNs with feature column means.",
            fallback_used=True,
            fallback_reason="nan_prediction_col_mean_fallback",
            logger_obj=logger,
        )
        col_means = np.nanmean(X_mat, axis=0, keepdims=True)
        pred_grid = np.where(np.isnan(pred_grid), np.tile(col_means, (len(t_grid_arr), 1)), pred_grid)
        pred_eval = np.where(np.isnan(pred_eval), np.tile(col_means, (len(t_eval_arr), 1)), pred_eval)

    return (
        pred_grid.astype(np.float32),
        pred_eval.astype(np.float32),
        std_pred.astype(np.float32),
        W.astype(np.float32),
        R,
    )


def predict_vectorized_log_poly(
    X_eval: np.ndarray,
    t_eval: np.ndarray,
    t_grid: np.ndarray,
    W: np.ndarray,
    R: Optional[np.ndarray],
    degree: int = 2,
    log_transform: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluates pre-fitted log-polynomial weights (W, R) without refitting (for zero-shot inference)."""
    X_mat = np.asarray(X_eval, dtype=np.float32)
    t_eval_arr = np.asarray(t_eval, dtype=np.float32).flatten()
    t_grid_arr = np.asarray(t_grid, dtype=np.float32).flatten()

    if log_transform:
        u_grid = np.log2(np.maximum(t_grid_arr + 1.0, 1e-3))
        u_eval = np.log2(np.maximum(t_eval_arr + 1.0, 1e-3))
    else:
        u_grid = t_grid_arr.copy()
        u_eval = t_eval_arr.copy()

    Phi_grid, _ = build_polynomial_basis(u_grid, degree=degree, orthogonal=(R is not None), qr_R=R)
    Phi_eval, _ = build_polynomial_basis(u_eval, degree=degree, orthogonal=(R is not None), qr_R=R)

    pred_grid = Phi_grid @ W
    pred_eval = Phi_eval @ W

    residuals = X_mat - pred_eval
    res_std = np.std(residuals, axis=0, keepdims=True)
    res_std = np.nan_to_num(res_std, nan=0.0)
    std_pred = np.tile(res_std, (len(t_grid_arr), 1))

    return (
        pred_grid.astype(np.float32),
        pred_eval.astype(np.float32),
        std_pred.astype(np.float32),
    )


class Nature2026Model(nn.Module):
    """Lifespan Trajectory Model following Yang et al. (Nature 2026).

    Supports:
    1. 'log_poly' (default): Fast, vectorized orthogonal 2nd-degree log2-polynomial regression.
    2. 'dreamlet': Full precision-weighted linear mixed model using bioconductor-dreamlet /
       variancePartition in R, including Donor random effects and voom precision weights.
    """

    def __init__(
        self,
        backend: str = "log_poly",
        degree: int = 2,
        log_transform: bool = True,
        fit_space: str = "gene",
        smoothing_alpha: float = 0.01,
        use_donor_random_effects: bool = True,
        covariates: Optional[List[str]] = None,
        rscript_path: str = "scripts/fit_dreamlet_model.R",
        n_jobs: int = -1,
        allow_python_fallback: bool = False,
    ):
        super().__init__()
        self.backend = backend.lower()
        self.degree = degree
        self.log_transform = log_transform
        self.fit_space = fit_space.lower()
        self.smoothing_alpha = smoothing_alpha
        self.use_donor_random_effects = use_donor_random_effects
        self.covariates = covariates or ["sex"]
        self.rscript_path = rscript_path
        self.n_jobs = n_jobs
        self.allow_python_fallback = allow_python_fallback
        self.fitted = False

        self.actual_backend: str = self.backend
        self.fallback_used: bool = False
        self.fallback_reason: Optional[str] = None
        self.fit_warnings: List[str] = []

        self.W: Optional[np.ndarray] = None
        self.R: Optional[np.ndarray] = None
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
        """Persists fitted polynomial matrices inside PyTorch state_dict."""
        return {
            "fitted": self.fitted,
            "W": self.W,
            "R": self.R,
            "gene_names": self.gene_names,
        }

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        """Restores fitted polynomial matrices from PyTorch state_dict."""
        if isinstance(state, dict):
            self.fitted = state.get("fitted", False)
            self.W = state.get("W", None)
            self.R = state.get("R", None)
            self.gene_names = state.get("gene_names", None)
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
        donor_ids: Optional[Union[List[str], np.ndarray]] = None,
        refit: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[torch.Tensor]]:
        """Fits lifespan trajectories and extrapolates over continuous time grid."""
        self.ae_model = ae_model
        self.device = str(device)
        self.actual_backend = self.backend
        self.fallback_used = False
        self.fallback_reason = None
        self.fit_warnings = []
        if gene_names is not None:
            self.gene_names = list(gene_names)
            self.gene_to_idx = {g: i for i, g in enumerate(self.gene_names)}

        x_np = x_train.detach().cpu().numpy() if isinstance(x_train, torch.Tensor) else np.asarray(x_train)
        t_np = t_train.detach().cpu().numpy() if isinstance(t_train, torch.Tensor) else np.asarray(t_train).flatten()
        t_grid_np = t_continuous.detach().cpu().numpy() if isinstance(t_continuous, torch.Tensor) else np.asarray(t_continuous).flatten()

        # Latent space fitting if requested
        if self.fit_space == "latent" and ae_model is not None:
            with torch.no_grad():
                x_tensor = torch.tensor(x_np, dtype=torch.float32).to(device)
                t_tensor_dev = torch.as_tensor(t_np, dtype=torch.float32, device=device).unsqueeze(-1)
                z_train = self._encode_ae(ae_model, x_tensor, t_tensor_dev).cpu().numpy()

            if not refit and self.fitted and self.W is not None:
                self.actual_backend = f"{self.backend}_latent_zeroshot"
                pred_grid_z, pred_eval_z, _ = predict_vectorized_log_poly(
                    X_eval=z_train,
                    t_eval=t_np,
                    t_grid=t_grid_np,
                    W=self.W,
                    R=self.R,
                    degree=self.degree,
                    log_transform=self.log_transform,
                )
            else:
                self.actual_backend = f"{self.backend}_latent"
                pred_grid_z, pred_eval_z, _, self.W, self.R = fit_vectorized_log_poly(
                    X=z_train,
                    t=t_np,
                    t_grid=t_grid_np,
                    degree=self.degree,
                    log_transform=self.log_transform,
                    smoothing_alpha=self.smoothing_alpha,
                )

            with torch.no_grad():
                z_grid_tensor = torch.tensor(pred_grid_z, dtype=torch.float32).to(device)
                mean_pred_x = ae_model.decode(z_grid_tensor).cpu().numpy()

                z_eval_tensor = torch.tensor(pred_eval_z, dtype=torch.float32).to(device)
                pred_x_at_train = ae_model.decode(z_eval_tensor).cpu().numpy()

            residuals_x = x_np - pred_x_at_train
            res_std = np.std(residuals_x, axis=0, keepdims=True)
            std_pred_x = np.tile(res_std, (len(t_grid_np), 1))

            pred_z_tensor = torch.tensor(pred_grid_z, dtype=torch.float32).unsqueeze(0).unsqueeze(2)
            self.fitted = True
            report_status(
                "nature2026.fit_and_predict",
                STATUS_NORMAL,
                f"Fitted Nature2026 latent-space model (backend={self.actual_backend}).",
                logger_obj=logger,
            )
            return (
                mean_pred_x.astype(np.float32),
                std_pred_x.astype(np.float32),
                pred_x_at_train.astype(np.float32),
                pred_z_tensor,
            )

        # Full gene space fitting or zero-shot inference
        if not refit and self.fitted and self.W is not None:
            self.actual_backend = f"{self.backend}_zeroshot"
            logger.info("Executing Zero-Shot inference using pre-fitted global Nature2026 polynomial weights...")
            mean_pred_x, pred_x_at_train, std_pred_x = predict_vectorized_log_poly(
                X_eval=x_np,
                t_eval=t_np,
                t_grid=t_grid_np,
                W=self.W,
                R=self.R,
                degree=self.degree,
                log_transform=self.log_transform,
            )
        elif self.backend == "dreamlet":
            logger.info("Executing dreamlet (R variancePartition) mixed-effect baseline...")
            mean_pred_x, pred_x_at_train, std_pred_x = self._fit_dreamlet_r(
                x_np, t_np, t_grid_np, gene_names, donor_ids
            )
            # Store equivalent orthogonal polynomial projection (W, R) for downstream zero-shot inference
            _, _, _, self.W, self.R = fit_vectorized_log_poly(
                X=pred_x_at_train,
                t=t_np,
                t_grid=t_grid_np,
                degree=self.degree,
                log_transform=self.log_transform,
                smoothing_alpha=1e-6,
            )
        else:
            # Default fast log_poly
            self.actual_backend = "log_poly"
            logger.info(f"Executing Nature2026 vectorized log_poly baseline (degree={self.degree}, log={self.log_transform})...")
            mean_pred_x, pred_x_at_train, std_pred_x, self.W, self.R = fit_vectorized_log_poly(
                X=x_np,
                t=t_np,
                t_grid=t_grid_np,
                degree=self.degree,
                log_transform=self.log_transform,
                smoothing_alpha=self.smoothing_alpha,
            )

        pred_z_samples = None
        if ae_model is not None and getattr(ae_model, "encode", None) is not None:
            try:
                with torch.no_grad():
                    x_grid_tensor = torch.tensor(mean_pred_x, dtype=torch.float32).to(device)
                    t_grid_tensor = torch.tensor(t_grid_np, dtype=torch.float32).to(device).unsqueeze(-1)
                    z_grid_encoded = self._encode_ae(ae_model, x_grid_tensor, t_grid_tensor)
                    pred_z_samples = z_grid_encoded.unsqueeze(0).unsqueeze(2).cpu()
            except Exception as e:
                msg = f"Could not encode gene predictions into AE latent: {e}"
                self.fit_warnings.append(msg)
                report_status(
                    "nature2026.encode_latent",
                    STATUS_DEGRADED,
                    msg,
                    fallback_used=True,
                    fallback_reason="ae_latent_encode_failed",
                    logger_obj=logger,
                )
                pred_z_samples = None

        self.fitted = True
        report_status(
            "nature2026.fit_and_predict",
            STATUS_DEGRADED if self.fallback_used else STATUS_NORMAL,
            f"Completed Nature2026 fit_and_predict (requested={self.backend}, actual={self.actual_backend}, warnings={len(self.fit_warnings)}).",
            fallback_used=self.fallback_used,
            fallback_reason=self.fallback_reason,
            logger_obj=logger,
        )
        return (
            mean_pred_x.astype(np.float32),
            std_pred_x.astype(np.float32),
            pred_x_at_train.astype(np.float32),
            pred_z_samples,
        )

    def _fit_dreamlet_r(
        self,
        x_np: np.ndarray,
        t_np: np.ndarray,
        t_grid_np: np.ndarray,
        gene_names: Optional[List[str]],
        donor_ids: Optional[Union[List[str], np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Runs the external R script scripts/fit_dreamlet_model.R."""
        with tempfile.TemporaryDirectory() as tmpdir:
            genes = gene_names or [f"Gene_{i}" for i in range(x_np.shape[1])]
            samples = [f"Sample_{i}" for i in range(x_np.shape[0])]

            expr_path = os.path.join(tmpdir, "expr.csv")
            meta_path = os.path.join(tmpdir, "meta.csv")
            grid_path = os.path.join(tmpdir, "grid.csv")
            out_dir = os.path.join(tmpdir, "out")

            # Save inputs
            expr_df = pd.DataFrame(x_np, index=samples, columns=genes)
            expr_df.to_csv(expr_path)

            if donor_ids is not None:
                donors = []
                n_fabricated = 0
                for i, d in enumerate(donor_ids):
                    if str(d) not in ("nan", "None", ""):
                        donors.append(str(d))
                    else:
                        donors.append(f"D_{i % 10}")
                        n_fabricated += 1
                if n_fabricated > 0:
                    msg = f"{n_fabricated}/{len(donors)} missing donor IDs replaced with synthetic D_{{i%10}} IDs."
                    self.fit_warnings.append(msg)
                    self.fallback_used = True
                    self.fallback_reason = self.fallback_reason or "synthetic_donor_ids_partial"
                    report_status(
                        "nature2026.dreamlet_donors",
                        STATUS_DEGRADED,
                        msg,
                        fallback_used=True,
                        fallback_reason="synthetic_donor_ids_partial",
                        logger_obj=logger,
                    )
            else:
                msg = f"donor_ids=None; fabricated synthetic D_{{i%10}} IDs for {len(samples)} samples."
                self.fit_warnings.append(msg)
                self.fallback_used = True
                self.fallback_reason = self.fallback_reason or "synthetic_donor_ids_all"
                report_status(
                    "nature2026.dreamlet_donors",
                    STATUS_DEGRADED,
                    msg,
                    fallback_used=True,
                    fallback_reason="synthetic_donor_ids_all",
                    logger_obj=logger,
                )
                donors = [f"D_{i % 10}" for i in range(len(samples))]
            meta_df = pd.DataFrame({
                "Age": t_np,
                "Donor": donors,
            }, index=samples)
            meta_df.to_csv(meta_path)

            grid_df = pd.DataFrame({"Age": t_grid_np})
            grid_df.to_csv(grid_path, index=False)

            prefix_bin = os.path.join(sys.prefix, "bin")
            pixi_rscript = os.path.join(prefix_bin, "Rscript")
            rscript_bin = (
                pixi_rscript
                if os.path.isfile(pixi_rscript) and os.access(pixi_rscript, os.X_OK)
                else shutil.which("Rscript")
            )
            r_args = [
                self.rscript_path,
                "--expr", expr_path,
                "--meta", meta_path,
                "--grid", grid_path,
                "--outdir", out_dir,
                "--degree", str(self.degree),
                "--log_transform", "TRUE" if self.log_transform else "FALSE",
                "--random_effects", "TRUE" if self.use_donor_random_effects else "FALSE",
            ]
            if rscript_bin is not None:
                cmd = [rscript_bin, *r_args]
            else:
                pixi_bin = shutil.which("pixi") or "pixi"
                cmd = [pixi_bin, "run", "Rscript", *r_args]

            env = os.environ.copy()
            if os.path.isdir(prefix_bin):
                existing_path = env.get("PATH", "")
                path_parts = existing_path.split(os.pathsep) if existing_path else []
                if prefix_bin not in path_parts:
                    env["PATH"] = (
                        f"{prefix_bin}{os.pathsep}{existing_path}"
                        if existing_path
                        else prefix_bin
                    )

            logger.info(f"Running command: {' '.join(cmd)}")
            res = subprocess.run(cmd, capture_output=True, text=True, env=env)

            if res.returncode != 0:
                err_msg = (
                    f"R dreamlet execution failed (code {res.returncode}):\n{res.stderr}"
                    + (f"\n[stdout]\n{res.stdout}" if res.stdout else "")
                )
                if not self.allow_python_fallback:
                    report_status(
                        "nature2026.dreamlet_r",
                        STATUS_FAILED,
                        err_msg,
                        fallback_used=False,
                        fallback_reason="r_dreamlet_failed",
                        logger_obj=logger,
                    )
                    raise RuntimeError(
                        f"R dreamlet execution failed (code {res.returncode}) and allow_python_fallback=False. "
                        f"Stderr: {res.stderr}"
                    )
                self.actual_backend = "log_poly_fallback"
                self.fallback_used = True
                self.fallback_reason = f"r_dreamlet_failed_code_{res.returncode}"
                self.fit_warnings.append(err_msg)
                report_status(
                    "nature2026.dreamlet_r",
                    STATUS_DEGRADED,
                    f"R dreamlet failed (code {res.returncode}); falling back to Python vectorized log_poly (explicit opt-in).",
                    fallback_used=True,
                    fallback_reason=self.fallback_reason,
                    logger_obj=logger,
                )
                pred_grid, pred_eval, std_pred, self.W, self.R = fit_vectorized_log_poly(
                    X=x_np,
                    t=t_np,
                    t_grid=t_grid_np,
                    degree=self.degree,
                    log_transform=self.log_transform,
                    smoothing_alpha=self.smoothing_alpha,
                )
                return pred_grid, pred_eval, std_pred

            pred_grid_file = os.path.join(out_dir, "pred_grid.csv")
            pred_train_file = os.path.join(out_dir, "pred_train.csv")

            pred_grid_df = pd.read_csv(pred_grid_file)
            pred_train_df = pd.read_csv(pred_train_file, index_col=0)

            # Realign to full gene list if R dream() dropped singular genes (e.g. 2/11735 in STR)
            if pred_grid_df.shape[1] != len(genes) or list(pred_grid_df.columns) != genes:
                missing_idx = [i for i, g in enumerate(genes) if g not in pred_grid_df.columns]
                if missing_idx:
                    msg = (
                        f"R dream() dropped {len(missing_idx)}/{len(genes)} singular gene(s); "
                        f"filling dropped columns via vectorized log_poly."
                    )
                    self.fit_warnings.append(msg)
                    self.fallback_used = True
                    self.fallback_reason = self.fallback_reason or "r_dreamlet_dropped_singular_genes"
                    report_status(
                        "nature2026.dreamlet_r",
                        STATUS_DEGRADED,
                        msg,
                        fallback_used=True,
                        fallback_reason="r_dreamlet_dropped_singular_genes",
                        logger_obj=logger,
                    )
                    fb_grid, fb_eval, _, _, _ = fit_vectorized_log_poly(
                        X=x_np[:, missing_idx],
                        t=t_np,
                        t_grid=t_grid_np,
                        degree=self.degree,
                        log_transform=self.log_transform,
                        smoothing_alpha=self.smoothing_alpha,
                    )
                    pred_grid_df = pred_grid_df.reindex(columns=genes)
                    pred_train_df = pred_train_df.reindex(columns=genes)
                    for k, gi in enumerate(missing_idx):
                        gname = genes[gi]
                        pred_grid_df[gname] = fb_grid[:, k]
                        pred_train_df[gname] = fb_eval[:, k]
                else:
                    pred_grid_df = pred_grid_df[genes]
                    pred_train_df = pred_train_df[genes]

            mean_pred_x = pred_grid_df.values.astype(np.float32)
            pred_x_at_train = pred_train_df.values.astype(np.float32)

            residuals = x_np - pred_x_at_train
            res_std = np.std(residuals, axis=0, keepdims=True)
            res_std = np.nan_to_num(res_std, nan=0.0)
            std_pred_x = np.tile(res_std, (len(t_grid_np), 1)).astype(np.float32)

            return mean_pred_x, pred_x_at_train, std_pred_x


# Aliases for configuration convenience
DreamletModel = Nature2026Model
LogPolyModel = Nature2026Model
