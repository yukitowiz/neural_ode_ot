from __future__ import annotations

import logging
import time
import traceback

import numpy as np
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

import pysindy as ps

logger = logging.getLogger(__name__)


def evaluate_forward_stability(model_sindy, module_traj_std, t_eval):
    """Checks if the forward simulation of the SINDy model is bounded."""
    try:
        x0 = module_traj_std[0]
        sim = model_sindy.simulate(x0, t_eval)
        is_bounded = np.all(np.isfinite(sim)) and (np.max(np.abs(sim)) < 1e5)
        return {
            "forward_simulation_bounded": bool(is_bounded),
            "sim_max": float(
                np.max(np.abs(sim)) if np.all(np.isfinite(sim)) else np.nan
            ),
        }
    except Exception as e:
        return {"forward_simulation_bounded": False, "error": str(e)}


def run_cluster_sindy_analysis(
    x_traj, cluster_representative_genes, t_cont, adata_train, cfg
):
    """Performs cluster-wise SINDy analysis with stability checks."""

    poly = ps.PolynomialLibrary(
        degree=cfg.degree, include_interaction=cfg.include_interaction
    )
    optimizer = ps.STLSQ(threshold=cfg.threshold, alpha=cfg.alpha)

    if cfg.differentiation == "SmoothedFiniteDifference":
        diff_method = ps.SmoothedFiniteDifference()
    elif cfg.differentiation == "Spline":
        diff_method = ps.Spline()
    else:
        diff_method = ps.FiniteDifference()

    results = {}
    for c, top in tqdm(
        cluster_representative_genes.items(), desc="Running SINDy per Cluster"
    ):
        feat_names = [adata_train.var_names[i] for i in top]
        module_traj = x_traj[top].T

        if cfg.feature_standardize:
            scaler = StandardScaler()
            module_traj_std = scaler.fit_transform(module_traj)
        else:
            module_traj_std = module_traj

        step = "initialization"
        try:
            model = ps.SINDy(
                optimizer=optimizer,
                feature_library=poly,
                differentiation_method=diff_method,
                feature_names=feat_names,
            )

            step = "model_fit"
            model.fit(module_traj_std, t=t_cont)

            step = "model_score"
            r2 = float(model.score(module_traj_std, t=t_cont))

            step = "evaluate_stability"
            stability = evaluate_forward_stability(model, module_traj_std, t_cont)

            step = "extract_coefficients"
            coeffs = model.coefficients()
            nonzero = int(np.sum(np.abs(coeffs) > 1e-8))
            max_coeff = float(np.max(np.abs(coeffs))) if coeffs.size > 0 else 0.0

            step = "extract_equations"
            try:
                eqs = str(model.equations(precision=3))
            except Exception as eq_e:
                eqs = f"Formatting failed: {eq_e}"

            logger.info(
                "Cluster %s: R2=%.4f nonzero=%d max_coeff=%.4e stability=%s",
                c,
                r2,
                nonzero,
                max_coeff,
                stability,
            )
            logger.info("Cluster %s equations:\n%s", c, eqs)

            results[c] = {
                "r2": r2,
                "nonzero": nonzero,
                "max_coeff": max_coeff,
                "equations": eqs,
                **stability,
            }
        except Exception as e:
            tb = traceback.format_exc()
            logger.error(
                f"SINDy analysis for cluster {c} failed at step '{step}':\n{tb}"
            )
            results[c] = {"error": str(e), "failed_step": step, "traceback": tb}

    return results


def sindy_grid_search(
    x: np.ndarray, cfg=None, thresholds: tuple[float, ...] = (1e-2, 1e-3, 1e-4)
):
    logger.info(
        "Starting SINDy grid search: x.shape=%s thresholds=%s", x.shape, thresholds
    )
    best = None
    best_score = -np.inf
    diagnostics = []

    # Default time array if not provided
    t = np.arange(x.shape[0])

    # Use default degree and include_interaction if cfg not provided
    degree = cfg.degree if cfg and hasattr(cfg, "degree") else 2
    include_interaction = (
        cfg.include_interaction
        if cfg and hasattr(cfg, "include_interaction")
        else False
    )

    for th in tqdm(thresholds, desc="SINDy Grid Search"):
        logger.info("SINDy grid search trial start: threshold=%s", th)
        start = time.perf_counter()
        poly = ps.PolynomialLibrary(
            degree=degree, include_interaction=include_interaction
        )

        try:
            model = ps.SINDy(
                optimizer=ps.STLSQ(threshold=th, max_iter=100), feature_library=poly
            )
            model.fit(x, t=t)
            score = (
                float(model.score(x, t=t)) if hasattr(model, "score") else float("nan")
            )
            elapsed = time.perf_counter() - start
            logger.info(
                "SINDy grid search trial done: threshold=%s score=%.6f elapsed=%.2fs",
                th,
                score,
                elapsed,
            )
            diagnostics.append(
                {"threshold": th, "score": score, "elapsed_sec": elapsed}
            )
            if np.isfinite(score) and score > best_score:
                best = model
                best_score = score
        except Exception as exc:
            elapsed = time.perf_counter() - start
            logger.warning(
                "SINDy grid search trial failed: threshold=%s elapsed=%.2fs error=%s",
                th,
                elapsed,
                exc,
            )
            diagnostics.append(
                {"threshold": th, "error": str(exc), "elapsed_sec": elapsed}
            )
    return best, {"best_score": best_score, "trials": diagnostics}
