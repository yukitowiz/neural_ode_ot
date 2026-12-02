from __future__ import annotations

import logging
import time
import traceback

import numpy as np
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

import pysindy as ps

from pipeline.utils.status import STATUS_DEGRADED, STATUS_NORMAL, report_status

logger = logging.getLogger(__name__)


def evaluate_forward_stability(model_sindy, module_traj_std, t_eval):
    """Checks if the forward simulation of the SINDy model is bounded."""
    try:
        x0 = module_traj_std[0]

        def _blowup_event(t_val, y):
            return 1e5 - float(np.max(np.abs(y)))

        _blowup_event.terminal = True
        _blowup_event.direction = -1.0

        sim = model_sindy.simulate(
            x0,
            t_eval,
            integrator_kws={
                "method": "LSODA",
                "rtol": 1e-8,
                "atol": 1e-8,
                "events": [_blowup_event],
            },
        )
        reached_end = sim.shape[0] == len(t_eval)
        is_bounded = (
            reached_end
            and bool(np.all(np.isfinite(sim)))
            and (float(np.max(np.abs(sim))) < 1e5)
        )
        if is_bounded:
            report_status(
                "sindy.evaluate_forward_stability",
                STATUS_NORMAL,
                f"SINDy forward simulation bounded (sim_max={float(np.max(np.abs(sim))):.4f}).",
                logger_obj=logger,
            )
        else:
            report_status(
                "sindy.evaluate_forward_stability",
                STATUS_DEGRADED,
                f"SINDy forward simulation unbounded/diverged (reached_end={reached_end}).",
                fallback_used=False,
                fallback_reason="sindy_forward_unbounded",
                logger_obj=logger,
            )
        return {
            "forward_simulation_bounded": bool(is_bounded),
            "sim_max": float(
                np.max(np.abs(sim))
                if (reached_end and np.all(np.isfinite(sim)))
                else np.nan
            ),
        }
    except Exception as e:
        report_status(
            "sindy.evaluate_forward_stability",
            STATUS_DEGRADED,
            f"SINDy forward stability simulation failed: {e}",
            fallback_used=True,
            fallback_reason="sindy_forward_simulation_exception",
            logger_obj=logger,
        )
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
    failed_clusters: list[Any] = []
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
                report_status(
                    "sindy.run_cluster_sindy_analysis",
                    STATUS_DEGRADED,
                    f"Cluster {c}: equation formatting failed ({eq_e}).",
                    fallback_used=True,
                    fallback_reason="sindy_equation_format_failed",
                    logger_obj=logger,
                )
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
                "coefficients": coeffs,
                "feature_names": feat_names,
                "model": model,
                **stability,
            }
        except Exception as e:
            tb = traceback.format_exc()
            failed_clusters.append(c)
            report_status(
                "sindy.run_cluster_sindy_analysis",
                STATUS_DEGRADED,
                f"Cluster {c} failed at step '{step}': {e}",
                fallback_used=True,
                fallback_reason="cluster_sindy_failed",
                logger_obj=logger,
            )
            logger.error(
                f"SINDy analysis for cluster {c} failed at step '{step}':\n{tb}"
            )
            results[c] = {"error": str(e), "failed_step": step, "traceback": tb}

    if not failed_clusters:
        report_status(
            "sindy.run_cluster_sindy_analysis",
            STATUS_NORMAL,
            f"Completed SINDy analysis cleanly across {len(results)} clusters.",
            logger_obj=logger,
        )
    return results


def aggregate_cluster_sindy_matrix(
    sindy_cluster_results: dict,
    gene_names: list[str] | np.ndarray,
) -> np.ndarray:
    """Aggregates cluster-wise SINDy linear coefficients into a global gene x gene interaction matrix.

    Parameters
    ----------
    sindy_cluster_results : dict
        Results dictionary returned by run_cluster_sindy_analysis.
    gene_names : list[str] | np.ndarray
        List of target gene symbols (e.g. plast_genes or adata.var_names).

    Returns
    -------
    np.ndarray
        Interaction matrix of shape (len(gene_names), len(gene_names)).
        Entry [i, j] represents the linear coefficient of gene j on the derivative of gene i.
    """
    gene_to_idx = {str(name): i for i, name in enumerate(gene_names)}
    n_genes = len(gene_names)
    matrix = np.zeros((n_genes, n_genes), dtype=np.float64)
    counts = np.zeros((n_genes, n_genes), dtype=np.int32)
    skipped_clusters: list[Any] = []

    for c, res in sindy_cluster_results.items():
        if not isinstance(res, dict) or "coefficients" not in res or "feature_names" not in res:
            skipped_clusters.append(c)
            report_status(
                "sindy.aggregate_cluster_sindy_matrix",
                STATUS_DEGRADED,
                f"Skipping cluster {c}: missing coefficients or feature_names.",
                fallback_used=True,
                fallback_reason="skipped_cluster_missing_fields",
                logger_obj=logger,
            )
            continue
        coeffs = np.asarray(res["coefficients"])  # shape: (n_cluster_genes, n_lib_features)
        cluster_genes = res["feature_names"]
        model = res.get("model", None)

        lib_names = None
        if model is not None and hasattr(model, "get_feature_names"):
            try:
                lib_names = model.get_feature_names()
            except Exception as err:
                report_status(
                    "sindy.aggregate_cluster_sindy_matrix",
                    STATUS_DEGRADED,
                    f"Cluster {c}: model.get_feature_names() failed ({err}).",
                    fallback_used=True,
                    fallback_reason="get_feature_names_failed",
                    logger_obj=logger,
                )
                lib_names = None

        if lib_names is None:
            if coeffs.ndim != 2 or coeffs.shape[1] > len(cluster_genes) + 1 or coeffs.shape[1] < len(cluster_genes):
                skipped_clusters.append(c)
                report_status(
                    "sindy.aggregate_cluster_sindy_matrix",
                    STATUS_DEGRADED,
                    f"Cluster {c}: cannot infer library feature names for coeffs shape {coeffs.shape} vs {len(cluster_genes)} genes; skipping cluster to prevent bias-column shift.",
                    fallback_used=True,
                    fallback_reason="ambiguous_sindy_feature_names",
                    logger_obj=logger,
                )
                continue
            elif coeffs.shape[1] == len(cluster_genes) + 1:
                report_status(
                    "sindy.aggregate_cluster_sindy_matrix",
                    STATUS_DEGRADED,
                    f"Cluster {c}: model.get_feature_names() unavailable; assuming ['1'] + cluster_genes layout.",
                    fallback_used=True,
                    fallback_reason="inferred_bias_plus_linear_feature_names",
                    logger_obj=logger,
                )
                lib_names = ["1"] + [str(g) for g in cluster_genes]
            else:
                report_status(
                    "sindy.aggregate_cluster_sindy_matrix",
                    STATUS_DEGRADED,
                    f"Cluster {c}: model.get_feature_names() unavailable; assuming linear cluster_genes layout.",
                    fallback_used=True,
                    fallback_reason="inferred_linear_feature_names",
                    logger_obj=logger,
                )
                lib_names = [str(g) for g in cluster_genes]

        for i_local, target_gene in enumerate(cluster_genes):
            target_str = str(target_gene)
            if target_str not in gene_to_idx:
                continue
            i_global = gene_to_idx[target_str]

            for k, feat_name in enumerate(lib_names):
                if k >= coeffs.shape[1]:
                    break
                source_gene = str(feat_name).strip()
                if source_gene in gene_to_idx:
                    j_global = gene_to_idx[source_gene]
                    val = float(coeffs[i_local, k])
                    if np.isfinite(val):
                        matrix[i_global, j_global] += val
                        counts[i_global, j_global] += 1

    nonzero = counts > 0
    matrix[nonzero] /= counts[nonzero]
    if not skipped_clusters:
        report_status(
            "sindy.aggregate_cluster_sindy_matrix",
            STATUS_NORMAL,
            f"Aggregated SINDy matrix ({n_genes}x{n_genes}) across {len(sindy_cluster_results)} clusters ({int(nonzero.sum())} nonzero entries).",
            logger_obj=logger,
        )
    return matrix


def fit_sindy(
    x: np.ndarray,
    t: np.ndarray | float | None = None,
    threshold: float = 1e-3,
    alpha: float = 0.05,
    degree: int = 2,
    include_interaction: bool = False,
    feature_names: list[str] | None = None,
    differentiation_method: Any | None = None,
) -> ps.SINDy:
    """Fit a PySINDy model to trajectory data."""
    if t is None:
        t = np.arange(x.shape[0])
    poly = ps.PolynomialLibrary(
        degree=degree, include_interaction=include_interaction
    )
    optimizer = ps.STLSQ(threshold=threshold, alpha=alpha, max_iter=100)
    kwargs: dict[str, Any] = {
        "optimizer": optimizer,
        "feature_library": poly,
    }
    if feature_names is not None:
        kwargs["feature_names"] = feature_names
    if differentiation_method is not None:
        kwargs["differentiation_method"] = differentiation_method

    model = ps.SINDy(**kwargs)
    model.fit(x, t=t)
    return model


def sindy_grid_search(
    x: np.ndarray,
    cfg=None,
    thresholds: tuple[float, ...] = (1e-2, 1e-3, 1e-4),
    t: np.ndarray | float | None = None,
):
    logger.info(
        "Starting SINDy grid search: x.shape=%s thresholds=%s", x.shape, thresholds
    )
    best = None
    best_score = -np.inf
    diagnostics = []

    # Default time array if not provided
    t_val = t if t is not None else np.arange(x.shape[0])

    # Use default degree and include_interaction if cfg not provided
    degree = cfg.degree if cfg and hasattr(cfg, "degree") else 2
    include_interaction = (
        cfg.include_interaction
        if cfg and hasattr(cfg, "include_interaction")
        else False
    )
    alpha = cfg.alpha if cfg and hasattr(cfg, "alpha") else 0.05

    for th in tqdm(thresholds, desc="SINDy Grid Search"):
        logger.info("SINDy grid search trial start: threshold=%s", th)
        start = time.perf_counter()

        try:
            model = fit_sindy(
                x,
                t=t_val,
                threshold=th,
                alpha=alpha,
                degree=degree,
                include_interaction=include_interaction,
            )
            score = (
                float(model.score(x, t=t_val)) if hasattr(model, "score") else float("nan")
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
