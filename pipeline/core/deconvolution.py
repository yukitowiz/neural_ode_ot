"""Bulk cell-type proportion estimation, within-age-bin orthogonal residualization,
and counterfactual composition-clamped intrinsic plasticity evaluation (Pillar B).
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from pipeline.core.ot import _compute_smart_age_bins
from pipeline.analysis.pathway_plasticity import (
    compute_pathway_activity_trajectories,
    compute_pathway_kinematics,
)
from pipeline.utils.status import (
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NORMAL,
    report_status,
)

logger = logging.getLogger(__name__)

# 7 major human brain cell types with canonical marker symbols
CANONICAL_BRAIN_CELLTYPE_MARKERS: dict[str, list[str]] = {
    "Excitatory": [
        "SLC17A7", "SLC17A6", "CAMK2A", "SATB2", "TBR1", "NRGN",
        "RORB", "FEZF2", "CUX2", "ENC1", "NEUROD6", "RBFOX3",
    ],
    "Inhibitory": [
        "GAD1", "GAD2", "SLC32A1", "PVALB", "SST", "VIP",
        "LAMP5", "DLX1", "DLX2", "DLX5", "LHX6", "CALB2",
    ],
    "Astrocyte": [
        "AQP4", "GFAP", "ALDH1L1", "SLC1A2", "SLC1A3", "GJA1",
        "SOX9", "S100B", "FGFR3", "NDRG2", "CLU", "SPARCL1",
    ],
    "Oligodendrocyte": [
        "MBP", "PLP1", "MOG", "MOBP", "MAG", "OPALIN",
        "CNP", "CLDN11", "ERMN", "TF", "MAL", "FA2H",
    ],
    "OPC": [
        "PDGFRA", "CSPG4", "OLIG1", "OLIG2", "SOX10",
        "VCAN", "GPR17", "NEU4", "BCAN", "PCDH15",
    ],
    "Microglia": [
        "CSF1R", "CX3CR1", "AIF1", "P2RY12", "TMEM119", "TYROBP",
        "C1QA", "C1QB", "C1QC", "ITGAM", "TREM2", "PTPRC",
    ],
    "Endothelial": [
        "CLDN5", "FLT1", "PECAM1", "VWF", "EPAS1",
        "ENG", "CDH5", "TIE1", "KDR", "ABCB1",
    ],
}


def estimate_celltype_proportions(
    expr: np.ndarray,
    gene_names: list[str],
    markers: dict[str, list[str]] | None = None,
    temperature: float = 1.0,
    allow_uniform_fallback: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Estimate bulk cell-type proportions from gene expression using canonical or custom markers.

    Args:
        expr: (N, G) expression matrix (may be log1p-transformed or Z-scored).
        gene_names: List of gene symbols corresponding to columns of expr.
        markers: Dictionary mapping cell type names to lists of marker gene symbols.
            Defaults to CANONICAL_BRAIN_CELLTYPE_MARKERS.
        temperature: Temperature parameter scaling scores before softplus normalization.

    Returns:
        proportions: (N, K) array of cell-type proportions (proportions >= 0, summing to 1.0).
        cell_type_names: List of cell type names of length K.
    """
    expr_arr = np.asarray(expr, dtype=np.float64)
    if expr_arr.ndim == 1:
        expr_arr = expr_arr.reshape(1, -1)
    N, G = expr_arr.shape

    marker_dict = markers if markers is not None else CANONICAL_BRAIN_CELLTYPE_MARKERS
    cell_type_names = list(marker_dict.keys())
    K = len(cell_type_names)

    if N == 0:
        return np.zeros((0, K), dtype=np.float32), cell_type_names

    gene_upper_to_idx = {str(g).strip().upper(): i for i, g in enumerate(gene_names)}

    matched_indices: dict[str, list[int]] = {}
    total_matches = 0
    zero_match_types: list[str] = []
    for ct in cell_type_names:
        ct_markers = marker_dict[ct]
        idxs = [
            gene_upper_to_idx[str(m).strip().upper()]
            for m in ct_markers
            if str(m).strip().upper() in gene_upper_to_idx
        ]
        matched_indices[ct] = idxs
        total_matches += len(idxs)
        if len(idxs) == 0:
            zero_match_types.append(ct)

    if total_matches == 0:
        if not allow_uniform_fallback:
            report_status(
                "deconvolution.estimate_celltype_proportions",
                STATUS_FAILED,
                f"0 cell-type markers matched across {len(gene_names)} genes for {K} cell types.",
                fallback_used=False,
                fallback_reason="no_markers_matched",
                logger_obj=logger,
            )
            raise ValueError(
                "0 cell-type marker genes matched gene_names; refusing silent uniform 1/K fallback. "
                "Pass allow_uniform_fallback=True to explicitly enable uniform fallback."
            )
        report_status(
            "deconvolution.estimate_celltype_proportions",
            STATUS_DEGRADED,
            f"0 cell-type markers matched across {len(gene_names)} genes; using explicit uniform 1/{max(K, 1)} fallback.",
            fallback_used=True,
            fallback_reason="uniform_proportions_fallback",
            logger_obj=logger,
        )
        uniform_props = np.full((N, K), 1.0 / max(K, 1), dtype=np.float32)
        return uniform_props, cell_type_names

    match_counts = {ct: len(idxs) for ct, idxs in matched_indices.items()}
    if zero_match_types:
        report_status(
            "deconvolution.estimate_celltype_proportions",
            STATUS_DEGRADED,
            f"Cell types with 0 matched markers ({zero_match_types}) assigned minimal prior weight 1e-4; matched_counts={match_counts}",
            fallback_used=True,
            fallback_reason="partial_marker_match",
            logger_obj=logger,
        )
    else:
        report_status(
            "deconvolution.estimate_celltype_proportions",
            STATUS_NORMAL,
            f"Estimated proportions for {N} samples across {K} cell types; matched_counts={match_counts}",
            logger_obj=logger,
        )

    # Gene-standardize expr across samples if N > 1, else center per sample
    if N > 1:
        g_mean = np.mean(expr_arr, axis=0, keepdims=True)
        g_std = np.std(expr_arr, axis=0, keepdims=True)
        valid_std = g_std > 1e-8
        expr_std = np.zeros_like(expr_arr)
        np.divide(expr_arr - g_mean, g_std, out=expr_std, where=valid_std)
    else:
        s_mean = np.mean(expr_arr, axis=1, keepdims=True)
        s_std = np.std(expr_arr, axis=1, keepdims=True)
        if np.any(s_std > 1e-8):
            expr_std = (expr_arr - s_mean) / np.maximum(s_std, 1e-6)
        else:
            expr_std = np.zeros_like(expr_arr)

    # Compute softplus row-normalization: w = softplus(z_ct / temp)
    temp = max(float(temperature), 1e-3)
    w = np.full((N, K), 1e-4, dtype=np.float64)

    for k, ct in enumerate(cell_type_names):
        idxs = matched_indices[ct]
        if len(idxs) > 0:
            z_ct = np.mean(expr_std[:, idxs], axis=1)
            z_scaled = z_ct / temp
            w[:, k] = np.log1p(np.exp(np.clip(z_scaled, -20.0, 20.0)))
        else:
            w[:, k] = 1e-4

    row_sums = np.sum(w, axis=1, keepdims=True)
    proportions = w / np.maximum(row_sums, 1e-12)
    return proportions.astype(np.float32), cell_type_names


def residualize_celltype_within_age_bins(
    expr: np.ndarray,
    ages: np.ndarray,
    proportions: np.ndarray,
    num_bins: int = 15,
    ref_age_window: tuple[float, float] = (20.0, 30.0),
    ridge_alpha: float = 1.0,
) -> dict[str, Any]:
    """Two-Stage Within-Age-Bin Orthogonal Residualization.

    Removes cell-type compositional effects without collinearity-induced
    erasure of true cell-intrinsic aging slopes or midlife bifurcations.

    Args:
        expr: (N, G) bulk gene expression matrix.
        ages: (N,) age vector.
        proportions: (N, K) cell-type proportions matrix.
        num_bins: Number of age bins for within-bin stratification.
        ref_age_window: Age interval [t_min, t_max] defining the young-adult baseline.
        ridge_alpha: L2 regularizer for Ridge regression.

    Returns:
        dict containing:
            - expr_intrinsic: (N, G) residualized intrinsic gene expression.
            - compositional_component: (N, G) compositional effect (comp_shift).
            - B_within: (K, G) regression coefficients.
            - w_ref: (K,) reference young-adult composition.
            - compositional_variance_fraction: float fraction of variance explained by composition.
    """
    W = np.asarray(proportions, dtype=np.float64)
    X = np.asarray(expr, dtype=np.float64)
    ages_arr = np.asarray(ages, dtype=np.float64).ravel()

    N, K = W.shape
    G = X.shape[1]

    bins = _compute_smart_age_bins(ages_arr, num_bins=num_bins)
    unique_bins = np.unique(bins)

    W_c_list: list[np.ndarray] = []
    X_c_list: list[np.ndarray] = []

    for b in unique_bins:
        mask_b = (bins == b)
        if np.sum(mask_b) >= 2:
            W_b = W[mask_b]
            X_b = X[mask_b]
            W_c_list.append(W_b - W_b.mean(axis=0, keepdims=True))
            X_c_list.append(X_b - X_b.mean(axis=0, keepdims=True))

    if len(W_c_list) > 0:
        W_c = np.concatenate(W_c_list, axis=0)
        X_c = np.concatenate(X_c_list, axis=0)
        lhs = W_c.T @ W_c + float(ridge_alpha) * np.eye(K, dtype=np.float64)
        rhs = W_c.T @ X_c
        B_within = np.linalg.solve(lhs, rhs)
    else:
        if N >= 2:
            report_status(
                "deconvolution.residualize_celltype",
                STATUS_DEGRADED,
                "No age bin contained >=2 samples; falling back to global mean-centered Ridge regression.",
                fallback_used=True,
                fallback_reason="no_multi_sample_age_bins",
                logger_obj=logger,
            )
            W_c = W - W.mean(axis=0, keepdims=True)
            X_c = X - X.mean(axis=0, keepdims=True)
            lhs = W_c.T @ W_c + float(ridge_alpha) * np.eye(K, dtype=np.float64)
            rhs = W_c.T @ X_c
            B_within = np.linalg.solve(lhs, rhs)
        else:
            report_status(
                "deconvolution.residualize_celltype",
                STATUS_DEGRADED,
                f"Only N={N} sample(s); cannot residualize composition, setting B_within=0.",
                fallback_used=True,
                fallback_reason="single_sample_zero_residualization",
                logger_obj=logger,
            )
            B_within = np.zeros((K, G), dtype=np.float64)

    ref_mask = (ages_arr >= ref_age_window[0]) & (ages_arr <= ref_age_window[1])
    if np.any(ref_mask):
        w_ref = W[ref_mask].mean(axis=0, keepdims=True)
    else:
        report_status(
            "deconvolution.residualize_celltype",
            STATUS_DEGRADED,
            f"0 samples in ref_age_window={ref_age_window}; falling back to cohort-wide mean composition.",
            fallback_used=True,
            fallback_reason="empty_ref_age_window",
            logger_obj=logger,
        )
        w_ref = W.mean(axis=0, keepdims=True)

    comp_shift = (W - w_ref) @ B_within
    expr_intrinsic = (X - comp_shift).astype(np.float32)

    total_var = float(np.var(X, axis=0).sum()) + 1e-12
    comp_var = float(np.var(comp_shift, axis=0).sum())
    compositional_variance_fraction = float(np.clip(comp_var / total_var, 0.0, 1.0))

    return {
        "expr_intrinsic": expr_intrinsic,
        "compositional_component": comp_shift.astype(np.float32),
        "B_within": B_within.astype(np.float32),
        "w_ref": w_ref.ravel().astype(np.float32),
        "compositional_variance_fraction": compositional_variance_fraction,
    }


def compute_counterfactual_clamped_conditions(
    base_region_onehot: np.ndarray | None,
    proportions: np.ndarray,
    ages: np.ndarray,
    ref_age_window: tuple[float, float] = (20.0, 30.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute observed and counterfactual composition-clamped conditions.

    Concatenates base region condition with cell-type proportions. In the
    counterfactual tensor, the proportion block is clamped to the reference
    young-adult composition w_ref across all samples.

    Args:
        base_region_onehot: (N, C_reg) region encoding or None.
        proportions: (N, K) cell-type proportions matrix.
        ages: (N,) age vector.
        ref_age_window: Age interval [t_min, t_max] defining the young-adult baseline.

    Returns:
        cond_observed: (N, C_reg + K) observed condition array.
        cond_counterfactual: (N, C_reg + K) clamped condition array.
        w_ref: (K,) reference young-adult composition vector.
    """
    W = np.asarray(proportions, dtype=np.float32)
    N, K = W.shape
    ages_arr = np.asarray(ages, dtype=np.float64).ravel()

    ref_mask = (ages_arr >= ref_age_window[0]) & (ages_arr <= ref_age_window[1])
    if np.any(ref_mask):
        w_ref = W[ref_mask].mean(axis=0, keepdims=True)
    else:
        report_status(
            "deconvolution.counterfactual_clamp",
            STATUS_DEGRADED,
            f"0 samples in ref_age_window={ref_age_window}; clamping to cohort-wide mean composition.",
            fallback_used=True,
            fallback_reason="empty_ref_age_window",
            logger_obj=logger,
        )
        w_ref = W.mean(axis=0, keepdims=True)

    w_ref_tiled = np.tile(w_ref, (N, 1))

    if base_region_onehot is None:
        cond_observed = W.copy()
        cond_counterfactual = w_ref_tiled.copy()
    else:
        reg = np.asarray(base_region_onehot, dtype=np.float32)
        if reg.ndim == 1:
            reg = reg.reshape(-1, 1)
        cond_observed = np.concatenate([reg, W], axis=1)
        cond_counterfactual = np.concatenate([reg, w_ref_tiled], axis=1)

    return (
        cond_observed.astype(np.float32),
        cond_counterfactual.astype(np.float32),
        w_ref.ravel().astype(np.float32),
    )


def evaluate_intrinsic_plasticity_retention(
    raw_traj: np.ndarray,
    intrinsic_traj: np.ndarray,
    t_grid: np.ndarray,
    gene_names: list[str],
    pathways: dict[str, Any],
    raw_b1_traj: np.ndarray | None = None,
    intrinsic_b1_traj: np.ndarray | None = None,
    branch_age: float = 45.0,
) -> dict[str, float]:
    """Evaluate intrinsic plasticity retention, concordance, and bifurcation retention.

    Args:
        raw_traj: Trajectory matrix for observed/raw bulk expression [T, G] or [G, T].
        intrinsic_traj: Trajectory matrix for intrinsic expression [T, G] or [G, T].
        t_grid: Age evaluation grid of shape [T].
        gene_names: Gene symbols of length G.
        pathways: Pathway definitions (e.g. from KEGG pathway loader).
        raw_b1_traj: Optional branch 1 trajectory for raw expression.
        intrinsic_b1_traj: Optional branch 1 trajectory for intrinsic expression.
        branch_age: Bifurcation onset age for evaluating divergence retention.

    Returns:
        dict with intrinsic_plasticity_slope_retention, intrinsic_trajectory_concordance,
        and optionally intrinsic_bifurcation_retention.
    """
    G = len(gene_names)
    r_traj = np.asarray(raw_traj, dtype=np.float64)
    i_traj = np.asarray(intrinsic_traj, dtype=np.float64)

    if r_traj.shape[1] != G and r_traj.shape[0] == G:
        r_traj = r_traj.T
    if i_traj.shape[1] != G and i_traj.shape[0] == G:
        i_traj = i_traj.T

    T = r_traj.shape[0]
    t_arr = np.asarray(t_grid, dtype=np.float64).ravel()

    # Determine adult period cutoff
    if float(np.max(t_arr)) > 20.0:
        adult_mask = t_arr >= 20.0
    else:
        t_span = float(t_arr[-1] - t_arr[0])
        adult_mask = t_arr >= (float(t_arr[0]) + 0.5 * t_span)

    if not np.any(adult_mask) or np.sum(adult_mask) < 2:
        half_idx = max(len(t_arr) // 2, 0)
        adult_mask = np.zeros(len(t_arr), dtype=bool)
        adult_mask[half_idx:] = True
        if np.sum(adult_mask) < 2:
            adult_mask[:] = True

    t_sub = t_arr[adult_mask]

    pw_dict = pathways.get("pathways", pathways) if isinstance(pathways, dict) else pathways

    retention_eval_mode = "pathway_level"
    fallback_reasons: list[str] = []
    try:
        raw_act = compute_pathway_activity_trajectories(r_traj, gene_names, pw_dict)
        intr_act = compute_pathway_activity_trajectories(i_traj, gene_names, pw_dict)
    except Exception as e:
        retention_eval_mode = "fallback_gene_level"
        fallback_reasons.append("pathway_activity_exception")
        report_status(
            "deconvolution.evaluate_intrinsic_plasticity_retention",
            STATUS_DEGRADED,
            f"Failed to compute pathway activity trajectories ({e}); falling back to gene-level evaluation.",
            fallback_used=True,
            fallback_reason="pathway_activity_exception",
            logger_obj=logger,
        )
        raw_act, intr_act = {}, {}

    retention_ratios: list[float] = []
    matched_raw_trajs: list[np.ndarray] = []
    matched_intr_trajs: list[np.ndarray] = []

    for p_name, raw_info in raw_act.items():
        if raw_info.get("matched_genes_count", 0) == 0:
            continue
        intr_info = intr_act.get(p_name)
        if intr_info is None:
            continue
        y_raw = np.asarray(raw_info["mean_trajectory"], dtype=np.float64)
        y_intr = np.asarray(intr_info["mean_trajectory"], dtype=np.float64)

        matched_raw_trajs.append(y_raw)
        matched_intr_trajs.append(y_intr)

        y_raw_sub = y_raw[adult_mask]
        y_intr_sub = y_intr[adult_mask]

        if len(t_sub) >= 2 and (t_sub[-1] - t_sub[0]) > 1e-6:
            s_raw = float(np.polyfit(t_sub, y_raw_sub, 1)[0])
            s_intr = float(np.polyfit(t_sub, y_intr_sub, 1)[0])
        else:
            dt = max(float(t_sub[-1] - t_sub[0]), 1e-6)
            s_raw = float((y_raw_sub[-1] - y_raw_sub[0]) / dt)
            s_intr = float((y_intr_sub[-1] - y_intr_sub[0]) / dt)

        if abs(s_raw) > 1e-4:
            ratio = float(np.clip(s_intr / s_raw, -2.0, 2.0))
            retention_ratios.append(ratio)

    # Fallback to gene-level trajectories if no pathways matched
    if len(matched_raw_trajs) == 0:
        retention_eval_mode = "fallback_gene_level"
        if "pathway_activity_exception" not in fallback_reasons:
            fallback_reasons.append("no_pathways_matched")
            report_status(
                "deconvolution.evaluate_intrinsic_plasticity_retention",
                STATUS_DEGRADED,
                "0 pathways matched expression genes; falling back to gene-level retention evaluation.",
                fallback_used=True,
                fallback_reason="no_pathways_matched",
                logger_obj=logger,
            )
        for g_idx in range(G):
            y_raw = r_traj[:, g_idx]
            y_intr = i_traj[:, g_idx]
            matched_raw_trajs.append(y_raw)
            matched_intr_trajs.append(y_intr)

            y_raw_sub = y_raw[adult_mask]
            y_intr_sub = y_intr[adult_mask]
            if len(t_sub) >= 2 and (t_sub[-1] - t_sub[0]) > 1e-6:
                s_raw = float(np.polyfit(t_sub, y_raw_sub, 1)[0])
                s_intr = float(np.polyfit(t_sub, y_intr_sub, 1)[0])
            else:
                dt = max(float(t_sub[-1] - t_sub[0]), 1e-6)
                s_raw = float((y_raw_sub[-1] - y_raw_sub[0]) / dt)
                s_intr = float((y_intr_sub[-1] - y_intr_sub[0]) / dt)

            if abs(s_raw) > 1e-4:
                ratio = float(np.clip(s_intr / s_raw, -2.0, 2.0))
                retention_ratios.append(ratio)

    if len(retention_ratios) > 0:
        slope_retention = float(np.mean(retention_ratios))
    else:
        slope_retention = float("nan")
        fallback_reasons.append("degenerate_signal_or_zero_slope")
        report_status(
            "deconvolution.evaluate_intrinsic_plasticity_retention",
            STATUS_DEGRADED,
            "All evaluated trajectories had near-zero adult slope (|s_raw| <= 1e-4); returning NaN for slope_retention.",
            fallback_used=True,
            fallback_reason="degenerate_signal_or_zero_slope",
            logger_obj=logger,
        )

    if len(matched_raw_trajs) > 0:
        flat_raw = np.concatenate([np.asarray(arr).ravel() for arr in matched_raw_trajs])
        flat_intr = np.concatenate([np.asarray(arr).ravel() for arr in matched_intr_trajs])
        if len(flat_raw) > 1 and np.std(flat_raw) > 1e-8 and np.std(flat_intr) > 1e-8:
            corr_mat = np.corrcoef(flat_raw, flat_intr)
            concordance = float(corr_mat[0, 1])
            if np.isnan(concordance):
                concordance = float("nan")
                fallback_reasons.append("nan_concordance")
                report_status(
                    "deconvolution.evaluate_intrinsic_plasticity_retention",
                    STATUS_DEGRADED,
                    "Trajectory concordance correlation evaluated to NaN; preserving NaN instead of fabricating 1.0.",
                    fallback_used=True,
                    fallback_reason="degenerate_signal_or_zero_slope",
                    logger_obj=logger,
                )
        else:
            concordance = float("nan")
            fallback_reasons.append("constant_signal_concordance")
            report_status(
                "deconvolution.evaluate_intrinsic_plasticity_retention",
                STATUS_DEGRADED,
                "Constant/zero-variance trajectory signal; returning NaN for trajectory concordance instead of fabricating 1.0.",
                fallback_used=True,
                fallback_reason="degenerate_signal_or_zero_slope",
                logger_obj=logger,
            )
    else:
        concordance = float("nan")
        fallback_reasons.append("empty_matched_trajectories")
        report_status(
            "deconvolution.evaluate_intrinsic_plasticity_retention",
            STATUS_DEGRADED,
            "No trajectories available to evaluate concordance; returning NaN.",
            fallback_used=True,
            fallback_reason="degenerate_signal_or_zero_slope",
            logger_obj=logger,
        )

    if not fallback_reasons:
        report_status(
            "deconvolution.evaluate_intrinsic_plasticity_retention",
            STATUS_NORMAL,
            f"Evaluated intrinsic plasticity retention ({retention_eval_mode}): slope_retention={slope_retention:.4f}, concordance={concordance:.4f}",
            logger_obj=logger,
        )

    results: dict[str, Any] = {
        "intrinsic_plasticity_slope_retention": float(slope_retention),
        "intrinsic_trajectory_concordance": float(concordance),
        "retention_eval_mode": retention_eval_mode,
        "status": STATUS_DEGRADED if fallback_reasons else STATUS_NORMAL,
    }

    if raw_b1_traj is not None and intrinsic_b1_traj is not None:
        r_b1 = np.asarray(raw_b1_traj, dtype=np.float64)
        i_b1 = np.asarray(intrinsic_b1_traj, dtype=np.float64)
        if r_b1.shape[1] != G and r_b1.shape[0] == G:
            r_b1 = r_b1.T
        if i_b1.shape[1] != G and i_b1.shape[0] == G:
            i_b1 = i_b1.T

        post_mask = t_arr >= branch_age
        if not np.any(post_mask) or np.sum(post_mask) < 1:
            cutoff_idx = int(0.7 * len(t_arr))
            post_mask = np.zeros(len(t_arr), dtype=bool)
            post_mask[cutoff_idx:] = True

        raw_div = float(np.linalg.norm(r_traj[post_mask] - r_b1[post_mask]))
        intr_div = float(np.linalg.norm(i_traj[post_mask] - i_b1[post_mask]))
        results["intrinsic_bifurcation_retention"] = float(intr_div / (raw_div + 1e-8))

    return results
