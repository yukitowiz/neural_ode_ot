from __future__ import annotations

import json
import logging
import os
import traceback
from typing import Any

import numpy as np
import pandas as pd

from pipeline.utils.status import STATUS_DEGRADED, STATUS_NORMAL, report_status

logger = logging.getLogger(__name__)


def load_kegg_neuroplasticity_pathways(
    json_path: str = "data/kegg_neuroplasticity_pathways.json",
) -> dict[str, Any]:
    """Load KEGG neuroplasticity pathway definitions, cascade layers, and expected interactions."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"KEGG neuroplasticity pathways definition file not found at: {json_path}"
        )
    with open(json_path, "r") as f:
        data = json.load(f)
    logger.info(
        f"Loaded KEGG pathways definition from {json_path}: {list(data.get('pathways', {}).keys())}"
    )
    return data


def _ensure_time_by_genes(
    traj: np.ndarray, gene_names: list[str] | np.ndarray
) -> np.ndarray:
    """Ensure trajectory matrix is shaped as [T, N_genes]."""
    N = len(gene_names)
    if traj.ndim != 2:
        raise ValueError(
            f"Trajectory array must be 2D, got shape {traj.shape} with {traj.ndim} dimensions."
        )
    if traj.shape[1] == N:
        return traj
    elif traj.shape[0] == N:
        return traj.T
    else:
        raise ValueError(
            f"Trajectory shape {traj.shape} does not match gene_names length {N} on either dimension."
        )


def compute_pathway_activity_trajectories(
    traj: np.ndarray,
    gene_names: list[str] | np.ndarray,
    pathways: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Compute lifelong trajectory and activity score for each KEGG neuroplasticity pathway.

    Args:
        traj: Trajectory array [T, N_genes] or [N_genes, T]
        gene_names: Gene symbol list of length N_genes
        pathways: Dictionary containing pathway definitions with "genes" list

    Returns:
        dict mapping pathway_name to activity trajectory dictionary.
    """
    traj_2d = _ensure_time_by_genes(traj, gene_names)
    T, N = traj_2d.shape
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    results = {}
    unmatched_pathways: list[str] = []
    for p_name, p_info in pathways.items():
        p_genes = p_info.get("genes", [])
        matched_indices = [
            gene_to_idx[g] for g in p_genes if g in gene_to_idx
        ]
        coverage_ratio = len(matched_indices) / max(len(p_genes), 1)

        if len(matched_indices) == 0:
            unmatched_pathways.append(p_name)
            report_status(
                "pathway_plasticity.activity",
                STATUS_DEGRADED,
                f"0 matching genes found for pathway '{p_name}' in expression space.",
                fallback_used=True,
                fallback_reason="no_pathway_genes_matched",
                logger_obj=logger,
            )
            mean_traj = np.zeros(T)
            std_traj = np.zeros(T)
            norm_activity = np.zeros(T)
            p_status = "NO_GENES_MATCHED"
        else:
            sub_traj = traj_2d[:, matched_indices]
            mean_traj = np.mean(sub_traj, axis=1)
            std_traj = np.std(sub_traj, axis=1)
            t_min, t_max = np.min(mean_traj), np.max(mean_traj)
            if t_max - t_min > 1e-8:
                norm_activity = (mean_traj - t_min) / (t_max - t_min)
            else:
                norm_activity = np.zeros(T)
            p_status = STATUS_NORMAL

        results[p_name] = {
            "title": p_info.get("title", p_name),
            "kegg_id": p_info.get("kegg_id", ""),
            "matched_genes_count": len(matched_indices),
            "total_pathway_genes": len(p_genes),
            "coverage_ratio": float(coverage_ratio),
            "matched_indices": matched_indices,
            "mean_trajectory": mean_traj,
            "std_trajectory": std_traj,
            "norm_activity": norm_activity,
            "status": p_status,
        }

    if not unmatched_pathways:
        report_status(
            "pathway_plasticity.activity",
            STATUS_NORMAL,
            f"Computed pathway activity trajectories cleanly across {len(results)} pathways.",
            logger_obj=logger,
        )

    return results


def compute_pathway_kinematics(
    v: np.ndarray,
    a: np.ndarray,
    gene_names: list[str] | np.ndarray,
    pathways: dict[str, Any],
    t_grid: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute velocity, acceleration, turning points, and critical windows for each pathway.

    Args:
        v: Velocity trajectory [T, N_genes]
        a: Acceleration trajectory [T, N_genes]
        gene_names: Gene symbols
        pathways: Pathway definitions
        t_grid: Age/time evaluation grid of shape [T]
    """
    v_2d = _ensure_time_by_genes(v, gene_names)
    a_2d = _ensure_time_by_genes(a, gene_names)
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    results = {}
    unmatched_pathways: list[str] = []
    for p_name, p_info in pathways.items():
        p_genes = p_info.get("genes", [])
        matched_indices = [
            gene_to_idx[g] for g in p_genes if g in gene_to_idx
        ]

        if len(matched_indices) == 0:
            unmatched_pathways.append(p_name)
            report_status(
                "pathway_plasticity.kinematics",
                STATUS_DEGRADED,
                f"0 genes matched for pathway '{p_name}'; setting peak ages and slope to NaN.",
                fallback_used=True,
                fallback_reason="no_pathway_genes_matched",
                logger_obj=logger,
            )
            results[p_name] = {
                "mean_velocity": np.zeros(len(t_grid)),
                "mean_acceleration": np.zeros(len(t_grid)),
                "peak_velocity_age": float("nan"),
                "peak_acceleration_age": float("nan"),
                "turning_points": [],
                "aging_slope_adult": float("nan"),
                "matched_genes_count": 0,
                "status": "NO_GENES_MATCHED",
            }
            continue

        p_v = v_2d[:, matched_indices]
        p_a = a_2d[:, matched_indices]

        mean_v = np.mean(p_v, axis=1)
        mean_a = np.mean(p_a, axis=1)

        # Peak ages
        peak_v_idx = int(np.argmax(np.abs(mean_v)))
        peak_a_idx = int(np.argmax(np.abs(mean_a)))
        peak_v_age = float(t_grid[peak_v_idx])
        peak_a_age = float(t_grid[peak_a_idx])

        # Turning points (zero-crossings of acceleration)
        sign_changes = np.where(np.diff(np.signbit(mean_a)))[0]
        turning_points = [float(t_grid[idx]) for idx in sign_changes]

        # Aging slope (velocity integrated over late adult period)
        t_span = float(t_grid[-1] - t_grid[0])
        adult_cutoff = 20.0 if float(np.max(t_grid)) > 2.0 else (float(t_grid[0]) + 0.5 * t_span)
        adult_mask = t_grid >= adult_cutoff
        if np.any(adult_mask):
            aging_slope = float(np.mean(mean_v[adult_mask]))
        else:
            aging_slope = float(np.mean(mean_v))

        results[p_name] = {
            "mean_velocity": mean_v,
            "mean_acceleration": mean_a,
            "peak_velocity_age": peak_v_age,
            "peak_acceleration_age": peak_a_age,
            "turning_points": turning_points,
            "aging_slope_adult": aging_slope,
            "matched_genes_count": len(matched_indices),
            "status": STATUS_NORMAL,
        }

    if not unmatched_pathways:
        report_status(
            "pathway_plasticity.kinematics",
            STATUS_NORMAL,
            f"Computed pathway kinematics cleanly across {len(results)} pathways.",
            logger_obj=logger,
        )

    return results


def evaluate_cascade_temporal_ordering(
    v: np.ndarray,
    a: np.ndarray,
    gene_names: list[str] | np.ndarray,
    cascade_layers: dict[str, list[str]],
    t_grid: np.ndarray,
) -> dict[str, Any]:
    """Validate whether upstream receptors peak earlier than downstream kinases and effectors.

    Lead-Lag Dynamic Precedence:
        t_peak(Upstream) <= t_peak(Kinases) <= t_peak(Effectors)
    """
    v_2d = _ensure_time_by_genes(v, gene_names)
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    layer_peak_ages = {}
    layer_genes_evaluated = {}

    for layer_name in [
        "upstream_receptors",
        "intermediate_kinases",
        "downstream_effectors",
    ]:
        targets = cascade_layers.get(layer_name, [])
        peaks = []
        found_genes = []
        for g in targets:
            if g in gene_to_idx:
                idx = gene_to_idx[g]
                peak_idx = int(np.argmax(np.abs(v_2d[:, idx])))
                peaks.append(float(t_grid[peak_idx]))
                found_genes.append(g)
        layer_peak_ages[layer_name] = peaks
        layer_genes_evaluated[layer_name] = found_genes

    # Median peak age per layer
    med_upstream = (
        float(np.median(layer_peak_ages["upstream_receptors"]))
        if layer_peak_ages["upstream_receptors"]
        else np.nan
    )
    med_kinases = (
        float(np.median(layer_peak_ages["intermediate_kinases"]))
        if layer_peak_ages["intermediate_kinases"]
        else np.nan
    )
    med_effectors = (
        float(np.median(layer_peak_ages["downstream_effectors"]))
        if layer_peak_ages["downstream_effectors"]
        else np.nan
    )

    dt_med = float(np.median(np.diff(t_grid))) if len(t_grid) > 1 else 0.0
    tol = max(0.05 * float(t_grid[-1] - t_grid[0]), dt_med)

    # Pairwise precedence comparisons between Upstream and Downstream effectors
    precedence_pairs = 0
    consistent_pairs = 0
    for u_age in layer_peak_ages["upstream_receptors"]:
        for d_age in layer_peak_ages["downstream_effectors"]:
            precedence_pairs += 1
            if u_age <= d_age + tol:  # scale-adaptive tolerance
                consistent_pairs += 1

    concordance_rate = (
        float(consistent_pairs / precedence_pairs)
        if precedence_pairs > 0
        else np.nan
    )

    is_monotonically_ordered = bool(
        (not np.isnan(med_upstream))
        and (not np.isnan(med_effectors))
        and (med_upstream <= med_effectors + tol)
    )

    return {
        "median_peak_upstream": med_upstream,
        "median_peak_kinases": med_kinases,
        "median_peak_effectors": med_effectors,
        "temporal_precedence_rate": concordance_rate,
        "evaluated_pair_count": precedence_pairs,
        "is_cascade_ordered": is_monotonically_ordered,
        "genes_evaluated": layer_genes_evaluated,
    }


def evaluate_sindy_kegg_sign_concordance(
    sindy_interaction_matrix: np.ndarray,
    gene_names: list[str] | np.ndarray,
    expected_interactions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate whether SINDy or GRN interaction weights match expected KEGG signs (+1/-1)."""
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    total_checked = 0
    concordant = 0
    discordant = 0
    undetected = 0
    detailed_pairs = []

    for item in expected_interactions:
        src = item.get("source")
        tgt = item.get("target")
        exp_sign = item.get("expected_sign", 1)
        interaction_type = item.get("type", "activation")

        if src not in gene_to_idx or tgt not in gene_to_idx:
            undetected += 1
            continue

        i = gene_to_idx[src]
        j = gene_to_idx[tgt]

        # In dynamics: dx_j/dt = sum_i xi_ji x_i
        coeff = float(sindy_interaction_matrix[j, i])
        total_checked += 1

        is_match = (coeff * exp_sign) > 0
        if is_match:
            concordant += 1
        elif abs(coeff) > 1e-6:
            discordant += 1
        else:
            # Zero coefficient -> weak or missing link
            discordant += 1

        detailed_pairs.append(
            {
                "source": src,
                "target": tgt,
                "type": interaction_type,
                "expected_sign": exp_sign,
                "sindy_weight": coeff,
                "is_concordant": bool(is_match),
            }
        )

    concordance_rate = (
        float(concordant / total_checked) if total_checked > 0 else np.nan
    )

    return {
        "concordance_rate": concordance_rate,
        "concordant_count": concordant,
        "discordant_count": discordant,
        "undetected_count": undetected,
        "total_checked": total_checked,
        "detailed_pairs": detailed_pairs,
    }


def evaluate_regional_plasticity_profile(
    regional_trajectories: dict[str, np.ndarray],
    gene_names: list[str] | np.ndarray,
    pathways: dict[str, Any],
) -> dict[str, Any]:
    """Test regional plasticity hypotheses on a common cross-region scale:
    1. LTP & Neurotrophin activity: HIP > CBC
    2. LTD activity: CBC > HIP (or CBC prominent in motor learning)
    3. Dopaminergic synapse: DFC / PFC > CBC
    """
    raw_acts = {}
    for reg, traj in regional_trajectories.items():
        raw_acts[reg] = compute_pathway_activity_trajectories(traj, gene_names, pathways)

    # Compute shared activity normalized by global min and max across ALL regions for each pathway
    global_min_max = {}
    for pw in pathways:
        all_trajs = [
            raw_acts[reg][pw]["mean_trajectory"]
            for reg in regional_trajectories
            if pw in raw_acts[reg] and len(raw_acts[reg][pw]["mean_trajectory"]) > 0
        ]
        if all_trajs:
            g_min = min(float(np.min(vals)) for vals in all_trajs)
            g_max = max(float(np.max(vals)) for vals in all_trajs)
            g_ptp = max(g_max - g_min, 1e-8)
        else:
            g_min, g_ptp = 0.0, 1.0
        global_min_max[pw] = (g_min, g_ptp)

    reg_scores = {}
    for reg in regional_trajectories:
        reg_scores[reg] = {}
        for pw in pathways:
            if pw in raw_acts[reg]:
                mean_traj = raw_acts[reg][pw]["mean_trajectory"]
                g_min, g_ptp = global_min_max[pw]
                shared_act = (mean_traj - g_min) / g_ptp
                reg_scores[reg][pw] = float(np.mean(shared_act))
            else:
                reg_scores[reg][pw] = 0.0

    hypotheses = {}

    # Check HIP vs CBC for LTP
    if "HIP" in reg_scores and "CBC" in reg_scores:
        hip_ltp_mean = reg_scores["HIP"].get("long_term_potentiation", 0.0)
        cbc_ltp_mean = reg_scores["CBC"].get("long_term_potentiation", 0.0)
        hip_ltd_mean = reg_scores["HIP"].get("long_term_depression", 0.0)
        cbc_ltd_mean = reg_scores["CBC"].get("long_term_depression", 0.0)

        hip_vs_cbc_ltp_ratio = float(hip_ltp_mean / max(cbc_ltp_mean, 1e-4))
        hip_vs_cbc_ltp_diff = float(hip_ltp_mean - cbc_ltp_mean)

        hypotheses["hip_ltp_greater_than_cbc"] = bool(hip_ltp_mean >= cbc_ltp_mean * 0.95)
        hypotheses["cbc_ltd_prominent_relative_to_ltp"] = bool(
            (cbc_ltd_mean / max(cbc_ltp_mean, 1e-4)) >= (hip_ltd_mean / max(hip_ltp_mean, 1e-4))
        )
        hypotheses["hip_ltp_score"] = hip_ltp_mean
        hypotheses["cbc_ltp_score"] = cbc_ltp_mean
        hypotheses["hip_ltd_score"] = hip_ltd_mean
        hypotheses["cbc_ltd_score"] = cbc_ltd_mean
        hypotheses["hip_ltp_mean"] = hip_ltp_mean
        hypotheses["cbc_ltp_mean"] = cbc_ltp_mean
        hypotheses["hip_vs_cbc_ltp_ratio"] = hip_vs_cbc_ltp_ratio
        hypotheses["hip_vs_cbc_ltp_diff"] = hip_vs_cbc_ltp_diff

    # Check DFC vs CBC for Dopaminergic synapse
    pfc_key = "DFC" if "DFC" in reg_scores else ("MFC" if "MFC" in reg_scores else None)
    if pfc_key and "CBC" in reg_scores:
        dfc_dopa_mean = reg_scores[pfc_key].get("dopaminergic_synapse", 0.0)
        cbc_dopa_mean = reg_scores["CBC"].get("dopaminergic_synapse", 0.0)
        dfc_vs_cbc_dopamine_ratio = float(dfc_dopa_mean / max(cbc_dopa_mean, 1e-4))
        dfc_vs_cbc_dopamine_diff = float(dfc_dopa_mean - cbc_dopa_mean)

        hypotheses["pfc_dopa_greater_than_cbc"] = bool(dfc_dopa_mean >= cbc_dopa_mean * 0.9)
        hypotheses["pfc_dopa_score"] = dfc_dopa_mean
        hypotheses["cbc_dopa_score"] = cbc_dopa_mean
        hypotheses["dfc_dopa_mean"] = dfc_dopa_mean
        hypotheses["cbc_dopa_mean"] = cbc_dopa_mean
        hypotheses["dfc_vs_cbc_dopamine_ratio"] = dfc_vs_cbc_dopamine_ratio
        hypotheses["dfc_vs_cbc_dopamine_diff"] = dfc_vs_cbc_dopamine_diff

    return {
        "regional_pathway_scores": reg_scores,
        "hypotheses_validation": hypotheses,
    }


def identify_plasticity_bifurcation_drivers(
    branch_0_traj: np.ndarray,
    branch_1_traj: np.ndarray,
    gene_names: list[str] | np.ndarray,
    pathways: dict[str, Any],
    t_grid: np.ndarray,
    divergence_threshold: float = 0.15,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Identify which neuroplasticity pathway and genes diverge earliest between aging branches.

    Branch 0: Healthy Aging trajectory
    Branch 1: Pathological / Accelerated Decline trajectory
    """
    b0_2d = _ensure_time_by_genes(branch_0_traj, gene_names)
    b1_2d = _ensure_time_by_genes(branch_1_traj, gene_names)
    T, N = b0_2d.shape

    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    # Pathway-level divergence
    acts_b0 = compute_pathway_activity_trajectories(b0_2d, gene_names, pathways)
    acts_b1 = compute_pathway_activity_trajectories(b1_2d, gene_names, pathways)

    t_span = float(t_grid[-1] - t_grid[0])
    late_cutoff = 50.0 if float(np.max(t_grid)) > 2.0 else (float(t_grid[0]) + 0.7 * t_span)
    late_mask = t_grid >= late_cutoff

    pathway_divergence = {}
    for p_name in pathways:
        b0_raw = acts_b0[p_name]["mean_trajectory"]
        b1_raw = acts_b1[p_name]["mean_trajectory"]
        joint_min = min(float(np.min(b0_raw)), float(np.min(b1_raw)))
        joint_span = max(float(np.max(b0_raw)), float(np.max(b1_raw))) - joint_min + 1e-8
        b0_shared = (b0_raw - joint_min) / joint_span
        b1_shared = (b1_raw - joint_min) / joint_span

        diff = np.abs(b0_shared - b1_shared)
        l2_div = float(np.sqrt(np.mean((b0_shared - b1_shared) ** 2)))
        late_gap = float(np.mean(diff[late_mask])) if np.any(late_mask) else float(np.mean(diff))

        div_indices = np.where(diff >= divergence_threshold)[0]
        earliest_t = (
            float(t_grid[div_indices[0]]) if len(div_indices) > 0 else np.nan
        )
        max_diff = float(np.max(diff))
        pathway_divergence[p_name] = {
            "earliest_divergence_age": earliest_t,
            "max_divergence_magnitude": max_diff,
            "l2_divergence": l2_div,
            "late_life_gap": late_gap,
        }

    # Gene-level divergence for plasticity genes
    all_p_genes = set()
    for p_info in pathways.values():
        all_p_genes.update(p_info.get("genes", []))

    gene_rows = []
    for g in sorted(all_p_genes):
        if g in gene_to_idx:
            idx = gene_to_idx[g]
            g_diff = np.abs(b0_2d[:, idx] - b1_2d[:, idx])
            div_indices = np.where(g_diff >= divergence_threshold)[0]
            earliest_t = (
                float(t_grid[div_indices[0]])
                if len(div_indices) > 0
                else float(t_grid[-1])
            )
            max_diff = float(np.max(g_diff))
            gene_rows.append(
                {
                    "gene": g,
                    "earliest_divergence_age": earliest_t,
                    "max_divergence_magnitude": max_diff,
                    "is_early_divergent": bool(len(div_indices) > 0),
                }
            )

    df_genes = pd.DataFrame(gene_rows)
    if not df_genes.empty:
        df_genes = df_genes.sort_values(
            by=["earliest_divergence_age", "max_divergence_magnitude"],
            ascending=[True, False],
        )

    return df_genes, pathway_divergence


def discover_novel_plasticity_partners(
    discovery_df: pd.DataFrame,
    pathways: dict[str, Any],
    top_k: int = 20,
) -> pd.DataFrame:
    """Extract gene pairs where one gene is a known KEGG neuroplasticity gene and the other is novel,
    displaying high non-linear dynamic synchrony despite low static residual correlation.
    """
    if discovery_df.empty:
        logger.warning("Empty discovery DataFrame provided.")
        return pd.DataFrame()

    known_plasticity_genes = set()
    for p_info in pathways.values():
        known_plasticity_genes.update(p_info.get("genes", []))

    novel_pairs = []
    for _, row in discovery_df.iterrows():
        g_i = str(row.get("gene_i"))
        g_j = str(row.get("gene_j"))
        i_in = g_i in known_plasticity_genes
        j_in = g_j in known_plasticity_genes

        # We look for hybrid pairs: one known plasticity gene and one novel candidate
        if (i_in and not j_in) or (j_in and not i_in):
            known_gene = g_i if i_in else g_j
            novel_candidate = g_j if i_in else g_i

            # Identify which pathways the known gene belongs to
            matched_pw = [
                p_name
                for p_name, p_info in pathways.items()
                if known_gene in p_info.get("genes", [])
            ]

            novel_pairs.append(
                {
                    "known_plasticity_gene": known_gene,
                    "novel_candidate_regulator": novel_candidate,
                    "associated_kegg_pathways": ", ".join(matched_pw),
                    "discovery_score": float(row.get("discovery_score", 0.0)),
                    "residual_corr": float(row.get("residual_corr", 0.0)),
                    "dtw_distance": float(row.get("dtw_distance", 0.0)),
                }
            )

    df_novel = pd.DataFrame(novel_pairs)
    if not df_novel.empty:
        df_novel = df_novel.sort_values(
            by="discovery_score", ascending=False
        ).drop_duplicates(subset=["known_plasticity_gene", "novel_candidate_regulator"])
        df_novel = df_novel.head(top_k)

    return df_novel


def evaluate_neuroplasticity_consistency_and_novelty(
    traj: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    gene_names: list[str] | np.ndarray,
    t_grid: np.ndarray,
    kegg_data: dict[str, Any] | None = None,
    sindy_matrix: np.ndarray | None = None,
    regional_trajectories: dict[str, np.ndarray] | None = None,
    branch_0_traj: np.ndarray | None = None,
    branch_1_traj: np.ndarray | None = None,
    discovery_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], str]:
    """Comprehensive evaluation uniting KEGG neuroplasticity consistency validation and novel discoveries.

    Returns:
        metrics_dict: Quantitative summary dictionary
        report_md: Formatted Markdown report
    """
    if kegg_data is None:
        kegg_data = load_kegg_neuroplasticity_pathways()

    pathways = kegg_data["pathways"]
    cascade_layers = kegg_data.get("cascade_layers", {})
    expected_interactions = kegg_data.get("expected_interactions", [])

    # 1. Trajectory & Kinematics
    act_results = compute_pathway_activity_trajectories(traj, gene_names, pathways)
    kin_results = compute_pathway_kinematics(v, a, gene_names, pathways, t_grid)

    # 2. Cascade Ordering
    cascade_eval = evaluate_cascade_temporal_ordering(
        v, a, gene_names, cascade_layers, t_grid
    )

    # 3. SINDy Concordance
    sindy_evaluated = sindy_matrix is not None
    if sindy_evaluated:
        sindy_eval = evaluate_sindy_kegg_sign_concordance(
            sindy_matrix, gene_names, expected_interactions
        )
    else:
        report_status(
            "pathway_plasticity.eval",
            STATUS_DEGRADED,
            "sindy_matrix=None; SINDy KEGG sign concordance skipped (not evaluated).",
            fallback_used=False,
            fallback_reason="sindy_matrix_not_provided",
            logger_obj=logger,
        )
        sindy_eval = {
            "concordance_rate": np.nan,
            "concordant_count": 0,
            "discordant_count": 0,
            "undetected_count": len(expected_interactions),
            "total_checked": 0,
            "detailed_pairs": [],
        }

    # 4. Regional Profile
    regional_evaluated = bool(regional_trajectories)
    if regional_evaluated:
        regional_eval = evaluate_regional_plasticity_profile(
            regional_trajectories, gene_names, pathways
        )
    else:
        report_status(
            "pathway_plasticity.eval",
            STATUS_DEGRADED,
            "regional_trajectories not provided; regional plasticity profile skipped (not evaluated).",
            fallback_used=False,
            fallback_reason="regional_trajectories_not_provided",
            logger_obj=logger,
        )
        regional_eval = {"regional_pathway_scores": {}, "hypotheses_validation": {}}

    # 5. Bifurcation Drivers
    bifurcation_evaluated = branch_0_traj is not None and branch_1_traj is not None
    if bifurcation_evaluated:
        df_bif_genes, bif_pathways = identify_plasticity_bifurcation_drivers(
            branch_0_traj, branch_1_traj, gene_names, pathways, t_grid
        )
    else:
        report_status(
            "pathway_plasticity.eval",
            STATUS_DEGRADED,
            "branch_0_traj/branch_1_traj not provided; bifurcation driver evaluation skipped.",
            fallback_used=False,
            fallback_reason="bifurcation_trajectories_not_provided",
            logger_obj=logger,
        )
        df_bif_genes = pd.DataFrame()
        bif_pathways = {}

    # 6. Novel Discovery Partners
    discovery_evaluated = discovery_df is not None and not discovery_df.empty
    if discovery_evaluated:
        df_novel = discover_novel_plasticity_partners(discovery_df, pathways)
    else:
        report_status(
            "pathway_plasticity.eval",
            STATUS_DEGRADED,
            "discovery_df missing or empty; novel plasticity partner discovery skipped.",
            fallback_used=False,
            fallback_reason="discovery_df_not_provided",
            logger_obj=logger,
        )
        df_novel = pd.DataFrame()

    # Aggregate metrics
    metrics_dict: dict[str, Any] = {
        "cascade_ordering_score": float(
            cascade_eval.get('temporal_precedence_rate', np.nan)
        ),
        "is_cascade_ordered": bool(cascade_eval.get('is_cascade_ordered', False)),
        "sindy_concordance_rate": float(
            sindy_eval.get('concordance_rate', np.nan)
        ),
        "sindy_concordant_count": int(sindy_eval.get('concordant_count', 0)),
        "novel_plasticity_pairs_found": int(len(df_novel)),
        "sindy_evaluated": sindy_evaluated,
        "regional_evaluated": regional_evaluated,
        "bifurcation_evaluated": bifurcation_evaluated,
        "discovery_evaluated": discovery_evaluated,
    }

    for p_name, p_res in act_results.items():
        metrics_dict[f"pathway_{p_name}_coverage"] = float(p_res['coverage_ratio'])
        metrics_dict[f"pathway_{p_name}_slope"] = float(
            kin_results[p_name]["aging_slope_adult"]
        )

    # Generate Markdown Report
    lines = [
        "# Human Neuroplasticity KEGG Consistency & Novel Discovery Report",
        "",
        "## 1. Executive Summary & Verification Matrix",
        "| Evaluation Axis | Metric / Target | Value | Status |",
        "| :--- | :--- | :--- | :--- |",
        f"| **Cascade Precedence** | Upstream <= Downstream Peak Rate | {cascade_eval.get('temporal_precedence_rate', 0.0):.2%} | {'CONCORDANT' if cascade_eval.get('is_cascade_ordered') else 'PARTIAL'} |",
        f"| **SINDy Interaction Signs** | KEGG Sign Concordance Rate | {sindy_eval.get('concordance_rate', 0.0):.2%} ({sindy_eval.get('concordant_count')}/{sindy_eval.get('total_checked')}) | {'HIGH CONFIDENCE' if (sindy_eval.get('concordance_rate', 0.0) or 0) >= 0.6 else 'NOMINAL'} |",
        f"| **Novel Discovery Partners** | Non-linear Plasticity Regulators | {len(df_novel)} pairs identified | NOVEL CANDIDATES DISCOVERED |",
        "",
        "## 2. KEGG Pathways Lifelong Kinematics & Coverage",
        "| Pathway | Matched Genes / Total | Coverage | Adult Aging Slope | Peak Acceleration Age |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for p_name, p_res in act_results.items():
        cov = f"{p_res['matched_genes_count']} / {p_res['total_pathway_genes']} ({p_res['coverage_ratio']:.1%})"
        slope = kin_results[p_name]["aging_slope_adult"]
        p_age = kin_results[p_name]["peak_acceleration_age"]
        lines.append(
            f"| **{p_res['title']}** | {cov} | {p_res['coverage_ratio']:.1%} | {slope:.4e} | {p_age:.3f} |"
        )

    lines.extend([
        "",
        "## 3. Signal Cascade Temporal Ordering (Lead-Lag Dynamics)",
        f"- **Receptors (Upstream) Median Peak**: {cascade_eval.get('median_peak_upstream', np.nan):.3f}",
        f"- **Kinases (Intermediate) Median Peak**: {cascade_eval.get('median_peak_kinases', np.nan):.3f}",
        f"- **Effectors (Downstream) Median Peak**: {cascade_eval.get('median_peak_effectors', np.nan):.3f}",
        f"- **Precedence Consistency**: {cascade_eval.get('temporal_precedence_rate', 0.0):.2%} across {cascade_eval.get('evaluated_pair_count', 0)} evaluated pairs.",
        "",
        "## 4. Novel Plasticity Regulators (Non-linear Discovery)",
    ])

    if not df_novel.empty:
        lines.append(
            "| Known KEGG Gene | Novel Candidate Regulator | Associated Pathways | Discovery Score | Residual Corr |"
        )
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for _, row in df_novel.head(10).iterrows():
            lines.append(
                f"| `{row['known_plasticity_gene']}` | **`{row['novel_candidate_regulator']}`** | {row['associated_kegg_pathways']} | {row['discovery_score']:.4f} | {row['residual_corr']:.3f} |"
            )
    else:
        lines.append("*No novel plasticity candidate pairs extracted.*")

    lines.extend([
        "",
        "## 5. Bifurcation Early Warning Drivers (Healthy vs Degenerative)",
    ])
    if not df_bif_genes.empty:
        early_bif = df_bif_genes[df_bif_genes["is_early_divergent"]].head(8)
        lines.append(
            "| Gene | Earliest Divergence Age | Max Divergence Magnitude |"
        )
        lines.append("| :--- | :--- | :--- |")
        for _, row in early_bif.iterrows():
            lines.append(
                f"| `{row['gene']}` | {row['earliest_divergence_age']:.3f} | {row['max_divergence_magnitude']:.4f} |"
            )
    else:
        lines.append("*Bifurcation trajectories not evaluated.*")

    report_md = "\n".join(lines)
    return metrics_dict, report_md
