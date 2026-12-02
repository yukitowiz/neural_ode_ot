"""Pillar C: Regulatory prior enrichment audit & In-Silico TF clamp perturbation sensitivity.

Implements:
1. Curated offline neuroplasticity & aging transcriptional regulatory edges.
2. Regulatory prior network loading and incidence matrix construction.
3. Permutation-based enrichment evaluation against learned dynamical / Jacobian / precedence scores.
4. Continuous-time in-silico TF clamp perturbation and rejuvenation trajectory rollout.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchdiffeq import odeint

from pipeline.core.models import (
    BranchedVectorFieldNet,
    ConditionedAutoencoder,
    ConditionedTimeAwareAutoencoder,
    ConditionedTimeAwareMLPAutoencoder,
    ConditionedTimeAwareTransformer,
    ConditionedVectorFieldNet,
    NeuralSDE,
    PHOENIX_ODEFunc,
    RobustCellAutoencoder,
    TimeAwareAutoencoder,
    TimeAwareMLPAutoencoder,
    TimeAwareTransformer,
    VariationalAutoencoder,
    VectorFieldNet,
)
from pipeline.core.ot import transform_to_log_age
from pipeline.utils.status import (
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NORMAL,
    STATUS_SKIPPED,
    report_status,
)

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# 1. Curated Transcriptional Regulatory Prior Targets
# -----------------------------------------------------------------------------

CURATED_NEUROPLASTICITY_TF_TARGETS: dict[str, list[str]] = {
    "CREB1": [
        "BDNF",
        "ARC",
        "FOS",
        "EGR1",
        "NR4A1",
        "NR4A2",
        "VGF",
        "SST",
        "SYN1",
        "GRIN2B",
        "CAMK4",
        "NTRK2",
    ],
    "EGR1": [
        "ARC",
        "SYN1",
        "SYN2",
        "PSD95",
        "DLG4",
        "GABRA1",
        "BDNF",
        "SNAP25",
        "SYP",
    ],
    "FOS": ["BDNF", "ARC", "NPTX2", "VGF", "EGR1", "JUN", "HOMER1"],
    "JUN": ["FOS", "BDNF", "MMP9", "GAP43", "ATF3"],
    "NPAS4": ["BDNF", "NPTX2", "GAD1", "GAD2", "FOS", "ARC", "RGS4"],
    "MEF2C": ["ARC", "BDNF", "HOMER1", "SYNGAP1", "KCNA1", "GRIA1", "PCDH10"],
    "REST": [
        "SYN1",
        "SYP",
        "SNAP25",
        "BDNF",
        "GRIN1",
        "SCN2A",
        "KCC2",
        "SLC12A5",
        "CHGA",
    ],
    "NFKB1": ["C1QA", "C1QB", "TNF", "IL1B", "CCL2", "GFAP", "BDNF"],
    "STAT3": ["GFAP", "AQP4", "SOCS3", "C3", "SERPINA3", "VIM"],
    "FOXO3": ["SOD2", "CAT", "GADD45A", "PINK1", "BNIP3", "BCL2L11"],
    "NR3C1": ["FKBP5", "TSC22D3", "SGK1", "PER1", "BDNF"],
    "SOX2": ["NES", "PAX6", "NOTCH1", "HES5", "FABP7"],
}


# -----------------------------------------------------------------------------
# 2. Regulatory Prior Loading & Incidence Matrix
# -----------------------------------------------------------------------------


def _load_tf_symbols_from_file(file_path: str) -> set[str]:
    """Load human TF symbols from file (TSV/CSV with header or plain 1-per-line)."""
    if not file_path or not os.path.exists(file_path):
        report_status(
            "perturbation.load_tf_symbols",
            STATUS_DEGRADED,
            f"TF reference file not found at '{file_path}'; returning empty file TF set.",
            fallback_used=True,
            fallback_reason="missing_tf_file",
            logger_obj=logger,
        )
        return set()

    # Attempt structured table parse
    try:
        sep = "\t" if (file_path.endswith(".txt") or file_path.endswith(".tsv")) else None
        try:
            df = pd.read_csv(file_path, sep=sep, engine="python" if sep is None else "c")
        except Exception as parse_err:
            logger.warning(f"Primary table parse of {file_path} failed ({parse_err}); retrying auto-sep.")
            df = pd.read_csv(file_path, sep=None, engine="python")

        cols_lower = {str(c).strip().lower(): c for c in df.columns}
        sym_col = None
        for cand in ["hgnc symbol", "symbol", "gene_name", "gene", "tf", "tf_name"]:
            if cand in cols_lower:
                sym_col = cols_lower[cand]
                break

        if sym_col is not None:
            if "is tf?" in cols_lower:
                tf_flag_col = cols_lower["is tf?"]
                mask = df[tf_flag_col].astype(str).str.strip().str.lower() == "yes"
                if mask.sum() > 0:
                    df = df[mask]
            extracted = df[sym_col].dropna().astype(str).str.strip()
            symbols = {s for s in extracted if s and s.lower() != "nan"}
            if len(symbols) > 0:
                report_status(
                    "perturbation.load_tf_symbols",
                    STATUS_NORMAL,
                    f"Loaded {len(symbols)} TF symbols from '{file_path}'.",
                    logger_obj=logger,
                )
                return symbols
    except Exception as e:
        report_status(
            "perturbation.load_tf_symbols",
            STATUS_DEGRADED,
            f"Structured read of '{file_path}' failed ({e}); falling back to line-by-line parser.",
            fallback_used=True,
            fallback_reason="structured_tf_parse_failed",
            logger_obj=logger,
        )

    # Fallback: line-by-line reading
    symbols = set()
    try:
        with open(file_path, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                tokens = [t.strip() for t in s.replace(",", "\t").split("\t") if t.strip()]
                if len(tokens) >= 3 and tokens[1].startswith("ENSG"):
                    symbols.add(tokens[2])
                elif tokens:
                    symbols.add(tokens[0])
    except Exception as e:
        report_status(
            "perturbation.load_tf_symbols",
            STATUS_DEGRADED,
            f"Fallback line-by-line reading of '{file_path}' failed: {e}",
            fallback_used=True,
            fallback_reason="tf_file_read_error",
            logger_obj=logger,
        )
        return set()

    if len(symbols) == 0:
        report_status(
            "perturbation.load_tf_symbols",
            STATUS_DEGRADED,
            f"Parsed 0 TF symbols from '{file_path}'.",
            fallback_used=True,
            fallback_reason="empty_tf_file",
            logger_obj=logger,
        )
    else:
        report_status(
            "perturbation.load_tf_symbols",
            STATUS_NORMAL,
            f"Loaded {len(symbols)} TF symbols via line-by-line parse from '{file_path}'.",
            logger_obj=logger,
        )

    return symbols


def load_curated_regulatory_priors(
    eval_gene_names: list[str],
    tf_list_path: str = "data/DatabaseExtract_v_1.01.txt",
    pathways: dict[str, Any] | None = None,
    custom_tf_targets: dict[str, list[str]] | None = None,
    allow_tf_all_targets_fallback: bool = False,
) -> dict[str, Any]:
    """Load TF symbols and build binary prior adjacency matrix over eval_gene_names.

    Args:
        eval_gene_names: List of M gene symbols evaluated.
        tf_list_path: Path to database TF extract (e.g. Lambert et al. 2018).
        pathways: KEGG / custom pathway dict mapping pathway names to gene lists or dicts.
        custom_tf_targets: Optional custom dict mapping TF symbol -> target gene list.
        allow_tf_all_targets_fallback: Opt-in flag allowing fallback where all off-diagonal
            edges from known TFs are marked as 1.0 when 0 curated/pathway edges match.

    Returns:
        dict with prior_adj, is_tf_mask, tf_symbols, and status provenance metadata.
    """
    file_tfs = _load_tf_symbols_from_file(tf_list_path)
    curated_tfs = set(CURATED_NEUROPLASTICITY_TF_TARGETS.keys())
    custom_tfs = set(custom_tf_targets.keys()) if custom_tf_targets else set()

    all_tfs = file_tfs | curated_tfs | custom_tfs
    all_tfs_upper = {t.upper() for t in all_tfs}

    M = len(eval_gene_names)
    if M == 0:
        report_status(
            "perturbation.load_curated_regulatory_priors",
            STATUS_SKIPPED,
            "eval_gene_names is empty (M=0); returning empty prior matrix.",
            fallback_used=False,
            fallback_reason="empty_eval_gene_names",
            logger_obj=logger,
        )
        return {
            "prior_adj": np.zeros((0, 0), dtype=np.float32),
            "is_tf_mask": np.zeros(0, dtype=bool),
            "tf_symbols": all_tfs,
            "status": STATUS_SKIPPED,
            "prior_mode": "empty",
            "fallback_used": False,
            "fallback_reason": "empty_eval_gene_names",
            "n_prior_edges": 0,
            "tf_file_loaded": bool(file_tfs),
            "n_file_tfs": len(file_tfs),
        }

    is_tf_mask = np.array(
        [(g in all_tfs or g.upper() in all_tfs_upper) for g in eval_gene_names],
        dtype=bool,
    )

    gene_to_idx = {g: i for i, g in enumerate(eval_gene_names)}
    gene_upper_to_idx = {g.upper(): i for i, g in enumerate(eval_gene_names)}

    def _lookup(g: str) -> int | None:
        if g in gene_to_idx:
            return gene_to_idx[g]
        g_up = g.upper()
        if g_up in gene_upper_to_idx:
            return gene_upper_to_idx[g_up]
        return None

    # Merge curated and custom target maps
    targets_map: dict[str, set[str]] = {}
    for tf, tgts in CURATED_NEUROPLASTICITY_TF_TARGETS.items():
        targets_map[tf] = set(tgts)

    if custom_tf_targets:
        for tf, tgts in custom_tf_targets.items():
            if tf in targets_map:
                targets_map[tf].update(tgts)
            else:
                targets_map[tf] = set(tgts)

    prior_adj = np.zeros((M, M), dtype=np.float32)

    # 1. Direct curated TF -> target edges
    for tf, tgts in targets_map.items():
        src_idx = _lookup(tf)
        if src_idx is not None:
            for tgt in tgts:
                dst_idx = _lookup(tgt)
                if dst_idx is not None and dst_idx != src_idx:
                    prior_adj[src_idx, dst_idx] = 1.0

    # 2. Pathway co-occurrence where source gene is a known TF
    if pathways is not None:
        pws = (
            pathways.get("pathways", pathways)
            if isinstance(pathways, dict)
            else {}
        )
        if isinstance(pws, dict):
            for p_info in pws.values():
                if isinstance(p_info, dict):
                    p_genes = p_info.get("genes", [])
                elif isinstance(p_info, (list, set, tuple)):
                    p_genes = list(p_info)
                else:
                    p_genes = []

                pw_indices = []
                for g in p_genes:
                    idx = _lookup(g)
                    if idx is not None:
                        pw_indices.append(idx)
                pw_indices = list(set(pw_indices))

                for i_idx in pw_indices:
                    if is_tf_mask[i_idx]:
                        for j_idx in pw_indices:
                            if i_idx != j_idx:
                                prior_adj[i_idx, j_idx] = 1.0

    # 3. Empty prior handling (no silent all-TF proxy by default)
    if prior_adj.sum() == 0.0 and M > 1:
        if not allow_tf_all_targets_fallback:
            report_status(
                "perturbation.load_curated_regulatory_priors",
                STATUS_DEGRADED,
                "0 curated/pathway TF->target edges matched eval_gene_names; silent all-TF fallback is disabled.",
                fallback_used=False,
                fallback_reason="no_prior_edges_matched",
                logger_obj=logger,
            )
            return {
                "prior_adj": prior_adj,
                "is_tf_mask": is_tf_mask,
                "tf_symbols": all_tfs,
                "status": "EMPTY_PRIOR",
                "prior_mode": "empty",
                "fallback_used": False,
                "fallback_reason": "no_prior_edges_matched",
                "n_prior_edges": 0,
                "tf_file_loaded": bool(file_tfs),
                "n_file_tfs": len(file_tfs),
            }
        off_diag = ~np.eye(M, dtype=bool)
        tf_origins = is_tf_mask[:, None] & off_diag
        prior_adj[tf_origins] = 1.0
        np.fill_diagonal(prior_adj, 0.0)
        n_edges = int(prior_adj.sum())
        report_status(
            "perturbation.load_curated_regulatory_priors",
            STATUS_DEGRADED,
            f"0 curated/pathway edges matched; populated {n_edges} all-TF off-diagonal proxy edges (explicit opt-in).",
            fallback_used=True,
            fallback_reason="tf_all_targets_proxy_explicitly_enabled",
            logger_obj=logger,
        )
        return {
            "prior_adj": prior_adj,
            "is_tf_mask": is_tf_mask,
            "tf_symbols": all_tfs,
            "status": STATUS_DEGRADED,
            "prior_mode": "fallback_tf_all_targets",
            "fallback_used": True,
            "fallback_reason": "tf_all_targets_proxy_explicitly_enabled",
            "n_prior_edges": n_edges,
            "tf_file_loaded": bool(file_tfs),
            "n_file_tfs": len(file_tfs),
        }

    np.fill_diagonal(prior_adj, 0.0)
    n_edges = int(prior_adj.sum())
    if n_edges == 0:
        report_status(
            "perturbation.load_curated_regulatory_priors",
            STATUS_DEGRADED,
            f"0 curated/pathway TF->target edges matched eval_gene_names (M={M}).",
            fallback_used=False,
            fallback_reason="no_prior_edges_matched",
            logger_obj=logger,
        )
        return {
            "prior_adj": prior_adj,
            "is_tf_mask": is_tf_mask,
            "tf_symbols": all_tfs,
            "status": "EMPTY_PRIOR",
            "prior_mode": "empty",
            "fallback_used": False,
            "fallback_reason": "no_prior_edges_matched",
            "n_prior_edges": 0,
            "tf_file_loaded": bool(file_tfs),
            "n_file_tfs": len(file_tfs),
        }

    report_status(
        "perturbation.load_curated_regulatory_priors",
        STATUS_NORMAL,
        f"Loaded {n_edges} TF->target prior edges across M={M} genes",
        logger_obj=logger,
    )
    return {
        "prior_adj": prior_adj,
        "is_tf_mask": is_tf_mask,
        "tf_symbols": all_tfs,
        "status": STATUS_NORMAL,
        "prior_mode": "curated_and_pathway",
        "fallback_used": False,
        "fallback_reason": None,
        "n_prior_edges": n_edges,
        "tf_file_loaded": bool(file_tfs),
        "n_file_tfs": len(file_tfs),
    }


# -----------------------------------------------------------------------------
# 3. Regulatory Prior Enrichment Audit
# -----------------------------------------------------------------------------


def evaluate_regulatory_prior_enrichment(
    score_matrix: np.ndarray,
    eval_gene_names: list[str],
    tf_list_path: str = "data/DatabaseExtract_v_1.01.txt",
    pathways: dict[str, Any] | None = None,
    custom_tf_targets: dict[str, list[str]] | None = None,
    top_k: int = 50,
    n_permutations: int = 1000,
    seed: int = 42,
    allow_tf_all_targets_fallback: bool = False,
) -> dict[str, Any]:
    """Permutation test assessing whether top dynamical edges are enriched for known regulatory priors.

    Args:
        score_matrix: (M, M) matrix where row i -> col j represents gene_i driving gene_j.
        eval_gene_names: List of M gene symbols.
        tf_list_path: Path to TF reference extract.
        pathways: Pathway definitions dict.
        custom_tf_targets: Custom TF -> targets mapping.
        top_k: Maximum number of top directed edges evaluated.
        n_permutations: Number of node-label random permutations.
        seed: Random seed for deterministic reproducibility.
        allow_tf_all_targets_fallback: Forwarded to load_curated_regulatory_priors.

    Returns:
        dict with enrichment metrics and structured status provenance.
    """
    M = len(eval_gene_names)
    prior_info = load_curated_regulatory_priors(
        eval_gene_names=eval_gene_names,
        tf_list_path=tf_list_path,
        pathways=pathways,
        custom_tf_targets=custom_tf_targets,
        allow_tf_all_targets_fallback=allow_tf_all_targets_fallback,
    )
    prior_adj = prior_info["prior_adj"]
    is_tf_mask = prior_info["is_tf_mask"]

    if M < 3 or prior_adj.sum() == 0.0:
        report_status(
            "perturbation.evaluate_regulatory_prior_enrichment",
            STATUS_SKIPPED,
            f"Skipping regulatory prior enrichment (M={M}, n_prior_edges={int(prior_adj.sum())}); returning NaN metrics.",
            fallback_used=False,
            fallback_reason="insufficient_genes_or_empty_prior",
            logger_obj=logger,
        )
        return {
            "prior_precision_at_k": float("nan"),
            "prior_expected_precision_null": float("nan"),
            "prior_fold_enrichment": float("nan"),
            "prior_permutation_pvalue": float("nan"),
            "tf_source_fraction_top_k": float("nan"),
            "n_prior_edges": 0,
            "prior_mode": prior_info["prior_mode"],
            "status": STATUS_SKIPPED,
            "fallback_used": bool(prior_info["fallback_used"]),
            "fallback_reason": "insufficient_genes_or_empty_prior",
        }

    # Prepare non-negative off-diagonal score matrix
    scores = np.abs(np.nan_to_num(score_matrix, nan=0.0)).copy()
    np.fill_diagonal(scores, 0.0)

    # Select top K off-diagonal directed edges
    off_diag_mask = ~np.eye(M, dtype=bool)
    all_rows, all_cols = np.where(off_diag_mask)
    all_scores = scores[all_rows, all_cols]

    total_off_diag = len(all_scores)
    K = min(top_k, max(1, total_off_diag // 4))

    order = np.argsort(-all_scores)
    top_indices = order[:K]
    top_rows = all_rows[top_indices]
    top_cols = all_cols[top_indices]

    obs_hits = float(prior_adj[top_rows, top_cols].sum())
    obs_prec = float(obs_hits / K)
    tf_source_fraction_top_k = float(is_tf_mask[top_rows].mean())

    # Fast deterministic permutation test
    rng = np.random.default_rng(seed)
    null_hits = np.zeros(n_permutations, dtype=np.float32)

    for p in range(n_permutations):
        perm = rng.permutation(M)
        null_hits[p] = prior_adj[perm[top_rows], perm[top_cols]].sum()

    null_mean = float(null_hits.mean()) / float(K)
    fold_enrichment = float((obs_prec + 1e-6) / (null_mean + 1e-6))
    p_val = float((1.0 + np.sum(null_hits >= obs_hits)) / (1.0 + n_permutations))

    n_prior_edges = int(prior_adj.sum())
    enr_status = STATUS_DEGRADED if prior_info["fallback_used"] else STATUS_NORMAL
    report_status(
        "perturbation.evaluate_regulatory_prior_enrichment",
        enr_status,
        (
            f"Evaluated regulatory prior enrichment: M={M}, K={K}, "
            f"n_prior_edges={n_prior_edges}, fold={fold_enrichment:.3f}, p={p_val:.4g}"
        ),
        fallback_used=bool(prior_info["fallback_used"]),
        fallback_reason=prior_info["fallback_reason"],
        logger_obj=logger,
    )
    return {
        "prior_precision_at_k": float(obs_prec),
        "prior_expected_precision_null": float(null_mean),
        "prior_fold_enrichment": float(fold_enrichment),
        "prior_permutation_pvalue": float(p_val),
        "tf_source_fraction_top_k": float(tf_source_fraction_top_k),
        "n_prior_edges": n_prior_edges,
        "prior_mode": prior_info["prior_mode"],
        "status": enr_status,
        "fallback_used": bool(prior_info["fallback_used"]),
        "fallback_reason": prior_info["fallback_reason"],
    }


# -----------------------------------------------------------------------------
# 4. In-Silico TF Clamp Perturbation & Rejuvenation Rollout
# -----------------------------------------------------------------------------


def _encode_cells(
    ae: nn.Module | None,
    x: torch.Tensor,
    t: torch.Tensor,
    condition: torch.Tensor | None = None,
    device: str = "cpu",
) -> torch.Tensor:
    """Safely encode expression profiles across all Autoencoder architectures."""
    if ae is None:
        return x.to(device)

    ae.eval()
    x = x.to(device)
    t = t.to(device)
    cond = condition.to(device) if condition is not None else None

    # Variational Autoencoder
    if isinstance(ae, VariationalAutoencoder) or hasattr(ae, "fc_mu"):
        res = ae.encode(x)
        if isinstance(res, tuple):
            mu, _ = res
            return mu
        return res

    is_trans = isinstance(
        ae,
        (
            TimeAwareAutoencoder,
            TimeAwareTransformer,
            TimeAwareMLPAutoencoder,
            ConditionedTimeAwareAutoencoder,
            ConditionedTimeAwareTransformer,
            ConditionedTimeAwareMLPAutoencoder,
        ),
    )
    is_cond = isinstance(
        ae,
        (
            ConditionedAutoencoder,
            ConditionedTimeAwareAutoencoder,
            ConditionedTimeAwareTransformer,
            ConditionedTimeAwareMLPAutoencoder,
        ),
    )

    if is_cond and cond is None:
        report_status(
            "perturbation.condition_fallback",
            STATUS_DEGRADED,
            "Conditioned model invoked with condition=None; using zero condition tensor",
            fallback_used=True,
            fallback_reason="missing_condition_zero_tensor",
            logger_obj=logger,
        )
        c_dim = getattr(ae, "condition_dim", 1)
        cond = torch.zeros(x.shape[0], c_dim, device=device, dtype=x.dtype)

    if is_trans:
        xt_3d = x.unsqueeze(0)
        tt_3d = t.view(1, -1, 1) if t.ndim < 3 else t
        if is_cond:
            ct_3d = cond.unsqueeze(0) if cond.ndim == 2 else cond
            z = ae.encode(xt_3d, tt_3d, ct_3d)
        else:
            z = ae.encode(xt_3d, tt_3d)
        if z.ndim == 3 and z.shape[0] == 1:
            z = z.squeeze(0)
        return z
    else:
        tt = t.unsqueeze(-1) if t.ndim == 1 else t
        if is_cond:
            return ae.encode(x, cond)
        else:
            return ae.encode(x, tt)


def _decode_latent(
    ae: nn.Module | None,
    z: torch.Tensor,
    condition: torch.Tensor | None = None,
    device: str = "cpu",
) -> torch.Tensor:
    """Safely decode latent representations back to expression space."""
    if ae is None:
        return z.to(device)

    ae.eval()
    z = z.to(device)
    cond = condition.to(device) if condition is not None else None

    is_cond = isinstance(
        ae,
        (
            ConditionedAutoencoder,
            ConditionedTimeAwareAutoencoder,
            ConditionedTimeAwareTransformer,
            ConditionedTimeAwareMLPAutoencoder,
        ),
    )
    if is_cond:
        if cond is None:
            report_status(
                "perturbation.condition_fallback",
                STATUS_DEGRADED,
                "Conditioned model invoked with condition=None; using zero condition tensor",
                fallback_used=True,
                fallback_reason="missing_condition_zero_tensor",
                logger_obj=logger,
            )
            c_dim = getattr(ae, "condition_dim", 1)
            cond = torch.zeros(z.shape[-2], c_dim, device=device, dtype=z.dtype)
        if z.ndim == 3 and cond.ndim == 2:
            cond = cond.unsqueeze(0).expand(z.shape[0], -1, -1)
        return ae.decode(z, cond)
    return ae.decode(z)


def _integrate_node(
    node: nn.Module,
    z0: torch.Tensor,
    t_grid: torch.Tensor,
    condition: torch.Tensor | None = None,
    device: str = "cpu",
    max_dt: float | None = None,
) -> torch.Tensor:
    """Safely integrate latent vector fields using RK4."""
    node.eval()
    z0 = z0.to(device)
    t_grid = t_grid.to(device)
    c_dev = condition.to(device) if condition is not None else None

    if isinstance(node, BranchedVectorFieldNet) or hasattr(node, "branch_vfs"):
        has_cond = getattr(node, "condition_dim", None) is not None and c_dev is not None
        if has_cond:
            def runner(t, z):
                v0 = node(t, z, condition=c_dev, branch_idx=0)
                v1 = node(t, z, condition=c_dev, branch_idx=1)
                return 0.5 * (v0 + v1)
        else:
            def runner(t, z):
                v0 = node(t, z, branch_idx=0)
                v1 = node(t, z, branch_idx=1)
                return 0.5 * (v0 + v1)
    elif hasattr(node, "drift"):
        has_cond = getattr(node, "condition_dim", None) is not None and c_dev is not None
        if has_cond:
            runner = lambda t, z: node.drift(t, z, condition=c_dev)
        else:
            runner = lambda t, z: node.drift(t, z)
    elif isinstance(node, NeuralSDE):
        has_cond = getattr(node, "condition_dim", None) is not None and c_dev is not None
        if has_cond:
            runner = lambda t, z: node.drift_net(t, z, c_dev)
        else:
            runner = lambda t, z: node.drift_net(t, z)
    elif isinstance(node, ConditionedVectorFieldNet):
        if c_dev is None:
            report_status(
                "perturbation.condition_fallback",
                STATUS_DEGRADED,
                "Conditioned model invoked with condition=None; using zero condition tensor",
                fallback_used=True,
                fallback_reason="missing_condition_zero_tensor",
                logger_obj=logger,
            )
            c_dev = torch.zeros(z0.shape[0], node.condition_dim, device=device, dtype=z0.dtype)
        runner = lambda t, z: node(t, z, c_dev)
    elif isinstance(node, PHOENIX_ODEFunc):
        runner = lambda t, z: node(t, z)
    elif hasattr(node, "forward"):
        import inspect

        sig = inspect.signature(node.forward)
        if "condition" in sig.parameters and c_dev is not None:
            runner = lambda t, z: node(t, z, condition=c_dev)
        else:
            runner = lambda t, z: node(t, z)
    else:
        runner = node

    options = {"step_size": float(max_dt)} if max_dt is not None else None
    return odeint(runner, z0, t_grid, method="rk4", options=options)


def run_insilico_tf_perturbation(
    ae_model: nn.Module,
    node_model: nn.Module,
    x_obs: torch.Tensor,
    t_obs: torch.Tensor,
    t_continuous: torch.Tensor,
    gene_names: list[str],
    pathways: dict[str, Any] | None = None,
    tf_list_path: str = "data/DatabaseExtract_v_1.01.txt",
    conditions: torch.Tensor | None = None,
    perturbation_age: float = 40.0,
    young_age_window: tuple[float, float] = (20.0, 30.0),
    top_n_tfs: int = 10,
    device: str = "cpu",
    max_dt: float | None = None,
    is_log_time: bool = False,
    log_offset: float = 1.0,
    t_min_ref: float = -0.5,
    allow_non_tf_fallback: bool = False,
) -> dict[str, Any]:
    """Perform in-silico TF clamp perturbation and quantify rejuvenation trajectory sensitivity.

    Clamps candidate driver TFs in midlife cells to their young baseline profile, rolls out
    the continuous-time dynamical trajectory over the remaining lifespan, and assesses
    restoration of neuroplasticity pathway expression and phenotypic distance.

    Args:
        ae_model: Trained Autoencoder module (or None if working directly in gene space).
        node_model: Trained Neural ODE / Vector Field network.
        x_obs: (N, G) observed cell expression profiles.
        t_obs: (N,) or (N, 1) cell chronological ages.
        t_continuous: (T,) continuous evaluation age grid.
        gene_names: List of G gene symbols.
        pathways: KEGG / custom pathway dictionary.
        tf_list_path: Path to TF reference extract.
        conditions: Optional (N, C) biological condition covariates.
        perturbation_age: Age in years at which clamp intervention occurs.
        young_age_window: Age interval (min, max) defining healthy young baseline.
        top_n_tfs: Number of candidate driver TFs to prioritize.
        device: Torch compute device ("cpu", "cuda", etc.).
        max_dt: Maximum numerical step size for ODE integration.
        is_log_time: Whether vector field was trained in logarithmic age space.
        log_offset: Log-time offset parameter.
        t_min_ref: Minimum reference age for log-time transform.

    Returns:
        dict with keys:
            - "summary_metrics": dict containing top TF rescue score, cocktail rescue, mean rescue, etc.
            - "ranking": list of dicts for each tested TF sorted by rejuvenation rescue score.
            - "cocktail_result": dict for top-3 simultaneous clamp cocktail.
            - "score_baseline": float baseline unperturbed late-life score.
    """
    if ae_model is not None:
        ae_model.to(device).eval()
    if node_model is not None:
        node_model.to(device).eval()

    G = len(gene_names)
    t_obs_flat = t_obs.view(-1).cpu()
    x_obs_cpu = x_obs.cpu().float()
    cohort_fallbacks: list[str] = []

    # 1. Select young reference cohort
    young_mask = (t_obs_flat >= young_age_window[0]) & (t_obs_flat <= young_age_window[1])
    if young_mask.sum() == 0:
        cutoff = torch.quantile(t_obs_flat.float(), 0.25)
        young_mask = t_obs_flat <= cutoff
        cohort_fallbacks.append("young_window_quantile_0.25")
        report_status(
            "perturbation.cohort_window",
            STATUS_DEGRADED,
            f"0 cells in young_age_window={young_age_window}; falling back to lowest 25% quantile (cutoff={float(cutoff):.2f}).",
            fallback_used=True,
            fallback_reason="young_window_quantile_0.25",
            logger_obj=logger,
        )
    if young_mask.sum() == 0:
        young_mask = torch.zeros_like(t_obs_flat, dtype=torch.bool)
        young_mask[torch.argmin(t_obs_flat)] = True
        cohort_fallbacks.append("young_window_argmin")
        report_status(
            "perturbation.cohort_window",
            STATUS_DEGRADED,
            "Young quantile mask empty; falling back to single youngest sample (argmin).",
            fallback_used=True,
            fallback_reason="young_window_argmin",
            logger_obj=logger,
        )

    x_young_mean = x_obs_cpu[young_mask].mean(dim=0)  # (G,)

    # 2. Select midlife cohort near perturbation_age
    mid_mask = (t_obs_flat >= (perturbation_age - 8.0)) & (t_obs_flat <= (perturbation_age + 8.0))
    mid_indices = torch.where(mid_mask)[0]
    if len(mid_indices) == 0:
        dists = torch.abs(t_obs_flat.float() - perturbation_age)
        mid_indices = torch.argsort(dists)[: min(16, len(t_obs_flat))]
        cohort_fallbacks.append("midlife_window_nearest")
        report_status(
            "perturbation.cohort_window",
            STATUS_DEGRADED,
            f"0 cells within +/-8y of perturbation_age={perturbation_age}; falling back to {len(mid_indices)} nearest cells.",
            fallback_used=True,
            fallback_reason="midlife_window_nearest",
            logger_obj=logger,
        )
    elif len(mid_indices) > 64:
        dists = torch.abs(t_obs_flat[mid_indices].float() - perturbation_age)
        sub = torch.argsort(dists)[:64]
        mid_indices = mid_indices[sub]

    x_mid = x_obs[mid_indices].float().to(device)
    t_mid = t_obs_flat[mid_indices].float().to(device)
    c_mid = conditions[mid_indices].to(device) if conditions is not None else None

    # 3. Identify candidate driver TFs
    late_mask = t_obs_flat >= perturbation_age
    if late_mask.sum() == 0:
        late_mask = t_obs_flat >= torch.quantile(t_obs_flat.float(), 0.75)
        cohort_fallbacks.append("late_window_quantile_0.75")
        report_status(
            "perturbation.cohort_window",
            STATUS_DEGRADED,
            f"0 cells >= perturbation_age={perturbation_age}; falling back to top 25% age quantile.",
            fallback_used=True,
            fallback_reason="late_window_quantile_0.75",
            logger_obj=logger,
        )
    if late_mask.sum() == 0:
        late_mask = torch.zeros_like(t_obs_flat, dtype=torch.bool)
        late_mask[torch.argmax(t_obs_flat)] = True
        cohort_fallbacks.append("late_window_argmax")
        report_status(
            "perturbation.cohort_window",
            STATUS_DEGRADED,
            "Late quantile mask empty; falling back to single oldest sample (argmax).",
            fallback_used=True,
            fallback_reason="late_window_argmax",
            logger_obj=logger,
        )

    x_late_mean = x_obs_cpu[late_mask].mean(dim=0)  # (G,)
    aging_shift = torch.abs(x_late_mean - x_young_mean)  # (G,)

    prior_info = load_curated_regulatory_priors(
        gene_names, tf_list_path=tf_list_path, pathways=pathways
    )
    is_tf_mask = prior_info["is_tf_mask"]
    matched_tf_indices = np.where(is_tf_mask)[0].tolist()

    if len(matched_tf_indices) == 0:
        if not allow_non_tf_fallback:
            report_status(
                "perturbation.run_insilico_tf_perturbation",
                STATUS_FAILED,
                "No known TFs matched gene_names; refusing silent non-TF substitution.",
                fallback_used=False,
                fallback_reason="no_known_tfs_matched",
                logger_obj=logger,
            )
            raise ValueError(
                "No known TFs matched gene_names; refusing silent non-TF substitution. "
                "Pass allow_non_tf_fallback=True to explicitly test non-TF genes."
            )
        candidate_selection_mode = "fallback_top_aging_genes"
        cand_indices = torch.argsort(-aging_shift)[: min(top_n_tfs, G)].tolist()
        report_status(
            "perturbation.candidate_selection",
            STATUS_DEGRADED,
            f"0 known TFs matched gene_names; falling back to top {len(cand_indices)} aging-shift non-TF genes (explicit opt-in).",
            fallback_used=True,
            fallback_reason="non_tf_top_aging_genes_fallback",
            logger_obj=logger,
        )
    else:
        candidate_selection_mode = "known_tfs"
        # Rank known TFs by absolute aging shift
        cand_indices = sorted(
            matched_tf_indices,
            key=lambda idx: float(aging_shift[idx]),
            reverse=True,
        )[:top_n_tfs]

    # 4. Construct forward integration grid
    t_post_phys = t_continuous[t_continuous >= perturbation_age]
    if len(t_post_phys) < 2:
        t_max_val = max(float(t_obs_flat.max().item()), perturbation_age + 1.0)
        t_post_phys = torch.linspace(perturbation_age, t_max_val, 15, dtype=torch.float32)
        cohort_fallbacks.append("t_post_phys_linspace")
        report_status(
            "perturbation.cohort_window",
            STATUS_DEGRADED,
            f"t_continuous had <2 points >= perturbation_age={perturbation_age}; synthesized 15-point linspace to {t_max_val:.2f}.",
            fallback_used=True,
            fallback_reason="t_post_phys_linspace",
            logger_obj=logger,
        )
    t_post_phys = t_post_phys.to(device)

    if is_log_time:
        t_post_integ, _ = transform_to_log_age(
            t_post_phys, offset=log_offset, t_min=t_min_ref
        )
        if not torch.is_tensor(t_post_integ):
            t_post_integ = torch.tensor(t_post_integ, dtype=torch.float32)
        t_post_integ = t_post_integ.to(device)
    else:
        t_post_integ = t_post_phys

    if max_dt is not None:
        step_size = float(max_dt)
    elif is_log_time:
        t_span = max(float((t_post_integ[-1] - t_post_integ[0]).item()), 1e-3)
        step_size = t_span / 200.0
    else:
        step_size = None

    # 5. Define pathway evaluation metric
    pw_genes_set: set[str] = set()
    if pathways is not None:
        pws = (
            pathways.get("pathways", pathways)
            if isinstance(pathways, dict)
            else {}
        )
        if isinstance(pws, dict):
            for p_info in pws.values():
                if isinstance(p_info, dict):
                    for g in p_info.get("genes", []):
                        pw_genes_set.add(g)
                        pw_genes_set.add(g.upper())
                elif isinstance(p_info, (list, set, tuple)):
                    for g in p_info:
                        pw_genes_set.add(g)
                        pw_genes_set.add(g.upper())

    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    gene_upper_to_idx = {g.upper(): i for i, g in enumerate(gene_names)}
    matching_pw_indices = [
        i
        for i, g in enumerate(gene_names)
        if (g in pw_genes_set or g.upper() in pw_genes_set)
    ]

    if len(matching_pw_indices) > 0:
        rejuvenation_metric_mode = "pathway_mean"
    else:
        rejuvenation_metric_mode = "fallback_neg_l2_global"
        report_status(
            "perturbation.rejuvenation_metric",
            STATUS_DEGRADED,
            "0 pathway genes matched; switching objective to global -L2 distance to young profile",
            fallback_used=True,
            fallback_reason="empty_pathway_match_neg_l2_fallback",
            logger_obj=logger,
        )

    def _calc_rejuvenation_score(x_traj: torch.Tensor) -> float:
        """Compute late-life pathway score or negative L2 distance to young profile."""
        T_steps = x_traj.shape[0]
        late_idx = max(0, int(T_steps * 0.75))
        x_late_window = x_traj[late_idx:]  # [T_late, N, G]
        profile = x_late_window.mean(dim=(0, 1))  # (G,)

        if len(matching_pw_indices) > 0:
            return float(profile[matching_pw_indices].mean().item())
        else:
            y_dev = x_young_mean.to(profile.device)
            dist = torch.norm(profile - y_dev, p=2)
            return float(-dist.item())

    # 6. Baseline unperturbed trajectory rollout
    with torch.no_grad():
        z0_base = _encode_cells(ae_model, x_mid, t_mid, c_mid, device=device)
        z_base_traj = _integrate_node(
            node_model,
            z0_base,
            t_post_integ,
            condition=c_mid,
            device=device,
            max_dt=step_size,
        )
        x_base_traj = _decode_latent(
            ae_model, z_base_traj, condition=c_mid, device=device
        )
        score_baseline = _calc_rejuvenation_score(x_base_traj)

    # 7. Single TF clamp simulations
    single_tf_rankings: list[dict[str, Any]] = []

    with torch.no_grad():
        for tf_idx in cand_indices:
            tf_name = gene_names[tf_idx]
            x_mid_pert = x_mid.clone()
            x_mid_pert[:, tf_idx] = x_young_mean[tf_idx].to(device)

            z0_pert = _encode_cells(
                ae_model, x_mid_pert, t_mid, c_mid, device=device
            )
            z_pert_traj = _integrate_node(
                node_model,
                z0_pert,
                t_post_integ,
                condition=c_mid,
                device=device,
                max_dt=step_size,
            )
            x_pert_traj = _decode_latent(
                ae_model, z_pert_traj, condition=c_mid, device=device
            )
            score_pert = _calc_rejuvenation_score(x_pert_traj)

            rescue_delta = score_pert - score_baseline
            denom = abs(score_baseline) + 1e-6
            rel_pct = (rescue_delta / denom) * 100.0

            single_tf_rankings.append(
                {
                    "tf": tf_name,
                    "gene_index": int(tf_idx),
                    "is_tf": bool(is_tf_mask[tf_idx]),
                    "rescue_score": float(rescue_delta),
                    "score_pert": float(score_pert),
                    "score_baseline": float(score_baseline),
                    "relative_rescue_pct": float(rel_pct),
                }
            )

    # 8. Combined Top-3 TF Cocktail clamp
    cocktail_entry: dict[str, Any] | None = None
    cocktail_delta: float = 0.0

    if len(cand_indices) > 0:
        with torch.no_grad():
            cocktail_tfs = cand_indices[: min(3, len(cand_indices))]
            x_mid_cocktail = x_mid.clone()
            for idx in cocktail_tfs:
                x_mid_cocktail[:, idx] = x_young_mean[idx].to(device)

            z0_cocktail = _encode_cells(
                ae_model, x_mid_cocktail, t_mid, c_mid, device=device
            )
            z_cocktail_traj = _integrate_node(
                node_model,
                z0_cocktail,
                t_post_integ,
                condition=c_mid,
                device=device,
                max_dt=step_size,
            )
            x_cocktail_traj = _decode_latent(
                ae_model, z_cocktail_traj, condition=c_mid, device=device
            )
            score_cocktail = _calc_rejuvenation_score(x_cocktail_traj)

            cocktail_delta = score_cocktail - score_baseline
            denom = abs(score_baseline) + 1e-6
            cocktail_pct = (cocktail_delta / denom) * 100.0

            cocktail_entry = {
                "tf": "TOP3_TF_COCKTAIL",
                "gene_indices": [int(i) for i in cocktail_tfs],
                "targets_clamped": [gene_names[i] for i in cocktail_tfs],
                "rescue_score": float(cocktail_delta),
                "score_pert": float(score_cocktail),
                "score_baseline": float(score_baseline),
                "relative_rescue_pct": float(cocktail_pct),
            }

    # 9. Format summary metrics and ranking
    ranking = sorted(single_tf_rankings, key=lambda x: x["rescue_score"], reverse=True)

    if len(single_tf_rankings) > 0:
        top_tf_rescue = max(r["rescue_score"] for r in single_tf_rankings)
        mean_tf_rescue = float(np.mean([r["rescue_score"] for r in single_tf_rankings]))
    else:
        top_tf_rescue = 0.0
        mean_tf_rescue = 0.0

    summary_metrics = {
        "insilico_top_tf_rescue_score": float(top_tf_rescue),
        "insilico_cocktail_rescue_score": float(cocktail_delta),
        "insilico_mean_tf_rescue_score": float(mean_tf_rescue),
        "insilico_n_tested_tfs": int(len(single_tf_rankings)),
    }

    missing_cond_fallback = (
        c_mid is None
        and (
            isinstance(
                ae_model,
                (
                    ConditionedAutoencoder,
                    ConditionedTimeAwareAutoencoder,
                    ConditionedTimeAwareTransformer,
                    ConditionedTimeAwareMLPAutoencoder,
                ),
            )
            or isinstance(node_model, ConditionedVectorFieldNet)
        )
    )
    fallback_reasons: list[str] = []
    if candidate_selection_mode != "known_tfs":
        fallback_reasons.append(candidate_selection_mode)
    if rejuvenation_metric_mode != "pathway_mean":
        fallback_reasons.append(rejuvenation_metric_mode)
    if cohort_fallbacks:
        fallback_reasons.extend(cohort_fallbacks)
    if missing_cond_fallback:
        fallback_reasons.append("missing_condition_zero_tensor")

    any_fallback = len(fallback_reasons) > 0
    pert_status = STATUS_DEGRADED if any_fallback else STATUS_NORMAL
    pert_reason = ",".join(fallback_reasons) if fallback_reasons else None
    report_status(
        "perturbation.run_insilico_tf_perturbation",
        pert_status,
        (
            f"Completed in-silico TF perturbation: tested={len(single_tf_rankings)}, "
            f"selection={candidate_selection_mode}, metric={rejuvenation_metric_mode}, "
            f"top_rescue={top_tf_rescue:.4f}"
        ),
        fallback_used=any_fallback,
        fallback_reason=pert_reason,
        logger_obj=logger,
    )

    return {
        "summary_metrics": summary_metrics,
        "ranking": ranking,
        "cocktail_result": cocktail_entry,
        "score_baseline": float(score_baseline),
        "status": pert_status,
        "fallback_used": any_fallback,
        "fallback_reason": pert_reason,
        "candidate_selection_mode": candidate_selection_mode,
        "rejuvenation_metric_mode": rejuvenation_metric_mode,
        "cohort_fallbacks": cohort_fallbacks,
    }
