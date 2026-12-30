from __future__ import annotations
from typing import Optional, Dict, List, Any
import matplotlib.pyplot as plt

import threading

save_lock = threading.Lock()

import itertools
import json
import os
import re
from sklearn.preprocessing import OneHotEncoder
import pickle
import random
import subprocess
import traceback
from pathlib import Path

import cuml.accel

cuml.accel.install()

import einops
from scipy.spatial.distance import cdist

import scanpy as sc
import anndata as ad
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint
from tqdm.auto import tqdm

from pipeline.analysis import (
    KinematicTrajectoryAnalyzer,
    analyze_non_linear_discovery,
    compute_all_metrics,
    compute_dynamic_features,
    evaluate_dimension_reduction,
    evaluate_theoretical_consistency,
    evaluate_theoretical_metrics,
    evaluate_neuroplasticity_consistency_and_novelty,
    load_kegg_neuroplasticity_pathways,
    compute_pathway_activity_trajectories,
    compute_pathway_kinematics,
    evaluate_cascade_temporal_ordering,
    evaluate_sindy_kegg_sign_concordance,
    evaluate_regional_plasticity_profile,
    identify_plasticity_bifurcation_drivers,
    discover_novel_plasticity_partners,
    perform_kinematic_clustering,
    run_cluster_sindy_analysis,
)
from pipeline.analysis.theoretical_metrics import compute_ise
from pipeline.analysis.causal import granger_causality_matrix
from pipeline.analysis.grn import (
    run_decoupler_ulm,
    run_full_grn_inference,
    run_go_enrichment,
)
from pipeline.analysis.sindy import sindy_grid_search
from pipeline.analysis.tca import run_tca_analysis
from pipeline.config import Config
from pipeline.core import (
    build_ot_trajectory_highres,
    load_data,
)
from pipeline.core.ot import (
    compute_binned_ot_couplings,
    transform_to_log_age,
    inverse_log_age,
)
from pipeline.core.models import (
    ConditionedODERunner,
    train_autoencoder,
    train_node,
    train_flow_matching,
    simulate_sde,
    NeuralSDE,
    BranchedVectorFieldNet,
    TimeAwareTransformer,
    TimeAwareAutoencoder,
    TimeAwareMLPAutoencoder,
    VariationalAutoencoder,
    RobustCellAutoencoder,
    ConditionedTimeAwareTransformer,
    ConditionedTimeAwareAutoencoder,
    ConditionedTimeAwareMLPAutoencoder,
    ConditionedAutoencoder,
    ConditionedResidualBiasAutoencoder,
    ConditionedAffineAutoencoder,
    ConditionedFiLMAffineAutoencoder,
    ConditionedEmpiricalRevINAutoencoder,
    VectorFieldNet,
    ConditionedVectorFieldNet,
    PHOENIX_ODEFunc,
)
from pipeline.core.evaluation import (
    compute_binned_trajectory_metrics,
    compute_trajectory_metrics,
)
from pipeline.core.downstream_analysis import run_downstream_analysis
from pipeline.export import save_top_gene_ranks_text
from pipeline.models.binn import BINNPredictor, MaskedLinear
from pipeline.models.gam import GAMModel
from pipeline.models.nature2026 import Nature2026Model, DreamletModel
from pipeline.utils import Logger
from pipeline.utils.mlflow_logger import MLflowTracker
from pipeline.utils.status import (
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NORMAL,
    STATUS_SKIPPED,
    report_status,
)
from scipy.interpolate import interp1d
from sklearn.metrics.pairwise import pairwise_distances
from pipeline.visualization import plot_umap_kinematic_clusters, plot_causal_network
from pipeline.analysis.regional import run_all_regional_analyses

from pipeline.visualization import (
    plot_cluster_markers_multi_gene_boxplot,
    plot_cluster_markers_multi_gene_scatter,
    plot_cluster_markers_multi_gene_violin,
    plot_cluster_ranked_genes_table,
    plot_cluster_representative_trajectories,
    plot_cluster_summary_panel,
    plot_cluster_top_trajectories,
    plot_cluster_top_trajectories_scatter_overlay,
    plot_cluster_top_trajectories_scatter_unified_yaxis,
    plot_cluster_top_trajectories_with_boxplot,
    plot_cluster_top_trajectories_with_boxplot_unified_yaxis,
    plot_cluster_top_trajectories_with_violin,
    plot_cluster_top_trajectories_with_violin_unified_yaxis,
    plot_discovery_pair,
    plot_discovery_summary_panel,
    plot_expression_heatmap,
    plot_gene_rank_top_barchart,
    plot_global_ranked_genes_by_variance,
    plot_hierarchical_clustermap,
    plot_hierarchical_clustermap_sindy_annotated,
    plot_hierarchical_clustermap_stratified_sindy_annotated,
    plot_hierarchical_clustermap_kinematic_balanced_sindy_annotated,
    plot_hierarchical_clustermap_time_ordered,
    plot_high_kinematic_score_genes,
    plot_kinematic_ablation_umap,
    plot_marker_cluster_summary,
    plot_marker_trajectory_comparison,
    plot_pca_trajectory_with_arrows,
    plot_phase_portrait,
    plot_selected_genes_lineplot,
    plot_similar_genes_correlation_heatmap,
    plot_target_gene_rank_table,
    plot_umap,
    plot_umap_gene_trajectories,
    plot_umap_gene_trajectories_tier3_stratified,
    plot_umap_trajectory_with_arrows,
    plot_uncertainty_bands_top_genes,
    save_marker_plots,
    plot_training_loss_curves,
    plot_trajectory_dynamics_quality,
    plot_theoretical_error_distributions,
    plot_theoretical_gene_gallery,
    plot_theoretical_distance_vs_error_uncertainty,
    plot_theoretical_sampling_design_geometry,
    plot_pathway_lifelong_dynamics,
    plot_pathway_raw_expression_dynamics,
    plot_pathway_regional_heterochrony,
    plot_pathway_bifurcation_divergence,
    plot_pathway_cascade_network,
)
from pipeline.visualization.grn_viz import (
    plot_enrichment_map,
    plot_go_summary_barplot,
    plot_grn_phase_portraits,
    plot_grn_top_hub_subnetwork,
    plot_grn_top_hubs_table,
    plot_kinematic_pathways,
)
from misc.target_gene_sets import (
    flatten_target_genes,
    iter_target_genes_within_data,
    summary_header_lines,
)


def fix_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_medoid(cluster_labels_dyn, plot_trajectory, top_n_markers):
    # クラスタごとに代表遺伝子と距離を格納する辞書
    cluster_representative_genes = {}
    cluster_top_dists = {}

    # ノイズ(-1)を除外してループを回す
    unique_labels = set(cluster_labels_dyn)
    if -1 in unique_labels:
        unique_labels.remove(-1)

    for i in tqdm(unique_labels, desc="Generating Cluster Summaries"):
        # 1. このクラスタに属する遺伝子のインデックスを取得
        indices = np.where(cluster_labels_dyn == i)[0]

        if len(indices) > 0:
            # 2. 高次元の軌跡データを取得
            plot_trajectory_np = np.asarray(plot_trajectory)
            cluster_data = plot_trajectory_np[indices]

            # 3. クラスタ内のすべての点同士の距離行列を計算（高次元で計算！）
            # dist_matrix は [N, N] の形状 (Nはクラスタ内の遺伝子数)
            if torch.cuda.is_available() and len(indices) > 50:
                try:
                    c_tensor = torch.as_tensor(
                        cluster_data, dtype=torch.float32, device="cuda"
                    )
                    dist_matrix = torch.cdist(c_tensor, c_tensor).cpu().numpy()
                except (torch.cuda.OutOfMemoryError, RuntimeError) as cuda_err:
                    print(f"[WARNING] compute_medoid: GPU cdist failed ({cuda_err}), falling back to CPU cdist")
                    dist_matrix = cdist(cluster_data, cluster_data, metric="euclidean")
            else:
                dist_matrix = cdist(cluster_data, cluster_data, metric="euclidean")

            # 4. 各点について、「他のすべての点までの距離の合計」を計算
            sum_dists = dist_matrix.sum(axis=1)

            # 5. 距離の合計が「最小」となる点のローカルインデックスを取得（これがメドイド）
            sorted_local_indices = np.argsort(sum_dists)
            medoid_local_index = sorted_local_indices[0]

            # 6. メドイドからクラスタ内の各点への距離を取得
            # dist_matrix の「メドイド行」が、メドイドから各点への距離になります
            dists = dist_matrix[medoid_local_index]

            # 7. 距離が近い順（メドイド自身が一番近いので0になる）に並び替えたインデックス (距離順とは限らない)
            # top_local_indices = sorted_local_indices[:top_n_markers]

            # 7. [代案] ★ここで、「メドイドからの距離（dists）」が小さい順にソートし直す
            sorted_by_medoid_dist = np.argsort(dists)
            # 8. 上位 N 個のインデックスと距離を取得
            top_local_indices = sorted_by_medoid_dist[:top_n_markers]
            # 8. 上位 N 個の「元の全体のインデックス」と「その距離」を取得
            top_indices = indices[top_local_indices].tolist()
            top_dists = dists[top_local_indices]

            cluster_representative_genes[i] = top_indices
            cluster_top_dists[i] = top_dists

    return cluster_representative_genes, cluster_top_dists


def _sample_node_predictions(
    node_vf,
    z0: torch.Tensor,
    t_continuous: torch.Tensor,
    n_samples: int = 30,
    device: str = "cpu",
    conditions: torch.Tensor | None = None,
    branch_idx: int = 0,
    is_sde: bool = False,
    sigma: float = 0.05,
    max_dt: float | None = None,
) -> torch.Tensor:
    """MC-Dropout sampling or SDE stochastic sampling. Returns [n_samples, T, cells, zdim]."""
    node_vf.train()  # enable dropout
    preds = []
    with torch.no_grad():
        for _ in range(n_samples):
            z0_noisy = z0 + torch.randn_like(z0) * 0.1
            if is_sde:
                pred_z = simulate_sde(
                    node_vf,
                    z0_noisy,
                    t_continuous,
                    branch_idx=branch_idx,
                    sigma=sigma,
                    condition=conditions,
                    device=device,
                    max_dt=max_dt,
                )
            else:
                if hasattr(node_vf, "branch_vfs"):
                    if getattr(node_vf, "condition_dim", None) is not None and conditions is not None:
                        cond_dev = conditions.to(device)
                        runner = lambda t, z: node_vf(t, z, condition=cond_dev, branch_idx=branch_idx)
                    else:
                        runner = lambda t, z: node_vf(t, z, branch_idx=branch_idx)
                elif conditions is not None:
                    cond_dev = conditions.to(device)
                    if getattr(node_vf, "condition_dim", None) is not None:
                        runner = lambda t, z: (
                            node_vf.drift(t, z, condition=cond_dev)
                            if hasattr(node_vf, "drift")
                            else node_vf(t, z, condition=cond_dev)
                        )
                    else:
                        runner = ConditionedODERunner(node_vf, cond_dev)
                elif hasattr(node_vf, "drift"):
                    runner = lambda t, z: node_vf.drift(t, z)
                else:
                    runner = node_vf
                ode_options = {"step_size": float(max_dt)} if max_dt is not None else None
                pred_z = odeint(
                    runner,
                    z0_noisy.to(device),
                    t_continuous.to(device),
                    method="rk4",
                    options=ode_options,
                )
            preds.append(pred_z.cpu().unsqueeze(0))
    return torch.cat(preds, dim=0)  # [n_samples, T, cells, zdim]


def _build_inference_time_grid(
    t_train: torch.Tensor,
    t_test: torch.Tensor | None,
    steps: int,
) -> torch.Tensor:
    """Build inference time grid spanning both train and held-out test ages."""
    t_inf_min = float(t_train.min().item())
    t_inf_max = float(t_train.max().item())
    if t_test is not None and len(t_test) > 0:
        valid_test = t_test[torch.isfinite(t_test)]
        if len(valid_test) > 0:
            t_inf_min = min(t_inf_min, float(valid_test.min().item()))
            t_inf_max = max(t_inf_max, float(valid_test.max().item()))
    return torch.linspace(t_inf_min, t_inf_max, steps=steps)


def _compute_branch_gate_metrics(
    branch_age: float,
    t_train: torch.Tensor | np.ndarray,
    node_hist: dict[str, Any] | None = None,
    t_binned: list[float] | np.ndarray | torch.Tensor | None = None,
    time_space: str = "linear",
    log_time_offset: float = 1.0,
    t_min_ref: float | None = None,
) -> dict[str, float]:
    """Compute branch-gate clamp bounds and hit flags from training history or time span."""
    t_tr_np = (
        t_train.detach().cpu().numpy().ravel()
        if isinstance(t_train, torch.Tensor)
        else np.asarray(t_train, dtype=float).ravel()
    )
    t_min_data = float(np.min(t_tr_np)) if len(t_tr_np) > 0 else 0.0
    t_max_data = float(np.max(t_tr_np)) if len(t_tr_np) > 0 else 0.0

    has_hist_bounds = (
        isinstance(node_hist, dict)
        and "branch_age_clamp_lo" in node_hist
        and "branch_age_clamp_hi" in node_hist
    )
    if has_hist_bounds:
        clamp_lo = float(node_hist["branch_age_clamp_lo"])
        clamp_hi = float(node_hist["branch_age_clamp_hi"])
    else:
        if t_binned is not None and len(t_binned) >= 2:
            tb_arr = (
                t_binned.detach().cpu().numpy().ravel()
                if isinstance(t_binned, torch.Tensor)
                else np.asarray(t_binned, dtype=float).ravel()
            )
            t1, t2 = float(np.min(tb_arr)), float(np.max(tb_arr))
        else:
            t1, t2 = t_min_data, t_max_data
            if time_space == "log":
                t_ref = float(t_min_ref) if t_min_ref is not None else t_min_data
                t_pair, _ = transform_to_log_age(
                    np.array([t1, t2]), offset=log_time_offset, t_min=t_ref
                )
                t1, t2 = float(t_pair[0]), float(t_pair[1])

        raw_span = max(t2 - t1, 0.0)
        lo_space = t1 + 0.10 * raw_span
        hi_space = max(lo_space, t2 - 0.05 * raw_span)
        if time_space == "log":
            t_ref = float(t_min_ref) if t_min_ref is not None else t_min_data
            bounds_real = inverse_log_age(
                np.array([lo_space, hi_space]), offset=log_time_offset, t_min=t_ref
            )
            clamp_lo, clamp_hi = float(bounds_real[0]), float(bounds_real[1])
        else:
            clamp_lo, clamp_hi = float(lo_space), float(hi_space)

    span_real = max(clamp_hi - clamp_lo, 1.0)
    tol = max(1e-3, 2e-3 * span_real)

    if isinstance(node_hist, dict) and "branch_age_hit_lower_clamp" in node_hist:
        hit_lo = float(node_hist["branch_age_hit_lower_clamp"])
    else:
        hit_lo = 1.0 if float(branch_age) <= clamp_lo + tol else 0.0

    if isinstance(node_hist, dict) and "branch_age_hit_upper_clamp" in node_hist:
        hit_hi = float(node_hist["branch_age_hit_upper_clamp"])
    else:
        hit_hi = 1.0 if float(branch_age) >= clamp_hi - tol else 0.0

    if isinstance(node_hist, dict) and "bifurcation_detected" in node_hist:
        bifurcation_detected = float(node_hist["bifurcation_detected"])
    else:
        bifurcation_detected = 0.0 if (hit_lo > 0.5 or hit_hi > 0.5) else 1.0

    return {
        "branch_age_clamp_lo": clamp_lo,
        "branch_age_clamp_hi": clamp_hi,
        "branch_age_hit_lower_clamp": hit_lo,
        "branch_age_hit_upper_clamp": hit_hi,
        "bifurcation_detected": bifurcation_detected,
    }


def _resolve_truth_grid_ages(truth_ad: ad.AnnData) -> np.ndarray:
    """Extract numerical age axis (years) from a ground-truth AnnData grid."""
    if "age_numerical" in truth_ad.obs.columns:
        return truth_ad.obs["age_numerical"].to_numpy(dtype=float)
    if "age" in truth_ad.obs.columns:
        return truth_ad.obs["age"].to_numpy(dtype=float)
    if "age_scaled" in truth_ad.obs.columns:
        return truth_ad.obs["age_scaled"].to_numpy(dtype=float)
    return np.asarray(truth_ad.obs.index, dtype=float)


def _align_ground_truth_scale(
    truth_matrix: np.ndarray,
    x_train_np: np.ndarray,
    common_genes: list[str],
    raw_obs_path: str | None,
    truth_grid_path: str,
    train_obs_names: Any = None,
    standardize_on_train_only: bool = True,
) -> tuple[np.ndarray, bool, np.ndarray | None, np.ndarray | None]:
    """Align raw un-standardized ground truth into the model's Z-scored coordinate space."""
    truth_arr = np.asarray(truth_matrix, dtype=np.float64)
    x_tr = np.asarray(x_train_np, dtype=np.float64)
    if x_tr.size == 0 or truth_arr.size == 0:
        return truth_arr, False, None, None

    x_mean = float(np.mean(x_tr))
    x_std = float(np.std(x_tr))
    truth_mean = float(np.mean(truth_arr))
    is_x_standardized = abs(x_mean) < 0.3 and 0.5 < x_std < 1.5
    scale_mismatch = is_x_standardized and (
        abs(truth_mean) > 0.5 or abs(truth_mean - x_mean) > 0.5
    )
    if not scale_mismatch:
        return truth_arr, False, None, None

    candidate_paths = []
    if raw_obs_path:
        candidate_paths.append(raw_obs_path)
    sibling_obs = os.path.join(
        os.path.dirname(os.path.abspath(truth_grid_path)), "observations.h5ad"
    )
    if sibling_obs not in candidate_paths:
        candidate_paths.append(sibling_obs)

    obs_source_path = next((p for p in candidate_paths if p and os.path.exists(p)), None)
    if obs_source_path is None:
        return truth_arr, False, None, None

    raw_ad = ad.read_h5ad(obs_source_path)
    raw_gene_set = set(raw_ad.var_names)
    if not all(g in raw_gene_set for g in common_genes):
        return truth_arr, False, None, None

    raw_sub = raw_ad[:, common_genes]
    if standardize_on_train_only and train_obs_names is not None:
        train_mask = raw_ad.obs_names.isin(train_obs_names)
        if int(np.sum(train_mask)) >= 2:
            raw_sub = raw_sub[train_mask]

    x_raw = (
        raw_sub.X.toarray()
        if hasattr(raw_sub.X, "toarray")
        else np.asarray(raw_sub.X)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.shape[0] == 0:
        return truth_arr, False, None, None

    mu_raw = np.mean(x_raw, axis=0, keepdims=True)
    ddof = 1 if x_raw.shape[0] > 1 else 0
    sd_raw = np.std(x_raw, axis=0, ddof=ddof, keepdims=True)
    sd_raw = np.where(np.isnan(sd_raw) | (sd_raw < 1e-8), 1.0, sd_raw)
    aligned_truth = (truth_arr - mu_raw) / sd_raw
    return aligned_truth, True, mu_raw, sd_raw


def _evaluate_bifurcating_branch_ground_truth(
    truth_grid_path: str,
    pred_genes: list[str],
    common_genes: list[str],
    t_cont_np: np.ndarray,
    mean_b0: np.ndarray,
    mean_b1: np.ndarray | None,
    b_age: float | None = None,
    mu_raw: np.ndarray | None = None,
    sd_raw: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate branch-matched ISE and true_branch_age_error when branch truth files exist."""
    out: dict[str, float] = {}
    truth_dir = os.path.dirname(os.path.abspath(truth_grid_path))
    tb0_path = os.path.join(truth_dir, "truth_branch0.h5ad")
    tb1_path = os.path.join(truth_dir, "truth_branch1.h5ad")

    if mean_b1 is not None and os.path.exists(tb0_path) and os.path.exists(tb1_path):
        tb0_ad = ad.read_h5ad(tb0_path)
        tb1_ad = ad.read_h5ad(tb1_path)
        tb0_genes = list(tb0_ad.var_names)
        tb1_genes = list(tb1_ad.var_names)
        tb0_set, tb1_set = set(tb0_genes), set(tb1_genes)
        branch_common = [g for g in common_genes if g in tb0_set and g in tb1_set]

        if branch_common:
            pred_idx = [pred_genes.index(g) for g in branch_common]
            tb0_idx = [tb0_genes.index(g) for g in branch_common]
            tb1_idx = [tb1_genes.index(g) for g in branch_common]
            branch_grid_t = _resolve_truth_grid_ages(tb0_ad)

            tb0_raw = (
                tb0_ad.X.toarray()
                if hasattr(tb0_ad.X, "toarray")
                else np.asarray(tb0_ad.X)
            )
            tb1_raw = (
                tb1_ad.X.toarray()
                if hasattr(tb1_ad.X, "toarray")
                else np.asarray(tb1_ad.X)
            )
            tb0_mat = np.asarray(tb0_raw, dtype=np.float64)[:, tb0_idx]
            tb1_mat = np.asarray(tb1_raw, dtype=np.float64)[:, tb1_idx]

            if mu_raw is not None and sd_raw is not None:
                common_idx = [common_genes.index(g) for g in branch_common]
                mu_sub = mu_raw[:, common_idx]
                sd_sub = sd_raw[:, common_idx]
                tb0_mat = (tb0_mat - mu_sub) / sd_sub
                tb1_mat = (tb1_mat - mu_sub) / sd_sub

            pred_b0_grid = interp1d(
                t_cont_np, mean_b0[:, pred_idx], axis=0, fill_value="extrapolate"
            )(branch_grid_t)
            pred_b1_grid = interp1d(
                t_cont_np, mean_b1[:, pred_idx], axis=0, fill_value="extrapolate"
            )(branch_grid_t)

            ise_00 = float(np.mean(compute_ise(pred_b0_grid, tb0_mat, branch_grid_t)))
            ise_11 = float(np.mean(compute_ise(pred_b1_grid, tb1_mat, branch_grid_t)))
            ise_01 = float(np.mean(compute_ise(pred_b0_grid, tb1_mat, branch_grid_t)))
            ise_10 = float(np.mean(compute_ise(pred_b1_grid, tb0_mat, branch_grid_t)))
            out["branch_matched_mean_ISE"] = float(
                0.5 * min(ise_00 + ise_11, ise_01 + ise_10)
            )

    meta_path = os.path.join(truth_dir, "metadata.json")
    if b_age is not None and os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        if isinstance(meta, dict) and meta.get("true_branch_age") is not None:
            true_b_age = float(meta["true_branch_age"])
            out["true_branch_age"] = true_b_age
            out["true_branch_age_error"] = float(abs(float(b_age) - true_b_age))

    return out


class NeuralODEPipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        # Only append suffix if output_dir is a standalone directory
        # and its parent does not already contain experiment / suffix information
        p = Path(self.cfg.output_dir)
        parent_name = p.parent.name if len(p.parts) > 1 else ""
        has_parent_suffix = any(
            parent_name.startswith(pre) for pre in ["exp_", "exp"]
        ) or "_integrated" in parent_name or "_leiden" in parent_name

        if not getattr(self.cfg, "exact_output_dir", False) and not has_parent_suffix:
            expected_suffix = f"_{self.cfg.target_name}_{self.cfg.method_name}"
            if cfg.data.use_integrated_data:
                expected_suffix += "_integrated"
            if expected_suffix not in self.cfg.output_dir:
                self.cfg.output_dir += expected_suffix

        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        self.logger = Logger(cfg.output_dir, cfg.verbose)
        fix_seeds(seed=self.cfg.seed)

    def run(self) -> dict:
        out_dir = self.cfg.output_dir

        # Create output subdirectories
        plots_dir = os.path.join(out_dir, "plots")
        clusters_dir = os.path.join(plots_dir, "clusters")
        kinematics_dir = os.path.join(plots_dir, "kinematics")
        markers_dir = os.path.join(plots_dir, "markers")

        Path(plots_dir).mkdir(parents=True, exist_ok=True)
        Path(clusters_dir).mkdir(parents=True, exist_ok=True)
        Path(kinematics_dir).mkdir(parents=True, exist_ok=True)
        Path(markers_dir).mkdir(parents=True, exist_ok=True)

        # Print output directory explicitly
        self.logger.info(f"Output directory: {os.path.abspath(out_dir)}")

        # Initialize MLflow tracker
        tracker = MLflowTracker(getattr(self.cfg, "mlflow", None))
        run_name = getattr(getattr(self.cfg, "mlflow", None), "run_name", None)

        p = Path(out_dir)
        parent_name = p.parent.name if len(p.parts) > 1 else ""
        clean_parent = re.sub(r"_\d{8}_\d{6}.*$", "", parent_name) if parent_name else ""
        clean_self = re.sub(r"_\d{8}_\d{6}.*$", "", p.name)

        # Inferred experiment name
        if clean_parent and clean_parent.startswith("exp"):
            exp_name = clean_parent
        elif clean_self.startswith("exp"):
            exp_name = clean_self
        elif getattr(self.cfg, "name", None):
            exp_name = str(self.cfg.name)
        else:
            exp_name = self.cfg.method_name

        # Inferred region name from folder hierarchy or target_name
        raw_region = p.name if (clean_parent and clean_parent.startswith("exp")) else getattr(self.cfg, "target_name", "all")
        if raw_region in ["position", "none", "null", ""]:
            raw_region = p.name

        known_regions = {
            "global", "str", "ocx", "dfc", "cb", "cbc", "hip", "mfc", "amy",
            "stc", "vfc", "itc", "ipc", "v1c", "a1c", "ofc", "m1c", "s1c",
            "md", "dth", "cge", "lge", "mge", "pcx", "url", "tcx", "m1c-s1c"
        }
        parts = raw_region.split("_")
        if parts[0].lower() in known_regions:
            region_name = parts[0].lower()
        else:
            region_name = re.sub(r"_(?:leiden|kmeans|hdbscan|integrated|position).*$", "", raw_region).lower()
        if not region_name:
            region_name = "global"

        if not run_name:
            run_name = f"{exp_name}/{region_name}"

        tracker.start_run(run_name=run_name)

        # Determine model family and tags for MLflow categorization
        method_lower = self.cfg.method_name.lower()
        if "gam" in method_lower:
            model_family = "GAM"
        elif getattr(self.cfg.node, "trajectory_mode", "single") in [
            "mixture",
            "schrodinger_bridge",
            "branched_mixture",
            "branched_sb",
        ]:
            model_family = "Branched"
        elif (
            "flow" in method_lower
            or getattr(self.cfg.node, "training_method", "") == "flow_matching"
        ):
            model_family = "FlowMatching"
        else:
            model_family = "NeuralODE"

        tracker.set_tags({
            "experiment_name": exp_name,
            "experiment_group": exp_name,
            "group": exp_name,
            "brain_region": region_name,
            "region": region_name,
            "model_family": model_family,
            "method_name": self.cfg.method_name,
            "trajectory_mode": getattr(self.cfg.node, "trajectory_mode", "single"),
            "has_condition": str(getattr(self.cfg.node, "use_condition", False)),
            "device": str(self.cfg.device),
        })

        # Log comprehensive hyperparameters for parallel coordinates and filtering
        flat_params = {
            "target_name": region_name,
            "method_name": self.cfg.method_name,
            "model_family": model_family,
            "training_method": getattr(self.cfg.node, "training_method", "trajectory_matching"),
            "trajectory_mode": getattr(self.cfg.node, "trajectory_mode", "single"),
            "device": str(self.cfg.device),
        }
        if hasattr(self.cfg, "ae") and self.cfg.ae:
            flat_params.update({
                "ae_latent_dim": getattr(self.cfg.ae, "latent_dim", None),
                "ae_lr": getattr(self.cfg.ae, "lr", None),
                "ae_pretrain_epochs": getattr(self.cfg.ae, "pretrain_epochs", None),
                "ae_finetune_epochs": getattr(self.cfg.ae, "finetune_epochs", None),
                "ae_use_condition": getattr(self.cfg.ae, "use_condition", None),
            })
        if hasattr(self.cfg, "node") and self.cfg.node:
            flat_params.update({
                "node_hidden_dim": getattr(self.cfg.node, "hidden_dim", None),
                "node_num_layers": getattr(self.cfg.node, "num_layers", None),
                "node_solver": getattr(self.cfg.node, "solver", None),
                "node_epochs": getattr(self.cfg.node, "epochs", None),
                "node_lr": getattr(self.cfg.node, "lr", None),
                "node_weight_decay": getattr(self.cfg.node, "weight_decay", None),
                "learnable_branch_age": getattr(self.cfg.node, "learnable_branch_age", True),
                "num_branches": getattr(self.cfg.node, "num_branches", 1),
                "branch_age": getattr(self.cfg.node, "branch_age", 45.0),
                "sb_diffusion_scale": getattr(self.cfg.node, "sb_diffusion_scale", 0.05),
            })
        if hasattr(self.cfg, "ot") and self.cfg.ot:
            flat_params.update({
                "ot_method": getattr(self.cfg.ot, "ot_method", None),
                "ot_reg_m": getattr(self.cfg.ot, "reg_m", None),
                "ot_reg_eps": getattr(self.cfg.ot, "reg_eps", None),
            })
        if hasattr(self.cfg, "sindy") and self.cfg.sindy:
            flat_params.update({
                "sindy_degree": getattr(self.cfg.sindy, "degree", None),
                "sindy_threshold": getattr(self.cfg.sindy, "threshold", None),
            })
        if hasattr(self.cfg, "discovery") and self.cfg.discovery:
            flat_params.update({
                "discovery_top_k": getattr(self.cfg.discovery, "top_k", None),
                "discovery_top_n_summary": getattr(self.cfg.discovery, "top_n_summary", None),
            })
        clean_params = {k: v for k, v in flat_params.items() if v is not None}
        tracker.log_params(clean_params)

        # ==================================================================
        # Phase 1: Trajectory Generation (Core Pipeline)
        # ==================================================================

        # ------------------------------------------------------------------
        # Step 1.1: Data Encoding (Dimensionality Reduction)
        # ------------------------------------------------------------------
        self.logger.info("Loading data")
        adata_train, adata_test, x_train, t_train, x_test, t_test = load_data(
            self.cfg.data
        )
        self.logger.info(
            f"Data loaded: x_train.shape={x_train.shape}, t_train.shape={t_train.shape}, x_test.shape={x_test.shape}, t_test.shape={t_test.shape}"
        )
        
        if x_train.shape[0] == 0:
            self.logger.warning("No cells remaining after filtering for this region. Skipping pipeline.")
            tracker.end_run()
            return {}
        marker_data = json.load(open(self.cfg.data.known_plasticity_markers, "r"))
        gene_to_category = {}
        for category, genes in marker_data["categories"].items():
            for gene in genes:
                gene_to_category[gene] = category
        known_markers = marker_data["markers"]
        self.logger.info(f"Known markers: {known_markers}")

        # Condition encoding (if configured)
        conditions_train = None
        conditions_test = None
        deconv_cfg_pre = getattr(self.cfg, "deconv", None)
        deconv_mode_pre = (
            str(getattr(deconv_cfg_pre, "mode", "none") or "none").lower().strip()
            if (deconv_cfg_pre is not None and getattr(deconv_cfg_pre, "enabled", False))
            else "none"
        )
        cond_requested = bool(
            getattr(self.cfg.ae, "use_condition", False)
            or getattr(self.cfg.node, "use_condition", False)
        )
        if cond_requested and getattr(self.cfg.node, "condition_columns", None):
            cond_cols = list(self.cfg.node.condition_columns)
            missing_cols = [col for col in cond_cols if col not in adata_train.obs.columns]
            if missing_cols:
                report_status(
                    "workflow.condition_encoding",
                    STATUS_FAILED,
                    f"Configured condition_columns missing from adata_train.obs: {missing_cols}",
                    fallback_used=False,
                    fallback_reason="missing_condition_columns",
                    logger_obj=self.logger,
                )
                raise KeyError(
                    f"Configured condition_columns missing from adata_train.obs: {missing_cols}"
                )
            if True:
                enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

                # If we are doing regional zero-shot inference, we MUST fit the encoder on the FULL dataset
                # so the condition dimension matches the global model.
                # Check if a pre-fitted encoder exists in the checkpoint directory
                load_dir = (
                    self.cfg.model_load_dir
                    if getattr(self.cfg, "model_load_dir", None)
                    else None
                )
                enc_path = (
                    os.path.join(load_dir, "condition_encoder.pkl")
                    if load_dir
                    else None
                )

                if (
                    not getattr(self.cfg.stages, "train_models", True)
                    and enc_path
                    and os.path.exists(enc_path)
                ):
                    with open(enc_path, "rb") as enc_file:
                        enc = pickle.load(enc_file)
                else:
                    # If we are doing regional zero-shot inference without a saved encoder, we MUST fit the encoder on the FULL dataset
                    # so the condition dimension matches the global model.
                    if (
                        getattr(self.cfg.data, "target_region", None) is not None
                        and not getattr(self.cfg.stages, "train_models", True)
                        and getattr(
                            self.cfg.data, "global_model_regional_inference", False
                        )
                    ):
                        custom_h5ad = getattr(self.cfg.data, "h5ad_path", None)
                        if custom_h5ad and os.path.exists(custom_h5ad):
                            h5ad_path = custom_h5ad
                        else:
                            h5ad_path = (
                                self.cfg.data.brain_integrated_h5ad
                                if self.cfg.data.use_integrated_data
                                else self.cfg.data.gtex_brain_h5ad
                            )
                        adata_full = sc.read_h5ad(h5ad_path, backed="r")
                        enc.fit(adata_full.obs[cond_cols])
                    else:
                        enc.fit(adata_train.obs[cond_cols])
                    self.enc_to_save = enc

                train_cond_df = adata_train.obs[cond_cols]
                test_cond_df = adata_test.obs[cond_cols]
                conditions_train = torch.tensor(
                    enc.transform(train_cond_df), dtype=torch.float32
                )
                conditions_test = torch.tensor(
                    enc.transform(test_cond_df), dtype=torch.float32
                )
        elif cond_requested and deconv_mode_pre != "condition_proportions":
            report_status(
                "workflow.condition_encoding",
                STATUS_FAILED,
                "use_condition=True but node.condition_columns is empty or unset.",
                fallback_used=False,
                fallback_reason="missing_condition_columns_config",
                logger_obj=self.logger,
            )
            raise ValueError(
                "use_condition=True requires node.condition_columns (or deconv.mode='condition_proportions')."
            )

        # Initialize pipeline state variables explicitly to prevent variable scope bugs and silent skips
        stage_statuses: Dict[str, Any] = {}
        fallbacks_used: List[Dict[str, Any]] = []
        prep_status_info = getattr(adata_train, "uns", {}).get("preprocessing_status", None)
        if isinstance(prep_status_info, dict):
            stage_statuses["data_loading"] = prep_status_info
            if prep_status_info.get("status") == STATUS_DEGRADED:
                fallbacks_used.append({"stage": "data_loading", **prep_status_info})
        ae_model: Optional[Any] = None
        node_model: Optional[Any] = None
        metrics: Dict[str, Any] = {}
        cluster_labels_dyn: Optional[np.ndarray] = None
        binn_results: Optional[Any] = None
        sindy_cluster_results: Dict[int, Any] = {}
        sindy_model: Optional[Any] = None
        sindy_diag: Optional[Any] = None
        ranking_lines: List[str] = []

        # Trajectory simulation state
        t_continuous: Optional[torch.Tensor] = None
        pred_z_samples: Optional[torch.Tensor] = None
        mean_pred_x: Optional[np.ndarray] = None
        std_pred_x: Optional[np.ndarray] = None
        pred_x_node: Optional[np.ndarray] = None
        mean_b1_np: Optional[np.ndarray] = None
        std_b0_np: Optional[np.ndarray] = None
        std_b1_np: Optional[np.ndarray] = None
        b_age: Optional[float] = None

        # Kinematic clustering and markers state
        x_traj: Optional[np.ndarray] = None
        v_traj: Optional[np.ndarray] = None
        a_traj: Optional[np.ndarray] = None
        dynamic_features: Optional[np.ndarray] = None
        # known_markers is loaded from marker_data above (line 471)
        if "known_markers" not in locals() or known_markers is None:
            known_markers = []
        novel_markers: List[str] = []

        # Discovery and enrichment state
        dtw_matrix: Optional[np.ndarray] = None
        df_top: Optional[pd.DataFrame] = None
        go_res: Optional[Any] = None

        # Theoretical and regional consistency state
        theo_cons_results: Optional[Dict[str, Any]] = None
        regional_trajectories: Optional[Dict[str, np.ndarray]] = None

        # --- TCA Integration (Optional part of Data Encoding) ---
        if self.cfg.tca.enabled:
            self.logger.info("Running TCA (Tensor Composition Analysis)")
            if not self.cfg.tca.w_prop_path:
                rec = report_status(
                    "workflow.tca",
                    STATUS_FAILED,
                    "tca.enabled=True but tca.w_prop_path not provided.",
                    fallback_used=False,
                    fallback_reason="missing_tca_w_prop_path",
                    logger_obj=self.logger,
                )
                stage_statuses["tca"] = rec
                raise ValueError("tca.enabled=True requires tca.w_prop_path.")
            try:
                # TCA expects Genes x Samples
                X_data = adata_train.X
                if hasattr(X_data, "toarray"):
                    X_data = X_data.toarray()
                X_bulk = pd.DataFrame(
                    X_data.T,
                    index=adata_train.var_names,
                    columns=adata_train.obs_names,
                )
                W_prop = pd.read_csv(self.cfg.tca.w_prop_path, index_col=0)

                z_ct_df = run_tca_analysis(
                    X_bulk, W_prop, target_cell_type=self.cfg.tca.target_cell_type
                )

                tca_status = (
                    z_ct_df.attrs.get("tca_status", STATUS_NORMAL)
                    if hasattr(z_ct_df, "attrs")
                    else STATUS_NORMAL
                )
                if tca_status != STATUS_NORMAL:
                    rec = report_status(
                        "workflow.tca",
                        tca_status,
                        f"TCA completed in non-normal state ({tca_status}).",
                        fallback_used=(tca_status == STATUS_DEGRADED),
                        fallback_reason=z_ct_df.attrs.get("fallback_reason") if hasattr(z_ct_df, "attrs") else None,
                        logger_obj=self.logger,
                    )
                    stage_statuses["tca"] = rec
                    if rec["fallback_used"]:
                        fallbacks_used.append(rec)
                elif isinstance(z_ct_df, pd.DataFrame):
                    new_x = torch.tensor(z_ct_df.values.T, dtype=torch.float32)
                    x_train = new_x
                    adata_train = ad.AnnData(
                        X=new_x.numpy(), obs=adata_train.obs, var=adata_train.var
                    )
                    rec = report_status(
                        "workflow.tca",
                        STATUS_NORMAL,
                        f"Updated training data with TCA results (Target: {self.cfg.tca.target_cell_type})",
                        logger_obj=self.logger,
                    )
                    stage_statuses["tca"] = rec
            except Exception as e:
                rec = report_status(
                    "workflow.tca",
                    STATUS_FAILED,
                    f"TCA integration failed: {e}",
                    fallback_used=False,
                    fallback_reason="tca_integration_failed",
                    logger_obj=self.logger,
                )
                stage_statuses["tca"] = rec
                raise

        # --- Pillar B: Native Cell-Type Proportion Residualization / Conditioning ---
        deconv_cfg = getattr(self.cfg, "deconv", None)
        deconv_mode = (
            str(getattr(deconv_cfg, "mode", "none") or "none").lower().strip()
            if (deconv_cfg is not None and getattr(deconv_cfg, "enabled", False))
            else "none"
        )
        base_region_conditions_train = (
            conditions_train.clone() if conditions_train is not None else None
        )
        deconv_w_ref: Optional[np.ndarray] = None
        deconv_comp_var_frac: Optional[float] = None
        deconv_raw_x_train: Optional[np.ndarray] = None
        counterfactual_mean_x: Optional[np.ndarray] = None
        counterfactual_mean_b1: Optional[np.ndarray] = None

        if deconv_mode != "none":
            from pipeline.core.deconvolution import (
                compute_counterfactual_clamped_conditions,
                estimate_celltype_proportions,
                residualize_celltype_within_age_bins,
            )

            self.logger.info(
                f"Running Cell-Type Deconvolution Ablation (mode={deconv_mode})"
            )
            custom_markers = None
            marker_json_p = getattr(deconv_cfg, "marker_json_path", None)
            if marker_json_p:
                if not os.path.exists(marker_json_p):
                    rec = report_status(
                        "workflow.deconvolution",
                        STATUS_FAILED,
                        f"Configured deconv.marker_json_path not found: {marker_json_p}",
                        fallback_used=False,
                        fallback_reason="missing_marker_json_path",
                        logger_obj=self.logger,
                    )
                    stage_statuses["deconvolution"] = rec
                    raise FileNotFoundError(
                        f"Configured deconv.marker_json_path not found: {marker_json_p}"
                    )
                with open(marker_json_p, "r", encoding="utf-8") as mf:
                    custom_markers = json.load(mf)

            w_train_np, ct_names = estimate_celltype_proportions(
                x_train.numpy(), list(adata_train.var_names), markers=custom_markers
            )
            adata_train.obsm["cell_type_proportions"] = w_train_np
            pd.DataFrame(
                w_train_np, index=adata_train.obs_names, columns=ct_names
            ).to_csv(os.path.join(out_dir, "estimated_celltype_proportions.csv"))

            ref_win = (
                float(getattr(deconv_cfg, "ref_age_min", 20.0)),
                float(getattr(deconv_cfg, "ref_age_max", 30.0)),
            )

            if deconv_mode == "residualize_proportions":
                deconv_raw_x_train = x_train.numpy().copy()
                res_dec = residualize_celltype_within_age_bins(
                    expr=deconv_raw_x_train,
                    ages=t_train.numpy(),
                    proportions=w_train_np,
                    num_bins=int(getattr(deconv_cfg, "num_age_bins", 15)),
                    ref_age_window=ref_win,
                    ridge_alpha=float(getattr(deconv_cfg, "ridge_alpha", 1.0)),
                )
                deconv_comp_var_frac = float(res_dec["compositional_variance_fraction"])
                deconv_w_ref = res_dec["w_ref"]
                x_train = torch.tensor(res_dec["expr_intrinsic"], dtype=torch.float32)
                adata_train.X = res_dec["expr_intrinsic"].copy()
                if len(x_test) > 0:
                    w_test_np, _ = estimate_celltype_proportions(
                        x_test.numpy(),
                        list(adata_test.var_names),
                        markers=custom_markers,
                    )
                    comp_test = (
                        w_test_np - res_dec["w_ref"][None, :]
                    ) @ res_dec["B_within"]
                    x_test_intr = (x_test.numpy() - comp_test).astype(np.float32)
                    x_test = torch.tensor(x_test_intr, dtype=torch.float32)
                    adata_test.X = x_test_intr.copy()
                self.logger.info(
                    f"Within-age-bin cell-type residualization complete: compositional_variance_fraction={deconv_comp_var_frac:.4f}"
                )
            elif deconv_mode == "condition_proportions":
                base_reg_np = (
                    conditions_train.numpy() if conditions_train is not None else None
                )
                c_obs_np, _, w_ref_np = compute_counterfactual_clamped_conditions(
                    base_reg_np,
                    w_train_np,
                    t_train.numpy(),
                    ref_age_window=ref_win,
                )
                conditions_train = torch.tensor(c_obs_np, dtype=torch.float32)
                deconv_w_ref = w_ref_np
                self.cfg.ae.use_condition = True
                self.cfg.node.use_condition = True
                if len(x_test) > 0:
                    w_test_np, _ = estimate_celltype_proportions(
                        x_test.numpy(),
                        list(adata_test.var_names),
                        markers=custom_markers,
                    )
                    base_reg_te = (
                        conditions_test.numpy()
                        if conditions_test is not None
                        else None
                    )
                    if base_reg_te is not None:
                        c_te_np = np.concatenate([base_reg_te, w_test_np], axis=1)
                    else:
                        c_te_np = w_test_np
                    conditions_test = torch.tensor(c_te_np, dtype=torch.float32)
                self.logger.info(
                    f"Conditioned model augmented with {len(ct_names)} cell-type proportions (total cond_dim={conditions_train.shape[1]})"
                )
            stage_statuses["deconvolution"] = report_status(
                "workflow.deconvolution",
                STATUS_NORMAL,
                f"Completed cell-type deconvolution (mode={deconv_mode}, cell_types={len(ct_names)}).",
                logger_obj=self.logger,
            )

        checkpoint_dir = os.path.join(out_dir, "checkpoints")
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        pred_x_file = os.path.join(checkpoint_dir, "pred_x_samples.pt")
        t_cont_file = os.path.join(checkpoint_dir, "t_continuous.pt")

        # Save condition encoder if fitted
        if hasattr(self, "enc_to_save"):
            with open(
                os.path.join(checkpoint_dir, "condition_encoder.pkl"), "wb"
            ) as enc_file:
                pickle.dump(self.enc_to_save, enc_file)

        ae_model = None
        node_model = None
        z_train = None
        ot_trajs = None
        t_binned = None
        c_binned_0 = None

        # ------------------------------------------------------------------
        # Step 1.2: Optimal Transport (OT) Alignment & Step 1.3: Neural ODE (NODE) Training
        # (Autoencoder training is also wrapped here)
        # ------------------------------------------------------------------
        ae_hist = None
        node_hist = None
        if getattr(self.cfg.stages, "train_models", True):
            node_mtype = getattr(self.cfg.node, "model_type", "node").lower()
            if node_mtype in ("gam", "log_poly", "dreamlet", "nature2026") and getattr(self.cfg.ae, "epochs", 50) == 0:
                self.logger.info(f"{node_mtype.upper()} Pure mode: bypassing Autoencoder training")
                ae_model = None
                z_train = x_train
                ae_hist = {"loss": []}
            else:
                self.logger.info(f"Training autoencoder ({self.cfg.ae.model_type})")
                ae_model, z_train, ae_hist = train_autoencoder(
                    x_train,
                    t_train,
                    self.cfg.ae,
                    self.cfg.device,
                    conditions=conditions_train,
                    return_history=True,
                )
                self.logger.info(f"Autoencoder trained: z_train.shape={z_train.shape}")

            t_min_train_val = float(t_train.min().item())
            if node_mtype in ("log_poly", "dreamlet", "nature2026"):
                backend = getattr(self.cfg.dreamlet, "backend", "dreamlet" if node_mtype == "dreamlet" else "log_poly")
                self.logger.info(
                    f"Initializing Nature2026 / Dreamlet model (backend={backend}, degree={getattr(self.cfg.dreamlet, 'degree', 2)})..."
                )
                node_model = Nature2026Model(
                    backend=backend,
                    degree=getattr(self.cfg.dreamlet, "degree", 2),
                    log_transform=getattr(self.cfg.dreamlet, "log_transform", True),
                    fit_space=getattr(self.cfg.dreamlet, "fit_space", "gene"),
                    smoothing_alpha=getattr(self.cfg.dreamlet, "smoothing_alpha", 0.01),
                    use_donor_random_effects=getattr(self.cfg.dreamlet, "use_donor_random_effects", True),
                    covariates=getattr(self.cfg.dreamlet, "covariates", ["sex"]),
                    rscript_path=getattr(self.cfg.dreamlet, "rscript_path", "scripts/fit_dreamlet_model.R"),
                    n_jobs=getattr(self.cfg.dreamlet, "n_jobs", -1),
                )
                node_hist = {"loss": []}
                ot_trajs = [z_train[:64]]
                c_binned_0 = None
            elif node_mtype == "gam":
                self.logger.info("Initializing GAM (Generalized Additive Model)...")
                node_model = GAMModel(
                    fit_space=getattr(self.cfg.gam, "fit_space", "gene"),
                    spline_degree=getattr(self.cfg.gam, "spline_degree", 3),
                    spline_df=getattr(self.cfg.gam, "spline_df", 5),
                    smoothing_alpha=getattr(self.cfg.gam, "smoothing_alpha", 0.05),
                    n_jobs=getattr(self.cfg.gam, "n_jobs", -1),
                    knot_strategy=getattr(self.cfg.gam, "knot_strategy", "quantile"),
                    penalty_type=getattr(self.cfg.gam, "penalty_type", "ridge"),
                )
                node_hist = {"loss": []}
                ot_trajs = [z_train[:64]]
                c_binned_0 = None
            elif (
                getattr(self.cfg.node, "training_method", "trajectory_matching")
                == "flow_matching"
                or getattr(self.cfg.node, "trajectory_mode", "single")
                in ("branched_mixture", "branched_sb")
            ):
                self.logger.info("Computing OT couplings for Flow Matching...")
                couplings, t_binned = compute_binned_ot_couplings(
                    z_train,
                    t_train,
                    c=conditions_train,
                    num_bins=self.cfg.ot.num_bins,
                    sinkhorn_eps=getattr(self.cfg.node, "ot_coupling_reg", 0.05),
                    unbalanced=self.cfg.ot.unbalanced,
                    reg_m=self.cfg.ot.reg_m,
                    time_space=getattr(self.cfg.node, "time_space", getattr(self.cfg.ot, "time_space", "linear")),
                    log_time_offset=getattr(self.cfg.node, "log_time_offset", getattr(self.cfg.ot, "log_time_offset", 1.0)),
                    t_min_ref=t_min_train_val,
                )
                self.logger.info(
                    f"Training Vector Field with Flow Matching (trajectory_mode={self.cfg.node.trajectory_mode})"
                )
                node_model, node_hist = train_flow_matching(
                    couplings,
                    self.cfg.node,
                    latent_dim=z_train.shape[1],
                    device=self.cfg.device,
                    conditions=conditions_train,
                    return_history=True,
                    t_min_ref=t_min_train_val,
                )
                ot_trajs = [torch.tensor(couplings[0][0], dtype=torch.float32)]
                c_binned_0 = (
                    torch.tensor(couplings[0][5], dtype=torch.float32)
                    if couplings[0][5] is not None
                    else None
                )
            else:
                self.logger.info("Building OT trajectory")
                ot_trajs, t_binned, c_binned_0 = build_ot_trajectory_highres(
                    z_train,
                    t_train,
                    c=conditions_train,
                    num_bins=self.cfg.ot.num_bins,
                    reg_start=self.cfg.ot.reg_start,
                    reg_end=self.cfg.ot.reg_end,
                    sinkhorn_eps=self.cfg.ot.sinkhorn_eps,
                    unbalanced=self.cfg.ot.unbalanced,
                    reg_m=self.cfg.ot.reg_m,
                    normalize_cells=self.cfg.ot.normalize_cells,
                    max_cells=getattr(self.cfg.ot, "max_cells", 512),
                    smooth=self.cfg.ot.smooth,
                    time_space=getattr(self.cfg.ot, "time_space", "linear"),
                    log_time_offset=getattr(self.cfg.ot, "log_time_offset", 1.0),
                    t_min_ref=t_min_train_val,
                )

                self.logger.info(f"Training {self.cfg.node.model_type.upper()}")
                node_model, node_hist = train_node(
                    ot_trajs[0],
                    t_binned,
                    ot_trajs,
                    self.cfg.node,
                    self.cfg.device,
                    conditions=c_binned_0,
                    return_history=True,
                    t_min_ref=t_min_train_val,
                )

            # Save model checkpoints
            if hasattr(ae_model, "state_dict"):
                torch.save(
                    ae_model.state_dict(), os.path.join(checkpoint_dir, "ae_model.pt")
                )
            if hasattr(node_model, "state_dict"):
                torch.save(
                    node_model.state_dict(),
                    os.path.join(checkpoint_dir, "node_model.pt"),
                )

            # Plot training loss curves
            try:
                curves_path = plot_training_loss_curves(ae_hist, node_hist, plots_dir)
                if curves_path:
                    self.logger.info(f"Training loss curves saved to {curves_path}")
                    tracker.log_artifact(curves_path)

                # Log time-series loss curves to MLflow for interactive charting
                if ae_hist and isinstance(ae_hist, dict):
                    for m_name, val_list in ae_hist.items():
                        if isinstance(val_list, list):
                            for ep, val in enumerate(val_list):
                                if isinstance(val, (int, float)):
                                    tracker.log_metric(f"ae_{m_name}", float(val), step=ep)

                if node_hist and isinstance(node_hist, dict):
                    for m_name, val_list in node_hist.items():
                        if isinstance(val_list, list):
                            for ep, val in enumerate(val_list):
                                if isinstance(val, (int, float)):
                                    tracker.log_metric(f"node_{m_name}", float(val), step=ep)
            except Exception as e:
                self.logger.warning(f"Failed to plot training loss curves: {e}")
        else:
            self.logger.info("Skipping model training, loading models...")

            load_dir = (
                self.cfg.model_load_dir
                if getattr(self.cfg, "model_load_dir", None)
                else checkpoint_dir
            )

            node_mtype = getattr(self.cfg.node, "model_type", "node").lower()

            # Reconstruct AE (skip if pure gene-space baseline with ae.epochs == 0)
            if node_mtype in ("gam", "log_poly", "dreamlet", "nature2026") and getattr(self.cfg.ae, "epochs", 50) == 0:
                ae_model = None
                z_train = x_train
                latent_dim = getattr(self.cfg.ae, "hidden_dim", 64)
            else:
                input_dim = x_train.shape[1]
                if (
                    getattr(self.cfg.ae, "use_condition", False)
                    and conditions_train is not None
                ):
                    if self.cfg.ae.model_type == "transformer":
                        ae_model = ConditionedTimeAwareTransformer(
                            input_dim, conditions_train.shape[1], self.cfg.ae.hidden_dim
                        )
                    elif self.cfg.ae.model_type == "time_aware":
                        ae_model = ConditionedTimeAwareAutoencoder(
                            input_dim, conditions_train.shape[1], self.cfg.ae.hidden_dim
                        )
                    elif self.cfg.ae.model_type == "time_aware_mlp":
                        ae_model = ConditionedTimeAwareMLPAutoencoder(
                            input_dim,
                            conditions_train.shape[1],
                            self.cfg.ae.hidden_dim,
                            ffn_multiplier=getattr(self.cfg.ae, "ffn_multiplier", 4),
                        )
                    elif self.cfg.ae.model_type == "region_bias":
                        ae_model = ConditionedResidualBiasAutoencoder(
                            input_dim, conditions_train.shape[1], self.cfg.ae.hidden_dim
                        )
                    elif self.cfg.ae.model_type == "region_affine":
                        ae_model = ConditionedAffineAutoencoder(
                            input_dim, conditions_train.shape[1], self.cfg.ae.hidden_dim
                        )
                    elif self.cfg.ae.model_type == "region_film_affine":
                        ae_model = ConditionedFiLMAffineAutoencoder(
                            input_dim, conditions_train.shape[1], self.cfg.ae.hidden_dim
                        )
                    elif self.cfg.ae.model_type in (
                        "region_revin_mean",
                        "region_revin_affine",
                        "region_revin_tunable",
                    ):
                        ae_model = ConditionedEmpiricalRevINAutoencoder(
                            input_dim,
                            conditions_train.shape[1],
                            self.cfg.ae.hidden_dim,
                            use_scale=(self.cfg.ae.model_type != "region_revin_mean"),
                            learnable_residual=(self.cfg.ae.model_type == "region_revin_tunable"),
                        )
                    else:
                        ae_model = ConditionedAutoencoder(
                            input_dim, conditions_train.shape[1], self.cfg.ae.hidden_dim
                        )
                else:
                    if self.cfg.ae.model_type == "transformer":
                        ae_model = TimeAwareTransformer(input_dim, self.cfg.ae.hidden_dim)
                    elif self.cfg.ae.model_type == "time_aware":
                        ae_model = TimeAwareAutoencoder(input_dim, self.cfg.ae.hidden_dim)
                    elif self.cfg.ae.model_type == "time_aware_mlp":
                        ae_model = TimeAwareMLPAutoencoder(
                            input_dim,
                            self.cfg.ae.hidden_dim,
                            ffn_multiplier=getattr(self.cfg.ae, "ffn_multiplier", 4),
                        )
                    elif self.cfg.ae.model_type == "vae":
                        ae_model = VariationalAutoencoder(input_dim, self.cfg.ae.hidden_dim)
                    else:
                        ae_model = RobustCellAutoencoder(input_dim, self.cfg.ae.hidden_dim)

                ae_pt = os.path.join(load_dir, "ae_model.pt")
                if os.path.exists(ae_pt):
                    ae_model.load_state_dict(
                        torch.load(ae_pt, map_location=self.cfg.device, weights_only=False)
                    )
                else:
                    if getattr(self.cfg.stages, "run_inference", True):
                        rec = report_status(
                            "workflow.load_checkpoint",
                            STATUS_FAILED,
                            f"Required AE checkpoint not found for run_inference=True: {ae_pt}",
                            fallback_used=False,
                            fallback_reason="missing_ae_checkpoint",
                            logger_obj=self.logger,
                        )
                        stage_statuses["checkpoint_ae"] = rec
                        raise FileNotFoundError(
                            f"Could not find AE checkpoint '{ae_pt}' with train_models=False and run_inference=True."
                        )
                    rec = report_status(
                        "workflow.load_checkpoint",
                        STATUS_DEGRADED,
                        f"AE checkpoint not found at {ae_pt} (run_inference=False).",
                        fallback_used=False,
                        fallback_reason="missing_ae_checkpoint",
                        logger_obj=self.logger,
                    )
                    stage_statuses["checkpoint_ae"] = rec
                ae_model.to(self.cfg.device)
                ae_model.eval()

                if hasattr(ae_model, "fc_mu"):
                    latent_dim = ae_model.fc_mu.out_features
                elif hasattr(self.cfg.ae, "latent_dim") and self.cfg.ae.latent_dim is not None:
                    latent_dim = self.cfg.ae.latent_dim
                else:
                    latent_dim = self.cfg.ae.hidden_dim

            # Reconstruct NODE
            node_pt = os.path.join(load_dir, "node_model.pt")
            is_branched = getattr(self.cfg.node, "trajectory_mode", "single") in (
                "branched_mixture",
                "branched_sb",
            )
            if node_mtype in ("log_poly", "dreamlet", "nature2026"):
                backend = getattr(self.cfg.dreamlet, "backend", "dreamlet" if node_mtype == "dreamlet" else "log_poly")
                node_model = Nature2026Model(
                    backend=backend,
                    degree=getattr(self.cfg.dreamlet, "degree", 2),
                    log_transform=getattr(self.cfg.dreamlet, "log_transform", True),
                    fit_space=getattr(self.cfg.dreamlet, "fit_space", "gene"),
                    smoothing_alpha=getattr(self.cfg.dreamlet, "smoothing_alpha", 0.01),
                    use_donor_random_effects=getattr(self.cfg.dreamlet, "use_donor_random_effects", True),
                    covariates=getattr(self.cfg.dreamlet, "covariates", ["sex"]),
                    rscript_path=getattr(self.cfg.dreamlet, "rscript_path", "scripts/fit_dreamlet_model.R"),
                    n_jobs=getattr(self.cfg.dreamlet, "n_jobs", -1),
                )
            elif node_mtype == "gam":
                node_model = GAMModel(
                    fit_space=getattr(self.cfg.gam, "fit_space", "gene"),
                    spline_degree=getattr(self.cfg.gam, "spline_degree", 3),
                    spline_df=getattr(self.cfg.gam, "spline_df", 5),
                    smoothing_alpha=getattr(self.cfg.gam, "smoothing_alpha", 0.05),
                    n_jobs=getattr(self.cfg.gam, "n_jobs", -1),
                    knot_strategy=getattr(self.cfg.gam, "knot_strategy", "quantile"),
                    penalty_type=getattr(self.cfg.gam, "penalty_type", "ridge"),
                )
            elif is_branched:
                cond_dim = (
                    conditions_train.shape[1]
                    if (getattr(self.cfg.node, "use_condition", False) and conditions_train is not None)
                    else None
                )
                if getattr(self.cfg.node, "time_space", "linear") == "log":
                    saved_t_min = float(t_train.min().item())
                    if os.path.exists(node_pt):
                        try:
                            sd_peek = torch.load(node_pt, map_location=self.cfg.device, weights_only=False)
                            if isinstance(sd_peek, dict) and "_t_min_ref" in sd_peek:
                                saved_t_min = float(sd_peek["_t_min_ref"].item())
                        except Exception as peek_err:
                            rec = report_status(
                                "workflow.load_checkpoint",
                                STATUS_DEGRADED,
                                f"Failed to inspect _t_min_ref from {node_pt} ({peek_err}); using t_train.min()={saved_t_min:.3f}.",
                                fallback_used=True,
                                fallback_reason="node_ckpt_peek_failed",
                                logger_obj=self.logger,
                            )
                            stage_statuses["node_ckpt_peek"] = rec
                            fallbacks_used.append(rec)
                    log_off = float(getattr(self.cfg.node, "log_time_offset", 1.0))
                    b_init_arr, _ = transform_to_log_age(
                        np.array([float(self.cfg.node.branch_age)]),
                        offset=log_off,
                        t_min=saved_t_min,
                    )
                    b_hi, _ = transform_to_log_age(
                        np.array([float(self.cfg.node.branch_age) + 0.5 * float(self.cfg.node.branch_transition_width)]),
                        offset=log_off,
                        t_min=saved_t_min,
                    )
                    b_lo, _ = transform_to_log_age(
                        np.array([max(saved_t_min, float(self.cfg.node.branch_age) - 0.5 * float(self.cfg.node.branch_transition_width))]),
                        offset=log_off,
                        t_min=saved_t_min,
                    )
                    init_b_age = float(b_init_arr[0])
                    init_t_width = max(float(b_hi[0] - b_lo[0]), 0.15)
                    node_model = BranchedVectorFieldNet(
                        latent_dim,
                        num_branches=self.cfg.node.num_branches,
                        branch_age=init_b_age,
                        learnable_branch_age=getattr(self.cfg.node, "learnable_branch_age", True),
                        transition_width=init_t_width,
                        dropout_p=self.cfg.node.dropout_p,
                        condition_dim=cond_dim,
                        t_min_ref=saved_t_min,
                    )
                else:
                    node_model = BranchedVectorFieldNet(
                        latent_dim,
                        num_branches=self.cfg.node.num_branches,
                        branch_age=self.cfg.node.branch_age,
                        learnable_branch_age=getattr(self.cfg.node, "learnable_branch_age", True),
                        transition_width=self.cfg.node.branch_transition_width,
                        dropout_p=self.cfg.node.dropout_p,
                        condition_dim=cond_dim,
                    )
            elif getattr(self.cfg.node, "model_type", "node") == "phoenix":
                node_model = PHOENIX_ODEFunc(
                    num_genes=latent_dim,
                    hill_n=getattr(self.cfg.node, "hill_n", 2.0),
                    hill_k=getattr(self.cfg.node, "hill_k", 1.0),
                )
            elif node_mtype == "sde":
                cond_dim = (
                    conditions_train.shape[1]
                    if (getattr(self.cfg.node, "use_condition", False) and conditions_train is not None)
                    else None
                )
                node_model = NeuralSDE(
                    latent_dim=latent_dim,
                    dropout_p=self.cfg.node.dropout_p,
                    condition_dim=cond_dim,
                )
            elif (
                getattr(self.cfg.node, "use_condition", False)
                and conditions_train is not None
            ):
                node_model = ConditionedVectorFieldNet(
                    latent_dim,
                    conditions_train.shape[1],
                    dropout_p=self.cfg.node.dropout_p,
                )
            else:
                node_model = VectorFieldNet(latent_dim, self.cfg.node.dropout_p)

            if os.path.exists(node_pt):
                sd = torch.load(node_pt, map_location=self.cfg.device, weights_only=False)
                if isinstance(sd, dict):
                    for k, v in node_model.state_dict().items():
                        if k.endswith("_t_min_ref") and k not in sd:
                            sd[k] = v
                node_model.load_state_dict(sd)
            else:
                if getattr(self.cfg.stages, "run_inference", True):
                    rec = report_status(
                        "workflow.load_checkpoint",
                        STATUS_FAILED,
                        f"Required NODE checkpoint not found for run_inference=True: {node_pt}",
                        fallback_used=False,
                        fallback_reason="missing_node_checkpoint",
                        logger_obj=self.logger,
                    )
                    stage_statuses["checkpoint_node"] = rec
                    raise FileNotFoundError(
                        f"Could not find NODE checkpoint '{node_pt}' with train_models=False and run_inference=True."
                    )
                rec = report_status(
                    "workflow.load_checkpoint",
                    STATUS_DEGRADED,
                    f"NODE checkpoint not found at {node_pt} (run_inference=False).",
                    fallback_used=False,
                    fallback_reason="missing_node_checkpoint",
                    logger_obj=self.logger,
                )
                stage_statuses["checkpoint_node"] = rec
            node_model.to(self.cfg.device)
            node_model.eval()

            # Also we need ot_trajs[0] and t_continuous for inference.
            # If we didn't train, we need to rebuild the initial state (z0) from the current region's train set.
            # To get accurate zero-shot inference for this region across the full lifespan, we encode x_train to get z_train.
            if getattr(self.cfg.stages, "run_inference", True) and ae_model is not None:
                self.logger.info(
                    "Building initial state for inference from current dataset..."
                )
                with torch.no_grad():
                    is_vae = isinstance(ae_model, VariationalAutoencoder)
                    is_transformer = isinstance(
                        ae_model,
                        (
                            TimeAwareAutoencoder,
                            TimeAwareTransformer,
                            TimeAwareMLPAutoencoder,
                            ConditionedTimeAwareAutoencoder,
                            ConditionedTimeAwareTransformer,
                            ConditionedTimeAwareMLPAutoencoder,
                        ),
                    )
                    xt = x_train.to(self.cfg.device)
                    tt = (
                        t_train.unsqueeze(-1).to(self.cfg.device)
                        if not is_transformer
                        else t_train.unsqueeze(0).unsqueeze(-1).to(self.cfg.device)
                    )

                    if is_vae:
                        mu, _ = ae_model.encode(xt)
                        z_train = mu.cpu()
                    elif (
                        getattr(self.cfg.ae, "use_condition", False)
                        and conditions_train is not None
                    ):
                        c = conditions_train.to(self.cfg.device)
                        if is_transformer:
                            xt_3d = xt.unsqueeze(0)
                            ct_3d = c.unsqueeze(0)
                            z_train = ae_model.encode(xt_3d, tt, ct_3d).reshape(-1, self.cfg.ae.hidden_dim).cpu()
                        else:
                            z_train = ae_model.encode(xt, c).cpu()
                    else:
                        if is_transformer:
                            xt_3d = xt.unsqueeze(0)
                            z_train = ae_model.encode(xt_3d, tt).reshape(-1, self.cfg.ae.hidden_dim).cpu()
                        else:
                            z_train = ae_model.encode(xt, tt).cpu()

                    # Defensive safeguard: ensure z_train is strictly 2D [N, hidden_dim]
                    if z_train.ndim == 3 and z_train.shape[0] == 1:
                        z_train = z_train.squeeze(0)

                # We use z_train as the starting point for this region's simulation to cover the full lifespan.
                # Specifically, we take the mean of the youngest cells to get a single z0, or just use the OT pipeline on z_train.
                # Simplest robust approach: build OT on the full subset!
                ot_trajs, t_binned, c_binned_0 = build_ot_trajectory_highres(
                    z_train,
                    t_train,
                    c=conditions_train,
                    num_bins=self.cfg.ot.num_bins,
                    reg_start=self.cfg.ot.reg_start,
                    reg_end=self.cfg.ot.reg_end,
                    sinkhorn_eps=self.cfg.ot.sinkhorn_eps,
                    unbalanced=self.cfg.ot.unbalanced,
                    reg_m=self.cfg.ot.reg_m,
                    normalize_cells=self.cfg.ot.normalize_cells,
                    max_cells=getattr(self.cfg.ot, "max_cells", 512),
                    smooth=self.cfg.ot.smooth,
                    time_space=getattr(self.cfg.ot, "time_space", "linear"),
                    log_time_offset=getattr(self.cfg.ot, "log_time_offset", 1.0),
                    t_min_ref=float(node_model._t_min_ref.item()) if hasattr(node_model, "_t_min_ref") else float(t_train.min().item()),
                )

        # ------------------------------------------------------------------
        # Step 1.4: Trajectory Simulation
        # ------------------------------------------------------------------
        if getattr(self.cfg.stages, "run_inference", True):
            t_continuous = _build_inference_time_grid(
                t_train, t_test, steps=self.cfg.node.inference_time_step
            )

            node_mtype = getattr(self.cfg.node, "model_type", "node").lower()
            if node_mtype in ("gam", "log_poly", "dreamlet", "nature2026"):
                if "donor_id" in adata_train.obs and "subject_id" in adata_train.obs:
                    donor_s = adata_train.obs["donor_id"].astype(str).values
                    subj_s = adata_train.obs["subject_id"].astype(str).values
                    donor_ids = np.where(
                        (donor_s != "nan") & (donor_s != "") & (donor_s != "None"),
                        donor_s,
                        subj_s,
                    )
                elif "donor_id" in adata_train.obs:
                    donor_ids = adata_train.obs["donor_id"].astype(str).values
                elif "subject_id" in adata_train.obs:
                    donor_ids = adata_train.obs["subject_id"].astype(str).values
                else:
                    donor_ids = None
                self.logger.info(
                    f"Running {node_mtype.upper()} inference..."
                )
                fit_kwargs = dict(
                    x_train=x_train,
                    t_train=t_train,
                    t_continuous=t_continuous,
                    ae_model=ae_model,
                    device=self.cfg.device,
                    gene_names=list(adata_train.var_names),
                    donor_ids=donor_ids,
                )
                if node_mtype in ("gam", "log_poly", "dreamlet", "nature2026"):
                    fit_kwargs["refit"] = getattr(self.cfg.stages, "train_models", True)
                mean_pred_x_np, std_pred_x_np, pred_x_train_np, pred_z_samples = node_model.fit_and_predict(**fit_kwargs)
                if getattr(self.cfg.stages, "train_models", True) and hasattr(node_model, "state_dict"):
                    torch.save(
                        node_model.state_dict(),
                        os.path.join(checkpoint_dir, "node_model.pt"),
                    )
                if pred_z_samples is None:
                    # Provide dummy latent trajectory if AE was disabled
                    pred_z_samples = torch.zeros(1, len(t_continuous), 1, getattr(self.cfg.ae, "hidden_dim", 64))

                # Shape: [1, T, 1, genes]
                pred_x_samples = torch.tensor(mean_pred_x_np, dtype=torch.float32).unsqueeze(0).unsqueeze(2)
                pred_x_samples_b1 = None
                gam_std_pred_x = torch.tensor(std_pred_x_np, dtype=torch.float32)
            else:
                self.logger.info("Running NODE inference")
                is_branched = getattr(self.cfg.node, "trajectory_mode", "single") in (
                    "branched_mixture",
                    "branched_sb",
                )
                is_sde = (
                    getattr(self.cfg.node, "trajectory_mode", "single") == "branched_sb"
                    or node_mtype == "sde"
                )
                sigma = getattr(self.cfg.node, "sb_diffusion_scale", 0.05)

                is_log_node = getattr(self.cfg.node, "time_space", "linear") == "log"
                max_dt_integ = None
                if is_log_node:
                    log_off = float(getattr(self.cfg.node, "log_time_offset", 1.0))
                    t_min_ref_val = (
                        float(node_model._t_min_ref.item())
                        if hasattr(node_model, "_t_min_ref")
                        else float(t_train.min().item())
                    )
                    t_integ, _ = transform_to_log_age(
                        t_continuous, offset=log_off, t_min=t_min_ref_val
                    )
                    t_integ_span = max(float(t_integ[-1].item() - t_integ[0].item()), 1e-3)
                    max_dt_integ = t_integ_span / 200.0
                else:
                    t_integ = t_continuous

                # c_binned_0 comes from OT alignment (initial snapshot donor conditions).
                # Sample branch 0 (baseline trajectory)
                pred_z_samples = _sample_node_predictions(
                    node_model,
                    ot_trajs[0],
                    t_integ,
                    n_samples=self.cfg.mc_samples,
                    device=self.cfg.device,
                    conditions=c_binned_0,
                    branch_idx=0,
                    is_sde=is_sde,
                    sigma=sigma,
                    max_dt=max_dt_integ,
                )

                pred_z_samples_b1 = None
                if is_branched and self.cfg.node.num_branches > 1:
                    self.logger.info("Sampling branch 1 trajectory...")
                    pred_z_samples_b1 = _sample_node_predictions(
                        node_model,
                        ot_trajs[0],
                        t_integ,
                        n_samples=self.cfg.mc_samples,
                        device=self.cfg.device,
                        conditions=c_binned_0,
                        branch_idx=1,
                        is_sde=is_sde,
                        sigma=sigma,
                        max_dt=max_dt_integ,
                    )

                # ------------------------------------------------------------------
                # Step 1.5: Decoding
                # ------------------------------------------------------------------
                self.logger.info("Decoding to expression space")
                ae_model.eval()

                def _decode_samples(z_samples, cond_override=None):
                    c_dec = cond_override if cond_override is not None else c_binned_0
                    with torch.no_grad():
                        n_samp, T, n_cells, zdim = z_samples.shape
                        pred_x_list = []
                        for s in range(n_samp):
                            z_tensor = z_samples[s].to(self.cfg.device)
                            if (
                                getattr(self.cfg.ae, "use_condition", False)
                                and c_dec is not None
                            ):
                                T_steps = z_tensor.shape[0]
                                c_expanded = (
                                    c_dec.unsqueeze(0)
                                    .expand(T_steps, -1, -1)
                                    .to(self.cfg.device)
                                )
                                decoded = ae_model.decode(z_tensor, c_expanded).cpu()
                            else:
                                decoded = ae_model.decode(z_tensor).cpu()
                            pred_x_list.append(decoded.unsqueeze(0))
                        return torch.cat(pred_x_list, dim=0)

                pred_x_samples = _decode_samples(pred_z_samples)
                pred_x_samples_b1 = (
                    _decode_samples(pred_z_samples_b1)
                    if pred_z_samples_b1 is not None
                    else None
                )
                gam_std_pred_x = None

                # Counterfactual composition-clamped rollout (Pillar B: condition_proportions)
                if (
                    deconv_mode == "condition_proportions"
                    and deconv_w_ref is not None
                    and c_binned_0 is not None
                ):
                    self.logger.info(
                        "Sampling counterfactual trajectory clamped at young-adult cell-type proportions..."
                    )
                    k_ct = len(deconv_w_ref)
                    c_binned_0_cf = c_binned_0.clone()
                    c_binned_0_cf[:, -k_ct:] = torch.tensor(
                        deconv_w_ref, dtype=torch.float32
                    ).unsqueeze(0)
                    pred_z_cf = _sample_node_predictions(
                        node_model,
                        ot_trajs[0],
                        t_integ,
                        n_samples=max(4, min(10, self.cfg.mc_samples)),
                        device=self.cfg.device,
                        conditions=c_binned_0_cf,
                        branch_idx=0,
                        is_sde=is_sde,
                        sigma=sigma,
                        max_dt=max_dt_integ,
                    )
                    counterfactual_mean_x = (
                        _decode_samples(pred_z_cf, cond_override=c_binned_0_cf)
                        .mean(dim=(0, 2))
                        .cpu()
                        .numpy()
                    )
                    if is_branched and self.cfg.node.num_branches > 1:
                        pred_z_cf_b1 = _sample_node_predictions(
                            node_model,
                            ot_trajs[0],
                            t_integ,
                            n_samples=max(4, min(10, self.cfg.mc_samples)),
                            device=self.cfg.device,
                            conditions=c_binned_0_cf,
                            branch_idx=1,
                            is_sde=is_sde,
                            sigma=sigma,
                            max_dt=max_dt_integ,
                        )
                        counterfactual_mean_b1 = (
                            _decode_samples(pred_z_cf_b1, cond_override=c_binned_0_cf)
                            .mean(dim=(0, 2))
                            .cpu()
                            .numpy()
                        )

            checkpoint_data = {
                "pred_z_samples": pred_z_samples.cpu(),
                "mean_pred_x": pred_x_samples.mean(dim=(0, 2)).cpu(),
                "std_pred_x": (
                    gam_std_pred_x
                    if gam_std_pred_x is not None
                    else pred_x_samples.std(dim=(0, 2)).cpu()
                ),
                "pred_x_node": pred_x_samples.mean(dim=0).cpu(),
                "pred_x_samples_viz": torch.stack(
                    [
                        pred_x_samples[i].mean(dim=1).cpu()
                        for i in range(pred_x_samples.shape[0])
                    ]
                ),
                "num_genes": pred_x_samples.size(-1),
                "mc_samples": self.cfg.mc_samples,
                "trajectory_mode": getattr(
                    self.cfg.node, "trajectory_mode", "single"
                ),
            }
            if counterfactual_mean_x is not None:
                checkpoint_data["mean_pred_x_counterfactual_intrinsic"] = torch.tensor(
                    counterfactual_mean_x, dtype=torch.float32
                )
            if counterfactual_mean_b1 is not None:
                checkpoint_data["mean_pred_x_branch1_counterfactual_intrinsic"] = (
                    torch.tensor(counterfactual_mean_b1, dtype=torch.float32)
                )

            if pred_x_samples_b1 is not None:
                checkpoint_data["pred_z_branch1"] = pred_z_samples_b1.cpu()
                checkpoint_data["mean_pred_x_branch1"] = pred_x_samples_b1.mean(
                    dim=(0, 2)
                ).cpu()
                checkpoint_data["std_pred_x_branch1"] = pred_x_samples_b1.std(
                    dim=(0, 2)
                ).cpu()
                checkpoint_data["pred_x_node_branch1"] = pred_x_samples_b1.mean(
                    dim=0
                ).cpu()
                del pred_x_samples_b1

            del pred_x_samples

            torch.save(checkpoint_data, pred_x_file)
            torch.save(t_continuous, t_cont_file)
            self.logger.info(f"Predictions saved to {checkpoint_dir}")
        else:
            self.logger.info("Skipping inference, loading pred_x_samples.pt...")
            load_dir = (
                self.cfg.model_load_dir
                if getattr(self.cfg, "model_load_dir", None)
                else checkpoint_dir
            )
            load_pred_x = os.path.join(load_dir, "pred_x_samples.pt")
            load_t_cont = os.path.join(load_dir, "t_continuous.pt")
            if not (os.path.exists(load_pred_x) and os.path.exists(load_t_cont)):
                load_pred_x = pred_x_file
                load_t_cont = t_cont_file

            if os.path.exists(load_pred_x) and os.path.exists(load_t_cont):
                checkpoint_data = torch.load(
                    load_pred_x, map_location="cpu", weights_only=False
                )
                t_continuous = torch.load(
                    load_t_cont, map_location="cpu", weights_only=False
                )
                # Legacy check
                if not isinstance(checkpoint_data, dict):
                    pred_x_samples = checkpoint_data
                    checkpoint_data = {
                        "mean_pred_x": pred_x_samples.mean(dim=(0, 2)).cpu(),
                        "std_pred_x": pred_x_samples.std(dim=(0, 2)).cpu(),
                        "pred_x_node": pred_x_samples.mean(dim=0).cpu(),
                        "pred_x_samples_viz": torch.stack(
                            [
                                pred_x_samples[i].mean(dim=1).cpu()
                                for i in range(pred_x_samples.shape[0])
                            ]
                        ),
                        "num_genes": pred_x_samples.size(-1),
                        "mc_samples": pred_x_samples.shape[0],
                    }
                if "pred_z_samples" in checkpoint_data:
                    pred_z_samples = checkpoint_data["pred_z_samples"]
            else:
                self.logger.warning(
                    f"Checkpoints not found in {load_dir}. Setting predictions to None."
                )
                checkpoint_data = None
                t_continuous = None

        # ------------------------------------------------------------------
        # Step 1.6: Aggregation & Visualization
        # ------------------------------------------------------------------
        if checkpoint_data is not None and "mean_pred_x" in checkpoint_data:
            mean_pred_x = checkpoint_data["mean_pred_x"].numpy()  # [T, genes]
            std_pred_x = checkpoint_data["std_pred_x"].numpy() / np.sqrt(
                checkpoint_data["mc_samples"]
            )  # [T, genes], Standard Error of the Mean: SEM
            pred_x_node = checkpoint_data["pred_x_node"].numpy()  # [T, cells, genes]
            num_genes = checkpoint_data["num_genes"]
            x_gene_features = einops.rearrange(
                pred_x_node, "t c g -> g (t c)"
            )  # [T, cells, genes] -> [genes, T, cells] -> [genes, T * cells]
            self.logger.info(f"x_gene_features: {x_gene_features.shape}")
            pred_x_samples_viz = list(checkpoint_data["pred_x_samples_viz"].numpy())
        else:
            if getattr(self.cfg.stages, "run_inference", True):
                raise RuntimeError(
                    "Inference stage was enabled (cfg.stages.run_inference=True), but failed to produce trajectory predictions."
                )
            if getattr(self.cfg.stages, "downstream", True) or getattr(self.cfg.stages, "evaluate_metrics", True):
                raise RuntimeError(
                    "No trajectory predictions available from checkpoint, but downstream stages or metric evaluation was requested."
                )
            mean_pred_x = std_pred_x = pred_x_node = num_genes = x_gene_features = (
                pred_x_samples_viz
            ) = None
            self.logger.warning(
                "No trajectory predictions available. Skipping downstream evaluation stages."
            )
            tracker.end_run()
            return {
                "metrics": metrics,
                "autoencoder": ae_model,
                "node": node_model,
                "adata_train": adata_train,
                "adata_test": adata_test,
                "mean_pred_x": None,
                "std_pred_x": None,
                "pred_x_node": None,
                "cluster_labels": None,
                "binn_results": None,
            }

        # Extract branch predictions if available
        mean_b1_np = None
        std_b0_np = None
        std_b1_np = None
        pred_x_node_b1_np = None
        b_age = None
        if isinstance(checkpoint_data, dict):
            cf_x = checkpoint_data.get("mean_pred_x_counterfactual_intrinsic", None)
            cf_b1 = checkpoint_data.get("mean_pred_x_branch1_counterfactual_intrinsic", None)
            if cf_x is not None and counterfactual_mean_x is None:
                counterfactual_mean_x = (
                    cf_x.numpy() if isinstance(cf_x, torch.Tensor) else np.asarray(cf_x)
                )
            if cf_b1 is not None and counterfactual_mean_b1 is None:
                counterfactual_mean_b1 = (
                    cf_b1.numpy() if isinstance(cf_b1, torch.Tensor) else np.asarray(cf_b1)
                )
            mean_b1 = checkpoint_data.get("mean_pred_x_branch1", None)
            std_b0 = checkpoint_data.get("std_pred_x", None)
            std_b1 = checkpoint_data.get("std_pred_x_branch1", None)
            pred_x_node_b1 = checkpoint_data.get("pred_x_node_branch1", None)
            mean_b1_np = mean_b1.numpy() if isinstance(mean_b1, torch.Tensor) else mean_b1
            std_b0_np = std_b0.numpy() if isinstance(std_b0, torch.Tensor) else std_b0
            std_b1_np = std_b1.numpy() if isinstance(std_b1, torch.Tensor) else std_b1
            pred_x_node_b1_np = (
                pred_x_node_b1.numpy()
                if isinstance(pred_x_node_b1, torch.Tensor)
                else pred_x_node_b1
            )
            if mean_b1_np is not None:
                raw_b_age = (
                    float(node_model.branch_age.item())
                    if hasattr(node_model, "branch_age")
                    else getattr(self.cfg.node, "branch_age", 45.0)
                )
                if getattr(self.cfg.node, "time_space", "linear") == "log" and hasattr(node_model, "branch_age"):
                    log_off = float(getattr(self.cfg.node, "log_time_offset", 1.0))
                    t_min_ref_val = (
                        float(node_model._t_min_ref.item())
                        if hasattr(node_model, "_t_min_ref")
                        else float(t_train.min().item())
                    )
                    b_age = float(inverse_log_age(np.array([raw_b_age]), offset=log_off, t_min=t_min_ref_val)[0])
                else:
                    b_age = raw_b_age
                self.logger.info(f"Learned / Effective Branching Age: {b_age:.1f} years")

        # Fail-fast check for branched trajectory mode
        is_branched_mode = getattr(self.cfg.node, "trajectory_mode", "single") in (
            "branched_mixture",
            "branched_sb",
        )
        if is_branched_mode and getattr(self.cfg.node, "num_branches", 1) > 1:
            if mean_b1_np is None:
                raise RuntimeError(
                    f"Trajectory mode is '{self.cfg.node.trajectory_mode}', but Branch 1 predictions "
                    "('mean_b1_np') were not generated or loaded. Downstream branch analysis cannot proceed."
                )

        if getattr(self.cfg.plots, "kinematic_score", True):
            if pred_z_samples is None:
                raise RuntimeError(
                    "Plotting kinematic score genes was requested (cfg.plots.kinematic_score=True), "
                    "but 'pred_z_samples' is None. Trajectory inference or checkpoint loading must provide latent samples."
                )
            for method in ["peak", "tv", "accel"]:
                plot_high_kinematic_score_genes(
                    adata_train,
                    pred_z_samples,
                    mean_pred_x,
                    t_continuous,
                    out_dir,
                    top_n_genes=[30, 50, 100],
                    scoring_method=method,
                    mean_pred_x_branch1=mean_b1_np,
                    std_pred_x=std_b0_np,
                    std_pred_x_branch1=std_b1_np,
                    branch_age=b_age,
                )

        if getattr(self.cfg.stages, "evaluate_metrics", True):
            self.logger.info("Evaluating metrics on training data")
            x_train_np = x_train.numpy()
            t_train_np = t_train.numpy()
            t_cont_np = t_continuous.numpy()
            metrics = compute_all_metrics(pred_x_node, x_train_np)

            if mean_pred_x is not None:
                # Interpolate the predicted continuous trajectory to the exact ages of the full cell population
                f_interp = interp1d(
                    t_cont_np, mean_pred_x, axis=0, fill_value="extrapolate"
                )
                pred_at_train = f_interp(t_train_np)  # [cells, genes]
                traj_metrics = compute_trajectory_metrics(pred_at_train, x_train_np)
                metrics.update(traj_metrics)

                num_eval_bins = getattr(self.cfg.ot, "num_bins", 15)
                binned_metrics = compute_binned_trajectory_metrics(
                    mean_pred_x=mean_pred_x,
                    t_continuous=t_cont_np,
                    x_obs=x_train_np,
                    t_obs=t_train_np,
                    num_bins=num_eval_bins,
                )
                binned_status = binned_metrics.get("status", STATUS_NORMAL)
                stage_statuses["binned_metrics"] = {"status": binned_status}
                if binned_status != STATUS_NORMAL:
                    fallbacks_used.append({"stage": "binned_metrics", "status": binned_status})
                binned_numeric = {
                    k: float(v)
                    for k, v in binned_metrics.items()
                    if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
                }
                metrics.update(binned_numeric)
                f_interp_eval = f_interp

                # Compute branch-specific and 2-branch mixture metrics if branched
                if mean_b1_np is not None:
                    # Preserve individual Branch 0 metrics before updating population mixture metrics
                    metrics["branch0_emd"] = float(metrics["emd"])
                    metrics.update({f"branch0_{k}": v for k, v in traj_metrics.items()})
                    metrics.update({f"branch0_{k}": v for k, v in binned_numeric.items()})

                    branch_div = np.linalg.norm(mean_pred_x - mean_b1_np, axis=1)
                    metrics["branch_divergence_mean"] = float(np.mean(branch_div))
                    metrics["branch_divergence_max"] = float(np.max(branch_div))
                    if b_age is not None:
                        metrics["branch_age_learned"] = float(b_age)
                        t_min_ref_gate = (
                            float(node_model._t_min_ref.item())
                            if hasattr(node_model, "_t_min_ref")
                            else None
                        )
                        gate_metrics = _compute_branch_gate_metrics(
                            branch_age=float(b_age),
                            t_train=t_train,
                            node_hist=node_hist,
                            t_binned=t_binned,
                            time_space=getattr(self.cfg.node, "time_space", "linear"),
                            log_time_offset=float(
                                getattr(self.cfg.node, "log_time_offset", 1.0)
                            ),
                            t_min_ref=t_min_ref_gate,
                        )
                        metrics.update(gate_metrics)
                        self.logger.info(
                            f"Branch gate: age={float(b_age):.2f}y, "
                            f"clamp=[{gate_metrics['branch_age_clamp_lo']:.2f}, {gate_metrics['branch_age_clamp_hi']:.2f}], "
                            f"hit_lo={gate_metrics['branch_age_hit_lower_clamp']:.0f}, "
                            f"hit_hi={gate_metrics['branch_age_hit_upper_clamp']:.0f}, "
                            f"bifurcation_detected={gate_metrics['bifurcation_detected']:.0f}"
                        )

                    f_interp_b1 = interp1d(
                        t_cont_np, mean_b1_np, axis=0, fill_value="extrapolate"
                    )
                    pred_b1_at_train = f_interp_b1(t_train_np)
                    traj_b1_metrics = compute_trajectory_metrics(
                        pred_b1_at_train, x_train_np
                    )
                    binned_b1_metrics = compute_binned_trajectory_metrics(
                        mean_pred_x=mean_b1_np,
                        t_continuous=t_cont_np,
                        x_obs=x_train_np,
                        t_obs=t_train_np,
                        num_bins=num_eval_bins,
                    )
                    binned_b1_numeric = {
                        k: float(v)
                        for k, v in binned_b1_metrics.items()
                        if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
                    }
                    metrics.update({f"branch1_{k}": v for k, v in traj_b1_metrics.items()})
                    metrics.update({f"branch1_{k}": v for k, v in binned_b1_numeric.items()})

                    # 2-branch mixture population trajectory (50/50 bifurcation ensemble)
                    mean_pred_x_mix = 0.5 * (mean_pred_x + mean_b1_np)
                    f_interp_mix = interp1d(
                        t_cont_np, mean_pred_x_mix, axis=0, fill_value="extrapolate"
                    )
                    pred_mix_at_train = f_interp_mix(t_train_np)
                    mix_traj_metrics = compute_trajectory_metrics(
                        pred_mix_at_train, x_train_np
                    )
                    mix_binned_metrics = compute_binned_trajectory_metrics(
                        mean_pred_x=mean_pred_x_mix,
                        t_continuous=t_cont_np,
                        x_obs=x_train_np,
                        t_obs=t_train_np,
                        num_bins=num_eval_bins,
                    )
                    mix_binned_numeric = {
                        k: float(v)
                        for k, v in mix_binned_metrics.items()
                        if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
                    }
                    metrics.update({f"mixture_{k}": v for k, v in mix_traj_metrics.items()})
                    metrics.update({f"mixture_{k}": v for k, v in mix_binned_numeric.items()})
                    # Set primary population summary metrics to the 2-branch mixture for fair comparison
                    metrics.update(mix_traj_metrics)
                    metrics.update(mix_binned_numeric)
                    f_interp_eval = f_interp_mix

                    if pred_x_node_b1_np is not None and pred_x_node is not None:
                        b1_all = compute_all_metrics(pred_x_node_b1_np, x_train_np)
                        metrics["branch1_emd"] = float(b1_all["emd"])
                        pred_x_node_mix = np.concatenate(
                            [pred_x_node, pred_x_node_b1_np], axis=1
                        )
                        mix_all = compute_all_metrics(pred_x_node_mix, x_train_np)
                        metrics["mixture_emd"] = float(mix_all["emd"])
                        metrics.update(mix_all)

                        # Post-branch gene-wise 1D Wasserstein distance (t >= branch_age)
                        eff_b_age = (
                            float(b_age)
                            if b_age is not None
                            else float(getattr(self.cfg.node, "branch_age", 45.0))
                        )
                        post_t_mask = t_cont_np >= eff_b_age
                        post_obs_mask = t_train_np >= eff_b_age
                        if np.any(post_t_mask) and np.sum(post_obs_mask) >= 2:
                            q_grid = np.linspace(0.005, 0.995, 100)
                            obs_post_q = np.quantile(
                                x_train_np[post_obs_mask], q_grid, axis=0
                            )
                            b0_post_flat = pred_x_node[post_t_mask].reshape(
                                -1, pred_x_node.shape[-1]
                            )
                            mix_post_flat = pred_x_node_mix[post_t_mask].reshape(
                                -1, pred_x_node_mix.shape[-1]
                            )
                            b0_post_q = np.quantile(b0_post_flat, q_grid, axis=0)
                            mix_post_q = np.quantile(mix_post_flat, q_grid, axis=0)
                            metrics["branch0_post_branch_gene_w1"] = float(
                                np.mean(np.abs(b0_post_q - obs_post_q))
                            )
                            metrics["post_branch_gene_w1"] = float(
                                np.mean(np.abs(mix_post_q - obs_post_q))
                            )

                # Held-out evaluation: legacy flag (are_all_data_used_for_train=False)
                # OR any Pillar A split_strategy (donor_holdout / donor_kfold / age_window).
                split_strategy_eval = str(
                    getattr(self.cfg.data, "split_strategy", "none") or "none"
                ).lower().strip()
                holdout_active = (split_strategy_eval != "none") or (
                    not getattr(self.cfg.data, "are_all_data_used_for_train", True)
                )
                if holdout_active and len(x_test) > 0:
                    self.logger.info("Evaluating metrics on test (hold-out) data")
                    pred_at_test = f_interp_eval(t_test.numpy())
                    test_traj_metrics = compute_trajectory_metrics(
                        pred_at_test, x_test.numpy()
                    )
                    metrics.update(
                        {f"test_{k}": v for k, v in test_traj_metrics.items()}
                    )

                # Pillar A split metadata (leak audit) & Pillar B compositional variance
                split_info = getattr(adata_train, "uns", {}).get("ablation_split_info", None)
                if isinstance(split_info, dict):
                    for k_s in (
                        "n_train_samples",
                        "n_test_samples",
                        "n_train_donors",
                        "n_test_donors",
                        "donor_overlap_count",
                    ):
                        v_s = split_info.get(k_s, None)
                        if v_s is not None:
                            metrics[k_s] = float(v_s)
                if deconv_comp_var_frac is not None:
                    metrics["compositional_variance_fraction"] = float(deconv_comp_var_frac)

                # Sampling-density uncertainty calibration (+ holdout binned/W1/coverage)
                try:
                    from pipeline.core.ablation_splits import (
                        evaluate_holdout_and_uncertainty_calibration,
                    )

                    is_mix_eval = mean_b1_np is not None
                    eval_mean = mean_pred_x_mix if is_mix_eval else mean_pred_x
                    eval_nodes = (
                        pred_x_node_mix
                        if (is_mix_eval and pred_x_node_b1_np is not None and pred_x_node is not None)
                        else pred_x_node
                    )
                    std_src = std_b0_np if std_b0_np is not None else std_pred_x
                    if isinstance(std_src, torch.Tensor):
                        std_src = std_src.detach().cpu().numpy()
                    cal_kwargs = dict(
                        mean_pred_x=np.asarray(eval_mean),
                        std_pred_x=(np.asarray(std_src) if std_src is not None else None),
                        t_continuous=t_cont_np,
                        x_train=x_train_np,
                        t_train=t_train_np,
                    )
                    if holdout_active and len(x_test) > 0:
                        cal_kwargs.update(
                            x_test=x_test.numpy(),
                            t_test=t_test.numpy(),
                            num_bins=num_eval_bins,
                            pred_x_node=(np.asarray(eval_nodes) if eval_nodes is not None else None),
                        )
                    metrics.update(evaluate_holdout_and_uncertainty_calibration(**cal_kwargs))
                except Exception:
                    self.logger.error(
                        f"Holdout / uncertainty calibration failed:\n{traceback.format_exc()}"
                    )
                    raise

                # Theoretical ground-truth metrics (ISE, GapISE, DISE, Peak Age, Turning Point, Coverage)
                truth_grid_path = getattr(self.cfg.data, "ground_truth_grid_path", None)
                if (
                    truth_grid_path
                    and os.path.exists(truth_grid_path)
                    and getattr(self.cfg.stages, "evaluate_theoretical_metrics", True)
                ):
                    self.logger.info(
                        f"Evaluating theoretical metrics against ground truth grid: {truth_grid_path}"
                    )
                    truth_ad = ad.read_h5ad(truth_grid_path)

                    pred_genes = list(adata_train.var_names)
                    truth_genes = list(truth_ad.var_names)
                    common_genes = [g for g in pred_genes if g in set(truth_genes)]

                    if common_genes:
                        pred_idx = [pred_genes.index(g) for g in common_genes]
                        truth_idx = [truth_genes.index(g) for g in common_genes]

                        # Use raw numerical age (Years) directly to match model inference and observations
                        grid_t = _resolve_truth_grid_ages(truth_ad)

                        t_cont_np = (
                            t_continuous.numpy()
                            if isinstance(t_continuous, torch.Tensor)
                            else np.asarray(t_continuous)
                        )
                        f_pred = interp1d(
                            t_cont_np,
                            mean_pred_x[:, pred_idx],
                            axis=0,
                            fill_value="extrapolate",
                        )
                        pred_on_grid = f_pred(grid_t)

                        std_on_grid = None
                        if std_b0_np is not None:
                            f_std = interp1d(
                                t_cont_np,
                                std_b0_np[:, pred_idx],
                                axis=0,
                                fill_value="extrapolate",
                            )
                            std_on_grid = np.maximum(f_std(grid_t), 0.0)

                        raw_truth_x = (
                            truth_ad.X.toarray()
                            if hasattr(truth_ad.X, "toarray")
                            else np.asarray(truth_ad.X)
                        )
                        truth_matrix = np.asarray(raw_truth_x)[:, truth_idx]
                        raw_obs_source = (
                            getattr(self.cfg.data, "brain_integrated_h5ad", None)
                            if getattr(self.cfg.data, "use_integrated_data", True)
                            else getattr(self.cfg.data, "gtex_brain_h5ad", None)
                        )
                        truth_matrix, scale_aligned, mu_raw, sd_raw = _align_ground_truth_scale(
                            truth_matrix=truth_matrix,
                            x_train_np=x_train_np,
                            common_genes=common_genes,
                            raw_obs_path=raw_obs_source,
                            truth_grid_path=truth_grid_path,
                            train_obs_names=adata_train.obs_names,
                            standardize_on_train_only=getattr(
                                self.cfg.data, "standardize_on_train_only", True
                            ),
                        )
                        metrics["truth_scale_aligned"] = 1.0 if scale_aligned else 0.0
                        if scale_aligned:
                            self.logger.info(
                                "Aligned ground-truth matrix to model Z-scored coordinate space."
                            )

                        obs_t_np = (
                            t_train.numpy()
                            if isinstance(t_train, torch.Tensor)
                            else np.asarray(t_train)
                        )

                        theo_gene_df, theo_summary = evaluate_theoretical_metrics(
                            pred=pred_on_grid,
                            truth=truth_matrix,
                            t=grid_t,
                            observed_t=obs_t_np,
                            std=std_on_grid,
                            gene_names=common_genes,
                            model_name=getattr(self.cfg.node, "model_type", "node"),
                        )

                        theo_csv_path = os.path.join(
                            out_dir, "theoretical_gene_metrics.csv"
                        )
                        theo_gene_df.to_csv(theo_csv_path, index=False)
                        self.logger.info(
                            f"Theoretical Metrics - Median ISE: {theo_summary.get('median_ISE', 0.0):.6f} | "
                            f"Median GapISE: {theo_summary.get('median_GapISE', 0.0):.6f} | "
                            f"Median DISE: {theo_summary.get('median_DISE', 0.0):.6f} | "
                            f"Fill dist: {theo_summary.get('geom_fill_distance', 0.0):.4f}"
                        )
                        metrics.update(theo_summary)

                        branch_truth_metrics = _evaluate_bifurcating_branch_ground_truth(
                            truth_grid_path=truth_grid_path,
                            pred_genes=pred_genes,
                            common_genes=common_genes,
                            t_cont_np=t_cont_np,
                            mean_b0=mean_pred_x,
                            mean_b1=mean_b1_np,
                            b_age=b_age,
                            mu_raw=mu_raw,
                            sd_raw=sd_raw,
                        )
                        if branch_truth_metrics:
                            metrics.update(branch_truth_metrics)
                            self.logger.info(
                                f"Bifurcating Ground-Truth Metrics: {branch_truth_metrics}"
                            )

                        tracker.log_artifact(theo_csv_path)

                        # Evaluate theoretical consistency hypotheses
                        theo_cons_results, theo_cons_md = evaluate_theoretical_consistency(
                            gene_df=theo_gene_df,
                            grid_t=grid_t,
                            obs_t=obs_t_np,
                            pred=pred_on_grid,
                            truth=truth_matrix,
                            out_dir=out_dir,
                            std=std_on_grid,
                            summary_metrics=theo_summary,
                            model_name=getattr(self.cfg.node, "model_type", "Neural ODE"),
                        )
                        if theo_cons_results is None:
                            raise RuntimeError(
                                "Ground truth evaluation was run, but evaluate_theoretical_consistency failed to produce 'theo_cons_results'."
                            )
                        cons_report_path = os.path.join(out_dir, "theoretical_consistency_report.md")
                        if os.path.exists(cons_report_path):
                            tracker.log_artifact(cons_report_path)

                        # Set MLflow tags for ground truth
                        try:
                            tracker.set_tags({
                                "has_ground_truth": "true",
                                "median_ISE": f"{theo_summary.get('median_ISE', 0.0):.6f}",
                                "median_GapISE": f"{theo_summary.get('median_GapISE', 0.0):.6f}",
                                "geom_fill_distance": f"{theo_summary.get('geom_fill_distance', 0.0):.4f}",
                                "geom_max_gap": f"{theo_summary.get('geom_max_gap', 0.0):.4f}",
                            })
                        except Exception as tag_err:
                            self.logger.warning(f"Failed to set ground truth tags: {tag_err}")

                        # Generate theoretical benchmark figures
                        try:
                            fig_err = plot_theoretical_error_distributions(
                                theo_gene_df, plots_dir, model_name=getattr(self.cfg.node, "model_type", "Neural ODE")
                            )
                            if fig_err and os.path.exists(fig_err):
                                tracker.log_artifact(fig_err)

                            truth_ad_for_plot = (
                                ad.AnnData(
                                    X=truth_matrix,
                                    obs=truth_ad.obs.copy(),
                                    var=pd.DataFrame(index=common_genes),
                                )
                                if scale_aligned
                                else truth_ad
                            )
                            fig_gal = plot_theoretical_gene_gallery(
                                obs_adata=adata_train,
                                truth_adata=truth_ad_for_plot,
                                pred_traj=pred_on_grid,
                                t_grid=grid_t,
                                gene_df=theo_gene_df,
                                out_dir=plots_dir,
                                std_traj=std_on_grid,
                                model_name=getattr(self.cfg.node, "model_type", "Neural ODE"),
                            )
                            if fig_gal and os.path.exists(fig_gal):
                                tracker.log_artifact(fig_gal)

                            fig_dist = plot_theoretical_distance_vs_error_uncertainty(
                                grid_t=grid_t,
                                obs_t=obs_t_np,
                                pred_matrix=pred_on_grid,
                                truth_matrix=truth_matrix,
                                out_dir=plots_dir,
                                std_matrix=std_on_grid,
                            )
                            if fig_dist and os.path.exists(fig_dist):
                                tracker.log_artifact(fig_dist)

                            fig_geom = plot_theoretical_sampling_design_geometry(
                                obs_adata=adata_train,
                                out_dir=plots_dir,
                                grid_t=grid_t,
                            )
                            if fig_geom and os.path.exists(fig_geom):
                                tracker.log_artifact(fig_geom)
                            self.logger.info("Saved and logged theoretical benchmark figures.")
                        except Exception as fig_err:
                            self.logger.warning(f"Failed to generate theoretical benchmark figures: {fig_err}")

            self.logger.info(
                f"EMD: {metrics.get('emd', 0.0):.6f} | "
                f"Smoothness: {metrics.get('smoothness', 0.0):.6f} | "
                f"Continuity: {metrics.get('local_continuity', 0.0):.6e} | "
                f"R2 Mean: {metrics.get('r2_mean', 0.0):.4f} | "
                f"MSE: {metrics.get('mse', 0.0):.4f}"
            )
            # Optionally save metrics.json for downstream inspection
            try:
                if (
                    getattr(self.cfg.plots, "save_metrics_json", False)
                    or self.cfg.outputs.save_metrics
                ):
                    with open(
                        os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8"
                    ) as fh:
                        json.dump(metrics, fh, indent=2, default=str)
                    self.logger.info("Saved metrics.json")
            except Exception as e:
                report_status(
                    "workflow.save_metrics",
                    STATUS_FAILED,
                    f"Saving metrics.json failed: {e}",
                    fallback_used=False,
                    fallback_reason="metrics_json_write_failed",
                    logger_obj=self.logger,
                )
                self.logger.error(f"Saving metrics.json failed: {e}")
                raise

            # Plot trajectory dynamics quality dashboard
            try:
                qual_path = plot_trajectory_dynamics_quality(
                    metrics, pred_x_node, t_continuous, plots_dir
                )
                if qual_path:
                    self.logger.info(f"Trajectory dynamics quality saved to {qual_path}")
                    tracker.log_artifact(qual_path)
            except Exception as e:
                self.logger.warning(f"Failed to plot trajectory dynamics quality: {e}")

            # Log numerical metrics to MLflow
            try:
                tracker.log_metrics(
                    {
                        k: float(v)
                        for k, v in metrics.items()
                        if isinstance(v, (int, float, np.number)) and not np.isnan(v)
                    }
                )
            except Exception as e:
                self.logger.warning(f"Failed to log metrics to MLflow: {e}")


        if self.cfg.stages.clustering:
            criterion = getattr(self.cfg.clustering, "novel_marker_criterion", "variance")
            self.logger.info(f"Generating gene rankings using criterion: {criterion}")

            if criterion == "variance":
                gene_rank_scores = np.var(mean_pred_x, axis=0)
            elif criterion in ["peak", "tv", "accel"]:
                if pred_z_samples is None or t_continuous is None:
                    raise RuntimeError(
                        f"Clustering novel marker criterion '{criterion}' requires 'pred_z_samples' "
                        "and 't_continuous', but they are missing or None."
                    )
                z_mean_traj = pred_z_samples.mean(dim=(0, 2)).cpu().numpy()
                t_vals = t_continuous.cpu().numpy() if hasattr(t_continuous, "cpu") else t_continuous.numpy()
                dt = np.diff(t_vals)
                dz = np.diff(z_mean_traj, axis=0)
                system_velocity = np.linalg.norm(dz, axis=1) / dt
                peak_idx = np.argmax(system_velocity)
                dx = np.diff(mean_pred_x, axis=0)
                gene_velocity = dx / dt[:, None]
                
                if criterion == "peak":
                    gene_rank_scores = np.abs(gene_velocity[peak_idx, :])
                elif criterion == "tv":
                    gene_rank_scores = np.sum(np.abs(gene_velocity) * dt[:, None], axis=0)
                elif criterion == "accel":
                    dv = np.diff(gene_velocity, axis=0)
                    gene_rank_scores = np.max(np.abs(dv), axis=0)
            else:
                self.logger.warning(f"Unknown criterion '{criterion}', using 'variance'.")
                gene_rank_scores = np.var(mean_pred_x, axis=0)
                criterion = "variance"

            gene_rank_order = np.argsort(gene_rank_scores)[::-1]
            gene_ranked_names = [adata_train.var_names[i] for i in gene_rank_order]

            ranking_lines = [
                f"Top {self.cfg.plots.top_n_markers} genes by {criterion}:"
            ]
            for i, gene in enumerate(
                gene_ranked_names[: self.cfg.plots.top_n_markers], start=1
            ):
                ranking_lines.append(
                    f"{i:02d}. {gene} score={gene_rank_scores[gene_rank_order[i - 1]]:.6f}"
                )

            # Export gene rankings to text file
            try:
                for top_n in [30, 50, 100]:
                    save_top_gene_ranks_text(
                        adata_train, gene_rank_scores, out_dir, top_n=top_n, criterion=criterion
                    )
                    self.logger.info(f"Saved top{top_n}_gene_ranks_{criterion}.txt")
            except Exception as e:
                self.logger.warning(f"Gene ranking export failed: {e}")

            # Identify novel markers early so hierarchical clustermap can use them
            gene_zscore = (gene_rank_scores - np.mean(gene_rank_scores)) / (
                np.std(gene_rank_scores) + 1e-8
            )
            novel_marker_indices = np.where(np.abs(gene_zscore) > 3)[0]
            
            # Sort by the score
            novel_marker_indices = sorted(
                novel_marker_indices.tolist(), 
                key=lambda idx: gene_rank_scores[idx], 
                reverse=True
            )
            novel_markers = [
                adata_train.var_names[i]
                for i in novel_marker_indices[: self.cfg.plots.top_n_markers]
            ]  # Top N
            if novel_markers:
                self.logger.info(
                    f"Identified {len(novel_markers)} novel markers (|Z|>3)"
                )

        # ==================================================================
        # Phase 2: Downstream Analysis & Biological Interpretation
        # ==================================================================

        cluster_labels_dyn = None
        binn_results = None

        if not getattr(self.cfg.stages, "downstream", True):
            self.logger.info("Skipping Phase 2 (downstream=False).")
            tracker.end_run()
            plt.close("all")
            return {
                "metrics": metrics,
                "autoencoder": ae_model,
                "node": node_model,
                "adata_train": adata_train,
                "adata_test": adata_test,
                "mean_pred_x": mean_pred_x,
                "std_pred_x": std_pred_x,
                "pred_x_node": pred_x_node,
                "cluster_labels": cluster_labels_dyn,
                "binn_results": binn_results,
            }

        # ------------------------------------------------------------------
        # Step 2.1: Kinematic Clustering
        # ------------------------------------------------------------------
        if self.cfg.stages.clustering:
            self.logger.info("Performing kinematic analysis and clustering")
            x_traj, v_traj, a_traj, _, _, _, dynamic_features = (
                compute_dynamic_features(
                    mean_pred_x, t_grid=t_continuous.detach().cpu().numpy()
                )
            )
            if v_traj is None or a_traj is None or dynamic_features is None:
                raise RuntimeError(
                    "Clustering stage was enabled (cfg.stages.clustering=True), "
                    "but compute_dynamic_features failed to produce 'v_traj', 'a_traj', or 'dynamic_features'."
                )
            self.logger.info(f"x_traj.shape {x_traj.shape}")

            kmeans, cluster_labels_dyn, kinematic_emb = perform_kinematic_clustering(
                dynamic_features,
                n_clusters=self.cfg.clustering.n_clusters,
                umap_n_neighbors=self.cfg.clustering.umap_n_neighbors,
                umap_min_dist=self.cfg.clustering.umap_min_dist,
                umap_metric=self.cfg.clustering.umap_metric,
                random_state=self.cfg.clustering.random_state,
            )
            cluster_centers = kmeans.cluster_centers_
            n_clusters = self.cfg.clustering.n_clusters
            method_name = "euclidean_umap_with_kmeans"
            plot_umap(
                adata_train,
                kinematic_emb,
                cluster_labels_dyn,
                f"Kinematic Trajectory UMAP ({method_name} Clusters: {n_clusters})",
                f"kinematic_umap_{method_name}.png",
                kinematics_dir,
            )
            plot_umap(
                adata_train,
                kinematic_emb,
                cluster_labels_dyn,
                f"Kinematic Trajectory UMAP ({method_name} Clusters: {n_clusters})",
                f"kinematic_umap_{method_name}_overlay.png",
                kinematics_dir,
                overlay_genes=True,
                known_markers=known_markers,
                novel_markers=novel_markers,
            )
            self.logger.info(
                f"UMAP plot saved to {kinematics_dir}/kinematic_umap_{method_name}.png and {kinematics_dir}/kinematic_umap_{method_name}_overlay.png"
            )

            # 解析クラスの初期化
            analyzer = KinematicTrajectoryAnalyzer(
                random_state=self.cfg.clustering.random_state
            )
            # 距離行列の計算 (Wasserstein距離)
            # 時間軸の位相ズレを吸収した正確な距離行列を事前計算します。
            target_trajectories = {
                "x_gene_features": x_gene_features,  # [genes, T * cells]
                "position": x_traj,  # [genes, T]
                "velocity": v_traj,
                "acceleration": a_traj,
                "integrated": (x_traj, v_traj, a_traj),
                "dynamic_features": dynamic_features,
            }
            # Initialize safe fallbacks in case target_name filter has no match
            cluster_labels_dyn = None
            plot_trajectory = x_traj

            # distances = ("l1", "cosine")
            distances = ("l1",)
            for target_trajectory_kv, distance in itertools.product(
                target_trajectories.items(), distances
            ):
                target_name, target_trajectory = target_trajectory_kv
                if target_name != self.cfg.target_name:
                    continue
                self.logger.info(
                    f"Processing target_name: {target_name}, distance: {distance}"
                )
                # 1. 共通基盤の構築：Wasserstein距離行列とUMAP座標の計算
                self.logger.info(
                    f"Computing/Loading distance matrix for {target_name}..."
                )

                safe_region = (
                    str(self.cfg.data.target_region)
                    .replace(" ", "_")
                    .replace("/", "_")
                    .lower()
                    if self.cfg.data.target_region
                    else "global"
                )
                region_suffix = f"_{safe_region}"

                if distance == "l1":
                    if target_name == "integrated":
                        x_traj, v_traj, a_traj = target_trajectory
                        distance_matrix_cache_pos_path = os.path.join(
                            self.cfg.data.data_root,
                            f"distance_matrix_position{region_suffix}.npy",
                        )
                        distance_matrix_cache_vel_path = os.path.join(
                            self.cfg.data.data_root,
                            f"distance_matrix_velocity{region_suffix}.npy",
                        )
                        distance_matrix_cache_acc_path = os.path.join(
                            self.cfg.data.data_root,
                            f"distance_matrix_acceleration{region_suffix}.npy",
                        )

                        if (
                            self.cfg.outputs.cache_distance_matrix
                            and os.path.exists(distance_matrix_cache_pos_path)
                            and os.path.exists(distance_matrix_cache_vel_path)
                            and os.path.exists(distance_matrix_cache_acc_path)
                        ):
                            self.logger.info(
                                "Loading cached distance matrices for position, velocity, and acceleration..."
                            )
                            distance_matrix_pos = np.load(
                                distance_matrix_cache_pos_path
                            )
                            distance_matrix_vel = np.load(
                                distance_matrix_cache_vel_path
                            )
                            distance_matrix_acc = np.load(
                                distance_matrix_cache_acc_path
                            )
                        else:
                            self.logger.info(
                                "Computing distance matrix for position..."
                            )
                            distance_matrix_pos = (
                                analyzer.compute_integrated_kinematic_distance_closed(
                                    x_traj
                                )
                            )
                            self.logger.info(
                                "Computing distance matrix for velocity..."
                            )
                            distance_matrix_vel = (
                                analyzer.compute_integrated_kinematic_distance_closed(
                                    v_traj
                                )
                            )
                            self.logger.info(
                                "Computing distance matrix for acceleration..."
                            )
                            distance_matrix_acc = (
                                analyzer.compute_integrated_kinematic_distance_closed(
                                    a_traj
                                )
                            )

                            if self.cfg.outputs.cache_distance_matrix:
                                with save_lock:
                                    np.save(
                                        distance_matrix_cache_pos_path,
                                        distance_matrix_pos,
                                    )
                                    np.save(
                                        distance_matrix_cache_vel_path,
                                        distance_matrix_vel,
                                    )
                                    np.save(
                                        distance_matrix_cache_acc_path,
                                        distance_matrix_acc,
                                    )
                                    self.logger.info(
                                        "Saved distance matrices to cache."
                                    )

                        distance_matrix = (
                            distance_matrix_pos
                            + distance_matrix_vel
                            + distance_matrix_acc
                        )
                    else:
                        distance_matrix_cache_path = os.path.join(
                            self.cfg.data.data_root,
                            f"distance_matrix_{target_name}{region_suffix}.npy",
                        )
                        if self.cfg.outputs.cache_distance_matrix and os.path.exists(
                            distance_matrix_cache_path
                        ):
                            self.logger.info(
                                f"Loading cached distance matrix for {target_name}..."
                            )
                            distance_matrix = np.load(distance_matrix_cache_path)
                        else:
                            distance_matrix = (
                                analyzer.compute_integrated_kinematic_distance_closed(
                                    target_trajectory
                                )
                            )
                            if self.cfg.outputs.cache_distance_matrix:
                                with save_lock:
                                    np.save(distance_matrix_cache_path, distance_matrix)

                else:
                    # x_traj: shape (n_genes, n_time_steps)
                    if target_name == "integrated":
                        distance_matrix = pairwise_distances(
                            dynamic_features, metric="cosine"
                        )
                    else:
                        distance_matrix = pairwise_distances(
                            target_trajectory, metric="cosine"
                        )

                self.logger.info(f"Distance matrix computed for {target_name}.")
                self.logger.info(f"Generating UMAP embedding for {target_name}...")

                if target_name == "integrated":
                    umap_embedding = analyzer.generate_umap_embedding(
                        target_trajectory[0],
                        distance_matrix=distance_matrix,
                        metric=distance,
                        n_neighbors=self.cfg.clustering.umap_n_neighbors,
                        min_dist=self.cfg.clustering.umap_min_dist,
                    )
                else:
                    umap_embedding = analyzer.generate_umap_embedding(
                        target_trajectory,
                        distance_matrix=distance_matrix,
                        metric=distance,
                        n_neighbors=self.cfg.clustering.umap_n_neighbors,
                        min_dist=self.cfg.clustering.umap_min_dist,
                    )

                self.logger.info(f"UMAP embedding generated for {target_name}.")

                # ループ直前に元のUMAP座標を退避（ディープコピー推奨）
                base_umap_embedding = umap_embedding.copy()

                # --- 遺伝子の発現ピーク年齢で色分けしたUMAPを描画 ---
                try:
                    from pipeline.visualization.ablation import (
                        plot_kinematic_peak_age_umap,
                    )

                    t_plot = (
                        t_continuous.numpy()
                        if hasattr(t_continuous, "numpy")
                        else np.array(t_continuous)
                    )

                    # x_traj_target は shape [genes, T]
                    x_traj_target = (
                        target_trajectory
                        if target_name != "integrated"
                        else target_trajectory[0]
                    )
                    # peak_pred_x として転置 [T, genes] を渡す
                    peak_pred_x = x_traj_target.T

                    plot_kinematic_peak_age_umap(
                        mean_pred_x=peak_pred_x,
                        t_continuous=t_plot,
                        umap_embedding=base_umap_embedding,
                        filename=f"kinematic_umap_{target_name}_peak_age_{distance}.png",
                        out_dir=kinematics_dir,
                        logger=self.logger,
                    )
                except Exception as e:
                    self.logger.warning(f"plot_kinematic_peak_age_umap failed: {e}")

                # 2. 比較する手法の定義:
                # Leidenを100次元軌跡空間で実行し、その最適クラスタ数 k_leiden に合わせて
                # K-meansも同じ100次元軌跡空間でクラスタリングする（UMAP 2D上のクラスタリングは行わない）
                X_cluster_space = (
                    target_trajectory
                    if target_name != "integrated"
                    else target_trajectory[0]
                )
                leiden_labels, leiden_n_clusters = analyzer.cluster_leiden(
                    distance_matrix=distance_matrix,
                    X=X_cluster_space,
                    resolution=1.0,
                    n_neighbors=self.cfg.clustering.umap_n_neighbors,
                    metric=distance,
                )
                k_unified = max(int(leiden_n_clusters), 2)
                methods = {
                    "leiden": lambda: (leiden_labels, leiden_n_clusters),
                    "kmeans": lambda: analyzer.cluster_kmeans(
                        X_cluster_space, n_clusters=k_unified
                    ),
                }

                clustering_results = dict()
                # 3. 各手法の実行と結果画像の保存
                for method_name, cluster_func in methods.items():
                    self.logger.info(f"Running {method_name} clustering...")
                    clustering_results[method_name] = cluster_func()
                    current_labels, current_n_clusters = clustering_results[method_name]

                    # 結果のプロット (キネマティックUMAPの出力) HDBSCANのノイズ(-1)を視覚的に分離（グレーで表示）
                    if "hdbscan" in method_name:
                        plot_umap(
                            adata_train,
                            base_umap_embedding,
                            current_labels,
                            f"Kinematic Trajectory UMAP ({method_name} Clusters: {current_n_clusters})",
                            f"kinematic_umap_{target_name}_{method_name}_{distance}.png",
                            kinematics_dir,
                            separate_noise=True,
                        )
                        plot_umap(
                            adata_train,
                            base_umap_embedding,
                            current_labels,
                            f"Kinematic Trajectory UMAP ({method_name} Clusters: {current_n_clusters})",
                            f"kinematic_umap_{target_name}_{method_name}_overlay_{distance}.png",
                            kinematics_dir,
                            overlay_genes=True,
                            separate_noise=True,
                            known_markers=known_markers,
                            novel_markers=novel_markers,
                        )
                        self.logger.info(
                            f"UMAP plot saved to {kinematics_dir}/kinematic_umap_{target_name}_{method_name}_{distance}.png and {kinematics_dir}/kinematic_umap_{target_name}_{method_name}_overlay_{distance}.png"
                        )
                    else:
                        plot_umap(
                            adata_train,
                            base_umap_embedding,
                            current_labels,
                            f"Kinematic Trajectory UMAP ({method_name} Clusters: {current_n_clusters})",
                            f"kinematic_umap_{target_name}_{method_name}_{distance}.png",
                            kinematics_dir,
                        )
                        plot_umap(
                            adata_train,
                            base_umap_embedding,
                            current_labels,
                            f"Kinematic Trajectory UMAP ({method_name} Clusters: {current_n_clusters})",
                            f"kinematic_umap_{target_name}_{method_name}_overlay_{distance}.png",
                            kinematics_dir,
                            overlay_genes=True,
                            known_markers=known_markers,
                            novel_markers=novel_markers,
                        )
                        self.logger.info(
                            f"UMAP plot saved to {kinematics_dir}/kinematic_umap_{target_name}_{method_name}_{distance}.png and {kinematics_dir}/kinematic_umap_{target_name}_{method_name}_overlay_{distance}.png"
                        )

                    # [追加] ヒートマップのプロット
                    heatmap_title = f"Gene Trajectory Heatmap ({method_name} Clusters: {current_n_clusters})"
                    heatmap_filename = (
                        f"kinematic_heatmap_{target_name}_{method_name}_{distance}.png"
                    )

                    # analyzer.plot_trajectory_heatmap(
                    #     x_traj=target_trajectory if target_name != "integrated" else target_trajectory[0],
                    #     labels=current_labels,
                    #     title=heatmap_title,
                    #     filename=heatmap_filename,
                    #     output_dir=kinematics_dir,
                    #     z_clip=1.0,          # 発現量のコントラストを強調したい場合は数値を調整してください
                    #     cmap='viridis'       # 'coolwarm' や 'plasma' も時系列変化が見やすいです
                    # )
                    # self.logger.info(f"Heatmap saved to {kinematics_dir}/{heatmap_filename}")

                    # Supervised UMAP embedding
                    self.logger.info(
                        f"Generating supervised UMAP embedding for {target_name}..."
                    )
                    supervised_umap_embedding = analyzer.generate_umap_embedding(
                        target_trajectory
                        if target_name != "integrated"
                        else target_trajectory[0],
                        y=current_labels,
                        enable_distance_matrix=False,
                        n_neighbors=self.cfg.clustering.umap_n_neighbors,
                        min_dist=self.cfg.clustering.umap_min_dist,
                    )

                    if (
                        target_name == self.cfg.target_name
                        and method_name == self.cfg.method_name
                    ):
                        n_clusters = current_n_clusters
                        cluster_labels_dyn = current_labels
                        plot_trajectory = target_trajectory
                        self.logger.info(
                            f"Selected {n_clusters} UMAP labels generated for {target_name} with {method_name} clustering"
                        )
                        self.logger.info(f"cluster_labels_dyn = {cluster_labels_dyn}")
                    pickle.dump(
                        current_n_clusters,
                        open(
                            f"{kinematics_dir}/n_clusters_{target_name}_{method_name}_{distance}.pkl",
                            "wb",
                        ),
                    )
                    self.logger.info(
                        f"n_clusters dumped to {kinematics_dir}/n_clusters_{target_name}_{method_name}_{distance}.pkl"
                    )
                    pickle.dump(
                        current_labels,
                        open(
                            f"{kinematics_dir}/cluster_labels_dyn_{target_name}_{method_name}_{distance}.pkl",
                            "wb",
                        ),
                    )
                    self.logger.info(
                        f"cluster_labels_dyn dumped to {kinematics_dir}/cluster_labels_dyn_{target_name}_{method_name}_{distance}.pkl"
                    )
                    pickle.dump(
                        target_trajectory,
                        open(
                            f"{kinematics_dir}/target_trajectory_{target_name}_{method_name}_{distance}.pkl",
                            "wb",
                        ),
                    )
                    self.logger.info(
                        f"target_trajectory dumped to {kinematics_dir}/target_trajectory_{target_name}_{method_name}_{distance}.pkl"
                    )

                    self.logger.info(f"UMAP embedding generated for {target_name}")
                    if "hdbscan" in method_name:
                        plot_umap(
                            adata_train,
                            supervised_umap_embedding,
                            current_labels,
                            f"Kinematic Trajectory UMAP ({method_name} Clusters: {current_n_clusters})",
                            f"kinematic_supervised_umap_{target_name}_{method_name}_{distance}.png",
                            kinematics_dir,
                            separate_noise=True,
                        )
                        plot_umap(
                            adata_train,
                            supervised_umap_embedding,
                            current_labels,
                            f"Kinematic Trajectory UMAP ({method_name} Clusters: {current_n_clusters})",
                            f"kinematic_supervised_umap_{target_name}_{method_name}_overlay_{distance}.png",
                            kinematics_dir,
                            overlay_genes=True,
                            separate_noise=True,
                            known_markers=known_markers,
                            novel_markers=novel_markers,
                        )
                        self.logger.info(
                            f"UMAP plot saved to {kinematics_dir}/kinematic_supervised_umap_{target_name}_{method_name}_{distance}.png and {kinematics_dir}/kinematic_supervised_umap_{target_name}_{method_name}_overlay_{distance}.png"
                        )
                    else:
                        plot_umap(
                            adata_train,
                            supervised_umap_embedding,
                            current_labels,
                            f"Kinematic Trajectory UMAP ({method_name} Clusters: {current_n_clusters})",
                            f"kinematic_supervised_umap_{target_name}_{method_name}_{distance}.png",
                            kinematics_dir,
                        )
                        plot_umap(
                            adata_train,
                            supervised_umap_embedding,
                            current_labels,
                            f"Kinematic Trajectory UMAP ({method_name} Clusters: {current_n_clusters})",
                            f"kinematic_supervised_umap_{target_name}_{method_name}_overlay_{distance}.png",
                            kinematics_dir,
                            overlay_genes=True,
                            known_markers=known_markers,
                            novel_markers=novel_markers,
                        )
                        self.logger.info(
                            f"UMAP plot saved to {kinematics_dir}/kinematic_supervised_umap_{target_name}_{method_name}_{distance}.png and {kinematics_dir}/kinematic_supervised_umap_{target_name}_{method_name}_overlay_{distance}.png"
                        )
            if cluster_labels_dyn is None:
                valid_targets = sorted(target_trajectories.keys())
                rec = report_status(
                    "workflow.clustering",
                    STATUS_DEGRADED,
                    f"No clustering match found for target_name='{self.cfg.target_name}' (available={valid_targets}); falling back to default single cluster.",
                    fallback_used=True,
                    fallback_reason="unmatched_target_name_single_cluster",
                    logger_obj=self.logger,
                )
                stage_statuses["clustering_target_name"] = rec
                fallbacks_used.append(rec)
                cluster_labels_dyn = np.zeros(x_traj.shape[0], dtype=int)
                plot_trajectory = x_traj

            cluster_representative_genes, cluster_top_dists = compute_medoid(
                cluster_labels_dyn, plot_trajectory, self.cfg.plots.top_n_markers
            )
            self.logger.info(
                f"Cluster representative genes: {cluster_representative_genes}"
            )
            for i, top_indices in tqdm(
                cluster_representative_genes.items(),
                desc="Generating Cluster Summaries",
            ):
                top_dists = (
                    cluster_top_dists.get(i, [])
                    if isinstance(cluster_top_dists, dict)
                    else cluster_top_dists
                )
                cluster_to_target_with_category = {}
                gene_names_list = list(adata_train.var_names)

                # 2. cluster_to_target 辞書の作成
                for marker in known_markers:
                    if marker in gene_names_list:
                        gene_idx = gene_names_list.index(marker)
                        assigned_cluster = cluster_labels_dyn[gene_idx]
                        category = gene_to_category.get(marker, "unknown")

                        # 値として、タプル (クラスタID, カテゴリ名) を保存する
                        cluster_to_target_with_category[marker] = (
                            assigned_cluster,
                            category,
                        )
                try:
                    plot_cluster_summary_panel(
                        i,
                        top_indices,
                        top_dists,
                        adata_train,
                        mean_pred_x,
                        pred_x_samples_viz,
                        cluster_to_target_with_category,
                        clusters_dir,
                    )
                    plot_cluster_ranked_genes_table(
                        i,
                        top_indices,
                        top_dists,
                        adata_train,
                        clusters_dir,
                    )
                    plot_cluster_representative_trajectories(
                        i, top_indices, adata_train, mean_pred_x, clusters_dir
                    )
                    plot_cluster_top_trajectories(
                        i,
                        top_indices,
                        adata_train,
                        mean_pred_x,
                        clusters_dir,
                        n_top=self.cfg.plots.top_n_markers,
                    )
                    # New: trajectories with data distribution overlays
                    try:
                        plot_cluster_top_trajectories_with_violin(
                            i,
                            top_indices,
                            adata_train,
                            mean_pred_x,
                            x_train,
                            t_train,
                            clusters_dir,
                            n_top=self.cfg.plots.top_n_markers,
                        )
                    except Exception as e:
                        self.logger.warning(
                            f"plot_cluster_top_trajectories_with_violin failed for cluster {i}: {e}"
                        )
                    try:
                        plot_cluster_top_trajectories_with_boxplot(
                            i,
                            top_indices,
                            adata_train,
                            mean_pred_x,
                            x_train,
                            t_train,
                            clusters_dir,
                            n_top=self.cfg.plots.top_n_markers,
                        )
                    except Exception as e:
                        self.logger.warning(
                            f"plot_cluster_top_trajectories_with_boxplot failed for cluster {i}: {e}"
                        )
                    try:
                        plot_cluster_top_trajectories_scatter_overlay(
                            i,
                            top_indices,
                            adata_train,
                            mean_pred_x,
                            x_train,
                            t_train,
                            clusters_dir,
                            n_top=self.cfg.plots.top_n_markers,
                        )
                    except Exception as e:
                        self.logger.warning(
                            f"plot_cluster_top_trajectories_scatter_overlay failed for cluster {i}: {e}"
                        )

                    # Unified y-axis versions (for comparison)
                    try:
                        plot_cluster_top_trajectories_with_violin_unified_yaxis(
                            i,
                            top_indices,
                            adata_train,
                            mean_pred_x,
                            x_train,
                            t_train,
                            clusters_dir,
                            n_top=self.cfg.plots.top_n_markers,
                        )
                    except Exception as e:
                        self.logger.warning(
                            f"plot_cluster_top_trajectories_with_violin_unified_yaxis failed for cluster {i}: {e}"
                        )
                    try:
                        plot_cluster_top_trajectories_with_boxplot_unified_yaxis(
                            i,
                            top_indices,
                            adata_train,
                            mean_pred_x,
                            x_train,
                            t_train,
                            clusters_dir,
                            n_top=self.cfg.plots.top_n_markers,
                        )
                    except Exception as e:
                        self.logger.warning(
                            f"plot_cluster_top_trajectories_with_boxplot_unified_yaxis failed for cluster {i}: {e}"
                        )
                    try:
                        plot_cluster_top_trajectories_scatter_unified_yaxis(
                            i,
                            top_indices,
                            adata_train,
                            mean_pred_x,
                            x_train,
                            t_train,
                            clusters_dir,
                            n_top=self.cfg.plots.top_n_markers,
                        )
                    except Exception as e:
                        self.logger.warning(
                            f"plot_cluster_top_trajectories_scatter_unified_yaxis failed for cluster {i}: {e}"
                        )

                    # Multi-gene single image versions (top 5 genes per image)
                    try:
                        plot_cluster_markers_multi_gene_violin(
                            i,
                            top_indices,
                            adata_train,
                            mean_pred_x,
                            x_train,
                            t_train,
                            clusters_dir,
                            n_genes_per_image=self.cfg.plots.top_n_markers,
                        )
                    except Exception as e:
                        self.logger.warning(
                            f"plot_cluster_markers_multi_gene_violin failed for cluster {i}: {e}"
                        )
                    try:
                        plot_cluster_markers_multi_gene_boxplot(
                            i,
                            top_indices,
                            adata_train,
                            mean_pred_x,
                            x_train,
                            t_train,
                            clusters_dir,
                            n_genes_per_image=self.cfg.plots.top_n_markers,
                        )
                    except Exception as e:
                        self.logger.warning(
                            f"plot_cluster_markers_multi_gene_boxplot failed for cluster {i}: {e}"
                        )
                    try:
                        plot_cluster_markers_multi_gene_scatter(
                            i,
                            top_indices,
                            adata_train,
                            mean_pred_x,
                            x_train,
                            t_train,
                            clusters_dir,
                            n_genes_per_image=self.cfg.plots.top_n_markers,
                        )
                    except Exception as e:
                        self.logger.warning(
                            f"plot_cluster_markers_multi_gene_scatter failed for cluster {i}: {e}"
                        )
                except Exception as e:
                    self.logger.error(f"Cluster {i} visualization failed: {e}")
                    raise


        if self.cfg.stages.clustering:
            if getattr(self.cfg, "discovery", None) and self.cfg.discovery.enabled:
                self.logger.info("Starting Non-linear Co-expression Discovery")
                try:
                    discovery_dir = os.path.join(plots_dir, "discovery")
                    Path(discovery_dir).mkdir(parents=True, exist_ok=True)

                    # Run analysis
                    df_top, residuals, corr_matrix, dtw_matrix = (
                        analyze_non_linear_discovery(
                            x_train=x_train.cpu().numpy(),
                            t_train=t_train.cpu().numpy(),
                            mean_pred_x=mean_pred_x,
                            gene_names=adata_train.var_names.values,
                            output_dir=out_dir,
                            corr_threshold=self.cfg.discovery.corr_threshold,
                            top_k=self.cfg.discovery.top_k,
                            logger=self.logger,
                        )
                    )

                    # Plot individual top pairs
                    if getattr(self.cfg.discovery, "save_individual_plots", True):
                        for idx, (_, row) in enumerate(df_top.iterrows()):
                            plot_discovery_pair(
                                gene_i=row["gene_i"],
                                gene_j=row["gene_j"],
                                idx_i=int(row["idx_i"]),
                                idx_j=int(row["idx_j"]),
                                residuals=residuals,
                                mean_pred_x=mean_pred_x,
                                t_train=t_train.cpu().numpy(),
                                t_continuous=t_continuous.numpy(),
                                r_val=row["residual_corr"],
                                dtw_val=row["dtw_distance"],
                                discovery_score=row["discovery_score"],
                                output_dir=discovery_dir,
                                rank=idx + 1,
                            )

                    # Plot summary panel of top N pairs
                    plot_discovery_summary_panel(
                        top_pairs_df=df_top,
                        residuals=residuals,
                        mean_pred_x=mean_pred_x,
                        t_continuous=t_continuous.numpy(),
                        output_dir=discovery_dir,
                        top_n=getattr(self.cfg.discovery, "top_n_summary", 20),
                    )

                    # Log discovery summary and CSV table to MLflow
                    disc_summary_path = os.path.join(discovery_dir, "discovery_summary_panel.png")
                    if os.path.exists(disc_summary_path):
                        tracker.log_artifact(disc_summary_path)
                    disc_csv_path = os.path.join(out_dir, "nonlinear_discovery_pairs.csv")
                    if os.path.exists(disc_csv_path):
                        tracker.log_artifact(disc_csv_path)

                    self.logger.info(
                        "Completed Non-linear Co-expression Discovery and saved plots"
                    )

                except Exception as e:
                    self.logger.error(
                        f"Non-linear Co-expression Discovery failed: {e}"
                    )
                    self.logger.debug(traceback.format_exc())
                    raise

        if self.cfg.stages.clustering:
            self.logger.info("Starting Dimension Reduction & Clustering Validation")
            try:
                # Pass precomputed dtw_matrix if Discovery was enabled, otherwise None
                is_discovery = getattr(self.cfg, "discovery", None) and getattr(self.cfg.discovery, "enabled", False)
                val_dtw_matrix = dtw_matrix if is_discovery else None

                validation_metrics = evaluate_dimension_reduction(
                    dynamic_features=dynamic_features,
                    dtw_matrix=val_dtw_matrix,
                    output_dir=out_dir,
                    logger=self.logger,
                    trajectory_matrix=x_traj,
                    gene_names=adata_train.var_names.values,
                    known_markers=known_markers,
                    novel_markers=novel_markers,
                    n_dendrogram_clusters=self.cfg.clustering.n_clusters,
                    umap_n_neighbors=self.cfg.clustering.umap_n_neighbors,
                    umap_min_dist=self.cfg.clustering.umap_min_dist,
                )

                # Print values to stdout
                self.logger.info(
                    f"Validation Summary:\n"
                    f"  - PCA Cumulative Variance (PC1+PC2): {validation_metrics['pca_cumulative_variance'] * 100:.2f}%\n"
                    f"  - Cophenetic Correlation (Cosine): {validation_metrics['cophenetic_corr_cosine']:.4f}"
                )
                if "cophenetic_corr_dtw" in validation_metrics:
                    self.logger.info(
                        f"  - Cophenetic Correlation (DTW): {validation_metrics['cophenetic_corr_dtw']:.4f}"
                    )

                # Inject validation results into global metrics dict to be saved in metrics.json
                metrics.update(validation_metrics)

                # Re-save metrics.json if enabled
                if (
                    getattr(self.cfg.plots, "save_metrics_json", False)
                    or self.cfg.outputs.save_metrics
                ):
                    with open(
                        os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8"
                    ) as fh:
                        json.dump(metrics, fh, indent=2, default=str)
                    self.logger.info("Updated metrics.json with validation metrics")

            except Exception as e:
                self.logger.warning(f"Dimension Reduction Validation failed: {e}")
                self.logger.debug(traceback.format_exc())


            if not self.cfg.outputs.save_plots:
                self.logger.info(
                    "Skipping visualizations (outputs.save_plots is False)"
                )
            else:
                self.logger.info("Generating general visualizations")

                # UMAP (Auto-estimated clusters)
                try:
                    if getattr(self.cfg.plots, "kinematic_umap", False):
                        plot_umap_gene_trajectories(
                            pred_x_node, adata_train, kinematics_dir
                        )
                        self.logger.info("Saved umap_gene_clusters_auto.png")
                    else:
                        self.logger.debug(
                            "umap_gene_trajectories disabled in cfg.plots"
                        )
                except Exception as e:
                    self.logger.warning(f"plot_umap_gene_trajectories failed: {e}")

                # UMAP (Kinematic clusters from Section 8)
                try:
                    if getattr(self.cfg.plots, "kinematic_umap", False):
                        plot_umap_kinematic_clusters(
                            pred_x_node, cluster_labels_dyn, adata_train, kinematics_dir
                        )
                        self.logger.info("Saved umap_gene_clusters_kinematic.png")
                    else:
                        self.logger.debug(
                            "umap_kinematic_clusters disabled in cfg.plots"
                        )
                except Exception as e:
                    self.logger.warning(f"plot_umap_kinematic_clusters failed: {e}")

                # Tier 3 Stratified UMAP
                if (
                    self.cfg.outputs.enable_tier3_viz
                    or self.cfg.outputs.enable_tier4_viz
                ):
                    try:
                        plot_umap_gene_trajectories_tier3_stratified(
                            pred_x_node, adata_train, kinematics_dir
                        )
                        self.logger.info(
                            "Saved umap_gene_clusters_tier3_stratified.png"
                        )
                        u3_path = os.path.join(kinematics_dir, "umap_gene_clusters_tier3_stratified.png")
                        if os.path.exists(u3_path):
                            tracker.log_artifact(u3_path)
                    except Exception as e:
                        self.logger.warning(
                            f"plot_umap_gene_trajectories_tier3_stratified failed: {e}"
                        )

                # Tier 4 Advanced Visualizations
                if self.cfg.outputs.enable_tier4_viz:
                    self.logger.info("Generating Tier 4 advanced visualizations")

                    # PCA + arrows
                    try:
                        plot_pca_trajectory_with_arrows(pred_x_node, kinematics_dir)
                        self.logger.info("Saved pca_trajectory_with_arrows.png")
                    except Exception as e:
                        self.logger.warning(
                            f"plot_pca_trajectory_with_arrows failed: {e}"
                        )

                    # UMAP + arrows
                    try:
                        plot_umap_trajectory_with_arrows(pred_x_node, kinematics_dir)
                        self.logger.info("Saved umap_trajectory_with_arrows.png")
                    except Exception as e:
                        self.logger.warning(
                            f"plot_umap_trajectory_with_arrows failed: {e}"
                        )

                    # Kinematic ablation
                    try:
                        plot_kinematic_ablation_umap(
                            pred_x_node, adata_train, kinematics_dir
                        )
                        self.logger.info("Saved kinematic ablation UMAPs")
                    except Exception as e:
                        self.logger.warning(f"plot_kinematic_ablation_umap failed: {e}")

                    # Phase portrait
                    try:
                        plot_phase_portrait(pred_x_node, kinematics_dir, t_continuous=t_continuous.numpy() if hasattr(t_continuous, "numpy") else t_continuous)
                        self.logger.info("Saved phase_portrait.png")
                    except Exception as e:
                        self.logger.warning(f"plot_phase_portrait failed: {e}")

                    # Expression heatmap
                    try:
                        plot_expression_heatmap(
                            pred_x_node,
                            adata_train,
                            kinematics_dir,
                            n_genes_show=self.cfg.plots.top_n_heatmap,
                        )
                        self.logger.info("Saved expression_heatmap.png")
                    except Exception as e:
                        self.logger.warning(f"plot_expression_heatmap failed: {e}")

                # Global gene analysis plots (Always run if save_plots is True)
                try:
                    plot_global_ranked_genes_by_variance(
                        adata_train,
                        mean_pred_x,
                        kinematics_dir,
                        top_n=self.cfg.plots.top_n_markers,
                    )
                    self.logger.info("Saved global_ranked_genes_by_variance.png")
                except Exception as e:
                    self.logger.warning(
                        f"plot_global_ranked_genes_by_variance failed: {e}"
                    )

            try:
                plot_gene_rank_top_barchart(
                    adata_train,
                    mean_pred_x,
                    kinematics_dir,
                    top_n=self.cfg.plots.top_n_markers,
                )
                self.logger.info(
                    f"Saved gene_rank_top{self.cfg.plots.top_n_markers}.png"
                )
            except Exception as e:
                self.logger.warning(f"plot_gene_rank_top_barchart failed: {e}")

            try:
                plot_uncertainty_bands_top_genes(
                    adata_train,
                    mean_pred_x,
                    std_pred_x,
                    t_continuous.numpy(),
                    kinematics_dir,
                    top_n=self.cfg.plots.top_n_markers,
                )
                self.logger.info("Saved uncertainty_bands_top_genes.png")
            except Exception as e:
                self.logger.warning(f"plot_uncertainty_bands_top_genes failed: {e}")

            try:
                plot_similar_genes_correlation_heatmap(
                    adata_train,
                    mean_pred_x,
                    kinematics_dir,
                    top_n_genes=self.cfg.plots.top_n_heatmap,
                )
                self.logger.info("Saved similar_genes_correlation_heatmap.png")
            except Exception as e:
                self.logger.warning(
                    f"plot_similar_genes_correlation_heatmap failed: {e}"
                )

            # Expression heatmap
            try:
                plot_expression_heatmap(
                    pred_x_node,
                    adata_train,
                    kinematics_dir,
                    n_genes_show=self.cfg.plots.top_n_heatmap,
                )
                self.logger.info("Saved expression_heatmap.png")
            except Exception as e:
                self.logger.warning(f"plot_expression_heatmap failed: {e}")

            # Hierarchical Clustermap
            try:
                if self.cfg.plots.hierarchical_clustermap:
                    plot_hierarchical_clustermap(
                        pred_x_node,
                        adata_train,
                        kinematics_dir,
                        n_genes_show=self.cfg.plots.top_n_heatmap,
                        novel_markers=novel_markers if novel_markers else None,
                        sindy_cluster_results=sindy_cluster_results if sindy_cluster_results else None,
                        metric=self.cfg.plots.clustermap_metric,
                    )
                    self.logger.info(
                        "Saved hierarchical_clustermap.png and custom-ticks variant"
                    )
                    hc_path = os.path.join(kinematics_dir, "hierarchical_clustermap.png")
                    if os.path.exists(hc_path):
                        tracker.log_artifact(hc_path)
                else:
                    self.logger.debug("hierarchical_clustermap disabled in cfg.plots")
            except Exception as e:
                self.logger.warning(f"plot_hierarchical_clustermap failed: {e}")

            try:
                if self.cfg.plots.hierarchical_clustermap_time_ordered:
                    plot_hierarchical_clustermap_time_ordered(
                        pred_x_node,
                        adata_train,
                        kinematics_dir,
                        n_genes_show=self.cfg.plots.top_n_heatmap,
                        metric=self.cfg.plots.clustermap_metric,
                    )
                    self.logger.info("Saved hierarchical_clustermap_time_ordered.png")
                    hct_path = os.path.join(kinematics_dir, "hierarchical_clustermap_time_ordered.png")
                    if os.path.exists(hct_path):
                        tracker.log_artifact(hct_path)
                else:
                    self.logger.debug(
                        "hierarchical_clustermap_time_ordered disabled in cfg.plots"
                    )
            except Exception as e:
                self.logger.warning(
                    f"plot_hierarchical_clustermap_time_ordered failed: {e}"
                )

            # Phase portrait
            try:
                plot_phase_portrait(pred_x_node, kinematics_dir, t_continuous=t_continuous.numpy() if hasattr(t_continuous, "numpy") else t_continuous)
                self.logger.info("Saved phase_portrait.png")
                pp_path = os.path.join(kinematics_dir, "phase_portrait.png")
                if os.path.exists(pp_path):
                    tracker.log_artifact(pp_path)
            except Exception as e:
                self.logger.warning(f"plot_phase_portrait failed: {e}")

            # Selected genes lineplot
            try:
                plot_selected_genes_lineplot(pred_x_node, adata_train, kinematics_dir)
                self.logger.info("Saved selected_genes_lineplot.png")
                sg_path = os.path.join(kinematics_dir, "selected_genes_lineplot.png")
                if os.path.exists(sg_path):
                    tracker.log_artifact(sg_path)
            except Exception as e:
                self.logger.warning(f"plot_selected_genes_lineplot failed: {e}")

            # Marker plots (Known Positive Controls)
            try:
                available_markers = [
                    gene
                    for _, gene, _ in iter_target_genes_within_data(
                        adata_train.var_names
                    )
                ]
                if not available_markers:
                    available_markers = flatten_target_genes()
                if not available_markers:
                    available_markers = list(adata_train.var_names[:3])

                save_marker_plots(
                    available_markers,
                    adata_train,
                    mean_pred_x,
                    std_pred_x,
                    t_continuous.numpy(),
                    cluster_labels_dyn,
                    x_train,
                    t_train,
                    x_test,
                    t_test,
                    markers_dir,
                    test_age_min=self.cfg.data.test_age_min
                    if not getattr(self.cfg.data, "are_all_data_used_for_train", True)
                    else None,
                    test_age_max=self.cfg.data.test_age_max
                    if not getattr(self.cfg.data, "are_all_data_used_for_train", True)
                    else None,
                    are_all_data_used_for_train=getattr(
                        self.cfg.data, "are_all_data_used_for_train", True
                    ),
                    mean_pred_x_branch1=mean_b1_np,
                    std_pred_x_branch1=std_b1_np,
                    branch_age=b_age,
                )
                self.logger.info(
                    f"Saved known marker plots for: {', '.join(available_markers)}"
                )

                # --- Novel Data-Driven Marker Plots (genes with Z-score > 3) ---
                if novel_markers:
                    try:
                        novel_markers_dir = os.path.join(plots_dir, "novel_markers")
                        Path(novel_markers_dir).mkdir(parents=True, exist_ok=True)
                        save_marker_plots(
                            novel_markers,
                            adata_train,
                            mean_pred_x,
                            std_pred_x,
                            t_continuous.numpy(),
                            cluster_labels_dyn,
                            x_train,
                            t_train,
                            x_test,
                            t_test,
                            novel_markers_dir,
                            test_age_min=self.cfg.data.test_age_min
                            if not getattr(self.cfg.data, "are_all_data_used_for_train", True)
                            else None,
                            test_age_max=self.cfg.data.test_age_max
                            if not getattr(self.cfg.data, "are_all_data_used_for_train", True)
                            else None,
                            are_all_data_used_for_train=getattr(
                                self.cfg.data, "are_all_data_used_for_train", True
                            ),
                            mean_pred_x_branch1=mean_b1_np,
                            std_pred_x_branch1=std_b1_np,
                            branch_age=b_age,
                        )
                        self.logger.info(
                            f"Saved NOVEL marker plots (Z>3) to {novel_markers_dir} for {len(novel_markers)} genes"
                        )
                    except Exception as e:
                        self.logger.warning(f"Saving novel markers failed: {e}")

                # Additional marker analysis plots
                try:
                    gene_trajectories = mean_pred_x.T  # [genes, T]

                    plot_marker_cluster_summary(
                        available_markers,
                        adata_train,
                        cluster_labels_dyn,
                        gene_trajectories,
                        kinematics_dir,
                    )
                    plot_marker_trajectory_comparison(
                        available_markers,
                        adata_train,
                        mean_pred_x,
                        std_pred_x,
                        t_continuous.numpy(),
                        markers_dir,
                    )
                    plot_target_gene_rank_table(
                        available_markers, adata_train, mean_pred_x, kinematics_dir
                    )
                    self.logger.info("Saved additional marker analysis plots")

                    # Log key marker and cluster summary artifacts to MLflow
                    mcs_path = os.path.join(kinematics_dir, "marker_cluster_summary.png")
                    if os.path.exists(mcs_path):
                        tracker.log_artifact(mcs_path)
                    mtc_path = os.path.join(markers_dir, "marker_trajectory_comparison.png")
                    if os.path.exists(mtc_path):
                        tracker.log_artifact(mtc_path)
                    bif_path = os.path.join(markers_dir, "bifurcated_genes_trajectory_grid.png")
                    if not os.path.exists(bif_path):
                        bif_path_root = os.path.join(out_dir, "bifurcated_genes_trajectory_grid.png")
                        if os.path.exists(bif_path_root):
                            import shutil
                            shutil.copy(bif_path_root, bif_path)
                    if os.path.exists(bif_path):
                        tracker.log_artifact(bif_path)
                except Exception as e:
                    self.logger.warning(f"Additional marker analysis failed: {e}")

            except Exception as e:
                self.logger.warning(f"save_marker_plots failed: {e}")

        # ------------------------------------------------------------------
        # Step 2.2: Functional Annotation of Trajectory Clusters
        # ------------------------------------------------------------------
        if self.cfg.stages.grn:
            if getattr(self.cfg, "grn", None) and self.cfg.grn.enabled:
                self.logger.info(
                    "Running GRN inference and enrichment (this may be slow)"
                )
                try:
                    grn_out_dir = os.path.join(out_dir, "grn")
                    Path(grn_out_dir).mkdir(parents=True, exist_ok=True)

                    # Subset by target cell type if requested
                    grn_adata = adata_train
                    if self.cfg.grn.target_cell_type and "cell_type" in getattr(
                        adata_train, "obs", {}
                    ):
                        try:
                            mask = (
                                adata_train.obs.get("cell_type")
                                == self.cfg.grn.target_cell_type
                            )
                            grn_adata = adata_train[mask].copy()
                            self.logger.info(
                                f"GRN: subset to cell_type={self.cfg.grn.target_cell_type}, n_cells={grn_adata.n_obs}"
                            )
                        except Exception as e:
                            self.logger.warning(
                                f"GRN: failed to subset by cell_type ({e}); running on full dataset"
                            )

                    # Run full GRN inference (Arboreto + Dask)
                    grn_res = run_full_grn_inference(
                        grn_adata,
                        tf_list_path=self.cfg.grn.tf_list_path,
                        out_dir=grn_out_dir,
                        seed=self.cfg.grn.arboreto_seed,
                        importance_quantile=self.cfg.grn.importance_quantile,
                        client_kwargs=self.cfg.grn.dask_kwargs,
                    )

                    # Run GSEA / Enrichr on available gene lists. Prefer DEGs if present, else novel_markers, else top variance genes
                    if self.cfg.grn.run_gsea:
                        genes_for_enrich = None
                        try:
                            # Prefer novel_markers computed earlier
                            if novel_markers:
                                genes_for_enrich = novel_markers
                            else:
                                # Fallback: top 200 by variance
                                self.logger.info(
                                    f"Falling back to top {self.cfg.grn.gsea_top_n} genes by variance"
                                )
                                genes_for_enrich = gene_ranked_names[
                                    : self.cfg.grn.gsea_top_n
                                ]
                        except Exception as e:
                            self.logger.warning(
                                f"Failed to determine gene list for GSEA enrichment: {e}"
                            )
                            genes_for_enrich = None

                        if genes_for_enrich:
                            try:
                                go_res = run_go_enrichment(
                                    genes_for_enrich, grn_out_dir
                                )
                                if go_res is not None:
                                    self.logger.info(
                                        "Saved GO enrichment results to grn/ (enrichr)"
                                    )
                                    try:
                                        plot_go_summary_barplot(go_res, grn_out_dir)
                                        self.logger.info("Saved GO summary barplot")
                                        go_sum_path = os.path.join(grn_out_dir, "go_enrichment_summary.png")
                                        if os.path.exists(go_sum_path):
                                            tracker.log_artifact(go_sum_path)
                                    except Exception as e:
                                        self.logger.warning(
                                            f"GO summary barplot failed: {e}"
                                        )
                                    try:
                                        # t_continuous がテンソルの場合は .cpu().numpy() で渡してください
                                        # mean_pred_x と t_plot は事前の推論ブロックから渡されると仮定
                                        plot_kinematic_pathways(
                                            go_res_df=go_res,
                                            adata_train=grn_adata,
                                            mean_pred_x=mean_pred_x,
                                            t_plot=t_continuous.numpy(),  # t_plot の変数名に合わせてください
                                            out_dir=grn_out_dir,
                                            top_n=5,
                                        )
                                        self.logger.info(
                                            "Saved Kinematic Pathway Velocity plot"
                                        )
                                        kp_path = os.path.join(grn_out_dir, "kinematic_pathways_velocity.png")
                                        if os.path.exists(kp_path):
                                            tracker.log_artifact(kp_path)
                                    except Exception as e:
                                        self.logger.warning(
                                            f"Kinematic Pathway Velocity plot failed: {e}"
                                        )
                            except Exception:
                                self.logger.error(
                                    f"GO enrichment failed:\n{traceback.format_exc()}"
                                )

                    # Optionally run decoupler TF/pathway activity
                    if self.cfg.grn.run_decoupler:
                        try:
                            # 1. TF activity via CollecTRI (as requested for bulk support)
                            self.logger.info(
                                "Running decoupler TF activity inference (CollecTRI)"
                            )
                            run_decoupler_ulm(
                                grn_adata, grn_out_dir, net_source="collectri"
                            )

                            # 2. Pathway activity via PROGENy
                            self.logger.info(
                                "Running decoupler pathway activity inference (PROGENy)"
                            )
                            run_decoupler_ulm(
                                grn_adata, grn_out_dir, net_source="progeny"
                            )

                            self.logger.info("Saved decoupler results to grn/")
                        except Exception:
                            self.logger.error(
                                f"decoupler analysis failed:\n{traceback.format_exc()}"
                            )

                    if grn_res is not None:
                        # Enrich with specialized GRN visualizations
                        try:
                            hubs = grn_res.get("top_hubs")
                            if hubs:
                                plot_grn_top_hubs_table(hubs, grn_out_dir)
                                self.logger.info("Saved GRN top hubs visualization")
                                gh_path = os.path.join(grn_out_dir, "grn_top_hubs.png")
                                if os.path.exists(gh_path):
                                    tracker.log_artifact(gh_path)

                            network_df = grn_res.get("network_df")
                            if network_df is not None:
                                # Plot subnetwork of top hubs
                                plot_grn_top_hub_subnetwork(
                                    None,
                                    network_df,
                                    grn_out_dir,
                                    top_n=self.cfg.grn.top_hubs_n,
                                )
                                self.logger.info("Saved GRN subnetwork visualization")
                                gn_path = os.path.join(grn_out_dir, "grn_top_hub_subnetwork.png")
                                if os.path.exists(gn_path):
                                    tracker.log_artifact(gn_path)
                                try:
                                    plot_grn_phase_portraits(
                                        network_df=network_df,
                                        adata_train=grn_adata,
                                        mean_pred_x=mean_pred_x,
                                        t_plot=t_continuous.numpy(),  # t_plot の変数名に合わせてください
                                        out_dir=grn_out_dir,
                                        top_n_hubs=4,
                                    )
                                    self.logger.info(
                                        "Saved GRN Phase Portrait visualization"
                                    )
                                    gp_path = os.path.join(grn_out_dir, "grn_phase_portraits.png")
                                    if os.path.exists(gp_path):
                                        tracker.log_artifact(gp_path)
                                except Exception as e:
                                    self.logger.warning(
                                        f"GRN Phase Portrait visualization failed: {e}"
                                    )
                        except Exception:
                            self.logger.error(
                                f"GRN visualization failed:\n{traceback.format_exc()}"
                            )

                    # Enrichment map if GO enrichment was successful
                    if self.cfg.grn.run_gsea and go_res is not None:
                        try:
                            plot_enrichment_map(go_res, grn_out_dir)
                            self.logger.info("Saved GO enrichment map")
                            for em_file in ["enrichment_map_filtered.png", "enrichment_map_full.png"]:
                                em_path = os.path.join(grn_out_dir, em_file)
                                if os.path.exists(em_path):
                                    tracker.log_artifact(em_path)
                        except Exception:
                            self.logger.error(
                                f"Enrichment map visualization failed:\n{traceback.format_exc()}"
                            )

                except Exception:
                    self.logger.error(
                        f"GRN inference pipeline failed:\n{traceback.format_exc()}"
                    )

        # ------------------------------------------------------------------
        # Step 2.3: Regional Trajectory Divergence
        # ------------------------------------------------------------------
        if (
            getattr(self.cfg.node, "use_condition", False)
            and conditions_train is not None
        ):
            self.logger.info("Running Regional Divergence and GRN Rewiring Analyses")
            try:
                categories = []
                cond_tensors_dict = {}
                unique_conds = torch.unique(conditions_train, dim=0)
                if (
                    deconv_mode == "condition_proportions"
                    and base_region_conditions_train is not None
                    and deconv_w_ref is not None
                ):
                    unique_reg = torch.unique(base_region_conditions_train, dim=0)
                    w_rep = (
                        torch.tensor(np.asarray(deconv_w_ref), dtype=torch.float32)
                        .unsqueeze(0)
                        .expand(len(unique_reg), -1)
                    )
                    unique_conds = torch.cat([unique_reg, w_rep], dim=1)
                # Try to load condition encoder to get real string names
                cond_encoder_path = os.path.join(
                    self.cfg.data.data_root, "condition_encoder.pkl"
                )
                if not os.path.exists(cond_encoder_path):
                    cond_encoder_path = os.path.join(
                        checkpoint_dir, "condition_encoder.pkl"
                    )

                real_names = None
                try:
                    if os.path.exists(cond_encoder_path):
                        with open(cond_encoder_path, "rb") as f:
                            enc = pickle.load(f)
                            real_names = enc.categories_[0]
                except Exception as e:
                    self.logger.warning(
                        f"Could not load condition encoder for names: {e}"
                    )

                n_reg_cols = (
                    int(base_region_conditions_train.shape[1])
                    if base_region_conditions_train is not None
                    else int(unique_conds.shape[1])
                )
                for i in range(len(unique_conds)):
                    cat_idx = int(unique_conds[i, :n_reg_cols].argmax().item())
                    if real_names is not None and cat_idx < len(real_names):
                        cat_name = str(real_names[cat_idx])
                    else:
                        cat_name = f"Condition_{cat_idx}"
                    categories.append(cat_name)
                    cond_tensors_dict[cat_name] = unique_conds[i].unsqueeze(0)

                regional_out_dir = Path(out_dir) / "regional_analysis"
                z0 = (
                    ot_trajs[0].mean(dim=0, keepdim=True).to(self.cfg.device)
                    if (ot_trajs is not None and len(ot_trajs) > 0)
                    else torch.zeros(1, self.cfg.ae.hidden_dim, device=self.cfg.device)
                )

                if getattr(self.cfg.node, "time_space", "linear") == "log":
                    log_off = float(getattr(self.cfg.node, "log_time_offset", 1.0))
                    t_min_ref_val = (
                        float(node_model._t_min_ref.item())
                        if hasattr(node_model, "_t_min_ref")
                        else float(t_train.min().item())
                    )
                    t_reg_steps, _ = transform_to_log_age(
                        t_continuous, offset=log_off, t_min=t_min_ref_val
                    )
                else:
                    t_reg_steps = t_continuous

                import inspect
                sig = inspect.signature(run_all_regional_analyses)
                reg_kwargs = dict(
                    ae=ae_model,
                    vf=node_model,
                    categories=categories,
                    cond_tensors=cond_tensors_dict,
                    z0=z0,
                    output_dir=regional_out_dir,
                    gene_names=adata_train.var_names.tolist(),
                )
                if "t_span" in sig.parameters:
                    reg_kwargs["t_span"] = t_reg_steps
                else:
                    reg_kwargs["t_steps"] = t_reg_steps

                regional_res = run_all_regional_analyses(**reg_kwargs)
                if regional_res:
                    regional_trajectories = regional_res
            except Exception as e:
                self.logger.error(f"Regional analyses failed: {e}")
                raise


            # ------------------------------------------------------------------
        # Step 2.4: Equation Extraction & Dynamic GRN Inference (SINDy)
        # ------------------------------------------------------------------
        # SINDy Cluster Analysis
        # ------------------------------------------------------------------
        if self.cfg.stages.sindy:
            self.logger.info("Running cluster-wise SINDy analysis")
            sindy_cluster_results = {}
            try:
                raw_sindy_results = run_cluster_sindy_analysis(
                    x_traj,
                    cluster_representative_genes,
                    t_continuous.numpy(),
                    adata_train,
                    self.cfg.sindy,
                )
                sindy_cluster_results = {}
                for k, v in raw_sindy_results.items():
                    sindy_cluster_results[int(k)] = v
                # Save JSON format (for data processing)
                def _sindy_json_default(obj):
                    if isinstance(obj, np.ndarray):
                        return obj.tolist()
                    if isinstance(obj, (np.floating, np.integer, np.bool_)):
                        return obj.item()
                    return str(obj)

                with open(
                    os.path.join(out_dir, "sindy_cluster_equations.json"), "w"
                ) as f:
                    json.dump(sindy_cluster_results, f, indent=2, default=_sindy_json_default)

                # Save text format (for readability) - split by cluster
                all_equations = []
                for c, result in sindy_cluster_results.items():
                    txt_file = os.path.join(out_dir, f"sindy_cluster_{c}_equations.txt")
                    with open(txt_file, "w") as f:
                        eq_str = result.get("equations", "N/A")
                        f.write(f"Cluster {c} Equations\n")
                        f.write("=" * 40 + "\n")
                        f.write(eq_str + "\n")
                    all_equations.append((c, eq_str))

                # Save unified text file
                with open(os.path.join(out_dir, "sindy_equations.txt"), "w") as f:
                    for c, eq_str in all_equations:
                        f.write(f"Cluster {c}:\n{eq_str}\n\n")
            except Exception as e:
                self.logger.error(f"Cluster SINDy analysis failed: {e}")
                raise

            try:
                if self.cfg.plots.hierarchical_clustermap_sindy_annotated:
                    plot_hierarchical_clustermap_sindy_annotated(
                        pred_x_node,
                        adata_train,
                        kinematics_dir,
                        cluster_labels=cluster_labels_dyn,
                        sindy_cluster_results=sindy_cluster_results,
                        n_genes_show=self.cfg.plots.top_n_heatmap,
                        metric=self.cfg.plots.clustermap_metric,
                    )
                    self.logger.info(
                        "Saved hierarchical_clustermap_sindy_annotated.png"
                    )
                    hcs_path = os.path.join(kinematics_dir, "hierarchical_clustermap_sindy_annotated.png")
                    if os.path.exists(hcs_path):
                        tracker.log_artifact(hcs_path)

                    # Option A: Stratified Clustermap (40 Decrease, 40 Increase, 40 Transient)
                    plot_hierarchical_clustermap_stratified_sindy_annotated(
                        pred_x_node,
                        adata_train,
                        kinematics_dir,
                        cluster_labels=cluster_labels_dyn,
                        sindy_cluster_results=sindy_cluster_results,
                        n_per_category=40,
                        metric=self.cfg.plots.clustermap_metric,
                    )
                    self.logger.info(
                        "Saved hierarchical_clustermap_stratified_sindy_annotated.png"
                    )
                    strat_path = os.path.join(kinematics_dir, "hierarchical_clustermap_stratified_sindy_annotated.png")
                    if os.path.exists(strat_path):
                        tracker.log_artifact(strat_path)

                    # Option B: Kinematic-Balanced Clustermap (equally sampled from clusters)
                    plot_hierarchical_clustermap_kinematic_balanced_sindy_annotated(
                        pred_x_node,
                        adata_train,
                        kinematics_dir,
                        cluster_labels=cluster_labels_dyn,
                        sindy_cluster_results=sindy_cluster_results,
                        target_total=120,
                        metric=self.cfg.plots.clustermap_metric,
                    )
                    self.logger.info(
                        "Saved hierarchical_clustermap_kinematic_balanced_sindy_annotated.png"
                    )
                    bal_path = os.path.join(kinematics_dir, "hierarchical_clustermap_kinematic_balanced_sindy_annotated.png")
                    if os.path.exists(bal_path):
                        tracker.log_artifact(bal_path)
                else:
                    self.logger.debug(
                        "hierarchical_clustermap_sindy_annotated disabled in cfg.plots"
                    )
            except Exception as e:
                self.logger.warning(
                    f"plot_hierarchical_clustermap_sindy_annotated failed: {e}"
                )

            # ------------------------------------------------------------------
        # SINDy Global Grid Search
        # ------------------------------------------------------------------
        if self.cfg.stages.sindy:
            sindy_diag: dict | None = None
            thresholds_grid = self.cfg.sindy.thresholds_grid
            if thresholds_grid:
                self.logger.info("Running global SINDy grid search")
                try:
                    selected_traj = mean_pred_x  # [T, genes]
                    sindy_model, sindy_meta = sindy_grid_search(
                        selected_traj,
                        cfg=self.cfg.sindy,
                        thresholds=tuple(thresholds_grid),
                        t=t_continuous.detach().cpu().numpy(),
                    )
                    sindy_diag = sindy_meta
                    if sindy_model is not None:
                        model_path = os.path.join(out_dir, "sindy_best_model.pkl")
                        with open(model_path, "wb") as fh:
                            pickle.dump(sindy_model, fh)
                        self.logger.info(f"SINDy best model saved to {model_path}")
                        cfg_path = os.path.join(out_dir, "sindy_best_cfg.json")
                        with open(cfg_path, "w", encoding="utf-8") as fh:
                            json.dump(sindy_meta, fh, indent=2, default=str)
                except Exception as e:
                    self.logger.warning(f"Global SINDy failed: {e}")
            else:
                self.logger.info(
                    "Skipping global SINDy grid search (sindy.thresholds_grid is not defined)."
                )

            # ------------------------------------------------------------------
        # Causal analysis
        # ------------------------------------------------------------------
        g_mat = None
        granger_selected_names = None
        if self.cfg.stages.causal:
            self.logger.info(
                f"Running causal (Granger) analysis (Top {self.cfg.causal.top_n_genes} genes)"
            )
            try:
                # Use top N genes by variance for network analysis
                gene_count = min(self.cfg.causal.top_n_genes, mean_pred_x.shape[1])
                top_v_idx = np.argsort(np.var(mean_pred_x, axis=0))[::-1][:gene_count]

                selected_data = mean_pred_x[:, top_v_idx]
                selected_names = [adata_train.var_names[i] for i in top_v_idx]
                granger_selected_names = list(selected_names)

                g_mat = granger_causality_matrix(
                    selected_data, maxlag=self.cfg.causal.maxlag
                )

                # Save matrix
                np.savetxt(
                    os.path.join(out_dir, "granger_pvalue_matrix.csv"),
                    g_mat,
                    delimiter=",",
                )
                self.logger.info("Saved granger_pvalue_matrix.csv")

                # Save network visualization
                plot_causal_network(
                    g_mat,
                    selected_names,
                    p_threshold=self.cfg.causal.p_value_threshold,
                    out_dir=out_dir,
                )
                self.logger.info("Saved causal_network.png")
                cn_path = os.path.join(out_dir, "causal_network.png")
                if os.path.exists(cn_path):
                    tracker.log_artifact(cn_path)

            except Exception as e:
                self.logger.warning(f"Granger causality failed: {e}")

            # ------------------------------------------------------------------
        # Step 2.5: BINN Pathway-Based Age Prediction
        # ------------------------------------------------------------------
        if self.cfg.stages.visualization:
            binn_results = None
            if self.cfg.binn.enabled:
                self.logger.info(
                    "Running BINN (Biologically Informed Neural Network) downstream analysis"
                )
                try:
                    if not self.cfg.binn.pathway_mask_path:
                        self.logger.warning(
                            "BINN enabled but pathway_mask_path not provided. Skipping."
                        )
                    else:
                        # Load pathway mask and align columns with dataset gene symbols
                        mask_df = pd.read_csv(
                            self.cfg.binn.pathway_mask_path, index_col=0
                        )
                        # Reindex columns to match adata_train.var_names exactly
                        mask_df = mask_df.reindex(columns=list(adata_train.var_names), fill_value=0.0)
                        mask_tensor = torch.tensor(
                            mask_df.values, dtype=torch.float32
                        ).to(self.cfg.device)

                        # Initialize BINN layer (Genes -> Pathways) with aligned gene features
                        binn_layer1 = MaskedLinear(
                            in_features=mask_df.shape[1],
                            out_features=mask_df.shape[0],
                            mask=mask_tensor,
                        )

                        # For simplicity, Genes -> Pathways -> 1 Output (Age)
                        binn_layer2 = nn.Linear(mask_df.shape[0], 1)

                        binn_model = BINNPredictor([binn_layer1, binn_layer2]).to(
                            self.cfg.device
                        )

                        # Get targets
                        y_train = torch.tensor(
                            adata_train.obs[self.cfg.binn.target_column].values,
                            dtype=torch.float32,
                        ).to(self.cfg.device)

                        # Train
                        binn_model.train()
                        optimizer = torch.optim.Adam(
                            binn_model.parameters(), lr=self.cfg.binn.learning_rate
                        )
                        for epoch in range(self.cfg.binn.epochs):
                            optimizer.zero_grad()
                            pred = binn_model(x_train.to(self.cfg.device))
                            loss = F.mse_loss(pred.squeeze(), y_train)
                            loss.backward()
                            optimizer.step()

                        self.logger.info(
                            f"BINN training complete. Final loss: {loss.item():.4f}"
                        )
                        binn_results = {"model": binn_model, "final_loss": loss.item()}

                        # Save BINN model
                        torch.save(
                            binn_model.state_dict(),
                            os.path.join(out_dir, "binn_model.pth"),
                        )
                except Exception as e:
                    self.logger.error(f"BINN analysis failed: {e}")
                    raise

            # ------------------------------------------------------------------
        # Step 2.6: Comprehensive Benchmarking & Reporting
        # ------------------------------------------------------------------
        # summary.txt
        # ------------------------------------------------------------------
        if self.cfg.stages.visualization:
            try:
                summary_lines = summary_header_lines()
            except Exception as e:
                self.logger.warning(f"Failed to generate summary header lines: {e}")
                summary_lines = []

            # Optionally save git_info.json for reproducibility
            try:
                if (
                    getattr(self.cfg.plots, "save_git_info_json", False)
                    or self.cfg.outputs.keep_code_snapshot
                ):
                    git_info = {}
                    try:
                        git_info["commit"] = (
                            subprocess.check_output(
                                ["git", "rev-parse", "HEAD"], cwd=os.getcwd()
                            )
                            .decode()
                            .strip()
                        )
                        git_info["branch"] = (
                            subprocess.check_output(
                                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                                cwd=os.getcwd(),
                            )
                            .decode()
                            .strip()
                        )
                        git_info["remote"] = (
                            subprocess.check_output(
                                ["git", "remote", "get-url", "origin"], cwd=os.getcwd()
                            )
                            .decode()
                            .strip()
                        )
                    except Exception as e:
                        git_info["error"] = str(e)
                        self.logger.warning(f"Git command failed: {e}")
                    try:
                        with open(
                            os.path.join(out_dir, "git_info.json"),
                            "w",
                            encoding="utf-8",
                        ) as fh:
                            json.dump(git_info, fh, indent=2)
                        self.logger.info("Saved git_info.json")
                    except Exception as e:
                        self.logger.warning(f"Saving git_info.json failed: {e}")
            except Exception as e:
                self.logger.warning(f"Failed to extract git info: {e}")

            summary_lines += [
                f"EMD (Neural ODE): {metrics['emd']:.6f}",
                f"Smoothness: {metrics['smoothness']:.6f}",
                f"Local Continuity: {metrics['local_continuity']:.6e}",
                "",
                "=== Gene Rankings ===",
                *ranking_lines,
                "",
                "=== SINDy Cluster Diagnostics ===",
            ]

            for c, res in sindy_cluster_results.items():
                if "error" in res:
                    summary_lines.append(f"Cluster {c}: FAILED ({res['error']})")
                else:
                    summary_lines.append(
                        f"Cluster {c}: R2={res['r2']:.4f}, Bounded={res['forward_simulation_bounded']}"
                    )

            summary_lines += [
                "",
                "=== Global SINDy Diagnostics ===",
            ]
            if sindy_diag:
                try:
                    summary_lines.append(json.dumps(sindy_diag, indent=2, default=str))
                except Exception as e:
                    self.logger.warning(f"JSON serialize sindy_diag failed ({e}), using str fallback")
                    summary_lines.append(str(sindy_diag))
            else:
                summary_lines.append("No global SINDy diagnostics collected.")

            summary_path = os.path.join(out_dir, "summary.txt")
            with open(summary_path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(summary_lines) + "\n")
            self.logger.info(f"Saved summary at: {summary_path}")
            tracker.log_artifact(summary_path)

            # ------------------------------------------------------------------
            # Human Neuroplasticity KEGG Pathways Validation & Novel Discovery
            # ------------------------------------------------------------------
            plasticity_section = ""
            try:
                self.logger.info("Evaluating KEGG Neuroplasticity Pathways Consistency & Novelty...")
                kegg_data = load_kegg_neuroplasticity_pathways()

                # Gather required inputs
                plast_traj = mean_pred_x  # [T, genes]
                plast_t_grid = t_continuous.numpy() if hasattr(t_continuous, "numpy") else np.array(t_continuous)
                plast_genes = adata_train.var_names.values

                # Trajectory derivatives (velocity & acceleration)
                if self.cfg.stages.clustering:
                    if v_traj is None or a_traj is None:
                        raise RuntimeError(
                            "Clustering stage was enabled (cfg.stages.clustering=True), "
                            "but 'v_traj' or 'a_traj' is missing for neuroplasticity validation."
                        )
                    plast_v = v_traj.T
                    plast_a = a_traj.T
                else:
                    plast_v = np.gradient(plast_traj, plast_t_grid, axis=0)
                    plast_a = np.gradient(plast_v, plast_t_grid, axis=0)

                # SINDy interaction matrix from cluster results or global model
                from pipeline.analysis.sindy import aggregate_cluster_sindy_matrix
                plast_sindy_mat = None
                if self.cfg.stages.sindy:
                    if sindy_cluster_results:
                        plast_sindy_mat = aggregate_cluster_sindy_matrix(sindy_cluster_results, plast_genes)
                    elif sindy_model is not None and hasattr(sindy_model, "coefficients"):
                        plast_sindy_mat = sindy_model.coefficients()
                    else:
                        raise RuntimeError(
                            "SINDy stage was enabled (cfg.stages.sindy=True), "
                            "but neither 'sindy_cluster_results' nor 'sindy_model' was produced."
                        )

                # Bifurcation trajectories if available
                plast_b0 = mean_pred_x if mean_b1_np is not None else None
                plast_b1 = mean_b1_np

                # Discovery DataFrame if available
                is_discovery = getattr(self.cfg, "discovery", None) and getattr(self.cfg.discovery, "enabled", False)
                if is_discovery:
                    if df_top is None:
                        raise RuntimeError(
                            "Discovery stage was enabled (cfg.discovery.enabled=True), "
                            "but 'df_top' was not produced."
                        )
                    plast_disc_df = df_top
                else:
                    plast_disc_df = None

                # Regional trajectories if available
                plast_regional = regional_trajectories

                plast_metrics, plast_report_md = evaluate_neuroplasticity_consistency_and_novelty(
                    traj=plast_traj,
                    v=plast_v,
                    a=plast_a,
                    gene_names=plast_genes,
                    t_grid=plast_t_grid,
                    kegg_data=kegg_data,
                    sindy_matrix=plast_sindy_mat,
                    regional_trajectories=plast_regional,
                    branch_0_traj=plast_b0,
                    branch_1_traj=plast_b1,
                    discovery_df=plast_disc_df,
                )

                # Log metrics to MLflow
                tracker.log_metrics(plast_metrics)

                # Generate and log Plasticity Figures
                plasticity_dir = os.path.join(plots_dir, "plasticity")
                os.makedirs(plasticity_dir, exist_ok=True)

                act_res = compute_pathway_activity_trajectories(plast_traj, plast_genes, kegg_data["pathways"])
                kin_res = compute_pathway_kinematics(plast_v, plast_a, plast_genes, kegg_data["pathways"], plast_t_grid)

                # Figure 1: Lifelong Dynamics (4 panels: Raw, Normalized, Velocity, Acceleration)
                f1_path = os.path.join(plasticity_dir, "pathway_plasticity_lifelong_dynamics.png")
                plot_pathway_lifelong_dynamics(act_res, kin_res, plast_t_grid, f1_path)
                if os.path.exists(f1_path):
                    tracker.log_artifact(f1_path)

                # Figure 1-Raw: Dedicated Unnormalized Lifelong Expression Dynamics
                f1_raw_path = os.path.join(plasticity_dir, "pathway_plasticity_lifelong_dynamics_raw.png")
                plot_pathway_raw_expression_dynamics(act_res, plast_t_grid, f1_raw_path)
                if os.path.exists(f1_raw_path):
                    tracker.log_artifact(f1_raw_path)

                # Figure 2: Regional Heterochrony (if regional scores available)
                if plast_regional:
                    f2_path = os.path.join(plasticity_dir, "pathway_plasticity_regional_heterochrony.png")
                    reg_sc = evaluate_regional_plasticity_profile(plast_regional, plast_genes, kegg_data["pathways"])["regional_pathway_scores"]
                    plot_pathway_regional_heterochrony(reg_sc, kegg_data["pathways"], f2_path)
                    if os.path.exists(f2_path):
                        tracker.log_artifact(f2_path)

                # Figure 3: Bifurcation Divergence (if branched)
                if plast_b0 is not None and plast_b1 is not None:
                    f3_path = os.path.join(plasticity_dir, "pathway_plasticity_bifurcation_divergence.png")
                    df_bif_g, bif_pws = identify_plasticity_bifurcation_drivers(plast_b0, plast_b1, plast_genes, kegg_data["pathways"], plast_t_grid)
                    plot_pathway_bifurcation_divergence(df_bif_g, bif_pws, f3_path)
                    if os.path.exists(f3_path):
                        tracker.log_artifact(f3_path)

                # Figure 4: Cascade SINDy Network
                if plast_sindy_mat is not None:
                    f4_path = os.path.join(plasticity_dir, "pathway_plasticity_cascade_network.png")
                    detailed_pairs = evaluate_sindy_kegg_sign_concordance(plast_sindy_mat, plast_genes, kegg_data.get("expected_interactions", [])).get("detailed_pairs", [])
                    plot_pathway_cascade_network(detailed_pairs, f4_path)
                    if os.path.exists(f4_path):
                        tracker.log_artifact(f4_path)

                # Save Markdown report & CSV
                rep_path = os.path.join(out_dir, "neuroplasticity_validation_report.md")
                with open(rep_path, "w", encoding="utf-8") as rf:
                    rf.write(plast_report_md)
                tracker.log_artifact(rep_path)

                p_metrics_csv = os.path.join(out_dir, "plasticity_consistency_metrics.csv")
                pd.DataFrame([plast_metrics]).to_csv(p_metrics_csv, index=False)
                tracker.log_artifact(p_metrics_csv)

                if plast_disc_df is not None and not plast_disc_df.empty:
                    df_nov = discover_novel_plasticity_partners(plast_disc_df, kegg_data["pathways"])
                    if not df_nov.empty:
                        nov_csv = os.path.join(out_dir, "novel_plasticity_partners.csv")
                        df_nov.to_csv(nov_csv, index=False)
                        tracker.log_artifact(nov_csv)

                c_score = plast_metrics.get("cascade_ordering_score", np.nan)
                s_score = plast_metrics.get("sindy_concordance_rate", np.nan)
                c_str = f"{c_score:.2%}" if not np.isnan(c_score) else "N/A"
                s_str = f"{s_score:.2%}" if not np.isnan(s_score) else "N/A"
                plasticity_section = (
                    f"### KEGG Neuroplasticity Validation & Novel Discovery\n"
                    f"- **Cascade Precedence Rate**: `{c_str}`\n"
                    f"- **SINDy Concordance Rate**: `{s_str}`\n"
                    f"- **Novel Partner Pairs Discovered**: `{plast_metrics.get('novel_plasticity_pairs_found', 0)}`\n\n"
                )
                self.logger.info("KEGG Neuroplasticity validation completed and artifacts logged.")

                # Merge scalar plasticity metrics into the run-level metrics
                for k_p, v_p in plast_metrics.items():
                    if isinstance(v_p, (int, float, np.number)) and not isinstance(v_p, bool):
                        metrics[f"plasticity_{k_p}"] = float(v_p)

                # ---------------- Pillar B: cell-intrinsic plasticity retention ----------------
                if deconv_mode != "none":
                    from pipeline.core.deconvolution import (
                        evaluate_intrinsic_plasticity_retention,
                    )

                    if deconv_mode == "condition_proportions":
                        if counterfactual_mean_x is None:
                            raise RuntimeError(
                                "deconv.mode=condition_proportions but the composition-clamped "
                                "counterfactual trajectory was not produced."
                            )
                        # raw = observed-composition rollout, intrinsic = young-adult composition clamp
                        ret = evaluate_intrinsic_plasticity_retention(
                            raw_traj=np.asarray(mean_pred_x),
                            intrinsic_traj=np.asarray(counterfactual_mean_x),
                            t_grid=plast_t_grid,
                            gene_names=list(plast_genes),
                            pathways=kegg_data["pathways"],
                            raw_b1_traj=mean_b1_np,
                            intrinsic_b1_traj=counterfactual_mean_b1,
                            branch_age=float(b_age) if b_age is not None else 45.0,
                        )
                    else:
                        # residualize_proportions: compare EMPIRICAL age-binned raw vs residualized
                        # expression so that the retention isolates the effect of composition removal
                        # (not model misfit).
                        from pipeline.core.ot import _compute_smart_age_bins

                        t_np_b = t_train.numpy().astype(np.float64)
                        bins_b = _compute_smart_age_bins(
                            t_np_b, num_bins=int(getattr(deconv_cfg, "num_age_bins", 15))
                        )
                        x_intr_np = x_train.numpy()
                        t_c, raw_c, intr_c = [], [], []
                        for b_lbl in np.unique(bins_b):
                            m_b = bins_b == b_lbl
                            if m_b.sum() < 2:
                                continue
                            t_c.append(float(t_np_b[m_b].mean()))
                            raw_c.append(deconv_raw_x_train[m_b].mean(axis=0))
                            intr_c.append(x_intr_np[m_b].mean(axis=0))
                        order_b = np.argsort(t_c)
                        t_c_arr = np.asarray(t_c)[order_b]
                        raw_on_grid = interp1d(
                            t_c_arr, np.asarray(raw_c)[order_b], axis=0,
                            bounds_error=False, fill_value=(np.asarray(raw_c)[order_b][0], np.asarray(raw_c)[order_b][-1]),
                        )(plast_t_grid)
                        intr_on_grid = interp1d(
                            t_c_arr, np.asarray(intr_c)[order_b], axis=0,
                            bounds_error=False, fill_value=(np.asarray(intr_c)[order_b][0], np.asarray(intr_c)[order_b][-1]),
                        )(plast_t_grid)
                        ret = evaluate_intrinsic_plasticity_retention(
                            raw_traj=raw_on_grid,
                            intrinsic_traj=intr_on_grid,
                            t_grid=plast_t_grid,
                            gene_names=list(plast_genes),
                            pathways=kegg_data["pathways"],
                        )
                    ret_numeric = {
                        k_r: float(v_r)
                        for k_r, v_r in ret.items()
                        if isinstance(v_r, (int, float, np.number)) and not isinstance(v_r, bool)
                    }
                    metrics.update(ret_numeric)
                    stage_statuses["intrinsic_plasticity_retention"] = {
                        "status": ret.get("status", STATUS_NORMAL),
                        "retention_eval_mode": ret.get("retention_eval_mode"),
                    }
                    if ret.get("status") != STATUS_NORMAL:
                        fallbacks_used.append({"stage": "intrinsic_plasticity_retention", **stage_statuses["intrinsic_plasticity_retention"]})
                    self.logger.info(f"Pillar B intrinsic retention metrics: {ret}")

                # ---------------- Pillar C: regulatory prior enrichment audit ----------------
                if getattr(self.cfg, "grn", None) is not None and getattr(
                    self.cfg.grn, "prior_enrichment_audit", False
                ):
                    from pipeline.analysis.perturbation import (
                        evaluate_regulatory_prior_enrichment,
                    )

                    audit_out: dict[str, Any] = {}
                    tf_path = getattr(self.cfg.grn, "tf_list_path", "data/DatabaseExtract_v_1.01.txt")
                    if plast_sindy_mat is not None:
                        # SINDy convention: [i, j] = coefficient of gene j on d(gene i)/dt
                        # -> transpose to driver(row) -> target(col).
                        s_drv = np.abs(np.nan_to_num(np.asarray(plast_sindy_mat, dtype=np.float64))).T
                        np.fill_diagonal(s_drv, 0.0)
                        # Restrict the permutation universe to genes participating in any edge
                        active = np.where((s_drv.sum(axis=0) + s_drv.sum(axis=1)) > 0)[0]
                        if len(active) >= 3:
                            res_s = evaluate_regulatory_prior_enrichment(
                                s_drv[np.ix_(active, active)],
                                [str(plast_genes[i]) for i in active],
                                tf_list_path=tf_path,
                                pathways=kegg_data["pathways"],
                                top_k=int(self.cfg.grn.prior_top_k),
                                n_permutations=int(self.cfg.grn.prior_permutations),
                            )
                            res_s["n_active_genes"] = float(len(active))
                            audit_out["sindy"] = res_s
                            metrics.update({
                                f"sindy_{k_a}": float(v_a)
                                for k_a, v_a in res_s.items()
                                if isinstance(v_a, (int, float, np.number)) and not isinstance(v_a, bool)
                            })
                            stage_statuses["prior_enrichment_sindy"] = {
                                "status": res_s.get("status"),
                                "fallback_used": res_s.get("fallback_used"),
                                "prior_mode": res_s.get("prior_mode"),
                            }
                            if res_s.get("fallback_used"):
                                fallbacks_used.append({"stage": "prior_enrichment_sindy", **stage_statuses["prior_enrichment_sindy"]})
                        else:
                            rec_s_skip = report_status(
                                "workflow.prior_enrichment_sindy",
                                STATUS_SKIPPED,
                                f"SINDy matrix had only {len(active)} active genes (<3 required); skipping enrichment.",
                                fallback_used=False,
                                fallback_reason="too_few_active_genes",
                                logger_obj=self.logger,
                            )
                            audit_out["sindy"] = {
                                "status": "SKIPPED_TOO_FEW_ACTIVE_GENES",
                                "n_active_genes": int(len(active)),
                                "detail": rec_s_skip["detail"],
                            }
                            stage_statuses["prior_enrichment_sindy"] = audit_out["sindy"]
                    else:
                        rec_s_none = report_status(
                            "workflow.prior_enrichment_sindy",
                            STATUS_SKIPPED,
                            "plast_sindy_mat is None; SINDy prior enrichment skipped.",
                            fallback_used=False,
                            fallback_reason="missing_sindy_matrix",
                            logger_obj=self.logger,
                        )
                        audit_out["sindy"] = {
                            "status": "SKIPPED_NO_SINDY_MATRIX",
                            "detail": rec_s_none["detail"],
                        }
                        stage_statuses["prior_enrichment_sindy"] = audit_out["sindy"]
                    if g_mat is not None and granger_selected_names is not None:
                        # Granger convention: [i, j] = p-value that gene j Granger-causes gene i
                        # -> transpose to driver(row) -> target(col).
                        g_drv = -np.log10(np.clip(np.asarray(g_mat, dtype=np.float64), 1e-12, 1.0)).T
                        np.fill_diagonal(g_drv, 0.0)
                        res_g = evaluate_regulatory_prior_enrichment(
                            g_drv,
                            [str(g) for g in granger_selected_names],
                            tf_list_path=tf_path,
                            pathways=kegg_data["pathways"],
                            top_k=int(self.cfg.grn.prior_top_k),
                            n_permutations=int(self.cfg.grn.prior_permutations),
                        )
                        audit_out["granger"] = res_g
                        metrics.update({
                            f"granger_{k_a}": float(v_a)
                            for k_a, v_a in res_g.items()
                            if isinstance(v_a, (int, float, np.number)) and not isinstance(v_a, bool)
                        })
                        stage_statuses["prior_enrichment_granger"] = {
                            "status": res_g.get("status"),
                            "fallback_used": res_g.get("fallback_used"),
                            "prior_mode": res_g.get("prior_mode"),
                        }
                        if res_g.get("fallback_used"):
                            fallbacks_used.append({"stage": "prior_enrichment_granger", **stage_statuses["prior_enrichment_granger"]})
                    with open(
                        os.path.join(out_dir, "regulatory_prior_enrichment_audit.json"),
                        "w",
                        encoding="utf-8",
                    ) as fa:
                        json.dump(audit_out, fa, indent=2, default=str)
                    self.logger.info(f"Pillar C prior enrichment audit: {audit_out}")

                # ---------------- Pillar C: in-silico TF clamp perturbation ----------------
                if getattr(self.cfg, "grn", None) is not None and getattr(
                    self.cfg.grn, "insilico_perturbation", False
                ):
                    if ae_model is None or node_model is None:
                        raise RuntimeError(
                            "grn.insilico_perturbation=True requires a latent AE + vector-field model."
                        )
                    from pipeline.analysis.perturbation import run_insilico_tf_perturbation

                    is_log_pert = getattr(self.cfg.node, "time_space", "linear") == "log"
                    t_min_pert = (
                        float(node_model._t_min_ref.item())
                        if hasattr(node_model, "_t_min_ref")
                        else float(t_train.min().item())
                    )
                    pert_res = run_insilico_tf_perturbation(
                        ae_model=ae_model,
                        node_model=node_model,
                        x_obs=x_train,
                        t_obs=t_train,
                        t_continuous=t_continuous,
                        gene_names=list(plast_genes),
                        pathways=kegg_data["pathways"],
                        tf_list_path=getattr(self.cfg.grn, "tf_list_path", "data/DatabaseExtract_v_1.01.txt"),
                        conditions=(
                            conditions_train
                            if getattr(self.cfg.node, "use_condition", False)
                            else None
                        ),
                        perturbation_age=float(self.cfg.grn.perturbation_age),
                        young_age_window=(
                            float(self.cfg.grn.perturbation_young_min),
                            float(self.cfg.grn.perturbation_young_max),
                        ),
                        top_n_tfs=int(self.cfg.grn.perturbation_top_tfs),
                        device=self.cfg.device,
                        is_log_time=is_log_pert,
                        log_offset=float(getattr(self.cfg.node, "log_time_offset", 1.0)),
                        t_min_ref=t_min_pert,
                    )
                    pd.DataFrame(pert_res["ranking"]).to_csv(
                        os.path.join(out_dir, "insilico_tf_perturbation_ranking.csv"), index=False
                    )
                    metrics.update({
                        k_q: float(v_q)
                        for k_q, v_q in pert_res["summary_metrics"].items()
                        if isinstance(v_q, (int, float, np.number)) and not isinstance(v_q, bool)
                    })
                    stage_statuses["insilico_perturbation"] = {
                        "status": pert_res.get("status", STATUS_NORMAL),
                        "fallback_used": bool(pert_res.get("fallback_used", False)),
                        "fallback_reason": pert_res.get("fallback_reason"),
                        "candidate_selection_mode": pert_res.get("candidate_selection_mode"),
                        "rejuvenation_metric_mode": pert_res.get("rejuvenation_metric_mode"),
                        "cohort_fallbacks": pert_res.get("cohort_fallbacks", []),
                    }
                    if pert_res.get("fallback_used"):
                        fallbacks_used.append({"stage": "insilico_perturbation", **stage_statuses["insilico_perturbation"]})
                    self.logger.info(f"Pillar C in-silico perturbation: {pert_res['summary_metrics']}")

                # Persist downstream metrics so metrics.json is complete on disk
                if getattr(self.cfg.plots, "save_metrics_json", False) or self.cfg.outputs.save_metrics:
                    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
                        json.dump(metrics, fh, indent=2, default=str)
                tracker.log_metrics(
                    {
                        k_m: float(v_m)
                        for k_m, v_m in metrics.items()
                        if isinstance(v_m, (int, float, np.number))
                        and not isinstance(v_m, bool)
                        and np.isfinite(v_m)
                    }
                )
            except Exception as plast_err:
                self.logger.error(f"KEGG Neuroplasticity validation failed:\n{traceback.format_exc()}")
                raise

            # Set rich markdown description for MLflow UI Run Overview
            try:
                theo_section = ""
                if theo_cons_results is not None:
                    h1 = theo_cons_results.get("hypothesis_1_gap_inflation", {})
                    h2 = theo_cons_results.get("hypothesis_2_distance_monotonicity", {})
                    h3 = theo_cons_results.get("hypothesis_3_velocity_boundedness", {})
                    h4 = theo_cons_results.get("hypothesis_4_uncertainty_calibration", {})
                    theo_section = (
                        f"### Theoretical & Minimax Ground Truth Analysis\n"
                        f"- **Median ISE**: `{metrics.get('median_ISE', 'N/A')}` | **Median GapISE**: `{metrics.get('median_GapISE', 'N/A')}`\n"
                        f"- **Median DISE**: `{metrics.get('median_DISE', 'N/A')}` | **Peak Age Error**: `{metrics.get('median_peak_age_error', 'N/A')}`\n"
                        f"- **Sampling Geometry**: Fill Dist $h_X$: `{metrics.get('geom_fill_distance', 'N/A')}`, Max Gap $H$: `{metrics.get('geom_max_gap', 'N/A')}`, Mesh Ratio $\\rho_X$: `{metrics.get('geom_mesh_ratio', 'N/A')}`\n"
                        f"- **Theoretical Hypotheses**:\n"
                        f"  - **H1 Gap Inflation**: `{h1.get('status', 'N/A')}` ({h1.get('description', '')})\n"
                        f"  - **H2 Distance Monotonicity**: `{h2.get('status', 'N/A')}` ({h2.get('description', '')})\n"
                        f"  - **H3 Velocity Boundedness**: `{h3.get('status', 'N/A')}` ({h3.get('description', '')})\n"
                        f"  - **H4 Uncertainty Calibration**: `{h4.get('status', 'N/A')}` ({h4.get('description', '')})\n\n"
                    )

                md_note = (
                    f"## Experiment Run: `{run_name}`\n\n"
                    f"- **Region**: `{region_name}`\n"
                    f"- **Model Family**: `{model_family}` (`{self.cfg.method_name}`)\n"
                    f"- **Trajectory Mode**: `{getattr(self.cfg.node, 'trajectory_mode', 'single')}`\n\n"
                    f"### Key Metrics\n"
                    f"- **EMD**: `{metrics.get('emd', 'N/A')}`\n"
                    f"- **Smoothness**: `{metrics.get('smoothness', 'N/A')}`\n"
                    f"- **Local Continuity**: `{metrics.get('local_continuity', 'N/A')}`\n"
                    f"- **R2 Mean**: `{metrics.get('r2_mean', 'N/A')}`\n\n"
                    + theo_section
                    + plasticity_section
                    + f"### Summary Report\n```text\n"
                    + "\n".join(summary_lines[:25])
                    + "\n```\n"
                )
                tracker.set_description(md_note)
            except Exception as note_err:
                self.logger.warning(f"Failed to set MLflow description note: {note_err}")

        self.logger.info("All done.")

        if getattr(self.cfg.stages, "clustering", True):
            self.logger.info("Starting Downstream Analysis script...")
            try:
                run_downstream_analysis(
                    out_dir,
                    self.cfg.data.h5ad_path,
                    var_names=adata_train.var_names.tolist(),
                )
                self.logger.info("Downstream Analysis script completed.")
            except Exception as e:
                self.logger.error(f"Downstream Analysis script failed: {e}", exc_info=True)
        else:
            self.logger.info("Skipping run_downstream_analysis (stages.clustering=False).")

        overall_status = STATUS_DEGRADED if fallbacks_used else STATUS_NORMAL
        status_summary = {
            "overall_status": overall_status,
            "n_fallbacks_used": len(fallbacks_used),
            "fallbacks_used": fallbacks_used,
            "stage_statuses": stage_statuses,
        }
        try:
            with open(os.path.join(out_dir, "stage_status_summary.json"), "w", encoding="utf-8") as fs:
                json.dump(status_summary, fs, indent=2, default=str)
        except Exception as status_err:
            self.logger.error(f"Failed to save stage_status_summary.json: {status_err}")
        report_status(
            "workflow.run",
            overall_status,
            f"Pipeline finished (fallbacks_used={len(fallbacks_used)}).",
            fallback_used=bool(fallbacks_used),
            fallback_reason=("pipeline_fallbacks_triggered" if fallbacks_used else None),
            logger_obj=self.logger,
        )

        tracker.end_run()
        plt.close("all")
        return {
            "metrics": metrics,
            "autoencoder": ae_model,
            "node": node_model,
            "adata_train": adata_train,
            "adata_test": adata_test,
            "mean_pred_x": mean_pred_x,
            "std_pred_x": std_pred_x,
            "pred_x_node": pred_x_node,
            "cluster_labels": cluster_labels_dyn,
            "binn_results": binn_results,
            "stage_statuses": stage_statuses,
            "fallbacks_used": fallbacks_used,
        }
