#!/usr/bin/env python3
"""
Modernize all Tier 1, 2, and 3 experiment configurations (total 28 configs):
- 11,735 protein-coding genes (processed brain_integrated.h5ad)
- No artificial age holdout (data.are_all_data_used_for_train: True)
- Correct mini-batching for both AE (batch_size: 64) and NODE (batch_size: 64)
- New dual kinematic clustermaps enabled (plots.hierarchical_clustermap_sindy_annotated: True)
- Full integration of GAM (fit_space: gene or latent, customizable spline degrees and smoothing)
"""

import os
from pathlib import Path
import yaml

CONFIGS_DIR = Path("/home/yamamoto/workspace/brain/neural_ode_ot/experiments/configs")
ROOT_CONFIGS_DIR = Path("/home/yamamoto/workspace/brain/neural_ode_ot/configs")

def get_base_modern_template():
    return {
        "seed": 42,
        "data": {
            "gtex_all_h5ad": "./data/gtex.h5ad",
            "gtex_brain_h5ad": "./data/gtex_brain.h5ad",
            "run_per_region": False,
            "global_model_regional_inference": True,
            "target_region": None,
            "are_all_data_used_for_train": True,
        },
        "preprocessing": {
            "age_column": "age_numerical",
            "standardize_on_train_only": False,
            "filter_low_variance": True,
            "variance_percentile": 30,
            "min_genes_per_sample": 1,
            "min_samples_per_gene": 1,
            "drop_all_nan_genes": True,
            "drop_all_nan_samples": True,
        },
        "ae": {
            "model_type": "robust",
            "hidden_dim": 64,
            "batch_size": 64,
            "lr": 0.001,
            "use_covariance_loss": True,
            "cov_loss_weight": 0.1,
            "use_distribution_matching": False,
            "mmd_weight": 0.0,
            "swd_weight": 0.0,
        },
        "ot": {
            "num_bins": 15,
            "reg_start": 0.1,
            "reg_end": 0.01,
            "sinkhorn_eps": 0.05,
            "unbalanced": True,
            "reg_m": 1.5,
            "normalize_cells": True,
            "smooth": True,
        },
        "node": {
            "model_type": "node",
            "batch_size": 64,
            "dropout_p": 0.1,
            "lr": 0.001,
            "use_diversity_loss": True,
            "diversity_weight": 0.1,
            "use_covariance_loss": False,
            "use_mmd_loss": False,
            "use_swd_loss": False,
            "trapping_enabled": True,
            "trapping_weight": 0.1,
            "trapping_margin": 0.0,
            "method": "rk4",
        },
        "sindy": {
            "degree": 1,
            "include_interaction": False,
            "threshold": 0.05,
            "differentiation": "SmoothedFiniteDifference",
            "optimizer": "STLSQ",
            "alpha": 0.05,
            "feature_standardize": True,
            "thresholds_grid": [],
        },
        "clustering": {
            "n_clusters": 8,
            "umap_n_neighbors": 15,
            "umap_min_dist": 0.1,
            "umap_metric": "euclidean",
            "random_state": 42,
        },
        "training": {
            "ae_pretrain_epochs": 30,
            "ae_finetune_epochs": 30,
            "node_train_epochs": 150,
            "mc_samples": 30,
        },
        "plots": {
            "hierarchical_clustermap": True,
            "hierarchical_clustermap_time_ordered": True,
            "hierarchical_clustermap_sindy_annotated": True,
            "clustermap_metric": "cityblock",
        },
        "outputs": {
            "save_equations": True,
            "save_plots": True,
            "save_metrics": True,
            "save_diagnostics": False,
            "keep_code_snapshot": True,
            "enable_tier3_viz": True,
            "enable_tier4_viz": False,
        },
    }

def deep_merge(target, src):
    for k, v in src.items():
        if isinstance(v, dict) and k in target and isinstance(target[k], dict):
            deep_merge(target[k], v)
        else:
            target[k] = v

def generate_all_configs():
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    generated = []

    # -------------------------------------------------------------
    # 1. Tier 1 (4 Configs)
    # -------------------------------------------------------------
    tier1_specs = [
        (
            "exp_suite10_binn_reactome_improved",
            "BINN: Biologically Informed Neural Network with Reactome pathway architecture",
            {
                "node": {"model_type": "binn"},
                "binn": {
                    "enabled": True,
                    "pathway_mask_path": "data/binn_reactome_mask.csv",
                },
            }
        ),
        (
            "exp_suite8_model_phoenix_improved",
            "Phoenix: Physics-informed Neural ODE with Hill kinetics",
            {
                "node": {
                    "model_type": "phoenix",
                    "hill_n": 2.0,
                    "hill_k": 1.0,
                    "prior_network_mask_path": "data/latent_modular_prior_mask.csv",
                },
            }
        ),
        (
            "exp_035_branched_mixture_improved",
            "Branched Mixture Neural ODE simulating branching trajectories",
            {
                "node": {
                    "trajectory_mode": "branched_mixture",
                    "num_branches": 2,
                },
            }
        ),
        (
            "exp_036_branched_sb_improved",
            "Branched Schrödinger Bridge Neural SDE with stochastic branching diffusion",
            {
                "node": {
                    "trajectory_mode": "branched_sb",
                    "num_branches": 2,
                    "sb_diffusion_scale": 0.05,
                },
            }
        ),
    ]

    # -------------------------------------------------------------
    # 2. Tier 2 (10 Configs) - GAM Suite & Core Architectural Options
    # -------------------------------------------------------------
    tier2_specs = [
        (
            "exp_000_gam_baseline_no_ae_improved",
            "Pure GAM: 11,735-gene direct cubic spline regression without AE latent mapping",
            {
                "node": {"model_type": "gam"},
                "gam": {"fit_space": "gene", "spline_degree": 3, "spline_df": 5, "smoothing_alpha": 0.05, "n_jobs": -1},
                "ae": {"epochs": 0},
                "training": {"ae_pretrain_epochs": 0, "ae_finetune_epochs": 0, "node_train_epochs": 0},
            }
        ),
        (
            "exp_000_gam_baseline_with_ae_improved",
            "GAM with Autoencoder: gene-space splines decoded and encoded into 64D latent representation",
            {
                "node": {"model_type": "gam"},
                "gam": {"fit_space": "gene", "spline_degree": 3, "spline_df": 5, "smoothing_alpha": 0.05, "n_jobs": -1},
                "ae": {"epochs": 50},
                "training": {"ae_pretrain_epochs": 30, "ae_finetune_epochs": 20, "node_train_epochs": 0},
            }
        ),
        (
            "exp_000_gam_latent_spline_improved",
            "Latent GAM: Spline regression fitted directly on 64D AE latent manifold",
            {
                "node": {"model_type": "gam"},
                "gam": {"fit_space": "latent", "spline_degree": 3, "spline_df": 5, "smoothing_alpha": 0.05, "n_jobs": -1},
                "ae": {"epochs": 50},
                "training": {"ae_pretrain_epochs": 30, "ae_finetune_epochs": 20, "node_train_epochs": 0},
            }
        ),
        (
            "exp_000_gam_degree1_improved",
            "Piecewise Linear GAM (Degree 1 spline) baseline for gene trajectories",
            {
                "node": {"model_type": "gam"},
                "gam": {"fit_space": "gene", "spline_degree": 1, "spline_df": 3, "smoothing_alpha": 0.05, "n_jobs": -1},
                "ae": {"epochs": 0},
                "training": {"ae_pretrain_epochs": 0, "ae_finetune_epochs": 0, "node_train_epochs": 0},
            }
        ),
        (
            "exp_000_gam_smooth_high_improved",
            "High Smoothing GAM (alpha=0.2) testing heavy regularization",
            {
                "node": {"model_type": "gam"},
                "gam": {"fit_space": "gene", "spline_degree": 3, "spline_df": 4, "smoothing_alpha": 0.20, "n_jobs": -1},
                "ae": {"epochs": 0},
                "training": {"ae_pretrain_epochs": 0, "ae_finetune_epochs": 0, "node_train_epochs": 0},
            }
        ),
        (
            "exp_suite4_sindy_degree1_improved",
            "SINDy Degree 1: First-order linear dynamic equations for gene clusters",
            {"sindy": {"degree": 1, "include_interaction": False}}
        ),
        (
            "exp_suite4_sindy_degree2_improved",
            "SINDy Degree 2: Second-order polynomial dynamic equations with non-linear interactions",
            {"sindy": {"degree": 2, "include_interaction": True}}
        ),
        (
            "exp_suite7_ae_timeaware_improved",
            "Time-Aware Autoencoder embedding temporal coordinates directly in latent space",
            {"ae": {"model_type": "time_aware"}}
        ),
        (
            "exp_suite9_ot_smooth_improved",
            "Optimal Transport with temporal trajectory smoothing enabled",
            {"ot": {"smooth": True}}
        ),
        (
            "exp_suite9_ot_standard_improved",
            "Optimal Transport with standard non-smoothed couplings",
            {"ot": {"smooth": False}}
        ),
    ]

    # -------------------------------------------------------------
    # 3. Tier 3 (14 Configs) - Loss Sweeps & Regularizers
    # -------------------------------------------------------------
    tier3_specs = [
        ("exp_015_node_covloss_0_1_improved", "NODE Covariance Loss weight 0.1", {"node": {"use_covariance_loss": True, "cov_loss_weight": 0.1}}),
        ("exp_016_node_covloss_0_5_improved", "NODE Covariance Loss weight 0.5", {"node": {"use_covariance_loss": True, "cov_loss_weight": 0.5}}),
        ("exp_017_ot_eps_0_05_improved", "Optimal Transport Sinkhorn epsilon 0.05", {"ot": {"sinkhorn_eps": 0.05}}),
        ("exp_018_ot_eps_0_5_improved", "Optimal Transport Sinkhorn epsilon 0.5", {"ot": {"sinkhorn_eps": 0.5}}),
        ("exp_019_node_mmd_0_1_improved", "NODE MMD Loss weight 0.1", {"node": {"use_mmd_loss": True, "mmd_loss_weight": 0.1}}),
        ("exp_020_node_mmd_0_5_improved", "NODE MMD Loss weight 0.5", {"node": {"use_mmd_loss": True, "mmd_loss_weight": 0.5}}),
        ("exp_021_node_swd_0_1_improved", "NODE SWD Loss weight 0.1", {"node": {"use_swd_loss": True, "swd_loss_weight": 0.1}}),
        ("exp_022_node_swd_0_5_improved", "NODE SWD Loss weight 0.5", {"node": {"use_swd_loss": True, "swd_loss_weight": 0.5}}),
        ("exp_023_node_swd_0_1_improved", "NODE SWD Loss weight 0.1 (Variant)", {"node": {"use_swd_loss": True, "swd_loss_weight": 0.1}}),
        ("exp_024_node_swd_0_5_improved", "NODE SWD Loss weight 0.5 (Variant)", {"node": {"use_swd_loss": True, "swd_loss_weight": 0.5}}),
        ("exp_025_unbalanced_ot_eps_0_05_improved", "Unbalanced OT with Sinkhorn epsilon 0.05", {"ot": {"unbalanced": True, "sinkhorn_eps": 0.05}}),
        ("exp_026_unbalanced_ot_eps_0_05_regm_2_improved", "Unbalanced OT with reg_m=2.0", {"ot": {"unbalanced": True, "sinkhorn_eps": 0.05, "reg_m": 2.0}}),
        ("exp_027_trapping_sindy_degree1_improved", "Trapping prior with linear SINDy", {"node": {"trapping_enabled": True}, "sindy": {"degree": 1}}),
        ("exp_028_trapping_sindy_degree2_improved", "Trapping prior with quadratic SINDy", {"node": {"trapping_enabled": True}, "sindy": {"degree": 2}}),
    ]

    all_suites = [("Tier 1", tier1_specs), ("Tier 2", tier2_specs), ("Tier 3", tier3_specs)]

    tier2_files = []
    tier3_files = []

    for tier_name, specs in all_suites:
        print(f"\nGenerating {tier_name} ({len(specs)} configs)...")
        for name, notes, overrides in specs:
            cfg_dict = get_base_modern_template()
            cfg_dict["name"] = name
            cfg_dict["notes"] = f"{notes} (Modernized: 11,735 genes, batch 64, balanced clustermap)."
            deep_merge(cfg_dict, overrides)

            out_path = CONFIGS_DIR / f"{name}.yaml"
            with open(out_path, "w") as f:
                yaml.dump(cfg_dict, f, default_flow_style=False, sort_keys=False)
            generated.append(str(out_path))
            print(f"  ✓ {out_path.name}")

            if tier_name == "Tier 2":
                tier2_files.append(f"experiments/configs/{name}.yaml")
            elif tier_name == "Tier 3":
                tier3_files.append(f"experiments/configs/{name}.yaml")

    # Update configs/tier2.yaml and configs/tier3.yaml lists
    ROOT_CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ROOT_CONFIGS_DIR / "tier2.yaml", "w") as f:
        yaml.dump({"tier2_experiments": tier2_files}, f, default_flow_style=False)
    print(f"Updated {ROOT_CONFIGS_DIR / 'tier2.yaml'} with {len(tier2_files)} configs.")

    with open(ROOT_CONFIGS_DIR / "tier3.yaml", "w") as f:
        yaml.dump({"tier3_experiments": tier3_files}, f, default_flow_style=False)
    print(f"Updated {ROOT_CONFIGS_DIR / 'tier3.yaml'} with {len(tier3_files)} configs.")

    print(f"\nSuccessfully generated total {len(generated)} modernized configs.")
    return generated

if __name__ == "__main__":
    generate_all_configs()
