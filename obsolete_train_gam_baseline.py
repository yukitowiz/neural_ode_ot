#!/usr/bin/env python3
"""
exp_000: GAM Baseline for Lifespan Gene Expression Trajectories

A simple, interpretable baseline using Generalized Additive Models (GAM)
for trajectory extraction, following the exact data loading and
preprocessing logic of the Neural ODE pipeline (v12).

Reference:
- Bethlehem et al. 2022 (Brain charts)
- Dear et al. 2024 (Cortical gene expression)
"""

import argparse
import os
import sys
import json
import yaml
from datetime import datetime
from pathlib import Path
import io

import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
import scipy.sparse
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

# GAM library
try:
    from pygam import LinearGAM, s
    HAS_PYGAM = True
except ImportError:
    HAS_PYGAM = False

import warnings
warnings.filterwarnings('ignore')

from target_gene_sets import TARGET_GENE_GROUPS, flatten_target_genes, genes_in_data

# ==========================================
# Utilities
# ==========================================

def log(msg):
    print(msg)

def load_config(config_path):
    if not config_path or not os.path.exists(config_path):
        return get_default_config()
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg if cfg else get_default_config()

def get_default_config():
    return {
        "name": "exp_000_gam_baseline",
        "seed": 42,
        "data": {
            "gtex_all_h5ad": "./data/gtex.h5ad",
            "gtex_brain_h5ad": "./data/gtex_brain.h5ad"
        },
        "gene_filtering": {
            "filter_low_variance": True,
            "variance_percentile": 30
        },
        "gam": {
            "n_splines": 15,
            "lam": 0.6,
            "max_iter": 100
        },
        "trajectory": {
            "n_timepoints": 100,
            "age_range": [0, 100]
        },
        "outputs": {
            "save_plots": True,
            "plot_dpi": 150
        }
    }

def filter_low_variance_genes(X_scaled, variance_percentile=30):
    """Matches the implementation in v12 script"""
    variances = np.var(X_scaled, axis=0)
    threshold = np.percentile(variances, variance_percentile)
    gene_mask = variances >= threshold
    return gene_mask, variances

def main(argv=None):
    parser = argparse.ArgumentParser(description="GAM Baseline (v12 Data Matching)")
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--out_dir', type=str, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    seed = cfg.get('seed', 42)
    np.random.seed(seed)

    if args.out_dir:
        out_dir = args.out_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = f"experiments/runs/{cfg['name']}_{timestamp}"
    os.makedirs(out_dir, exist_ok=True)

    # 1. Data Loading (Exact match to v12)
    GTEX_ALL_H5AD = cfg['data'].get('gtex_all_h5ad', "./data/gtex.h5ad")
    GTEX_BRAIN_H5AD = cfg['data'].get('gtex_brain_h5ad', "./data/gtex_brain.h5ad")

    if not os.path.exists(GTEX_ALL_H5AD):
        raise FileNotFoundError(f"Required H5AD file not found: {GTEX_ALL_H5AD}")
    if not os.path.exists(GTEX_BRAIN_H5AD):
        raise FileNotFoundError(f"Required H5AD file not found: {GTEX_BRAIN_H5AD}")

    log(f"Loading data: {GTEX_BRAIN_H5AD}")
    # adata_all = ad.read_h5ad(GTEX_ALL_H5AD) # Not needed for GAM fitting directly but loaded in v12
    adata_brain = ad.read_h5ad(GTEX_BRAIN_H5AD)

    # 欠損区間のシミュレーション (30-40歳をホールドアウト) - Exact v12 logic
    adata_brain = adata_brain[adata_brain.obs.sort_values('age_numerical').index].copy()
    test_mask = (adata_brain.obs['age_numerical'] >= 30.0) & (adata_brain.obs['age_numerical'] <= 40.0)

    adata_train = adata_brain[~test_mask].copy()

    # 全遺伝子の事前標準化（モード崩壊防止）- Exact v12 logic
    scaler = StandardScaler()
    X_train_raw = adata_train.X.toarray() if scipy.sparse.issparse(adata_train.X) else adata_train.X
    X_train_scaled = scaler.fit_transform(X_train_raw)

    # PHASE 2: Low-variance gene filtering - Exact v12 logic
    filter_config = cfg.get('gene_filtering', {})
    filter_low_variance = bool(filter_config.get('filter_low_variance', False))
    variance_percentile = int(filter_config.get('variance_percentile', 30))

    if filter_low_variance:
        gene_mask, _ = filter_low_variance_genes(X_train_scaled, variance_percentile=variance_percentile)
        X_train_scaled = X_train_scaled[:, gene_mask]
        adata_train = adata_train[:, gene_mask]
        log(f"Retained genes for analysis: {X_train_scaled.shape[1]}")

    # 2. GAM Fitting (Using the cleaned/scaled/filtered data)
    log("\n[GAM Fitting]")
    if not HAS_PYGAM:
        raise ImportError("pygam is required. pip install pygam")

    # X_train_scaled is now a dense ndarray
    ages = adata_train.obs['age_numerical'].values
    age_min, age_max = ages.min(), ages.max()
    ages_norm = (ages - age_min) / (age_max - age_min)
    ages_norm_2d = ages_norm.reshape(-1, 1)

    gam_cfg = cfg.get('gam', {})
    n_splines = gam_cfg.get('n_splines', 15)
    lam = gam_cfg.get('lam', 0.6)
    max_iter = gam_cfg.get('max_iter', 100)

    # Prediction grid
    n_timepoints = cfg.get('trajectory', {}).get('n_timepoints', 100)
    age_grid_phys = np.linspace(ages.min(), ages.max(), n_timepoints)
    age_grid_norm = (age_grid_phys - age_min) / (age_max - age_min)
    age_grid_norm_2d = age_grid_norm.reshape(-1, 1)

    trajectories = []
    r2_scores = []

    for i in tqdm(range(X_train_scaled.shape[1]), desc="Fitting GAM models"):
        gene_expr = X_train_scaled[:, i]

        if np.all(gene_expr == 0):
            trajectories.append(np.zeros(n_timepoints))
            r2_scores.append(0.0)
            continue

        try:
            gam = LinearGAM(s(0, n_splines=n_splines, lam=lam), max_iter=max_iter)
            gam.fit(ages_norm_2d, gene_expr)

            traj = gam.predict(age_grid_norm_2d)
            trajectories.append(traj)

            r2 = r2_score(gene_expr, gam.predict(ages_norm_2d))
            r2_scores.append(r2)
        except Exception:
            trajectories.append(np.zeros(n_timepoints))
            r2_scores.append(0.0)

    trajectories = np.array(trajectories) # [genes, timepoints]

    # 3. Save Results
    log("\n[Saving Results]")
    metrics = {
        "method": "gam_baseline",
        "n_genes": int(trajectories.shape[0]),
        "mean_r2": float(np.mean(r2_scores)),
        "smoothness": float(np.mean([np.sum(np.diff(t, n=2)**2) for t in trajectories]))
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Novel Candidate Ranking (Trajectory Variance)
    variances = np.var(trajectories, axis=1)
    rank_df = pd.DataFrame({
        "gene": adata_train.var_names,
        "trajectory_variance": variances,
        "r2": r2_scores
    }).sort_values("trajectory_variance", ascending=False)
    rank_df.to_csv(os.path.join(out_dir, "novel_candidates.csv"), index=False)

    # Known Marker Validation
    known_markers = [g for g in flatten_target_genes() if g in adata_train.var_names]
    known_data = []
    for gene in known_markers:
        idx = list(adata_train.var_names).index(gene)
        traj = trajectories[idx]
        known_data.append({
            "gene": gene,
            "variance": float(np.var(traj)),
            "r2": float(r2_scores[idx]),
            "dynamic_range": float(np.max(traj) - np.min(traj))
        })
    pd.DataFrame(known_data).to_csv(os.path.join(out_dir, "known_markers_trajectories.csv"), index=False)

    # Plots
    if cfg.get('outputs', {}).get('save_plots', True):
        plot_dir = os.path.join(out_dir, "plots")
        os.makedirs(plot_dir, exist_ok=True)
        for gene in known_markers[:20]:
            idx = list(adata_train.var_names).index(gene)
            plt.figure(figsize=(8, 4))
            plt.plot(age_grid_phys, trajectories[idx], lw=2.5, color='steelblue')
            plt.title(f"{gene} (GAM Baseline)")
            plt.xlabel("Age")
            plt.ylabel("Scaled Expression")
            plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(plot_dir, f"trajectory_{gene}.png"), dpi=cfg['outputs'].get('plot_dpi', 150))
            plt.close()

    log(f"Summary: Mean R2={metrics['mean_r2']:.4f}, Smoothness={metrics['smoothness']:.6f}")
    log(f"Results saved to {out_dir}")

if __name__ == '__main__':
    main()
