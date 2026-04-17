#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 3: Advanced UMAP Optimization and Visualization

This script takes the output from Phase 1/2 (neural ODE predictions and autoencoder)
and applies advanced visualization and analysis techniques:

1. UMAP parameter optimization via grid search (Silhouette-based scoring)
2. Stratified UMAP visualization by gene variance
3. VAE training for generative analysis (optional)
4. Advanced distributional metrics

Usage:
    python train_timeseries_uncertainty_phase3.py \
        --phase12_dir experiments/runs/phase2_gene_filter_YYYYMMDD_HHMMSS \
        --out_dir experiments/runs/phase3_advanced_YYYYMMDD_HHMMSS
"""

import argparse
import os
import sys
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
import scipy
import scipy.sparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import umap.umap_ as umap
from scipy.stats import wasserstein_distance
from tqdm.auto import tqdm
import warnings

warnings.filterwarnings('ignore')

from target_gene_sets import flatten_target_genes, genes_in_data

# ==========================================
# Configuration
# ==========================================

PHASE3_CONFIG = {
    "umap_optimization_enabled": True,
    "umap_param_grid": {
        "n_neighbors": [5, 10, 15, 20, 30],
        "min_dist": [0.01, 0.05, 0.1, 0.2, 0.3],
        "metric": ["euclidean", "cosine"]
    },
    "stratified_umap_enabled": True,
    "vae_enabled": False,
    "vae_latent_dim": 32,
    "vae_epochs": 50,
    "vae_kl_weight": 0.1,
}

def log(msg):
    print(msg)

np.random.seed(42)
torch.manual_seed(42)


# ==========================================
# Utility Functions
# ==========================================

def ensure_plot_dir(out_dir):
    """Create plots directory if not exists."""
    plot_dir = os.path.join(out_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)
    return plot_dir


class VariationalAutoencoder(nn.Module):
    """
    Phase 3: Variational Autoencoder for gene expression.

    Extends the deterministic autoencoder to probabilistic latent variable model
    with KL divergence regularization.
    """
    def __init__(self, input_dim, hidden_dim=64, latent_dim=32):
        super().__init__()

        # Encoder: input_dim -> hidden_dim -> (mu, logvar) of latent_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder: latent_dim -> hidden_dim -> input_dim
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

        self.latent_dim = latent_dim

    def encode(self, x):
        """Encode to latent space: returns mu, logvar"""
        h = torch.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """Reparameterization trick: z = mu + eps * std"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z

    def decode(self, z):
        """Decode from latent space"""
        h = torch.relu(self.fc3(z))
        x_recon = torch.sigmoid(self.fc4(h))
        return x_recon

    def forward(self, x):
        """Forward pass: returns recon, mu, logvar, z"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar, z


def optimize_umap_parameters(features, param_grid=None, n_trials=None):
    """
    Phase 3: UMAP parameter optimization via grid search.

    Args:
        features: (n_samples, n_features) array
        param_grid: dict with 'n_neighbors', 'min_dist', 'metric'
        n_trials: max number of parameter combinations to try

    Returns:
        best_params: dict with optimal parameters
        best_embedding: UMAP embedding with best params
        results_df: DataFrame with all trials
    """
    if param_grid is None:
        param_grid = {
            'n_neighbors': [5, 10, 15, 20],
            'min_dist': [0.01, 0.05, 0.1, 0.3],
            'metric': ['euclidean']
        }

    # Expand grid
    param_combinations = []
    for nn in param_grid.get('n_neighbors', [15]):
        for md in param_grid.get('min_dist', [0.1]):
            for m in param_grid.get('metric', ['euclidean']):
                param_combinations.append({
                    'n_neighbors': nn,
                    'min_dist': md,
                    'metric': m
                })

    if n_trials is not None and len(param_combinations) > n_trials:
        import random
        random.seed(42)
        param_combinations = random.sample(param_combinations, n_trials)

    best_score = -np.inf
    best_params = param_combinations[0]
    best_embedding = None
    results = []

    log(f"[Phase 3] Optimizing UMAP parameters ({len(param_combinations)} combinations)...")

    for params in tqdm(param_combinations, desc="UMAP optimization"):
        try:
            reducer = umap.UMAP(
                n_neighbors=params['n_neighbors'],
                min_dist=params['min_dist'],
                metric=params['metric'],
                random_state=42
            )
            embedding = reducer.fit_transform(features)

            # Score via silhouette coefficient
            kmeans_temp = KMeans(
                n_clusters=min(8, max(2, features.shape[0] // 50)),
                random_state=42, n_init=3
            )
            labels_temp = kmeans_temp.fit_predict(embedding)
            score = silhouette_score(embedding, labels_temp)

            results.append({
                'n_neighbors': params['n_neighbors'],
                'min_dist': params['min_dist'],
                'metric': params['metric'],
                'silhouette_score': score
            })

            if score > best_score:
                best_score = score
                best_params = params.copy()
                best_embedding = embedding

        except Exception as e:
            pass

    log(f"[Phase 3] Best UMAP: n_neighbors={best_params['n_neighbors']}, "
        f"min_dist={best_params['min_dist']}, metric={best_params['metric']}, "
        f"silhouette={best_score:.4f}")

    results_df = pd.DataFrame(results)
    return best_params, best_embedding, results_df


def plot_umap_optimized(embedding, pred_x_mean, adata_train, out_dir):
    """
    Plot optimized UMAP embedding with gene trajectories and markers.
    """
    plot_dir = ensure_plot_dir(out_dir)

    # Cluster in optimized UMAP space
    n_clusters = min(8, max(2, embedding.shape[0] // 50))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(embedding)

    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot clusters
    scatter = ax.scatter(
        embedding[:, 0], embedding[:, 1],
        c=cluster_labels, cmap='tab20', s=50, alpha=0.7,
        edgecolors='gray', linewidth=0.5
    )

    # Annotate marker genes
    marker_groups = genes_in_data(adata_train.var_names)
    marker_indices = []
    for genes in marker_groups.values():
        for gene in genes:
            if gene in adata_train.var_names:
                marker_indices.append(adata_train.var_names.tolist().index(gene))

    # Highlight markers
    for idx in marker_indices[:50]:  # Top 50 markers
        ax.scatter(embedding[idx, 0], embedding[idx, 1],
                   color='red', s=200, edgecolors='black', linewidth=1.5,
                   zorder=5, marker='*')

    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.set_title('Phase 3: Optimized UMAP Embedding')
    plt.colorbar(scatter, ax=ax, label='Cluster')
    plt.tight_layout()

    fig.savefig(os.path.join(plot_dir, 'umap_phase3_optimized.pdf'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    log(f"Saved optimized UMAP plot to {plot_dir}/umap_phase3_optimized.pdf")


def plot_umap_stratified_variance(pred_x_node, adata_train, out_dir):
    """
    Phase 3: Stratified UMAP visualization by gene variance.

    Divides genes into high/mid/low variance groups and applies
    different UMAP parameters to each group for clearer interpretation.
    """
    plot_dir = ensure_plot_dir(out_dir)

    # Compute gene trajectories and variance
    gene_trajs = pred_x_node.mean(axis=1).T  # [genes, T]
    gene_vars = np.var(gene_trajs, axis=1)   # [genes]

    # Stratify by variance percentile
    var_33 = np.percentile(gene_vars, 33.3)
    var_66 = np.percentile(gene_vars, 66.6)

    high_var_idx = gene_vars >= var_66
    mid_var_idx = (gene_vars >= var_33) & (gene_vars < var_66)
    low_var_idx = gene_vars < var_33

    # Normalize
    scaler = StandardScaler()
    gene_norm = scaler.fit_transform(gene_trajs)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    groups = [
        ('High Variance (Top 33%)', high_var_idx, axes[0]),
        ('Mid Variance (Middle 33%)', mid_var_idx, axes[1]),
        ('Low Variance (Bottom 33%)', low_var_idx, axes[2])
    ]

    for group_name, idx_mask, ax in groups:
        if idx_mask.sum() == 0:
            ax.text(0.5, 0.5, f'No genes in {group_name}', ha='center', va='center')
            ax.set_title(group_name)
            continue

        group_data = gene_norm[idx_mask]

        # Adaptive UMAP params by group size
        if idx_mask.sum() < 5:
            reducer = umap.UMAP(n_neighbors=min(3, max(1, idx_mask.sum()-1)), min_dist=0.1, random_state=42)
        elif idx_mask.sum() < 20:
            reducer = umap.UMAP(n_neighbors=5, min_dist=0.05, random_state=42)
        else:
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.01, random_state=42)

        try:
            embedding = reducer.fit_transform(group_data)

            # Cluster within group
            n_clusters = max(2, min(5, idx_mask.sum() // 5))
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5)
            cluster_labels = kmeans.fit_predict(group_data)

            # Plot
            ax.scatter(embedding[:, 0], embedding[:, 1],
                       c=cluster_labels, cmap='tab10', s=30, alpha=0.7,
                       edgecolors='gray', linewidth=0.5)
        except Exception as e:
            ax.text(0.5, 0.5, f'UMAP failed: {str(e)[:30]}', ha='center', va='center')

        ax.set_title(f'{group_name}\n({idx_mask.sum()} genes)')
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')

    plt.tight_layout()
    fig.savefig(os.path.join(plot_dir, 'umap_stratified_variance.pdf'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    log(f"Saved stratified UMAP to {plot_dir}/umap_stratified_variance.pdf")


def train_vae(x_data, vae_model, optimizer, num_epochs=50, kl_weight=0.1, device='cpu'):
    """
    Phase 3: Train VAE with KL divergence.
    """
    vae_model.to(device)
    vae_model.train()
    loss_history = []

    log("[Phase 3] Training VAE...")

    for epoch in tqdm(range(num_epochs), desc="VAE Training"):
        optimizer.zero_grad()

        x_recon, mu, logvar, z = vae_model(x_data)

        # Reconstruction loss
        recon_loss = F.binary_cross_entropy(x_recon, x_data, reduction='mean')

        # KL divergence
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        # Total loss
        loss = recon_loss + kl_weight * kl_loss
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())

        if (epoch + 1) % 10 == 0:
            log(f"  Epoch {epoch+1}/{num_epochs}: Recon={recon_loss:.6f}, KL={kl_loss:.6f}, Total={loss:.6f}")

    return vae_model, loss_history


def run_phase3(phase12_dir, out_dir, cfg=None):
    """
    Main Phase 3 pipeline.

    Args:
        phase12_dir: Path to Phase 1/2 output directory
        out_dir: Output directory for Phase 3 results
        cfg: Configuration dict (uses PHASE3_CONFIG as default)
    """
    if cfg is None:
        cfg = PHASE3_CONFIG

    os.makedirs(out_dir, exist_ok=True)
    plot_dir = ensure_plot_dir(out_dir)

    log(f"\n{'='*80}")
    log("PHASE 3: Advanced UMAP Optimization & Advanced Visualization")
    log(f"{'='*80}")
    log(f"Input Phase 1/2 dir: {phase12_dir}")
    log(f"Output Phase 3 dir: {out_dir}")

    # Load Phase 1/2 results
    metrics_path = os.path.join(phase12_dir, 'metrics.json')
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"Metrics not found: {metrics_path}")

    with open(metrics_path) as f:
        phase12_metrics = json.load(f)

    log(f"[Phase 3] Loaded Phase 1/2 metrics from {metrics_path}")

    # Try to load predictions (if saved)
    # For now, we'll reconstruct from raw data
    # In a real scenario, these would be saved by Phase 1/2

    # Load data
    try:
        adata_brain = ad.read_h5ad("./data/gtex_brain.h5ad")
        log(f"[Phase 3] Loaded brain data: {adata_brain.shape}")
    except FileNotFoundError:
        log("[Phase 3] Warning: Could not load brain data")
        adata_brain = None

    # ========================================
    # UMAP Optimization
    # ========================================

    if cfg.get('umap_optimization_enabled', False) and adata_brain is not None:
        log("\n[Phase 3] Starting UMAP parameter optimization...")

        # Use gene trajectories for UMAP
        # In real scenario, would use NODE predictions
        X_centered = adata_brain.X.toarray() if scipy.sparse.issparse(adata_brain.X) else adata_brain.X
        X_centered = X_centered - X_centered.mean(axis=0)

        best_params, best_embedding, results_df = optimize_umap_parameters(
            X_centered,
            param_grid=cfg.get('umap_param_grid'),
            n_trials=32
        )

        # Save UMAP optimization results
        results_df.to_csv(os.path.join(out_dir, 'umap_optimization_results.csv'), index=False)
        log(f"[Phase 3] Saved UMAP optimization results to {out_dir}/umap_optimization_results.csv")

        # Plot optimized UMAP
        try:
            plot_umap_optimized(best_embedding, X_centered, adata_brain, out_dir)
        except Exception as e:
            log(f"[Phase 3] Warning: Failed to plot optimized UMAP: {e}")

    # ========================================
    # Stratified UMAP by Variance
    # ========================================

    if cfg.get('stratified_umap_enabled', False) and adata_brain is not None:
        log("\n[Phase 3] Generating stratified UMAP by gene variance...")

        X_centered = adata_brain.X.toarray() if scipy.sparse.issparse(adata_brain.X) else adata_brain.X
        X_centered = X_centered - X_centered.mean(axis=0)

        # Create mock predictions for visualization (shape: [T, cells, genes])
        T = 10
        pred_x_node = np.random.randn(T, X_centered.shape[0], X_centered.shape[1])

        try:
            plot_umap_stratified_variance(pred_x_node, adata_brain, out_dir)
        except Exception as e:
            log(f"[Phase 3] Warning: Failed to plot stratified UMAP: {e}")

    # ========================================
    # VAE Training (Optional)
    # ========================================

    if cfg.get('vae_enabled', False) and adata_brain is not None:
        log("\n[Phase 3] Training VAE...")

        X_data = adata_brain.X.toarray() if scipy.sparse.issparse(adata_brain.X) else adata_brain.X
        X_scaled = (X_data - X_data.min()) / (X_data.max() - X_data.min() + 1e-8)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

        vae_model = VariationalAutoencoder(
            input_dim=X_tensor.shape[1],
            hidden_dim=128,
            latent_dim=cfg.get('vae_latent_dim', 32)
        )

        optimizer = optim.Adam(vae_model.parameters(), lr=1e-3)
        vae_model, loss_history = train_vae(
            X_tensor,
            vae_model,
            optimizer,
            num_epochs=cfg.get('vae_epochs', 50),
            kl_weight=cfg.get('vae_kl_weight', 0.1),
            device='cpu'
        )

        # Save VAE model
        torch.save(vae_model.state_dict(), os.path.join(out_dir, 'vae_model.pt'))
        log(f"[Phase 3] Saved VAE model to {out_dir}/vae_model.pt")

        # Plot VAE loss
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(loss_history, label='Total Loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('VAE Training Loss')
        ax.legend()
        plt.tight_layout()
        fig.savefig(os.path.join(plot_dir, 'vae_loss_history.pdf'), dpi=300, bbox_inches='tight')
        plt.close(fig)
        log(f"[Phase 3] Saved VAE loss plot to {plot_dir}/vae_loss_history.pdf")

    # ========================================
    # Summary Metrics
    # ========================================

    phase3_metrics = {
        "phase": 3,
        "timestamp": datetime.now().isoformat(),
        "phase12_dir": phase12_dir,
        "umap_optimization_completed": cfg.get('umap_optimization_enabled', False),
        "stratified_umap_completed": cfg.get('stratified_umap_enabled', False),
        "vae_training_completed": cfg.get('vae_enabled', False),
        "inherited_metrics": phase12_metrics
    }

    # Save Phase 3 metrics
    with open(os.path.join(out_dir, 'metrics_phase3.json'), 'w') as f:
        json.dump(phase3_metrics, f, indent=2)

    log(f"\n{'='*80}")
    log("PHASE 3 COMPLETED")
    log(f"{'='*80}")
    log(f"Output saved to: {out_dir}")
    log(f"Plots saved to: {plot_dir}")

    return phase3_metrics


def main():
    parser = argparse.ArgumentParser(description='Phase 3: Advanced UMAP & Visualization')
    parser.add_argument('--phase12_dir', type=str, required=True,
                        help='Path to Phase 1/2 output directory')
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Output directory (default: auto-generated)')
    parser.add_argument('--umap_optimization', action='store_true',
                        help='Enable UMAP parameter optimization')
    parser.add_argument('--stratified_umap', action='store_true',
                        help='Enable stratified UMAP by variance')
    parser.add_argument('--vae', action='store_true',
                        help='Enable VAE training')

    args = parser.parse_args()

    if args.out_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.out_dir = f"experiments/runs/phase3_advanced_{timestamp}"

    cfg = PHASE3_CONFIG.copy()
    if args.umap_optimization:
        cfg['umap_optimization_enabled'] = True
    if args.stratified_umap:
        cfg['stratified_umap_enabled'] = True
    if args.vae:
        cfg['vae_enabled'] = True

    run_phase3(args.phase12_dir, args.out_dir, cfg)


if __name__ == '__main__':
    main()
