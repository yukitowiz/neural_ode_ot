# %% [markdown]
# ヒト脳遺伝子発現データの時系列ダイナミクス推定と因果探索
# 1. データのロードとZスコア事前標準化 (モード崩壊の防止)
# 2. ハイブリッド表現学習 (Autoencoder)
# 3. 潜在空間での最適輸送(OT) と Neural ODE / SDE の学習
# 4. 定量的評価: EMD(Wasserstein距離), Smoothness, scTRAM(連続性)
# 5. [生物学的発見] 力学的特徴 (発現量・速度・加速度) に基づく軌道クラスタリング
# 6. リファレンスマッピングによる新規マーカーの客観的同定
# 7. モジュール内 SINDy (Module-specific SINDy) による方程式抽出
#
# 変更点: このスクリプトは実験ランナーと連携できるように
#  - YAML/JSON 設定ファイルを受け取る `--config` 引数
#  - 出力先ディレクトリを指定する `--out_dir` 引数
# をサポートします。実行例:
#   python neural_ode_ot/train_timeseries_uncertainty_v11.py --config experiments/configs/exp_001_baseline.yaml --out_dir experiments/runs/exp_001_YYYYMMDD_HHMMSS
#
# 設定が与えられない場合はデフォルト値で実行し、出力は ./experiments/runs/{name}_{timestamp} に保存されます。
#
# %%
#
# 変更点: CLI での config 読み取りと `--out_dir` 指定を導入し、
# 実験ランナーが期待する構造化された出力 (`metrics.json`, `sindy_equations.txt`,
# `config.yaml` コピー, optional `git_info.json`) を書き出すようにしました。
#
# 使い方:
# python neural_ode_ot/train_timeseries_uncertainty_v11.py --config experiments/configs/exp_001_baseline.yaml --out_dir experiments/runs/exp_001_YYYYMMDD_HHMMSS
#
# config は任意ですが YAML 形式で SINDy/Node/OT のハイパなどを与えられます。
# 設定が無い場合はこれまでのデフォルト動作（スクリプト埋め込みのハイパ）で実行します。

# %%
import argparse
import os
import sys
import json
from typing import Optional, Sequence, Tuple
try:
    import yaml
except Exception:
    yaml = None
import shutil
import subprocess
from datetime import datetime
import io
import contextlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchdiffeq import odeint
import ot
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from scipy.signal import savgol_filter
import pysindy as ps
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score
import umap.umap_ as umap
from tqdm.auto import tqdm
import warnings
warnings.filterwarnings('ignore')

from target_gene_sets import TARGET_GENE_GROUPS, flatten_target_genes, genes_in_data, iter_target_genes_within_data, summary_header_lines

def log(msg):
    print(msg)

np.random.seed(42)
torch.manual_seed(42)
zero = int(0)
one = int(1)

# ==========================================
# CLI / Config utilities
# ==========================================
DEFAULT_CONFIG = {
    "name": "exp_default",
    "seed": 42,
    "data": {
        "gtex_all_h5ad": "./data/gtex.h5ad",
        "gtex_brain_h5ad": "./data/gtex_brain.h5ad"
    },
    "analysis": {
        "target_marker_set": "curated_neuroplasticity_v1",
        "target_markers": flatten_target_genes()
    },
    "gene_filtering": {
        "filter_low_variance": False,
        "variance_percentile": 30,
        "n_hvg": None
    },
    "sindy": {
        "threshold": 0.01,
        "degree": 2,
        "differentiation": "FiniteDifference",  # options: FiniteDifference, SmoothedFiniteDifference, Spline
        "optimizer": "STLSQ",
        "alpha": 0.05,
        "feature_standardize": True
    },
    "node": {
        "use_covariance_loss": False,
        "cov_loss_weight": 0.0,
        "use_mmd_loss": False,
        "mmd_loss_weight": 0.0,
        "use_swd_loss": False,
        "swd_loss_weight": 0.0,
        "swd_num_projections": 16,
        "model_type": "node"
    },
    "ot": {
        "sinkhorn_eps": 0.1,
        "unbalanced": False
    },
    "phase3": {
        "umap_optimization_enabled": False,
        "umap_param_grid": {
            "n_neighbors": [5, 10, 15, 20],
            "min_dist": [0.01, 0.05, 0.1, 0.3],
            "metric": ["euclidean"]
        },
        "stratified_umap_enabled": False,
        "vae_enabled": False,
        "vae_latent_dim": 32,
        "vae_weight": 0.1
    },
    "outputs": {
        "save_equations": True,
        "save_plots": True,
        "save_umap": True,
        "save_uncertainty": True,
        "save_similarity": True,
        "save_marker_figures": True,
        "save_sde_figures": True,
        "cluster_top_k": 100
    }
}

PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}

for _k, _v in PLOT_STYLE.items():
    plt.rcParams[_k] = _v


def _parse_scalar(value):
    value = value.strip()
    if value in ("true", "True"):
        return True
    if value in ("false", "False"):
        return False
    if value in ("null", "Null", "None", "~"):
        return None
    try:
        if "." in value or "e" in value.lower():
            return float(value)
        return int(value)
    except Exception:
        pass
    if (value.startswith("'") and value.endswith("'")) or (value.startswith('"') and value.endswith('"')):
        return value[1:-1]
    return value


def _simple_yaml_load(text):
    lines = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        if raw.lstrip().startswith("#"):
            continue
        if "#" in raw:
            raw = raw.split("#", 1)[0].rstrip()
        if raw.strip():
            lines.append(raw.rstrip())
    root = {}
    stack = [(0, root)]

    def current_container(indent):
        while len(stack) > 1 and indent < stack[-1][0]:
            stack.pop()
        return stack[-1][1]

    i = 0
    while i < len(lines):
        line = lines[i]
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        container = current_container(indent)

        if stripped.startswith("- "):
            item = _parse_scalar(stripped[2:])
            if not isinstance(container, list):
                raise ValueError("Unsupported YAML structure in fallback parser")
            container.append(item)
            i += 1
            continue

        if ":" not in stripped:
            i += 1
            continue

        key, val = stripped.split(":", 1)
        key = key.strip()
        val = val.strip()

        if val == "":
            j = i + 1
            next_is_list = False
            while j < len(lines):
                nxt = lines[j]
                if not nxt.strip():
                    j += 1
                    continue
                next_indent = len(nxt) - len(nxt.lstrip(" "))
                next_stripped = nxt.strip()
                next_is_list = next_indent > indent and next_stripped.startswith("- ")
                break
            container[key] = [] if next_is_list else {}
            stack.append((indent + 1, container[key]))
        else:
            if val.startswith("[") and val.endswith("]"):
                inner = val[1:-1].strip()
                if not inner:
                    container[key] = []
                else:
                    container[key] = [_parse_scalar(x.strip()) for x in inner.split(",")]
            else:
                container[key] = _parse_scalar(val)
        i += 1

    return root


def load_config(path):
    if path is None:
        return DEFAULT_CONFIG
    with open(path, 'r') as f:
        raw = f.read()
    if yaml is not None:
        cfg = yaml.safe_load(raw)
    else:
        cfg = _simple_yaml_load(raw)
    # Merge defaults (simple shallow merge)
    merged = DEFAULT_CONFIG.copy()
    for k, v in cfg.items():
        if isinstance(v, dict) and k in merged:
            merged[k] = {**merged[k], **v}
        else:
            merged[k] = v
    return merged


def snapshot_code_and_git(out_dir, entry_script_path):
    info = {}
    # copy the script
    try:
        os.makedirs(out_dir, exist_ok=True)
        shutil.copy(entry_script_path, os.path.join(out_dir, os.path.basename(entry_script_path)))
    except Exception:
        pass
    # git info
    try:
        git_hash = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()
        git_diff = subprocess.check_output(['git', 'diff', '--name-only']).decode().splitlines()
        info['git_hash'] = git_hash
        info['git_uncommitted_files'] = git_diff
    except Exception:
        info['git_hash'] = None
        info['git_uncommitted_files'] = None
    try:
        with open(os.path.join(out_dir, 'git_info.json'), 'w') as fh:
            json.dump(info, fh, indent=2)
    except Exception:
        pass
    return info


def write_metrics(out_dir, metrics):
    try:
        with open(os.path.join(out_dir, 'metrics.json'), 'w') as fh:
            json.dump(metrics, fh, indent=2)
    except Exception:
        print("Failed to write metrics.json", file=sys.stderr)


def ensure_plot_dir(out_dir):
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    return plot_dir


def _save_fig(fig, out_dir, name, dpi=300):
    plot_dir = ensure_plot_dir(out_dir)
    fig.savefig(os.path.join(plot_dir, name), dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def _gene_display_name(gene_name, adata_train):
    if gene_name in adata_train.var_names:
        return gene_name
    return str(gene_name)


def _top_gene_table_text(gene_names, distances, adata_train):
    rows = []
    for rank, (gene_name, dist) in enumerate(zip(gene_names, distances), start=1):
        rows.append(f"{rank:>2}. {_gene_display_name(gene_name, adata_train)}  (Dist to centroid: {dist:.4f})")
    return "\n".join(rows)


def _marker_gene_names(cluster_to_target, cluster_label=None):
    if cluster_label is None:
        return list(cluster_to_target.keys())
    return [marker for marker, c in cluster_to_target.items() if c == cluster_label]


def filter_low_variance_genes(X_scaled, variance_percentile=30, min_var_threshold=None):
    """
    Filter out low-variance genes based on variance percentile or threshold.

    Args:
        X_scaled: (n_samples, n_genes) array
        variance_percentile: Keep genes above this percentile (0-100)
        min_var_threshold: Absolute variance threshold (if set, overrides percentile)

    Returns:
        gene_mask: boolean array of shape (n_genes,) indicating genes to keep
        variances: variance of each gene
    """
    variances = np.var(X_scaled, axis=0)

    if min_var_threshold is not None:
        gene_mask = variances >= min_var_threshold
    else:
        threshold = np.percentile(variances, variance_percentile)
        gene_mask = variances >= threshold

    n_removed = (~gene_mask).sum()
    n_kept = gene_mask.sum()
    print(f"Gene filtering: Removed {n_removed} low-variance genes, kept {n_kept}")

    return gene_mask, variances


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

    print(f"[Phase 3] Optimizing UMAP parameters ({len(param_combinations)} combinations)...")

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

            if score > best_score:
                best_score = score
                best_params = params.copy()
                best_embedding = embedding

        except Exception as e:
            pass

    print(f"[Phase 3] Best UMAP: n_neighbors={best_params['n_neighbors']}, "
          f"min_dist={best_params['min_dist']}, silhouette={best_score:.4f}")

    return best_params, best_embedding


def plot_umap_gene_trajectories_tier3_stratified(pred_x_node, adata_train, out_dir):
    """
    Phase 3: Stratified UMAP visualization by gene variance.

    Divides genes into high/mid/low variance groups and applies
    different UMAP parameters to each group for clearer interpretation.

    Args:
        pred_x_node: (T, Ncells, genes) trajectory array
        adata_train: training adata object
        out_dir: output directory
    """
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
            reducer = umap.UMAP(n_neighbors=min(3, idx_mask.sum()-1), min_dist=0.1, random_state=42)
        elif idx_mask.sum() < 20:
            reducer = umap.UMAP(n_neighbors=5, min_dist=0.05, random_state=42)
        else:
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.01, random_state=42)

        embedding = reducer.fit_transform(group_data)

        # Cluster within group
        n_clusters = max(2, min(5, idx_mask.sum() // 5))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5)
        cluster_labels = kmeans.fit_predict(group_data)

        # Plot
        ax.scatter(embedding[:, 0], embedding[:, 1],
                   c=cluster_labels, cmap='tab10', s=30, alpha=0.7,
                   edgecolors='gray', linewidth=0.5)

        ax.set_title(f'{group_name}\n({idx_mask.sum()} genes)')
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')

    plt.tight_layout()
    plot_dir = ensure_plot_dir(out_dir)
    fig.savefig(os.path.join(plot_dir, 'umap_stratified_variance.pdf'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Phase 3] Saved stratified UMAP to {plot_dir}/umap_stratified_variance.pdf")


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


def train_vae_tier3(vae_model, x_data, optimizer, num_epochs=30, kl_weight=0.1, device='cpu'):
    """
    Phase 3: Train VAE with KL divergence.

    Args:
        vae_model: VariationalAutoencoder instance
        x_data: (batch, features) tensor
        optimizer: torch optimizer
        num_epochs: training iterations
        kl_weight: weight on KL divergence term
        device: 'cpu' or 'cuda'

    Returns:
        vae_model: trained model
        loss_history: list of epoch losses
    """
    vae_model.to(device)
    vae_model.train()
    loss_history = []

    for epoch in tqdm(range(num_epochs), desc="VAE Training"):
        optimizer.zero_grad()

        x_recon, mu, logvar, z = vae_model(x_data)

        # Reconstruction loss (binary cross-entropy for [0,1] values)
        recon_loss = F.binary_cross_entropy(x_recon, x_data, reduction='mean')

        # KL divergence: E[log(p(z)) - log(q(z|x))]
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        # Total loss
        loss = recon_loss + kl_weight * kl_loss
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{num_epochs}: Recon={recon_loss:.6f}, KL={kl_loss:.6f}, Total={loss:.6f}")

    return vae_model, loss_history


def plot_umap_gene_trajectories(umap_embedding, cluster_labels, adata_train, target_markers, cluster_to_target, out_dir, title="Kinematic Trajectory Clustering (Position, Velocity, Acceleration)"):
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(
        umap_embedding[:, zero],
        umap_embedding[:, one],
        c=cluster_labels,
        cmap='tab10',
        s=5,
        alpha=0.6
    )
    found_targets = [g for g in target_markers if g in adata_train.var_names]
    for g in found_targets:
        idx = adata_train.var_names.get_loc(g)
        c_label = cluster_labels[idx]
        cluster_to_target[g] = c_label
        ax.scatter(
            umap_embedding[idx, zero],
            umap_embedding[idx, one],
            color='red',
            s=120,
            edgecolors='black',
            zorder=5
        )
        ax.annotate(
            f"{g} (C{c_label})",
            (umap_embedding[idx, zero], umap_embedding[idx, one]),
            xytext=(5, 5),
            textcoords='offset points',
            fontweight='bold'
        )
    ax.set_title(title)
    plt.colorbar(scatter, ax=ax, label="Dynamic Cluster Label")
    _save_fig(fig, out_dir, "kinematic_umap_clusters.png")


def plot_ranked_gene_table(c_label, gene_names, distances, adata_train, ref_genes, out_dir):
    fig, ax = plt.subplots(figsize=(12, max(4, 0.45 * (len(gene_names) + 3))))
    ax.axis("off")
    title = f"Cluster {c_label} ranked genes"
    if ref_genes:
        title += f"  |  Ref: {', '.join(ref_genes)}"
    ax.set_title(title, pad=18)
    cell_text = [[
        f"{rank}",
        _gene_display_name(gene_name, adata_train),
        f"{dist:.4f}"
    ] for rank, (gene_name, dist) in enumerate(zip(gene_names, distances), start=1)]
    table = ax.table(
        cellText=cell_text,
        colLabels=["Rank", "Gene", "Dist to centroid"],
        loc="center",
        cellLoc="left"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.25)
    _save_fig(fig, out_dir, f"cluster_{c_label}_ranked_genes_table.png")


def plot_cluster_summary_panel(c_label, top_indices, distances, adata_train, pred_x_mean, pred_x_samples, cluster_to_target, out_dir):
    gene_names = [adata_train.var_names[i] for i in top_indices]
    ref_genes = [k for k, v in cluster_to_target.items() if v == c_label]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    axes[0].axis("off")
    axes[0].set_title("Top genes", pad=12)
    axes[0].text(
        0.02,
        0.98,
        _top_gene_table_text(gene_names, distances, adata_train),
        va="top",
        ha="left",
        family="monospace",
        fontsize=9,
    )

    for idx in top_indices:
        axes[1].plot(np.arange(pred_x_mean.shape[0]), pred_x_mean[:, idx], linewidth=2, label=_gene_display_name(adata_train.var_names[idx], adata_train))
    axes[1].set_title(f"Representative trajectories | Ref: {', '.join(ref_genes) if ref_genes else '-'}")
    axes[1].set_xlabel("Time step")
    axes[1].set_ylabel("Scaled Expression")
    axes[1].legend(fontsize=7, bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1].grid(True, linestyle="--", alpha=0.4)

    if pred_x_samples is not None and len(pred_x_samples) > 0:
        sample_stack = np.stack(pred_x_samples, axis=0)
        sample_mean = sample_stack.mean(axis=0)
        sample_std = sample_stack.std(axis=0)
        top_uncert_idx = top_indices[0]
        axes[2].plot(np.arange(pred_x_mean.shape[0]), sample_mean[:, top_uncert_idx], color="black", linewidth=2)
        axes[2].fill_between(
            np.arange(pred_x_mean.shape[0]),
            sample_mean[:, top_uncert_idx] - sample_std[:, top_uncert_idx],
            sample_mean[:, top_uncert_idx] + sample_std[:, top_uncert_idx],
            alpha=0.2
        )
        axes[2].set_title(f"Uncertainty band | {_gene_display_name(adata_train.var_names[top_uncert_idx], adata_train)}")
        axes[2].set_xlabel("Time step")
        axes[2].set_ylabel("Scaled Expression")
        axes[2].grid(True, linestyle="--", alpha=0.4)
    else:
        axes[2].axis("off")

    axes[3].axis("off")
    axes[3].set_title("Marker summary", pad=12)
    marker_text = []
    if ref_genes:
        marker_text.append(f"Known markers: {', '.join(ref_genes)}")
    marker_text.append("Representative genes:")
    for idx in top_indices:
        marker_text.append(f"- {_gene_display_name(adata_train.var_names[idx], adata_train)}")
    axes[3].text(0.02, 0.98, "\n".join(marker_text), va="top", ha="left", fontsize=10)

    fig.suptitle(f"Cluster {c_label} summary panel", fontsize=14)
    _save_fig(fig, out_dir, f"cluster_{c_label}_summary_panel.png")


def _marker_violin_plot(marker, adata_train, mean_pred_x, std_pred_x, t_plot, out_dir, x_train=None, t_train=None, x_test_true=None, t_test=None):
    if marker not in adata_train.var_names:
        return
    idx = adata_train.var_names.get_loc(marker)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(
        t_plot,
        mean_pred_x[:, idx] - 2 * std_pred_x[:, idx],
        mean_pred_x[:, idx] + 2 * std_pred_x[:, idx],
        color='red',
        alpha=0.2
    )
    ax.plot(t_plot, mean_pred_x[:, idx], color='red', linewidth=2, label='Mean Trajectory')

    if x_train is not None and t_train is not None:
        train_ages = np.asarray(t_train)
        train_expr = np.asarray(x_train)[:, idx]
        uniq_train_ages = np.unique(train_ages)
        train_data = [train_expr[train_ages == a] for a in uniq_train_ages]
        if len(train_data) > 0:
            parts = ax.violinplot(train_data, positions=uniq_train_ages, widths=3.0, showmeans=True)
            for pc in parts.get('bodies'):
                pc.set_facecolor('blue')
                pc.set_alpha(0.3)

    if t_test is not None and x_test_true is not None:
        t_test_arr = np.asarray(t_test)
        test_mask_plot = (t_test_arr >= 30.0) & (t_test_arr <= 40.0)
        if test_mask_plot.any():
            test_ages = t_test_arr[test_mask_plot]
            test_expr = np.asarray(x_test_true)[test_mask_plot, idx]
            uniq_test_ages = np.unique(test_ages)
            test_data = [test_expr[test_ages == a] for a in uniq_test_ages]
            if len(test_data) > 0:
                parts_t = ax.violinplot(test_data, positions=uniq_test_ages, widths=3.0, showmeans=True)
                for pc in parts_t.get('bodies'):
                    pc.set_facecolor('green')
                    pc.set_alpha(0.3)

    ax.set_title(f'Decoded Trajectory & Cell Distribution: {marker}')
    ax.set_xlabel('Age (Numerical)')
    ax.set_ylabel('Expression Level')
    ax.legend(loc='upper right')
    _save_fig(fig, out_dir, f"trajectory_violin_{marker}.png")


def _gene_rank_histogram(gene_names, values, adata_train, out_dir, top_n=20, title="Gene ranking"):
    top_n = min(int(top_n), len(gene_names))
    fig, ax = plt.subplots(figsize=(14, max(6, 0.35 * top_n + 2)))
    labels = [_gene_display_name(g, adata_train) for g in gene_names[:top_n]]
    vals = np.asarray(values[:top_n], dtype=float)
    ax.barh(range(top_n)[::-1], vals[::-1], color="steelblue")
    ax.set_yticks(range(top_n)[::-1])
    ax.set_yticklabels(labels[::-1], fontsize=8)
    ax.set_xlabel("Distance / score")
    ax.set_title(title)
    ax.grid(True, axis='x', linestyle='--', alpha=0.3)
    _save_fig(fig, out_dir, "gene_rank_top20.png")


def _target_gene_rank_table(target_genes, ranked_genes, adata_train, out_dir):
    ranked_lookup = {gene: i + 1 for i, gene in enumerate(ranked_genes)}
    rows = []
    for gene in target_genes:
        rank = ranked_lookup.get(gene, None)
        rows.append([gene, str(rank) if rank is not None else "not in top list"])
    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(rows) + 2)))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Target gene", "Rank"],
        loc="center",
        cellLoc="left"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.25)
    ax.set_title("Target gene ranks in the selected list", pad=18)
    _save_fig(fig, out_dir, "target_gene_rank_table.png")


def save_marker_plots(available_markers, adata_train, mean_pred_x, std_pred_x, t_plot, cluster_labels, out_dir, x_train=None, t_train=None, x_test_true=None, t_test=None, top_n=20):
    """
    Extended plotting to reproduce figures from v4 and make the merged analysis usable here too:
      - trajectory (raw), trajectory (z), trajectory_raw_dot, trajectory_norm_dot
      - trajectory_violin (train/test distributions)
      - similar_to_<marker> (raw and normalized)
      - cluster trajectory plots (per-marker)
      - gene ranking and target-gene rank tables
    """
    if not available_markers:
        log("保存するマーカーがありません。")
        return

    gene_trajectories = mean_pred_x.T
    try:
        scaler_g = StandardScaler()
        gene_trajectories_norm = scaler_g.fit_transform(gene_trajectories.T).T
    except Exception:
        gene_trajectories_norm = np.zeros_like(gene_trajectories)
        for gi in range(gene_trajectories.shape[0]):
            g = gene_trajectories[gi]
            gmean = g.mean()
            gstd = g.std() + 1e-12
            gene_trajectories_norm[gi] = (g - gmean) / gstd

    def _save(fig, path):
        try:
            fig.savefig(path, dpi=300, bbox_inches='tight')
        except Exception as e:
            log(f"Failed to save {path}: {e}")
        finally:
            plt.close(fig)

    ranked_gene_names = np.array(list(adata_train.var_names))
    ranked_gene_scores = np.var(mean_pred_x, axis=0)
    ranked_order = np.argsort(ranked_gene_scores)[::-1]
    ranked_gene_names_sorted = ranked_gene_names[ranked_order]
    ranked_gene_scores_sorted = ranked_gene_scores[ranked_order]
    _gene_rank_histogram(
        ranked_gene_names_sorted,
        ranked_gene_scores_sorted,
        adata_train,
        out_dir,
        top_n=top_n,
        title=f"Global gene ranking (top {top_n})"
    )
    _target_gene_rank_table(available_markers, ranked_gene_names_sorted, adata_train, out_dir)

    for marker in available_markers:
        if marker not in adata_train.var_names:
            log(f"{marker} が var_names に存在しないためスキップ")
            continue
        idx = adata_train.var_names.get_loc(marker)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(t_plot,
                        mean_pred_x[:, idx] - 2*std_pred_x[:, idx],
                        mean_pred_x[:, idx] + 2*std_pred_x[:, idx],
                        color='red', alpha=0.2, label='Uncertainty (95% CI)')
        ax.plot(t_plot, mean_pred_x[:, idx], color='red', linewidth=2, label='Mean Trajectory')
        if x_train is not None and t_train is not None:
            ax.scatter(np.asarray(t_train), np.asarray(x_train)[:, idx], color='blue', alpha=0.1, s=10, label='Train Cells')
        if t_test is not None and x_test_true is not None:
            t_test_arr = np.asarray(t_test)
            test_mask_plot = (t_test_arr >= 30.0) & (t_test_arr <= 40.0)
            if test_mask_plot.any():
                ax.scatter(t_test_arr[test_mask_plot], np.asarray(x_test_true)[test_mask_plot, idx], color='green', alpha=0.1, s=10, label='Test Cells')
        ax.set_title(f'Predicted Trajectory: {marker} (Raw Scale)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Expression Level')
        ax.legend(loc='upper right')
        _save(fig, os.path.join(out_dir, f"trajectory_raw_{marker}.png"))

        fig, ax = plt.subplots(figsize=(10, 5))
        marker_mean_val = mean_pred_x[:, idx].mean()
        marker_std_val = mean_pred_x[:, idx].std() + 1e-8
        mean_norm = (mean_pred_x[:, idx] - marker_mean_val) / marker_std_val
        std_norm = std_pred_x[:, idx] / marker_std_val
        ax.fill_between(t_plot, mean_norm - 2*std_norm, mean_norm + 2*std_norm, color='red', alpha=0.2)
        ax.plot(t_plot, mean_norm, color='red', linewidth=2)
        if x_train is not None and t_train is not None:
            train_norm = (np.asarray(x_train)[:, idx] - marker_mean_val) / marker_std_val
            ax.scatter(np.asarray(t_train), train_norm, color='blue', alpha=0.1, s=10)
        if t_test is not None and x_test_true is not None:
            t_test_arr = np.asarray(t_test)
            test_mask_plot = (t_test_arr >= 30.0) & (t_test_arr <= 40.0)
            if test_mask_plot.any():
                test_norm = (np.asarray(x_test_true)[test_mask_plot, idx] - marker_mean_val) / marker_std_val
                ax.scatter(t_test_arr[test_mask_plot], test_norm, color='green', alpha=0.1, s=10)
        ax.set_title(f'Predicted Trajectory: {marker} (Z-score Normalized)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Z-scored Expression')
        _save(fig, os.path.join(out_dir, f"trajectory_norm_{marker}.png"))
        _save(fig, os.path.join(out_dir, f"traj_z_{marker}.png"))

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(t_plot, mean_pred_x[:, idx], color='red', linewidth=2, label='Mean Trajectory')
        ax.fill_between(t_plot,
                        mean_pred_x[:, idx] - 2*std_pred_x[:, idx],
                        mean_pred_x[:, idx] + 2*std_pred_x[:, idx],
                        color='red', alpha=0.15)
        if x_train is not None and t_train is not None:
            ax.scatter(np.asarray(t_train), np.asarray(x_train)[:, idx], color='blue', alpha=0.1, s=8)
        if t_test is not None and x_test_true is not None:
            t_test_arr = np.asarray(t_test)
            test_mask_plot = (t_test_arr >= 30.0) & (t_test_arr <= 40.0)
            if test_mask_plot.any():
                ax.scatter(t_test_arr[test_mask_plot], np.asarray(x_test_true)[test_mask_plot, idx], color='green', alpha=0.1, s=8)
        ax.set_title(f'Predicted Trajectory: {marker} (Raw Dot)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Expression Level')
        _save(fig, os.path.join(out_dir, f"trajectory_raw_dot_{marker}.png"))

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(t_plot, mean_norm, color='red', linewidth=2, label='Mean Trajectory (Z)')
        ax.fill_between(t_plot, mean_norm - 2*std_norm, mean_norm + 2*std_norm, color='red', alpha=0.15)
        if x_train is not None and t_train is not None:
            ax.scatter(np.asarray(t_train), train_norm, color='blue', alpha=0.1, s=8)
        if t_test is not None and x_test_true is not None:
            t_test_arr = np.asarray(t_test)
            test_mask_plot = (t_test_arr >= 30.0) & (t_test_arr <= 40.0)
            if test_mask_plot.any():
                ax.scatter(t_test_arr[test_mask_plot], test_norm, color='green', alpha=0.1, s=8)
        ax.set_title(f'Predicted Trajectory: {marker} (Z-score Dot)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Z-scored Expression')
        _save(fig, os.path.join(out_dir, f"trajectory_norm_dot_{marker}.png"))

        _marker_violin_plot(marker, adata_train, mean_pred_x, std_pred_x, t_plot, out_dir, x_train=x_train, t_train=t_train, x_test_true=x_test_true, t_test=t_test)

        marker_traj = mean_pred_x[:, idx]
        corrs = []
        for gi in range(mean_pred_x.shape[1]):
            if gi == idx:
                corrs.append(-1.0)
                continue
            traj_i = mean_pred_x[:, gi]
            if np.std(traj_i) > 1e-6 and np.std(marker_traj) > 1e-6:
                r = pearsonr(marker_traj, traj_i)[0]
            else:
                r = 0.0
            corrs.append(r)
        corrs = np.array(corrs)
        top_k = min(int(top_n), max(3, len(corrs) - 1))
        top_idx = np.argsort(corrs)[-top_k:][::-1]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(t_plot, marker_traj - 2*std_pred_x[:, idx], marker_traj + 2*std_pred_x[:, idx], color='black', alpha=0.1)
        ax.plot(t_plot, marker_traj, color='black', linewidth=3, label=f'{marker} (Target)')
        colors = ['blue', 'green', 'orange', 'purple', 'brown']
        for j, gi in enumerate(top_idx[:5]):
            sim_traj = mean_pred_x[:, gi]
            sim_std = std_pred_x[:, gi]
            ax.fill_between(t_plot, sim_traj - 2*sim_std, sim_traj + 2*sim_std, color=colors[j % len(colors)], alpha=0.1)
            ax.plot(t_plot, sim_traj, color=colors[j % len(colors)], linestyle='--', label=f'{adata_train.var_names[gi]} (r={corrs[gi]:.2f})')
        ax.set_title(f'Trajectories Similar to {marker} (Raw Scale)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Expression Level')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper right')
        _save(fig, os.path.join(out_dir, f"similar_to_{marker}_raw.png"))

        fig, ax = plt.subplots(figsize=(10, 5))
        mmean = marker_traj.mean()
        mstd = marker_traj.std() + 1e-8
        mt = (marker_traj - mmean) / mstd
        ms = std_pred_x[:, idx] / mstd
        ax.fill_between(t_plot, mt - 2*ms, mt + 2*ms, color='black', alpha=0.1)
        ax.plot(t_plot, mt, color='black', linewidth=3, label=f'{marker} (Target)')
        for j, gi in enumerate(top_idx[:5]):
            sim_traj = mean_pred_x[:, gi]
            sim_std = std_pred_x[:, gi]
            smean = sim_traj.mean()
            sstd = sim_traj.std() + 1e-8
            st = (sim_traj - smean) / sstd
            ss = sim_std / sstd
            ax.fill_between(t_plot, st - 2*ss, st + 2*ss, color=colors[j % len(colors)], alpha=0.1)
            ax.plot(t_plot, st, color=colors[j % len(colors)], linestyle='--', label=f'{adata_train.var_names[gi]} (r={corrs[gi]:.2f})')
        ax.set_title(f'Trajectories Similar to {marker} (Z-score normalized)')
        ax.set_xlabel('Age (Numerical)')
        ax.set_ylabel('Normalized Expression Level')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper right')
        _save(fig, os.path.join(out_dir, f"similar_to_{marker}_norm.png"))

        try:
            c_label = int(cluster_labels[idx]) if cluster_labels is not None else 0
            cluster_genes_idx = np.where(cluster_labels == c_label)[0]
            fig, ax = plt.subplots(figsize=(10, 5))
            for gi in cluster_genes_idx:
                if gi != idx:
                    ax.plot(t_plot, gene_trajectories_norm[gi], color='gray', alpha=0.05, linewidth=1)
            ax.plot(t_plot, gene_trajectories_norm[idx], color='red', linewidth=3, label=f'{marker} (Target)')
            ax.set_title(f'Cluster {c_label} Trajectories (Target: {marker})')
            ax.set_xlabel('Age (Numerical)')
            ax.set_ylabel('Z-scored Expression Level')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            _save(fig, os.path.join(out_dir, f"cluster_{c_label}_traj_{marker}.png"))
        except Exception as e:
            log(f"Cluster plotting (v4 style) failed for {marker}: {e}")

    log(f"Saved marker plots for: {', '.join(available_markers)}")
    rows = []
    for marker, c_label in cluster_to_target.items():
        rep_idxs = cluster_representative_genes.get(c_label, [])
        rep_genes = [_gene_display_name(adata_train.var_names[i], adata_train) for i in rep_idxs]
        rows.append((marker, c_label, ", ".join(rep_genes)))
    fig, ax = plt.subplots(figsize=(14, max(4, len(rows) * 0.55)))
    ax.axis("off")
    table = ax.table(
        cellText=[[str(a), str(b), str(c)] for a, b, c in rows],
        colLabels=["Known marker", "Cluster", "Representative genes"],
        loc="center",
        cellLoc="left"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.25)
    ax.set_title("Known marker vs discovered representative genes", pad=18)
    _save_fig(fig, out_dir, "marker_cluster_summary.png")


def plot_similarity_heatmap(pred_x_mean, cluster_representative_genes, adata_train, out_dir):
    if not cluster_representative_genes:
        return
    genes = []
    trajectories = []
    for c_label, idxs in cluster_representative_genes.items():
        for idx in idxs:
            genes.append(adata_train.var_names[idx])
            trajectories.append(pred_x_mean[:, idx])
    X = np.asarray(trajectories)
    X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)
    corr = np.corrcoef(X)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap='viridis', vmin=-1, vmax=1)
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(genes, rotation=90, fontsize=8)
    ax.set_yticks(range(len(genes)))
    ax.set_yticklabels(genes, fontsize=8)
    ax.set_title("Similar genes / representative trajectory correlation")
    fig.colorbar(im, ax=ax, shrink=0.8)
    _save_fig(fig, out_dir, "similar_genes_correlation_heatmap.png")


def plot_uncertainty_bands(t_axis, pred_x_mean, pred_x_samples, gene_names, out_dir, title_prefix="Uncertainty", top_n=20):
    if pred_x_samples is None or len(pred_x_samples) == 0:
        return
    pred_stack = np.stack(pred_x_samples, axis=0)
    mean_curve = pred_x_mean
    std_curve = pred_stack.std(axis=0)
    gene_order = np.argsort(std_curve.mean(axis=0))[::-1][:min(int(top_n), std_curve.shape[1])]
    fig, ax = plt.subplots(figsize=(14, 7))
    for idx in gene_order:
        gene_label = gene_names[idx]
        ax.plot(t_axis, mean_curve[:, idx], linewidth=2, label=gene_label)
        ax.fill_between(
            t_axis,
            mean_curve[:, idx] - std_curve[:, idx],
            mean_curve[:, idx] + std_curve[:, idx],
            alpha=0.18
        )
    ax.set_title(f"{title_prefix}: mean trajectory with uncertainty bands")
    ax.set_xlabel("Age (Numerical)")
    ax.set_ylabel("Scaled Expression")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.4)
    _save_fig(fig, out_dir, "uncertainty_bands_top_genes.png")


def plot_sde_diagnostics(t_axis, pred_samples, gene_names, out_dir, top_n=20):
    if pred_samples is None or len(pred_samples) == 0:
        return
    pred_stack = np.stack(pred_samples, axis=0)
    sample_mean = pred_stack.mean(axis=0)
    sample_std = pred_stack.std(axis=0)
    gene_order = np.argsort(sample_std.mean(axis=0))[::-1][:min(int(top_n), sample_std.shape[1])]
    fig, axes = plt.subplots(len(gene_order), 1, figsize=(14, 2.3 * len(gene_order)), sharex=True)
    if len(gene_order) == 1:
        axes = [axes]
    for ax, idx in zip(axes, gene_order):
        gene_label = gene_names[idx]
        ax.plot(t_axis, sample_mean[:, idx], color="black", linewidth=2, label=f"{gene_label} mean")
        ax.fill_between(t_axis, sample_mean[:, idx] - sample_std[:, idx], sample_mean[:, idx] + sample_std[:, idx], alpha=0.2)
        ax.set_ylabel(gene_label)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[-1].set_xlabel("Age (Numerical)")
    fig.suptitle("SDE diagnostics: sample mean and diffusion spread", y=0.995)
    fig.tight_layout()
    _save_fig(fig, out_dir, "sde_uncertainty_diagnostics.png")



def plot_neighbor_trajectories(pred_x_mean, cluster_representative_genes, adata_train, out_dir):
    if not cluster_representative_genes:
        return
    for c_label, idxs in cluster_representative_genes.items():
        if len(idxs) == 0:
            continue
        fig, ax = plt.subplots(figsize=(12, 5))
        for idx in idxs:
            gene_name = adata_train.var_names[idx]
            ax.plot(np.arange(pred_x_mean.shape[0]), pred_x_mean[:, idx], linewidth=2, label=gene_name)
        ax.set_title(f"Cluster {c_label} representative / similar genes trajectories")
        ax.set_xlabel("Time step")
        ax.set_ylabel("Scaled Expression")
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, linestyle="--", alpha=0.4)
        _save_fig(fig, out_dir, f"cluster_{c_label}_representative_trajectories.png")


def ensure_plot_dir(out_dir):
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    return plot_dir


def _save_fig(fig, out_dir, name, dpi=300):
    plot_dir = ensure_plot_dir(out_dir)
    fig.savefig(os.path.join(plot_dir, name), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _gene_display_name(gene_name, adata_train):
    if gene_name in adata_train.var_names:
        return gene_name
    return str(gene_name)


def _top_gene_table_text(gene_names, distances, adata_train):
    rows = []
    for rank, (gene_name, dist) in enumerate(zip(gene_names, distances), start=1):
        rows.append(f"{rank:>2}. {_gene_display_name(gene_name, adata_train)}  (Dist to centroid: {dist:.4f})")
    return "\n".join(rows)


def plot_ranked_gene_table(c_label, gene_names, distances, adata_train, ref_genes, out_dir):
    fig, ax = plt.subplots(figsize=(12, max(4, 0.45 * (len(gene_names) + 3))))
    ax.axis("off")
    title = f"Cluster {c_label} ranked genes"
    if ref_genes:
        title += f"  |  Ref: {', '.join(ref_genes)}"
    ax.set_title(title, pad=18)
    cell_text = [[
        f"{rank}",
        _gene_display_name(gene_name, adata_train),
        f"{dist:.4f}"
    ] for rank, (gene_name, dist) in enumerate(zip(gene_names, distances), start=1)]
    table = ax.table(
        cellText=cell_text,
        colLabels=["Rank", "Gene", "Dist to centroid"],
        loc="center",
        cellLoc="left"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.25)
    _save_fig(fig, out_dir, f"cluster_{c_label}_ranked_genes_table.png")


def plot_cluster_summary_panel(c_label, top_indices, distances, adata_train, pred_x_mean, pred_x_samples, cluster_to_target, out_dir):
    gene_names = [adata_train.var_names[i] for i in top_indices]
    ref_genes = [k for k, v in cluster_to_target.items() if v == c_label]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    # 1) ranked gene table
    axes[0].axis("off")
    axes[0].set_title("Top genes", pad=12)
    cell_text = [[
        f"{rank}",
        _gene_display_name(gene_name, adata_train),
        f"{dist:.4f}"
    ] for rank, (gene_name, dist) in enumerate(zip(gene_names, distances), start=1)]
    table = axes[0].table(
        cellText=cell_text,
        colLabels=["Rank", "Gene", "Dist"],
        loc="center",
        cellLoc="left"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.15)

    # 2) trajectories
    for idx in top_indices:
        axes[1].plot(np.arange(pred_x_mean.shape[0]), pred_x_mean[:, idx], linewidth=2, label=_gene_display_name(adata_train.var_names[idx], adata_train))
    axes[1].set_title(f"Representative trajectories | Ref: {', '.join(ref_genes) if ref_genes else '-'}")
    axes[1].set_xlabel("Time step")
    axes[1].set_ylabel("Scaled Expression")
    axes[1].legend(fontsize=7, bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1].grid(True, linestyle="--", alpha=0.4)

    # 3) uncertainty band
    if pred_x_samples is not None and len(pred_x_samples) > 0:
        sample_stack = np.stack(pred_x_samples, axis=0)
        sample_mean = sample_stack.mean(axis=0)
        sample_std = sample_stack.std(axis=0)
        top_uncert_idx = top_indices[0]
        axes[2].plot(np.arange(pred_x_mean.shape[0]), sample_mean[:, top_uncert_idx], color="black", linewidth=2)
        axes[2].fill_between(
            np.arange(pred_x_mean.shape[0]),
            sample_mean[:, top_uncert_idx] - sample_std[:, top_uncert_idx],
            sample_mean[:, top_uncert_idx] + sample_std[:, top_uncert_idx],
            alpha=0.2
        )
        axes[2].set_title(f"Uncertainty band | {_gene_display_name(adata_train.var_names[top_uncert_idx], adata_train)}")
        axes[2].set_xlabel("Time step")
        axes[2].set_ylabel("Scaled Expression")
        axes[2].grid(True, linestyle="--", alpha=0.4)
    else:
        axes[2].axis("off")

    # 4) marker summary text
    axes[3].axis("off")
    axes[3].set_title("Marker summary", pad=12)
    marker_text = []
    if ref_genes:
        marker_text.append(f"Known markers: {', '.join(ref_genes)}")
    marker_text.append("Representative genes:")
    for idx in top_indices:
        marker_text.append(f"- {_gene_display_name(adata_train.var_names[idx], adata_train)}")
    axes[3].text(0.02, 0.98, "\n".join(marker_text), va="top", ha="left", fontsize=10)

    fig.suptitle(f"Cluster {c_label} summary panel", fontsize=14)
    _save_fig(fig, out_dir, f"cluster_{c_label}_summary_panel.png")


def plot_marker_ranking_panel(cluster_to_target, cluster_representative_genes, adata_train, pred_x_mean, out_dir):
    rows = []
    for marker, c_label in cluster_to_target.items():
        rep_idxs = cluster_representative_genes.get(c_label, [])
        rep_genes = [_gene_display_name(adata_train.var_names[i], adata_train) for i in rep_idxs]
        rows.append((marker, c_label, ", ".join(rep_genes)))
    fig, ax = plt.subplots(figsize=(14, max(4, len(rows) * 0.55)))
    ax.axis("off")
    table = ax.table(
        cellText=[[str(a), str(b), str(c)] for a, b, c in rows],
        colLabels=["Known marker", "Cluster", "Representative genes"],
        loc="center",
        cellLoc="left"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.25)
    ax.set_title("Known marker vs discovered representative genes", pad=18)
    _save_fig(fig, out_dir, "marker_cluster_summary.png")


def plot_umap_gene_trajectories(umap_embedding, cluster_labels, adata_train, target_markers, cluster_to_target, out_dir, title="Kinematic Trajectory Clustering (Position, Velocity, Acceleration)"):
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(
        umap_embedding[:, zero],
        umap_embedding[:, one],
        c=cluster_labels,
        cmap='tab10',
        s=5,
        alpha=0.6
    )
    found_targets = [g for g in target_markers if g in adata_train.var_names]
    for g in found_targets:
        idx = adata_train.var_names.get_loc(g)
        c_label = cluster_labels[idx]
        cluster_to_target[g] = c_label
        ax.scatter(
            umap_embedding[idx, zero],
            umap_embedding[idx, one],
            color='red',
            s=120,
            edgecolors='black',
            zorder=5
        )
        ax.annotate(
            f"{g} (C{c_label})",
            (umap_embedding[idx, zero], umap_embedding[idx, one]),
            xytext=(5, 5),
            textcoords='offset points',
            fontweight='bold'
        )
    ax.set_title(title)
    plt.colorbar(scatter, ax=ax, label="Dynamic Cluster Label")
    _save_fig(fig, out_dir, "kinematic_umap_clusters.png")


def plot_gene_rank_histogram(gene_names, distances, adata_train, out_dir, top_n=5, title="Gene ranking"):
    top_n = min(int(top_n), len(gene_names))
    fig, ax = plt.subplots(figsize=(14, max(6, 0.35 * top_n + 2)))
    labels = [_gene_display_name(g, adata_train) for g in gene_names[:top_n]]
    values = np.asarray(distances[:top_n], dtype=float)
    ax.barh(range(top_n)[::-1], values[::-1], color="steelblue")
    ax.set_yticks(range(top_n)[::-1])
    ax.set_yticklabels(labels[::-1], fontsize=8)
    ax.set_xlabel("Distance / score")
    ax.set_title(title)
    ax.grid(True, axis='x', linestyle='--', alpha=0.3)
    _save_fig(fig, out_dir, "gene_rank_top20.png")


def plot_target_gene_rank_table(target_genes, ranked_genes, ranked_scores, adata_train, out_dir):
    target_rows = []
    ranked_lookup = {gene: i + 1 for i, gene in enumerate(ranked_genes)}
    for gene in target_genes:
        rank = ranked_lookup.get(gene, None)
        target_rows.append([gene, str(rank) if rank is not None else "not in top list"])
    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(target_rows) + 2)))
    ax.axis("off")
    table = ax.table(
        cellText=target_rows,
        colLabels=["Target gene", "Rank"],
        loc="center",
        cellLoc="left"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.25)
    ax.set_title("Target gene ranks in the selected list", pad=18)
    _save_fig(fig, out_dir, "target_gene_rank_table.png")


# def plot_uncertainty_bands(t_axis, pred_x_mean, pred_x_samples, gene_names, out_dir, title_prefix="Uncertainty"):
#     if pred_x_samples is None or len(pred_x_samples) == 0:
#         return
#     pred_stack = np.stack(pred_x_samples, axis=0)
#     mean_curve = pred_x_mean
#     std_curve = pred_stack.std(axis=0)
#     gene_order = np.argsort(std_curve.mean(axis=0))[::-1][:min(6, std_curve.shape[1])]
#     fig, ax = plt.subplots(figsize=(12, 6))
#     for idx in gene_order:
#         gene_label = gene_names[idx]
#         ax.plot(t_axis, mean_curve[:, idx], linewidth=2, label=gene_label)
#         ax.fill_between(
#             t_axis,
#             mean_curve[:, idx] - std_curve[:, idx],
#             mean_curve[:, idx] + std_curve[:, idx],
#             alpha=0.18
#         )
#     ax.set_title(f"{title_prefix}: mean trajectory with uncertainty bands")
#     ax.set_xlabel("Age (Numerical)")
#     ax.set_ylabel("Scaled Expression")
#     ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
#     ax.grid(True, linestyle='--', alpha=0.4)
#     _save_fig(fig, out_dir, "uncertainty_bands_top_genes.png")


def plot_similarity_heatmap(pred_x_mean, cluster_representative_genes, adata_train, out_dir):
    if not cluster_representative_genes:
        return
    genes = []
    trajectories = []
    for c_label, idxs in cluster_representative_genes.items():
        for idx in idxs:
            genes.append(adata_train.var_names[idx])
            trajectories.append(pred_x_mean[:, idx])
    X = np.asarray(trajectories)
    X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)
    corr = np.corrcoef(X)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap='viridis', vmin=-1, vmax=1)
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(genes, rotation=90, fontsize=8)
    ax.set_yticks(range(len(genes)))
    ax.set_yticklabels(genes, fontsize=8)
    ax.set_title("Similar genes / representative trajectory correlation")
    fig.colorbar(im, ax=ax, shrink=0.8)
    _save_fig(fig, out_dir, "similar_genes_correlation_heatmap.png")


def plot_marker_summary(cluster_to_target, cluster_representative_genes, adata_train, pred_x_mean, out_dir):
    if not cluster_to_target:
        return
    rows = []
    for marker, c_label in cluster_to_target.items():
        rep_idxs = cluster_representative_genes.get(c_label, [])
        rep_genes = [adata_train.var_names[i] for i in rep_idxs]
        rows.append((marker, c_label, ", ".join(rep_genes)))
    fig, ax = plt.subplots(figsize=(12, max(4, len(rows) * 0.45)))
    ax.axis("off")
    table = ax.table(
        cellText=[[str(a), str(b), str(c)] for a, b, c in rows],
        colLabels=["Marker", "Cluster", "Representative genes"],
        loc="center",
        cellLoc="left"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.3)
    ax.set_title("Marker-to-cluster summary")
    _save_fig(fig, out_dir, "marker_cluster_summary.png")


def plot_global_ranked_genes(pred_x_mean, adata_train, out_dir, top_n=30):
    gene_scores = np.var(pred_x_mean, axis=0)
    ranked_idx = np.argsort(gene_scores)[::-1][:min(top_n, len(gene_scores))]
    ranked_names = [adata_train.var_names[i] for i in ranked_idx]
    ranked_scores = gene_scores[ranked_idx]
    fig, ax = plt.subplots(figsize=(12, max(4, 0.35 * len(ranked_idx) + 2)))
    ax.barh(range(len(ranked_idx))[::-1], ranked_scores[::-1], color="steelblue")
    ax.set_yticks(range(len(ranked_idx))[::-1])
    ax.set_yticklabels(ranked_names[::-1])
    ax.set_xlabel("Variance across predicted trajectory")
    ax.set_title("Global ranked genes by trajectory variance")
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    _save_fig(fig, out_dir, "global_ranked_genes_by_variance.png")


def _trim_ylim(values, percentiles=(1.0, 99.0), pad_frac=0.08):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    lo, hi = np.percentile(arr, percentiles)
    if not np.isfinite(lo) or not np.isfinite(hi):
        return None
    if hi <= lo:
        return (float(lo - 1.0), float(hi + 1.0))
    pad = max((hi - lo) * float(pad_frac), 1e-6)
    return (float(lo - pad), float(hi + pad))


def _extract_gene_observed_points(
    idx,
    x_train=None,
    t_train=None,
    x_test_true=None,
    t_test=None,
    jitter=0.0,
):
    xs = []
    ys = []
    colors = []
    labels = []
    if x_train is not None and t_train is not None:
        t_arr = np.asarray(t_train, dtype=float)
        x_arr = np.asarray(x_train)[:, idx]
        if jitter > 0:
            t_arr = t_arr + np.random.uniform(-jitter, jitter, size=t_arr.shape[0])
        xs.append(t_arr)
        ys.append(x_arr)
        colors.append("tab:blue")
        labels.append("train")
    if x_test_true is not None and t_test is not None:
        t_arr = np.asarray(t_test, dtype=float)
        x_arr = np.asarray(x_test_true)[:, idx]
        if jitter > 0:
            t_arr = t_arr + np.random.uniform(-jitter, jitter, size=t_arr.shape[0])
        xs.append(t_arr)
        ys.append(x_arr)
        colors.append("tab:green")
        labels.append("test")
    return xs, ys, colors, labels


def _plot_gene_trajectory_panel(
    ax,
    gene_name,
    idx,
    pred_x_mean,
    mean_band=None,
    std_band=None,
    t_plot=None,
    x_train=None,
    t_train=None,
    x_test_true=None,
    t_test=None,
    overlay_mode="raw",
    trim_percentiles=(1.0, 99.0),
    jitter=0.0,
    scatter_alpha=0.18,
    scatter_size=12,
    violin_width=3.0,
):
    if t_plot is None:
        t_plot = np.arange(pred_x_mean.shape[0], dtype=float)

    if mean_band is not None and std_band is not None:
        ax.fill_between(
            t_plot,
            mean_band[:, idx] - 2 * std_band[:, idx],
            mean_band[:, idx] + 2 * std_band[:, idx],
            color="red",
            alpha=0.15,
            linewidth=0,
        )

    ax.plot(t_plot, pred_x_mean[:, idx], color="red", linewidth=2, label="Mean Trajectory")

    if overlay_mode in ("scatter", "scatter_full", "scatter_trimmed"):
        xs, ys, colors, labels = _extract_gene_observed_points(
            idx,
            x_train=x_train,
            t_train=t_train,
            x_test_true=x_test_true,
            t_test=t_test,
            jitter=jitter,
        )
        for xvals, yvals, color, label in zip(xs, ys, colors, labels):
            ax.scatter(
                xvals,
                yvals,
                s=scatter_size,
                alpha=scatter_alpha,
                color=color,
                edgecolors="none",
                rasterized=True,
                label=f"{label} points",
            )
        if overlay_mode == "scatter_trimmed":
            all_vals = []
            if x_train is not None:
                all_vals.append(np.asarray(x_train)[:, idx])
            if x_test_true is not None:
                all_vals.append(np.asarray(x_test_true)[:, idx])
            if all_vals:
                ylims = _trim_ylim(np.concatenate(all_vals), percentiles=trim_percentiles)
                if ylims is not None:
                    ax.set_ylim(*ylims)

    elif overlay_mode in ("violin", "violin_full", "violin_trimmed"):
        if x_train is not None and t_train is not None:
            train_ages = np.asarray(t_train, dtype=float)
            train_expr = np.asarray(x_train)[:, idx]
            uniq_train_ages = np.unique(train_ages)
            train_data = [train_expr[train_ages == a] for a in uniq_train_ages]
            if len(train_data) > 0:
                parts = ax.violinplot(train_data, positions=uniq_train_ages, widths=violin_width, showmeans=True)
                for pc in parts.get("bodies"):
                    pc.set_facecolor("tab:blue")
                    pc.set_alpha(0.25)
        if x_test_true is not None and t_test is not None:
            test_ages = np.asarray(t_test, dtype=float)
            test_expr = np.asarray(x_test_true)[:, idx]
            uniq_test_ages = np.unique(test_ages)
            test_data = [test_expr[test_ages == a] for a in uniq_test_ages]
            if len(test_data) > 0:
                parts_t = ax.violinplot(test_data, positions=uniq_test_ages, widths=violin_width, showmeans=True)
                for pc in parts_t.get("bodies"):
                    pc.set_facecolor("tab:green")
                    pc.set_alpha(0.25)
        if overlay_mode == "violin_trimmed":
            all_vals = []
            if x_train is not None:
                all_vals.append(np.asarray(x_train)[:, idx])
            if x_test_true is not None:
                all_vals.append(np.asarray(x_test_true)[:, idx])
            if all_vals:
                ylims = _trim_ylim(np.concatenate(all_vals), percentiles=trim_percentiles)
                if ylims is not None:
                    ax.set_ylim(*ylims)


def plot_marker_trajectory_comparison(
    pred_x_mean,
    adata_train,
    marker_genes,
    out_dir,
    x_train=None,
    t_train=None,
    x_test_true=None,
    t_test=None,
    pred_x_std=None,
    t_plot=None,
):
    available = [g for g in marker_genes if g in adata_train.var_names]
    if not available:
        return

    if t_plot is None:
        t_plot = np.arange(pred_x_mean.shape[0], dtype=float)

    for overlay_mode in ("raw", "scatter_full", "scatter_trimmed", "violin_trimmed"):
        fig, ax = plt.subplots(figsize=(12, 6))
        for g in available:
            idx = adata_train.var_names.get_loc(g)
            if overlay_mode == "raw":
                ax.plot(t_plot, pred_x_mean[:, idx], linewidth=2, label=g)
            else:
                _plot_gene_trajectory_panel(
                    ax,
                    g,
                    idx,
                    pred_x_mean,
                    mean_band=pred_x_mean,
                    std_band=pred_x_std,
                    t_plot=t_plot,
                    x_train=x_train,
                    t_train=t_train,
                    x_test_true=x_test_true,
                    t_test=t_test,
                    overlay_mode="scatter_full" if overlay_mode == "scatter_full" else "scatter_trimmed",
                    trim_percentiles=(1.0, 99.0),
                    jitter=0.18,
                    scatter_alpha=0.16,
                    scatter_size=10,
                    violin_width=3.0,
                )
        title_map = {
            "raw": "Known marker trajectory comparison",
            "scatter_full": "Known marker trajectory comparison (with observed points)",
            "scatter_trimmed": "Known marker trajectory comparison (trimmed view with observed points)",
            "violin_trimmed": "Known marker trajectory comparison (trimmed view with observed distribution)",
        }
        ax.set_title(title_map[overlay_mode])
        ax.set_xlabel("Time step" if overlay_mode == "raw" else "Age (Numerical)")
        ax.set_ylabel("Scaled Expression")
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, linestyle="--", alpha=0.4)
        _save_fig(fig, out_dir, f"marker_trajectory_comparison_{overlay_mode}.png")


def plot_cluster_gene_trajectory_variants(
    pred_x_mean,
    adata_train,
    gene_indices,
    out_dir,
    cluster_id,
    x_train=None,
    t_train=None,
    x_test_true=None,
    t_test=None,
    pred_x_std=None,
    t_plot=None,
    trim_percentiles=(1.0, 99.0),
):
    if gene_indices is None or len(gene_indices) == 0:
        return

    if t_plot is None:
        t_plot = np.arange(pred_x_mean.shape[0], dtype=float)

    gene_names_local = [adata_train.var_names[i] for i in gene_indices]

    for overlay_mode in ("raw", "scatter_full", "scatter_trimmed", "violin_trimmed"):
        fig, ax = plt.subplots(figsize=(12, 6))
        for idx, gene_name in zip(gene_indices, gene_names_local):
            if overlay_mode == "raw":
                ax.plot(t_plot, pred_x_mean[:, idx], linewidth=2, label=gene_name)
            elif overlay_mode == "scatter_full":
                _plot_gene_trajectory_panel(
                    ax,
                    gene_name,
                    idx,
                    pred_x_mean,
                    mean_band=pred_x_mean,
                    std_band=pred_x_std,
                    t_plot=t_plot,
                    x_train=x_train,
                    t_train=t_train,
                    x_test_true=x_test_true,
                    t_test=t_test,
                    overlay_mode="scatter_full",
                    trim_percentiles=trim_percentiles,
                    jitter=0.18,
                    scatter_alpha=0.16,
                    scatter_size=10,
                )
            elif overlay_mode == "scatter_trimmed":
                _plot_gene_trajectory_panel(
                    ax,
                    gene_name,
                    idx,
                    pred_x_mean,
                    mean_band=pred_x_mean,
                    std_band=pred_x_std,
                    t_plot=t_plot,
                    x_train=x_train,
                    t_train=t_train,
                    x_test_true=x_test_true,
                    t_test=t_test,
                    overlay_mode="scatter_trimmed",
                    trim_percentiles=trim_percentiles,
                    jitter=0.18,
                    scatter_alpha=0.16,
                    scatter_size=10,
                )
            elif overlay_mode == "violin_trimmed":
                _plot_gene_trajectory_panel(
                    ax,
                    gene_name,
                    idx,
                    pred_x_mean,
                    mean_band=pred_x_mean,
                    std_band=pred_x_std,
                    t_plot=t_plot,
                    x_train=x_train,
                    t_train=t_train,
                    x_test_true=x_test_true,
                    t_test=t_test,
                    overlay_mode="violin_trimmed",
                    trim_percentiles=trim_percentiles,
                    jitter=0.0,
                    scatter_alpha=0.0,
                    scatter_size=0,
                )

        title_map = {
            "raw": f"Cluster {cluster_id} Dynamic Trajectories",
            "scatter_full": f"Cluster {cluster_id} Dynamic Trajectories (overlay scatter full)",
            "scatter_trimmed": f"Cluster {cluster_id} Dynamic Trajectories (overlay scatter trimmed)",
            "violin_trimmed": f"Cluster {cluster_id} Dynamic Trajectories (overlay violin trimmed)",
        }
        ax.set_title(title_map[overlay_mode])
        ax.set_xlabel("Age (Numerical)")
        ax.set_ylabel("Scaled Expression")
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, linestyle="--", alpha=0.4)
        _save_fig(fig, out_dir, f"cluster_{cluster_id}_top_trajectories_{overlay_mode}.png")


def plot_cluster_comparison_heatmap(pred_x_mean, cluster_representative_genes, adata_train, out_dir):
    if not cluster_representative_genes:
        return
    cluster_ids = sorted(cluster_representative_genes.keys())
    if len(cluster_ids) < 2:
        return
    max_len = max(len(cluster_representative_genes[c]) for c in cluster_ids)
    mat = []
    labels = []
    for c in cluster_ids:
        idxs = cluster_representative_genes[c]
        if len(idxs) == 0:
            continue
        traces = pred_x_mean[:, idxs].T
        if traces.shape[0] < max_len:
            pad = np.full((max_len - traces.shape[0], traces.shape[1]), np.nan)
            traces = np.vstack([traces, pad])
        mean_trace = np.nanmean(traces, axis=0)
        mat.append(mean_trace)
        labels.append(f"C{c}")
    if len(mat) < 2:
        return
    X = np.asarray(mat)
    corr = np.corrcoef(X)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap="viridis", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title("Cluster-to-cluster trajectory similarity")
    fig.colorbar(im, ax=ax, shrink=0.8)
    _save_fig(fig, out_dir, "cluster_comparison_heatmap.png")


def plot_cluster_comparison_heatmap(pred_x_mean, cluster_representative_genes, adata_train, out_dir):
    if not cluster_representative_genes:
        return
    cluster_ids = sorted(cluster_representative_genes.keys())
    if len(cluster_ids) < 2:
        return
    max_len = max(len(cluster_representative_genes[c]) for c in cluster_ids)
    mat = []
    labels = []
    for c in cluster_ids:
        idxs = cluster_representative_genes[c]
        if len(idxs) == 0:
            continue
        traces = pred_x_mean[:, idxs].T
        if traces.shape[0] < max_len:
            pad = np.full((max_len - traces.shape[0], traces.shape[1]), np.nan)
            traces = np.vstack([traces, pad])
        mean_trace = np.nanmean(traces, axis=0)
        mat.append(mean_trace)
        labels.append(f"C{c}")
    if len(mat) < 2:
        return
    X = np.asarray(mat)
    corr = np.corrcoef(X)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap="viridis", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title("Cluster-to-cluster trajectory similarity")
    fig.colorbar(im, ax=ax, shrink=0.8)
    _save_fig(fig, out_dir, "cluster_comparison_heatmap.png")


def plot_sde_diagnostics(t_axis, pred_samples, out_dir):
    if pred_samples is None or len(pred_samples) == 0:
        return
    pred_stack = np.stack(pred_samples, axis=0)
    sample_mean = pred_stack.mean(axis=0)
    sample_std = pred_stack.std(axis=0)
    gene_order = np.argsort(sample_std.mean(axis=0))[::-1][:min(6, sample_std.shape[1])]
    fig, axes = plt.subplots(len(gene_order), 1, figsize=(12, 2.3 * len(gene_order)), sharex=True)
    if len(gene_order) == 1:
        axes = [axes]
    for ax, idx in zip(axes, gene_order):
        gene_label = gene_names[idx]
        ax.plot(t_axis, sample_mean[:, idx], color="black", linewidth=2, label=f"{gene_label} mean")
        ax.fill_between(t_axis, sample_mean[:, idx] - sample_std[:, idx], sample_mean[:, idx] + sample_std[:, idx], alpha=0.2)
        ax.set_ylabel(gene_label)
        ax.grid(True, linestyle="--", alpha=0.3)
    axes[-1].set_xlabel("Age (Numerical)")
    axes[0].set_title("SDE uncertainty / drift-diffusion diagnostic")
    _save_fig(fig, out_dir, "sde_uncertainty_diagnostics.png")


def plot_neighbor_trajectories(pred_x_mean, cluster_representative_genes, adata_train, out_dir):
    if not cluster_representative_genes:
        return
    for c_label, idxs in cluster_representative_genes.items():
        if len(idxs) == 0:
            continue
        fig, ax = plt.subplots(figsize=(12, 5))
        for idx in idxs:
            gene_name = adata_train.var_names[idx]
            ax.plot(np.arange(pred_x_mean.shape[0]), pred_x_mean[:, idx], linewidth=2, label=gene_name)
        ax.set_title(f"Cluster {c_label} representative / similar genes trajectories")
        ax.set_xlabel("Time step")
        ax.set_ylabel("Scaled Expression")
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, linestyle='--', alpha=0.4)
        _save_fig(fig, out_dir, f"cluster_{c_label}_representative_trajectories.png")


def plot_marker_trajectory_violin(marker, adata_train, mean_pred_x, std_pred_x, t_plot, out_dir, x_train=None, t_train=None, x_test_true=None, t_test=None):
    if marker not in adata_train.var_names:
        return
    idx = adata_train.var_names.get_loc(marker)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(
        t_plot,
        mean_pred_x[:, idx] - 2 * std_pred_x[:, idx],
        mean_pred_x[:, idx] + 2 * std_pred_x[:, idx],
        color='red',
        alpha=0.2
    )
    ax.plot(t_plot, mean_pred_x[:, idx], color='red', linewidth=2)
    if x_train is not None and t_train is not None:
        train_ages = np.asarray(t_train)
        train_expr = np.asarray(x_train)[:, idx]
        uniq_train_ages = np.unique(train_ages)
        train_data = [train_expr[train_ages == a] for a in uniq_train_ages]
        if len(train_data) > 0:
            parts = ax.violinplot(train_data, positions=uniq_train_ages, widths=3.0, showmeans=True)
            for pc in parts.get('bodies'):
                pc.set_facecolor('blue')
                pc.set_alpha(0.3)
    if t_test is not None and x_test_true is not None:
        t_test_arr = np.asarray(t_test)
        test_mask_plot = (t_test_arr >= 30.0) & (t_test_arr <= 40.0)
        if test_mask_plot.any():
            test_ages = t_test_arr[test_mask_plot]
            test_expr = np.asarray(x_test_true)[test_mask_plot, idx]
            uniq_test_ages = np.unique(test_ages)
            test_data = [test_expr[test_ages == a] for a in uniq_test_ages]
            if len(test_data) > 0:
                parts_t = ax.violinplot(test_data, positions=uniq_test_ages, widths=3.0, showmeans=True)
                for pc in parts_t.get('bodies'):
                    pc.set_facecolor('green')
                    pc.set_alpha(0.3)
    ax.set_title(f'Decoded Trajectory & Cell Distribution: {marker}')
    ax.set_xlabel('Age (Numerical)')
    ax.set_ylabel('Expression Level')
    _save_fig(fig, out_dir, f"trajectory_violin_{marker}.png")


def evaluate_forward_stability(model_sindy, module_traj_std, t_eval, max_steps=100, blowup_threshold=1e3):
    """
    Evaluate whether a fitted SINDy model stays bounded under forward simulation.

    Parameters
    ----------
    model_sindy : pysindy.SINDy
        Fitted SINDy model.
    module_traj_std : array-like, shape [time_steps, n_features]
        Trajectory used for fitting, in the same scale passed to SINDy.
    t_eval : array-like
        Time grid used for the fit / simulation.
    max_steps : int
        Number of integration points to check.
    blowup_threshold : float
        Absolute magnitude threshold above which the simulation is considered unstable.

    Returns
    -------
    dict
        Contains bounded flag, maximum absolute value, and optional failure reason.
    """
    result = {
        "forward_simulation_bounded": False,
        "forward_simulation_max_abs": None,
        "forward_simulation_reason": ""
    }

    try:
        t_eval = np.asarray(t_eval, dtype=float)
        if t_eval.size < 2:
            result["forward_simulation_reason"] = "insufficient_time_grid"
            return result

        t_dense = np.linspace(float(t_eval.min()), float(t_eval.max()), num=int(max_steps))
        x0 = np.asarray(module_traj_std[0], dtype=float)

        pred = model_sindy.simulate(x0, t_dense)
        pred = np.asarray(pred)
        max_abs = float(np.max(np.abs(pred)))
        result["forward_simulation_max_abs"] = max_abs
        result["forward_simulation_bounded"] = bool(np.isfinite(max_abs) and max_abs < blowup_threshold)

        if not np.all(np.isfinite(pred)):
            result["forward_simulation_bounded"] = False
            result["forward_simulation_reason"] = "non_finite_values"
        elif max_abs >= blowup_threshold:
            result["forward_simulation_reason"] = "blowup_threshold_exceeded"
        else:
            result["forward_simulation_reason"] = "stable"
    except Exception as e:
        result["forward_simulation_bounded"] = False
        result["forward_simulation_reason"] = str(e)

    return result


def save_text(out_dir, fname, text):
    try:
        with open(os.path.join(out_dir, fname), 'w') as fh:
            fh.write(text)
    except Exception:
        print(f"Failed to write {fname}", file=sys.stderr)


# ==========================================
# Main experimental pipeline (mostly unchanged)
# ==========================================
def run_pipeline(cfg, out_dir):
    # Setup seeds
    seed = cfg.get('seed', 42)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Data paths from config
    GTEX_ALL_H5AD = cfg['data'].get('gtex_all_h5ad', "./data/gtex.h5ad")
    GTEX_BRAIN_H5AD = cfg['data'].get('gtex_brain_h5ad', "./data/gtex_brain.h5ad")

    # create out_dir
    os.makedirs(out_dir, exist_ok=True)
    # Save the config copy
    try:
        with open(os.path.join(out_dir, 'config.yaml'), 'w') as fh:
            if yaml is not None:
                yaml.safe_dump(cfg, fh)
            else:
                fh.write(json.dumps(cfg, indent=2))
    except Exception:
        pass

    # If git available, snapshot
    snapshot_code_and_git(out_dir, os.path.abspath(__file__))

    # Data load (unchanged)
    def to_tensor(X_mat):
        if scipy.sparse.issparse(X_mat):
            return torch.tensor(X_mat.toarray(), dtype=torch.float32)
        return torch.tensor(X_mat, dtype=torch.float32)

    if not os.path.exists(GTEX_ALL_H5AD):
        raise FileNotFoundError(f"Required H5AD file not found: {GTEX_ALL_H5AD}")
    if not os.path.exists(GTEX_BRAIN_H5AD):
        raise FileNotFoundError(f"Required H5AD file not found: {GTEX_BRAIN_H5AD}")

    adata_all = ad.read_h5ad(GTEX_ALL_H5AD)
    adata_brain = ad.read_h5ad(GTEX_BRAIN_H5AD)

    # 欠損区間のシミュレーション (30-40歳をホールドアウト)
    adata_brain = adata_brain[adata_brain.obs.sort_values('age_numerical').index].copy()
    test_mask = (adata_brain.obs['age_numerical'] >= 30.0) & (adata_brain.obs['age_numerical'] <= 40.0)

    adata_train = adata_brain[~test_mask].copy()
    adata_test = adata_brain[test_mask].copy()

    # 全遺伝子の事前標準化（モード崩壊防止）
    scaler = StandardScaler()
    X_train_raw = adata_train.X.toarray() if scipy.sparse.issparse(adata_train.X) else adata_train.X
    X_train_scaled = scaler.fit_transform(X_train_raw)

    X_test_raw = adata_test.X.toarray() if scipy.sparse.issparse(adata_test.X) else adata_test.X
    X_test_scaled = scaler.transform(X_test_raw)

    X_all_raw = adata_all.X.toarray() if scipy.sparse.issparse(adata_all.X) else adata_all.X
    X_all_scaled = scaler.transform(X_all_raw)

    # PHASE 2: Low-variance gene filtering
    filter_config = cfg.get('gene_filtering', {})
    filter_low_variance = bool(filter_config.get('filter_low_variance', False))
    variance_percentile = int(filter_config.get('variance_percentile', 30))

    if filter_low_variance:
        gene_mask, variances = filter_low_variance_genes(X_train_scaled, variance_percentile=variance_percentile)
        X_train_scaled = X_train_scaled[:, gene_mask]
        X_test_scaled = X_test_scaled[:, gene_mask]
        X_all_scaled = X_all_scaled[:, gene_mask]
        adata_train = adata_train[:, gene_mask]
        adata_test = adata_test[:, gene_mask]
        adata_all = adata_all[:, gene_mask]
        print(f"Retained genes for downstream analysis: {X_train_scaled.shape[1]}")

    t_train = torch.tensor(adata_train.obs['age_numerical'].values, dtype=torch.float32)
    x_train = torch.tensor(X_train_scaled, dtype=torch.float32)
    t_test = torch.tensor(adata_test.obs['age_numerical'].values, dtype=torch.float32)
    x_test_true = torch.tensor(X_test_scaled, dtype=torch.float32)

    x_all_tensor = torch.tensor(X_all_scaled, dtype=torch.float32)
    t_all_tensor = torch.tensor(adata_all.obs['age_numerical'].values, dtype=torch.float32)

    print(f"Train samples: {x_train.shape}, Test samples: {x_test_true.shape}")

    # %% Autoencoder with optional covariance loss
    class RobustCellAutoencoder(nn.Module):
        def __init__(self, input_dim, hidden_dim=64):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_dim + 1, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, hidden_dim)
            )
            self.decoder = nn.Sequential(
                nn.Linear(hidden_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, input_dim)
            )

        def encode(self, x, t):
            return self.encoder(torch.cat([x, t], dim=-1))

        def decode(self, z):
            return self.decoder(z)

    def compute_covariance_loss(x_true, x_recon, weight=0.1):
        """
        Compute covariance loss to preserve gene correlations.
        Encourages reconstruction to preserve inter-gene relationships.
        """
        x_true_flat = x_true.reshape(-1, x_true.shape[-1])
        x_recon_flat = x_recon.reshape(-1, x_recon.shape[-1])

        # Center
        x_true_centered = x_true_flat - x_true_flat.mean(dim=0, keepdim=True)
        x_recon_centered = x_recon_flat - x_recon_flat.mean(dim=0, keepdim=True)

        # Compute covariance matrices
        n = x_true_centered.shape[0]
        cov_true = (x_true_centered.t() @ x_true_centered) / max(n - 1, 1)
        cov_recon = (x_recon_centered.t() @ x_recon_centered) / max(n - 1, 1)

        # MSE of covariance matrices
        cov_loss = F.mse_loss(cov_recon, cov_true)
        return weight * cov_loss

    x_brn = x_train.unsqueeze(zero)
    t_brn = t_train.unsqueeze(zero).unsqueeze(-1)
    x_all_batch = x_all_tensor.unsqueeze(zero)
    t_all_batch = t_all_tensor.unsqueeze(zero).unsqueeze(-1)

    _, _, num_genes = x_brn.shape
    hidden_dim = int(64)

    model_hybrid = RobustCellAutoencoder(input_dim=num_genes, hidden_dim=hidden_dim)

    # Phase 1: All Tissues
    opt_hybrid_pre = optim.Adam(model_hybrid.parameters(), lr=1e-3)
    for epoch in tqdm(range(30), desc="Phase 1 (Pre-training)"):
        opt_hybrid_pre.zero_grad()
        loss = F.smooth_l1_loss(model_hybrid.decode(model_hybrid.encode(x_all_batch, t_all_batch)), x_all_batch)
        loss.backward()
        opt_hybrid_pre.step()

    # Phase 2: Brain Data with optional covariance loss
    use_cov_loss_ae = bool(cfg.get("node", {}).get("use_covariance_loss", False))
    cov_loss_weight_ae = float(cfg.get("node", {}).get("cov_loss_weight", 0.0))

    opt_hybrid_ft = optim.Adam(model_hybrid.parameters(), lr=1e-4)
    for epoch in tqdm(range(30), desc="Phase 2 (Fine-tuning)"):
        opt_hybrid_ft.zero_grad()
        x_recon = model_hybrid.decode(model_hybrid.encode(x_brn, t_brn))
        loss_h = F.smooth_l1_loss(x_recon, x_brn)

        # Add covariance loss if enabled
        if use_cov_loss_ae and cov_loss_weight_ae > 0.0:
            loss_h = loss_h + compute_covariance_loss(x_brn, x_recon, weight=cov_loss_weight_ae)

        loss_h.backward()
        opt_hybrid_ft.step()

    model_hybrid.eval()
    with torch.no_grad():
        z_train_tensor = model_hybrid.encode(x_brn, t_brn).squeeze(zero)

    # %% OT and NODE
    # PHASE 1: High-resolution OT trajectory with adaptive regularization and smoothing
    num_bins = 30  # Increased from 5 to 30 for high-resolution
    age_bins = np.digitize(t_train.numpy(), bins=np.histogram_bin_edges(t_train.numpy(), bins=num_bins))
    unique_bins = np.unique(age_bins)

    # Cell count normalization: use minimum sampling strategy
    Z_binned = []
    t_binned = []
    min_cells_per_bin = np.inf
    for b in unique_bins:
        z_b = z_train_tensor[age_bins == b].numpy()
        if len(z_b) > 0:
            Z_binned.append(z_b)
            t_binned.append(t_train[age_bins == b].mean().item())
            min_cells_per_bin = min(min_cells_per_bin, len(z_b))

    # Normalize cell counts by sampling min_cells_per_bin from each bin
    Z_binned_normalized = []
    for z_b in Z_binned:
        n_cells = len(z_b)
        if n_cells > int(min_cells_per_bin):
            idx_sample = np.random.choice(n_cells, size=int(min_cells_per_bin), replace=False)
            z_b = z_b[idx_sample]
        Z_binned_normalized.append(z_b)
    Z_binned = Z_binned_normalized

    ot_trajectories_z = [Z_binned[zero]]
    current_Z = Z_binned[zero]

    # Adaptive Sinkhorn regularization: gradually decrease regularization
    sinkhorn_eps_start = cfg['ot'].get('sinkhorn_eps', 0.1)
    sinkhorn_eps_end = sinkhorn_eps_start * 0.5  # Decrease to 50% at final bin
    use_unbalanced_ot = bool(cfg.get("ot", {}).get("unbalanced", False))
    ot_reg_m = float(cfg.get("ot", {}).get("reg_m", 1.0))

    num_transitions = len(unique_bins) - 1
    for i in range(num_transitions):
        # Adaptive regularization: linearly interpolate between start and end
        alpha = i / max(num_transitions - 1, 1)
        sinkhorn_eps = sinkhorn_eps_start * (1.0 - alpha) + sinkhorn_eps_end * alpha

        Z1, Z2 = current_Z, Z_binned[i + 1]
        a, b = np.ones(len(Z1)) / len(Z1), np.ones(len(Z2)) / len(Z2)
        M = cdist(Z1, Z2, metric='sqeuclidean')
        if M.max() > 0:
            M /= M.max()

        if use_unbalanced_ot:
            try:
                P = ot.unbalanced.sinkhorn_knopp_unbalanced(a, b, M, sinkhorn_eps, ot_reg_m)
            except Exception:
                P = ot.sinkhorn(a, b, M, sinkhorn_eps)
        else:
            P = ot.sinkhorn(a, b, M, sinkhorn_eps)

        current_Z = (P / a[:, None]) @ Z2
        ot_trajectories_z.append(current_Z)

    ot_trajectories_z = np.array(ot_trajectories_z)

    # Savitzky-Golay smoothing for trajectory stability
    # Apply smoothing per latent dimension to reduce noise and stabilize SINDy
    if len(ot_trajectories_z) > 5:  # Only if we have enough time points
        window_length = min(5, len(ot_trajectories_z) // 2 * 2 + 1)  # Ensure odd window
        ot_trajectories_z_smooth = np.zeros_like(ot_trajectories_z)
        for dim in range(ot_trajectories_z.shape[-1]):
            # For each dimension, apply Savitzky-Golay filter
            for cell_idx in range(ot_trajectories_z.shape[1]):
                traj_1d = ot_trajectories_z[:, cell_idx, dim]
                try:
                    traj_smooth = savgol_filter(traj_1d, window_length=window_length, polyorder=2)
                    ot_trajectories_z_smooth[:, cell_idx, dim] = traj_smooth
                except Exception:
                    # If smoothing fails, keep original
                    ot_trajectories_z_smooth[:, cell_idx, dim] = traj_1d
        ot_trajectories_z = ot_trajectories_z_smooth

    ot_trajectories_z = torch.tensor(ot_trajectories_z, dtype=torch.float32)
    t_tensor = torch.tensor(t_binned, dtype=torch.float32)
    z0_all = ot_trajectories_z[zero]

    # Neural ODE / SDE
    class VectorFieldNet(nn.Module):
        def __init__(self, dim, dropout_p=0.1):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(dim, 64), nn.Tanh(), nn.Dropout(p=dropout_p), nn.Linear(64, dim))

        def forward(self, t, z):
            return self.net(z)

    class DiffusionNet(nn.Module):
        def __init__(self, dim, dropout_p=0.1):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(dim, 64),
                nn.Tanh(),
                nn.Dropout(p=dropout_p),
                nn.Linear(64, dim),
                nn.Softplus()
            )

        def forward(self, t_or_z, z=None):
            if z is None:
                z = t_or_z
            return self.net(z)

    node_model_type = str(cfg.get("node", {}).get("model_type", "node")).lower()
    node_vf = VectorFieldNet(hidden_dim)
    diffusion_net = DiffusionNet(hidden_dim)
    node_params = list(node_vf.parameters())
    if node_model_type == "sde":
        node_params = node_params + list(diffusion_net.parameters())
    opt_node = optim.Adam(node_params, lr=1e-3)
    use_covariance_loss = bool(cfg.get("node", {}).get("use_covariance_loss", False))
    cov_loss_weight = float(cfg.get("node", {}).get("cov_loss_weight", 0.0))
    use_mmd_loss = bool(cfg.get("node", {}).get("use_mmd_loss", False))
    mmd_loss_weight = float(cfg.get("node", {}).get("mmd_loss_weight", 0.0))
    use_swd_loss = bool(cfg.get("node", {}).get("use_swd_loss", False))
    swd_loss_weight = float(cfg.get("node", {}).get("swd_loss_weight", 0.0))
    swd_num_projections = int(cfg.get("node", {}).get("swd_num_projections", 16))
    use_sde_loss = bool(cfg.get("node", {}).get("use_sde_loss", False))
    sde_diffusion_weight = float(cfg.get("node", {}).get("sde_diffusion_weight", 0.0))
    sde_num_samples = int(cfg.get("node", {}).get("sde_num_samples", 8))
    trap_sindy_enabled = bool(cfg.get("sindy", {}).get("trapping_enabled", False))
    trap_sindy_weight = float(cfg.get("sindy", {}).get("trapping_weight", 0.0))
    trap_sindy_margin = float(cfg.get("sindy", {}).get("trapping_margin", 0.0))

    def covariance_loss(pred_z, target_z):
        pred_flat = pred_z.reshape(-1, pred_z.shape[-1])
        target_flat = target_z.reshape(-1, target_z.shape[-1])
        pred_centered = pred_flat - pred_flat.mean(dim=0, keepdim=True)
        target_centered = target_flat - target_flat.mean(dim=0, keepdim=True)
        pred_cov = (pred_centered.t() @ pred_centered) / max(pred_centered.shape[0] - 1, 1)
        target_cov = (target_centered.t() @ target_centered) / max(target_centered.shape[0] - 1, 1)
        return F.mse_loss(pred_cov, target_cov)

    def mmd_loss(x, y, sigma=None):
        x_flat = x.reshape(-1, x.shape[-1])
        y_flat = y.reshape(-1, y.shape[-1])
        if sigma is None:
            with torch.no_grad():
                xy = torch.cat([x_flat, y_flat], dim=0)
                dists = torch.cdist(xy, xy, p=2)
                sigma = torch.median(dists[dists > 0])
                if not torch.isfinite(sigma) or sigma.item() <= 0:
                    sigma = torch.tensor(1.0, device=xy.device, dtype=xy.dtype)
        gamma = 1.0 / (2.0 * sigma ** 2)

        def kernel(a, b):
            return torch.exp(-gamma * torch.cdist(a, b, p=2) ** 2)

        kxx = kernel(x_flat, x_flat).mean()
        kyy = kernel(y_flat, y_flat).mean()
        kxy = kernel(x_flat, y_flat).mean()
        return kxx + kyy - 2.0 * kxy

    def sliced_wasserstein_loss(x, y, num_projections=16):
        x_flat = x.reshape(-1, x.shape[-1])
        y_flat = y.reshape(-1, y.shape[-1])
        if x_flat.shape[1] != y_flat.shape[1]:
            raise ValueError("x and y must have the same feature dimension for sliced Wasserstein loss")
        dim = x_flat.shape[1]
        losses = []
        for _ in range(max(int(num_projections), 1)):
            direction = torch.randn(dim, device=x_flat.device, dtype=x_flat.dtype)
            direction = direction / (torch.norm(direction) + 1e-12)
            x_proj = torch.sort(x_flat @ direction, dim=0).values
            y_proj = torch.sort(y_flat @ direction, dim=0).values
            n = min(x_proj.shape[0], y_proj.shape[0])
            if n <= 1:
                continue
            losses.append(torch.mean(torch.abs(x_proj[:n] - y_proj[:n])))
        if not losses:
            return torch.tensor(0.0, device=x_flat.device, dtype=x_flat.dtype)
        return torch.stack(losses).mean()

    def trapping_sindy_penalty(traj, margin=0.0):
        traj_flat = traj.reshape(-1, traj.shape[-1])
        centered = traj_flat - traj_flat.mean(dim=0, keepdim=True)
        radial = (centered * traj_flat).sum(dim=-1)
        return torch.mean(F.relu(radial + margin) ** 2)

    for _ in tqdm(range(150), desc="NODE Training"):
        opt_node.zero_grad()
        pred_z = odeint(node_vf, z0_all, t_tensor, method='rk4')
        loss = F.smooth_l1_loss(pred_z, ot_trajectories_z)

        if node_model_type == "sde":
            diffusion_strength = diffusion_net(pred_z.reshape(-1, pred_z.shape[-1])).mean()
            loss = loss + sde_diffusion_weight * diffusion_strength

        if use_covariance_loss and cov_loss_weight > 0.0:
            loss = loss + cov_loss_weight * covariance_loss(pred_z, ot_trajectories_z)
        if use_mmd_loss and mmd_loss_weight > 0.0:
            loss = loss + mmd_loss_weight * mmd_loss(pred_z, ot_trajectories_z)
        if use_swd_loss and swd_loss_weight > 0.0:
            loss = loss + swd_loss_weight * sliced_wasserstein_loss(
                pred_z, ot_trajectories_z, num_projections=swd_num_projections
            )
        if trap_sindy_enabled and trap_sindy_weight > 0.0:
            loss = loss + trap_sindy_weight * trapping_sindy_penalty(pred_z, margin=trap_sindy_margin)
        loss.backward()
        opt_node.step()

    # 高解像度での推論 (MC Dropoutによる不確実性推定)
    t_continuous = torch.linspace(t_tensor.min().item(), t_tensor.max().item(), steps=100)
    node_vf.train()
    predictions_z = list()
    with torch.no_grad():
        for _ in range(30):
            z0_sampled = z0_all + z0_all.std(dim=0) * 0.1 * torch.randn_like(z0_all)
            if node_model_type == "sde":
                drift = odeint(node_vf, z0_sampled, t_continuous, method='rk4')
                diffusion = diffusion_net(drift.reshape(-1, drift.shape[-1])).reshape_as(drift)
                noise = torch.randn_like(drift)
                pred_sample = drift + diffusion * noise
                predictions_z.append(pred_sample.unsqueeze(zero))
            else:
                predictions_z.append(odeint(node_vf, z0_sampled, t_continuous, method='rk4').unsqueeze(zero))

    pred_z_tensor = torch.cat(predictions_z, dim=0).mean(dim=0)
    pred_x_samples = []
    with torch.no_grad():
        # Shape: [time_steps, cells, genes] -> 細胞平均をとって [time_steps, genes]
        pred_x_mean = model_hybrid.decode(pred_z_tensor).mean(dim=1).numpy()
        for sample_z in predictions_z:
            pred_x_samples.append(model_hybrid.decode(sample_z.squeeze(0)).mean(dim=1).numpy())

    # 定量評価
    w_dist = wasserstein_distance(pred_x_mean[len(pred_x_mean) // 2].flatten(), x_test_true.numpy().flatten())
    smoothness = np.linalg.norm(np.diff(pred_x_mean, n=2, axis=0))
    sctram_continuity = np.var(pred_x_mean, axis=0).mean()  # 平坦化(モード崩壊)していないかの指標
    # Improved scTRAM diagnostics: time-local continuity and sequential distribution changes
    try:
        pred_time = pred_x_mean
        local_var = []
        sequential_emd = []
        for i in range(len(pred_time) - 1):
            a = pred_time[i].reshape(-1)
            b = pred_time[i + 1].reshape(-1)
            sequential_emd.append(float(wasserstein_distance(a, b)))
            local_var.append(float(np.var(pred_time[i + 1] - pred_time[i])))
        scTRAM_local_continuity = float(1.0 / (1.0 + np.mean(local_var))) if local_var else None
        scTRAM_sequential_emd = float(np.mean(sequential_emd)) if sequential_emd else None
    except Exception:
        scTRAM_local_continuity = None
        scTRAM_sequential_emd = None
    cov_norm_mean = None
    if use_covariance_loss or use_mmd_loss or use_swd_loss or node_model_type == "sde":
        try:
            covs = []
            for z in pred_z_tensor.detach().cpu().numpy():
                covs.append(np.cov(z.T))
            cov_norm_mean = float(np.mean([np.linalg.norm(cov) for cov in covs]))
        except Exception:
            cov_norm_mean = None

    sde_diffusion_mean = None
    sde_diffusion_std = None
    if node_model_type == "sde":
        try:
            diffusion_vals = diffusion_net(pred_z_tensor.reshape(-1, pred_z_tensor.shape[-1]))
            sde_diffusion_mean = float(diffusion_vals.mean().item())
            sde_diffusion_std = float(diffusion_vals.std().item())
        except Exception:
            sde_diffusion_mean = None
            sde_diffusion_std = None

    print(f"\n[評価] EMD: {w_dist:.4f}, Smoothness: {smoothness:.4f}, scTRAM: {sctram_continuity:.4e}")

    plot_dir = ensure_plot_dir(out_dir)

    # === Kinematic clustering & ablation mapping ===
    print("\n=== 力学的特徴 (Kinematics) に基づくデータ駆動型マーカー探索 ===")

    if cfg['outputs'].get('save_plots', True):
        try:
            plot_uncertainty_bands(t_continuous.numpy(), pred_x_mean, pred_x_samples, adata_train.var_names.tolist(), out_dir)
            plot_global_ranked_genes(pred_x_mean, adata_train, out_dir, top_n=30)
            plot_marker_trajectory_comparison(pred_x_mean, adata_train, list(("BDNF", "CAMK2A", "GFAP", "REST")), out_dir)
        except Exception as e:
            print("Failed to save uncertainty plot:", e)

    print("[Ablation] Kinematic feature summary:")
    print("  - pos     : position only")
    print("  - pos_vel : position + velocity")
    print("  - full    : position + velocity + acceleration")
    print("  - outputs : kinematic_umap_pos.png / kinematic_umap_pos_vel.png / kinematic_umap_full.png")

    # [time_steps, genes] -> [genes, time_steps]
    x_traj = pred_x_mean.T

    # 1. 力学的特徴の抽出: 速度(Velocity) と 加速度(Acceleration)
    v_traj = np.gradient(x_traj, axis=1)
    a_traj = np.gradient(v_traj, axis=1)

    # 2. 特徴量ごとのスケーリング (スケールではなく形を重視)
    scaler_k = StandardScaler()
    x_norm = scaler_k.fit_transform(x_traj.T).T
    v_norm = scaler_k.fit_transform(v_traj.T).T
    a_norm = scaler_k.fit_transform(a_traj.T).T

    # 3. 動的特徴マトリックスの結合 [genes, time_steps * 3]
    dynamic_features = np.hstack([x_norm, v_norm, a_norm])

    # 4. KMeans + UMAP による教師なしクラスタリング
    n_clusters = int(8)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(dynamic_features)

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='euclidean', random_state=42)
    umap_embedding = reducer.fit_transform(dynamic_features)

    if cfg['outputs'].get('save_plots', True):
        try:
            target_markers = cfg.get("analysis", {}).get("target_markers", flatten_target_genes())
            cluster_to_target = {}
            plot_umap_gene_trajectories(
                umap_embedding,
                cluster_labels,
                adata_train,
                target_markers,
                cluster_to_target,
                out_dir,
            )
        except Exception as e:
            print("Failed to save UMAP plot:", e)

    print("[Ablation] Evaluation log:")
    print(f"  - n_clusters     : {n_clusters}")
    print(f"  - dynamic shape  : {dynamic_features.shape}")
    print(f"  - UMAP mode      : n_neighbors=15, min_dist=0.1, metric=euclidean")
    print(f"  - baseline plot  : kinematic_umap_clusters.png")

    # --- Ablation study: position / position+velocity / full ---
    if cfg['outputs'].get('save_plots', True):
        try:
            from sklearn.metrics import silhouette_score

            mode_specs = [
                ("pos", x_norm, "Position only", "kinematic_umap_pos.png"),
                ("pos_vel", np.hstack([x_norm, v_norm]), "Position + Velocity", "kinematic_umap_pos_vel.png"),
                ("full", dynamic_features, "Position + Velocity + Acceleration", "kinematic_umap_full.png"),
            ]
            ablation_rows = []

            for mode_name, features, title_suffix, filename in mode_specs:
                reducer_ab = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='euclidean', random_state=42)
                emb = reducer_ab.fit_transform(features)

                n_clusters_ab = int(max(2, min(8, features.shape[0] // 5)))
                kmeans_ab = KMeans(n_clusters=n_clusters_ab, random_state=42)
                labels_ab = kmeans_ab.fit_predict(features)

                sil = np.nan
                if len(np.unique(labels_ab)) > 1 and features.shape[0] > len(np.unique(labels_ab)):
                    try:
                        sil = silhouette_score(features, labels_ab)
                    except Exception as e:
                        print(f"Warning: silhouette failed for {mode_name}: {e}")

                ablation_rows.append({
                    "mode": mode_name,
                    "n_genes": int(features.shape[0]),
                    "n_features": int(features.shape[1]),
                    "n_clusters": int(n_clusters_ab),
                    "silhouette": float(sil) if sil == sil else np.nan,
                    "output_file": filename,
                })

                fig, ax = plt.subplots(figsize=(10, 8))
                sc = ax.scatter(emb[:, 0], emb[:, 1], c=labels_ab, cmap='tab10', s=50, alpha=0.6)

                for idx in [i for i, g in enumerate(adata_train.var_names) if any(g in genes for genes in TARGET_GENE_GROUPS.values())]:
                    g = adata_train.var_names[idx]
                    c_label = labels_ab[idx]
                    ax.scatter(emb[idx, 0], emb[idx, 1],
                               color='red', s=120, edgecolors='black', linewidth=1.5, zorder=5)
                    ax.annotate(f"{g} (C{c_label})",
                                (emb[idx, 0], emb[idx, 1]),
                                xytext=(5, 5), textcoords='offset points',
                                fontsize=9, fontweight='bold',
                                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))

                ax.set_title(f"Kinematic Trajectory Clustering\n{title_suffix}", fontsize=12, fontweight='bold')
                ax.set_xlabel("UMAP 1")
                ax.set_ylabel("UMAP 2")
                plt.colorbar(sc, ax=ax, label="Dynamic Cluster")
                ax.grid(True, alpha=0.3)

                p = os.path.join(out_dir, filename)
                plt.savefig(p, dpi=300, bbox_inches='tight')
                plt.close()
                print(f"Saved kinematic ablation UMAP ({mode_name}): {p} | silhouette={sil}")

            ablation_df = pd.DataFrame(ablation_rows)
            ablation_csv = os.path.join(out_dir, "kinematic_umap_ablation_summary.csv")
            ablation_df.to_csv(ablation_csv, index=False)

            print("[Ablation] Summary:")
            for _, row in ablation_df.iterrows():
                print(
                    f"  - mode={row['mode']:<7} "
                    f"n_features={int(row['n_features']):<4} "
                    f"n_clusters={int(row['n_clusters']):<2} "
                    f"silhouette={row['silhouette']:.4f} "
                    f"file={row['output_file']}"
                )
            print(f"[Ablation] Saved summary CSV: {ablation_csv}")
        except Exception as e:
            print("Failed to save kinematic ablation plots:", e)

    # --- Reference mapping and representative extraction ---
    target_gene_groups = TARGET_GENE_GROUPS
    analysis_cfg = cfg.get("analysis", {})
    target_markers = analysis_cfg.get("target_markers", flatten_target_genes())
    target_marker_set = analysis_cfg.get("target_marker_set", "curated_neuroplasticity_v1")
    found_targets = [g for g in target_markers if g in adata_train.var_names]

    cluster_to_target = {}
    for g in found_targets:
        idx = adata_train.var_names.get_loc(g)
        c_label = cluster_labels[idx]
        cluster_to_target[g] = c_label

    target_clusters = set(cluster_to_target.values())
    cluster_representative_genes = {}

    for c_label in tqdm(sorted(target_clusters), desc="Cluster summaries"):
        # このクラスタに属する全遺伝子のインデックス
        c_indices = np.where(cluster_labels == c_label)[zero]

        # クラスタ重心(Centroid)の計算
        centroid = kmeans.cluster_centers_[c_label]

        # 重心からの距離を計算し、最も動態が典型的なトップ遺伝子を抽出
        distances = np.linalg.norm(dynamic_features[c_indices] - centroid, axis=1)
        sorted_local = np.argsort(distances)
        cluster_top_k = int(cfg.get("outputs", {}).get("cluster_top_k", DEFAULT_CONFIG["outputs"]["cluster_top_k"]))
        top_k_idx = c_indices[sorted_local[:cluster_top_k]]
        top_k_dist = distances[sorted_local[:cluster_top_k]]

        ref_genes = [k for k, v in cluster_to_target.items() if v == c_label]
        print(f"\n[Cluster {c_label}] 代表的遺伝子 (Reference: {', '.join(ref_genes)})")

        cluster_representative_genes[c_label] = top_k_idx

        for rank, idx in enumerate(top_k_idx):
            print(f"  {rank + 1}. {adata_train.var_names[idx]} (Dist to centroid: {top_k_dist[rank]:.4f})")

        if cfg['outputs'].get('save_plots', True):
            try:
                fig, ax = plt.subplots(figsize=(10, 5))
                for idx in top_k_idx:
                    gene_name = adata_train.var_names[idx]
                    ax.plot(t_continuous.numpy(), x_traj[idx], linewidth=2, label=f'{gene_name}')
                ref_label = ', '.join(ref_genes) if ref_genes else '-'
                ax.set_title(f'Cluster {c_label} Dynamic Trajectories (Ref: {ref_label})')
                ax.set_xlabel('Age (Numerical)')
                ax.set_ylabel('Scaled Expression')
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                plt.grid(True, linestyle='--', alpha=0.6)
                _save_fig(fig, out_dir, f"cluster_{c_label}_top_trajectories_raw.png")

                plot_cluster_gene_trajectory_variants(
                    pred_x_mean,
                    adata_train,
                    top_k_idx,
                    out_dir,
                    c_label,
                    x_train=x_train,
                    t_train=t_train,
                    x_test_true=x_test_true,
                    t_test=t_test,
                    pred_x_std=np.std(np.stack(pred_x_samples, axis=0), axis=0) if pred_x_samples is not None and len(pred_x_samples) > 0 else None,
                    t_plot=t_continuous.numpy(),
                    trim_percentiles=(1.0, 99.0),
                )

                plot_ranked_gene_table(c_label, [adata_train.var_names[i] for i in top_k_idx], top_k_dist, adata_train, ref_genes, out_dir)
                plot_cluster_summary_panel(c_label, top_k_idx, top_k_dist, adata_train, pred_x_mean, pred_x_samples, cluster_to_target, out_dir)
            except Exception as e:
                print("Failed to save cluster trajectories:", e)

    # marker summary and additional biological interpretation figures
    if cfg['outputs'].get('save_plots', True):
        try:
            save_marker_plots(
                target_markers,
                adata_train,
                pred_x_mean,
                np.std(np.stack(pred_x_samples, axis=0), axis=0) if pred_x_samples is not None and len(pred_x_samples) > 0 else np.zeros_like(pred_x_mean),
                t_continuous.numpy(),
                cluster_labels,
                out_dir,
                x_train=x_train,
                t_train=t_train,
                x_test_true=x_test_true,
                t_test=t_test,
                top_n=20,
            )
        except Exception as e:
            print("Failed to save marker figure set:", e)

    # marker summary and additional biological interpretation figures
    if cfg['outputs'].get('save_plots', True):
        try:
            save_marker_plots(
                target_markers,
                adata_train,
                pred_x_mean,
                np.std(np.stack(pred_x_samples, axis=0), axis=0) if pred_x_samples is not None and len(pred_x_samples) > 0 else np.zeros_like(pred_x_mean),
                t_continuous.numpy(),
                cluster_labels,
                out_dir,
                x_train=x_train,
                t_train=t_train,
                x_test_true=x_test_true,
                t_test=t_test,
                top_n=20,
            )
        except Exception as e:
            print("Failed to save marker figure set:", e)

    # === Module-specific SINDy ===
    print("\n=== モジュール内 SINDy (Module-specific SINDy) による方程式抽出 ===")

    # build library and optimizer from config
    sindy_cfg = cfg.get('sindy', {})
    degree = sindy_cfg.get('degree', 2)
    poly_library = ps.PolynomialLibrary(degree=degree, include_interaction=True)

    threshold = sindy_cfg.get('threshold', 0.01)
    alpha = sindy_cfg.get('alpha', 0.05)
    optimizer_sindy = ps.STLSQ(threshold=threshold, alpha=alpha)

    sindy_results_text = io.StringIO()
    sindy_metrics = {
        "total_nonzero_terms": 0,
        "max_coeff_abs": 0.0,
        "models": {}
    }

    for c_label, top_indices in tqdm(cluster_representative_genes.items(), desc="SINDy clusters"):
        ref_genes = [k for k, v in cluster_to_target.items() if v == c_label]
        print(f"\n>> Extracting equations for Cluster {c_label} (Ref: {ref_genes})")

        feature_names = [adata_train.var_names[i] for i in top_indices]
        model_sindy = ps.SINDy(optimizer=optimizer_sindy, feature_library=poly_library)

        # 該当モジュールの軌道データ [time_steps, n_genes_in_module]
        module_traj = x_traj[top_indices].T

        # optional feature standardize before fitting
        if sindy_cfg.get('feature_standardize', True):
            scaler_feat = StandardScaler()
            module_traj_std = scaler_feat.fit_transform(module_traj)
        else:
            module_traj_std = module_traj

        try:
            # choose differentiation method if specified
            diff_method_name = sindy_cfg.get('differentiation', 'FiniteDifference')
            if diff_method_name == 'SmoothedFiniteDifference':
                diff_method = ps.SmoothedFiniteDifference()
            elif diff_method_name == 'Spline':
                diff_method = ps.Spline()
            else:
                diff_method = ps.FiniteDifference()
            model_sindy = ps.SINDy(optimizer=optimizer_sindy, feature_library=poly_library,
                                   differentiation_method=diff_method)
            model_sindy.fit(module_traj_std, t=t_continuous.numpy(), feature_names=feature_names)
            r2 = model_sindy.score(module_traj_std, t=t_continuous.numpy())
            print(f"  Fit R^2 Score: {r2:.4f}")

            # capture textual representation
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                model_sindy.print()
            eq_text = buf.getvalue()
            sindy_results_text.write(f"Cluster {c_label} (Ref: {ref_genes})\n")
            sindy_results_text.write(eq_text + "\n\n")

            # compute metrics for this model
            coeffs_list = model_sindy.coefficients()
            nonzero = 0
            max_coeff = 0.0
            for arr in coeffs_list:
                nonzero += int(np.sum(np.abs(arr) > 1e-8))
                if arr.size > 0:
                    max_coeff = max(max_coeff, float(np.max(np.abs(arr))))
            stability = evaluate_forward_stability(
                model_sindy=model_sindy,
                module_traj_std=module_traj_std,
                t_eval=t_continuous.numpy(),
                max_steps=int(cfg.get("training", {}).get("forward_check_steps", 100)),
                blowup_threshold=float(cfg.get("training", {}).get("forward_blowup_threshold", 1e3)),
            )
            sindy_metrics['total_nonzero_terms'] += nonzero
            sindy_metrics['max_coeff_abs'] = max(sindy_metrics['max_coeff_abs'], max_coeff)
            sindy_metrics['models'][str(c_label)] = {
                "r2": float(r2),
                "nonzero": int(nonzero),
                "max_coeff": float(max_coeff),
                **stability
            }

            if cfg['outputs'].get('save_equations', True):
                # append per-cluster equation files
                save_text(out_dir, f"sindy_cluster_{c_label}_equations.txt", eq_text)

        except Exception as e:
            print(f"  SINDy Fit Failed for cluster {c_label}: {e}")
            sindy_results_text.write(f"Cluster {c_label} Fit Failed: {e}\n\n")

    # Save aggregated SINDy text
    save_text(out_dir, "sindy_equations.txt", sindy_results_text.getvalue())

    # === Biology-oriented figures ===
    if cfg['outputs'].get('save_plots', True):
        try:
            plot_similarity_heatmap(pred_x_mean, cluster_representative_genes, adata_train, out_dir)
        except Exception as e:
            print("Failed to save similarity heatmap:", e)
        try:
            plot_marker_summary(cluster_to_target, cluster_representative_genes, adata_train, pred_x_mean, out_dir)
        except Exception as e:
            print("Failed to save marker summary:", e)
        try:
            plot_uncertainty_bands(
                t_continuous.numpy(),
                pred_x_mean,
                pred_x_samples,
                adata_train.var_names.tolist(),
                out_dir,
                top_n=20,
            )
            plot_marker_trajectory_comparison(
                pred_x_mean,
                adata_train,
                list(("BDNF", "CAMK2A", "GFAP", "REST")),
                out_dir,
                x_train=x_train,
                t_train=t_train,
                x_test_true=x_test_true,
                t_test=t_test,
                pred_x_std=np.std(np.stack(pred_x_samples, axis=0), axis=0) if pred_x_samples is not None and len(pred_x_samples) > 0 else None,
                t_plot=t_continuous.numpy(),
            )
        except Exception as e:
            print("Failed to save uncertainty plot:", e)
        try:
            plot_neighbor_trajectories(pred_x_mean, cluster_representative_genes, adata_train, out_dir)
        except Exception as e:
            print("Failed to save representative trajectories:", e)
        try:
            if node_model_type == "sde":
                plot_sde_diagnostics(t_continuous.numpy(), pred_x_samples, adata_train.var_names.tolist(), out_dir, top_n=20)
        except Exception as e:
            print("Failed to save SDE diagnostics:", e)

    target_gene_rank_lines = []
    gene_rank_scores = np.var(pred_x_mean, axis=0)
    gene_rank_order = np.argsort(gene_rank_scores)[::-1]
    gene_ranked_names = [adata_train.var_names[i] for i in gene_rank_order]
    target_gene_ordered = iter_target_genes_within_data(adata_train.var_names)

    current_group = None
    for group_name, gene, _group_rank in target_gene_ordered:
        if group_name != current_group:
            current_group = group_name
            target_gene_rank_lines.append(f"{group_name}:")
        target_gene_rank_lines.append(f"  - {gene}: #{gene_ranked_names.index(gene) + 1}")

    summary_rank_path = os.path.join(out_dir, "top20_gene_ranks.txt")
    with open(summary_rank_path, "w", encoding="utf-8") as fh:
        fh.write("Top 20 genes by trajectory variance\n")
        for i, gene in enumerate(gene_ranked_names[:20], start=1):
            fh.write(f"{i:02d}. {gene}  score={gene_rank_scores[gene_rank_order[i - 1]]:.6f}\n")
        fh.write("\nTarget gene ranks\n")
        for line in target_gene_rank_lines:
            fh.write(line + "\n")

    summary_path = os.path.join(out_dir, "summary.txt")
    with open(summary_path, "a", encoding="utf-8") as fh:
        for line in summary_header_lines():
            fh.write(line + "\n")
        fh.write("Evaluation summary\n")
        fh.write(f"  EMD: {w_dist:.4f}\n")
        fh.write(f"  Smoothness: {smoothness:.4f}\n")
        fh.write(f"  scTRAM: {sctram_continuity:.4e}\n")
        if scTRAM_local_continuity is not None:
            fh.write(f"  scTRAM local continuity: {scTRAM_local_continuity:.4f}\n")
        if scTRAM_sequential_emd is not None:
            fh.write(f"  scTRAM sequential EMD: {scTRAM_sequential_emd:.4f}\n")
        if cov_norm_mean is not None:
            fh.write(f"  Covariance norm mean: {cov_norm_mean:.4f}\n")
        if sde_diffusion_mean is not None:
            fh.write(f"  SDE diffusion mean: {sde_diffusion_mean:.4f}\n")
        if sde_diffusion_std is not None:
            fh.write(f"  SDE diffusion std: {sde_diffusion_std:.4f}\n")
        fh.write("Target gene ranks\n")
        for line in target_gene_rank_lines:
            fh.write(line + "\n")
        fh.write("\nTop 20 genes by trajectory variance\n")
        for i, gene in enumerate(gene_ranked_names[:20], start=1):
            fh.write(f"{i:02d}. {gene}  score={gene_rank_scores[gene_rank_order[i - 1]]:.6f}\n")

    log(f"Saved top-20 gene ranks to: {summary_rank_path}")
    for line in target_gene_rank_lines:
        log(line)

    # === Compact evaluation summary ===
    summary_eval_path = os.path.join(out_dir, "evaluation_summary.txt")
    with open(summary_eval_path, "w", encoding="utf-8") as fh:
        fh.write("Evaluation summary\n")
        fh.write(f"EMD: {w_dist:.4f}\n")
        fh.write(f"Smoothness: {smoothness:.4f}\n")
        fh.write(f"scTRAM: {sctram_continuity:.4e}\n")
        if scTRAM_local_continuity is not None:
            fh.write(f"scTRAM local continuity: {scTRAM_local_continuity:.4f}\n")
        if scTRAM_sequential_emd is not None:
            fh.write(f"scTRAM sequential EMD: {scTRAM_sequential_emd:.4f}\n")
        if cov_norm_mean is not None:
            fh.write(f"Covariance norm mean: {cov_norm_mean:.4f}\n")
        if sde_diffusion_mean is not None:
            fh.write(f"SDE diffusion mean: {sde_diffusion_mean:.4f}\n")
        if sde_diffusion_std is not None:
            fh.write(f"SDE diffusion std: {sde_diffusion_std:.4f}\n")

    # === Pack up metrics ===
    metrics = {
        "EMD": float(w_dist),
        "smoothness": float(smoothness),
        "scTRAM": float(sctram_continuity),
        "sindy_total_nonzero_terms": int(sindy_metrics.get('total_nonzero_terms', 0)),
        "sindy_max_coeff_abs": float(sindy_metrics.get('max_coeff_abs', 0.0)),
        "evaluation_summary": {
            "EMD": float(w_dist),
            "Smoothness": float(smoothness),
            "scTRAM": float(sctram_continuity),
            "scTRAM_local_continuity": float(scTRAM_local_continuity) if scTRAM_local_continuity is not None else None,
            "scTRAM_sequential_emd": float(scTRAM_sequential_emd) if scTRAM_sequential_emd is not None else None,
            "covariance_norm_mean": float(cov_norm_mean) if cov_norm_mean is not None else None,
            "sde_diffusion_mean": float(sde_diffusion_mean) if sde_diffusion_mean is not None else None,
            "sde_diffusion_std": float(sde_diffusion_std) if sde_diffusion_std is not None else None,
        },
    }
    # Merge per-model metrics
    for k, v in sindy_metrics['models'].items():
        metrics[f"sindy_cluster_{k}_r2"] = v['r2']
        metrics[f"sindy_cluster_{k}_nonzero"] = int(v['nonzero'])
        metrics[f"sindy_cluster_{k}_max_coeff"] = float(v['max_coeff'])
        metrics[f"sindy_cluster_{k}_forward_simulation_bounded"] = bool(v.get("forward_simulation_bounded", False))
        metrics[f"sindy_cluster_{k}_forward_simulation_max_abs"] = (
            float(v["forward_simulation_max_abs"])
            if v.get("forward_simulation_max_abs") is not None
            else None
        )
        metrics[f"sindy_cluster_{k}_forward_simulation_reason"] = v.get("forward_simulation_reason", "")
    metrics["sindy_trapping_enabled"] = bool(trap_sindy_enabled)
    metrics["sindy_trapping_weight"] = float(trap_sindy_weight)
    metrics["sindy_trapping_margin"] = float(trap_sindy_margin)
    if cov_norm_mean is not None:
        metrics["node_covariance_norm_mean"] = cov_norm_mean
    if scTRAM_local_continuity is not None:
        metrics["sctram_local_continuity"] = scTRAM_local_continuity
    if scTRAM_sequential_emd is not None:
        metrics["sctram_sequential_emd"] = scTRAM_sequential_emd
    if sde_diffusion_mean is not None:
        metrics["sde_diffusion_mean"] = sde_diffusion_mean
    if sde_diffusion_std is not None:
        metrics["sde_diffusion_std"] = sde_diffusion_std
    metrics["node_model_type"] = node_model_type

    # optional node/ot diagnostics placeholders
    # compute simple covariance mismatch diagnostic (if enabled)
    if cfg['node'].get('use_covariance_loss', False):
        try:
            # compute covariance matrix of latent populations at each binned time and compare means
            covs = []
            for z in ot_trajectories_z.numpy():
                covs.append(np.cov(z.T))
            covs = np.array(covs)
            cov_mean = np.mean([np.linalg.norm(cov) for cov in covs])
            metrics['node_covariance_norm_mean'] = float(cov_mean)
        except Exception:
            pass

    # write metrics.json
    write_metrics(out_dir, metrics)

    print(f"\nAll outputs saved to: {out_dir}")
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train timeseries uncertainty pipeline with experiment runner hooks.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file (optional).")
    parser.add_argument("--out_dir", type=str, default=None, help="Directory to write outputs. If omitted, creates ./experiments/runs/{name}_{timestamp}")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)
    # determine out_dir
    if args.out_dir is not None:
        out_dir = args.out_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{cfg.get('name','exp')}_{timestamp}_{os.getpid()}"
        out_dir = os.path.join("experiments", "runs", run_id)
    # ensure parent exists
    os.makedirs(out_dir, exist_ok=True)
    if args.out_dir is None:
        with open(os.path.join(out_dir, "run_id.txt"), "w", encoding="utf-8") as fh:
            fh.write(run_id + "\n")
    # run
    try:
        metrics = run_pipeline(cfg, out_dir)
    except Exception as e:
        # try to write error log
        try:
            with open(os.path.join(out_dir, "error.log"), "w") as fh:
                fh.write(str(e))
        except Exception:
            pass
        print("Pipeline failed:", e)
        raise
