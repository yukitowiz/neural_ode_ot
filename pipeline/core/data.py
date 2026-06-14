from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import scanpy as sc

import pandas as pd
import anndata as ad
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from pipeline.config import DataConfig


def filter_low_variance_genes(x: torch.Tensor, percentile: float = 30.0):
    """Excludes genes with low variance based on percentile."""
    x_np = x.numpy() if isinstance(x, torch.Tensor) else x
    variances = np.var(x_np, axis=0)
    threshold = np.percentile(variances, percentile)
    mask = variances >= threshold
    return mask, variances

def filter_protein_coding_genes(adata, hgnc_protein_coding_file="protein-coding_gene.txt"):
    """
    HGNCのリストを用いて、adataをタンパク質コード遺伝子のみに絞り込む。
    ※ 事前に https://www.genenames.org/download/statistics-and-files/ から
       "protein-coding gene" のtxtファイルをダウンロードしておく想定です。
    """
    print(f"Original shape: {adata.shape}")

    try:
        # HGNCのリストを読み込む (symbol列に遺伝子名が入っている想定)
        hgnc_df = pd.read_csv(hgnc_protein_coding_file, sep='\t', dtype=str)
        protein_coding_genes = set(hgnc_df['symbol'].dropna())

        # adata.var_names と一致するものだけを残す
        valid_genes = [g for g in adata.var_names if g in protein_coding_genes]
        adata_filtered = adata[:, valid_genes].copy()

        print(f"Filtered to protein-coding genes. New shape: {adata_filtered.shape}")
        return adata_filtered
    except Exception as e:
        print(f"Warning: Failed to filter protein coding genes. Proceeding without filtering. Error: {e}")
        return adata

def remove_low_variance(adata: AnnData, threshold: float = 1e-6) -> AnnData:
    # BrainSpan と GTEx それぞれのデータ行列を取得
    X_bs = adata[adata.obs['batch'] == 'BrainSpan'].X
    X_gtex = adata[adata.obs['batch'] == 'GTEx'].X

    # スパース行列(csr_matrix)の場合は通常の配列(dense)に変換
    X_bs = X_bs.toarray() if hasattr(X_bs, 'toarray') else X_bs
    X_gtex = X_gtex.toarray() if hasattr(X_gtex, 'toarray') else X_gtex

    # 各バッチごとに分散を計算
    var_bs = np.var(X_bs, axis=0)
    var_gtex = np.var(X_gtex, axis=0)

    # 両方のバッチで分散が 0 より大きい遺伝子だけを残す
    valid_genes = (var_bs > threshold) & (var_gtex > threshold)
    adata = adata[:, valid_genes].copy()
    print(f"Removed {np.sum(~valid_genes)} genes with zero variance in a specific batch.")
    return adata

def load_data(cfg: DataConfig):
    if cfg.use_integrated_data:
        brain_path = Path(cfg.brain_integrated_h5ad)
    else:
        brain_path = Path(cfg.gtex_brain_h5ad)
    all_path = Path(cfg.gtex_all_h5ad)

    if not all_path.exists() or not brain_path.exists():
        raise FileNotFoundError(
            f"Required H5AD files not found: {all_path}, {brain_path}"
        )

    adata_all = ad.read_h5ad(str(all_path))
    adata_brain = ad.read_h5ad(str(brain_path))
    # adata_all = remove_low_variance(adata_all)
    # adata_brain = remove_low_variance(adata_brain)
    if cfg.use_integrated_data:
        print("Performing batch correction (ComBat)...")
        sc.pp.combat(adata_brain, key='batch')
    sc.pp.scale(adata_all, max_value=cfg.scale_max_value)
    sc.pp.scale(adata_brain, max_value=cfg.scale_max_value)
    adata_brain = adata_brain[adata_brain.obs.sort_values("age_numerical").index].copy()

    test_mask = (adata_brain.obs["age_numerical"] >= cfg.test_age_min) & (
        adata_brain.obs["age_numerical"] <= cfg.test_age_max
    )
    if cfg.are_all_data_used_for_train:
        adata_train = adata_brain.copy()
    else:
        adata_train = adata_brain[~test_mask].copy()
    adata_test = adata_brain[test_mask].copy()

    # Scaling and Filtering
    x_tr_raw = (
        adata_train.X.toarray() if hasattr(adata_train.X, "toarray") else adata_train.X
    )

    # If requested, filter low-variance genes BEFORE fitting the scaler so transform shapes match
    if cfg.filtering.filter_low_variance:
        mask, _ = filter_low_variance_genes(x_tr_raw, cfg.filtering.variance_percentile)
        adata_train = adata_train[:, mask].copy()
        adata_test = adata_test[:, mask].copy()
        x_tr_raw = x_tr_raw[:, mask]
    if cfg.filtering.filter_protein_coding_genes_file_path:
        adata_train = filter_protein_coding_genes(adata_train, cfg.filtering.filter_protein_coding_genes_file_path)
        if adata_test:
            adata_test = filter_protein_coding_genes(adata_test, cfg.filtering.filter_protein_coding_genes_file_path)
        x_tr_raw = (
            adata_train.X.toarray() if hasattr(adata_train.X, "toarray") else adata_train.X
        )

    scaler = StandardScaler()
    x_tr_sc = scaler.fit_transform(x_tr_raw)

    x_te_raw = (
        adata_test.X.toarray() if hasattr(adata_test.X, "toarray") else adata_test.X
    )
    x_te_sc = scaler.transform(x_te_raw)

    t_train = torch.tensor(adata_train.obs["age_numerical"].values, dtype=torch.float32)
    t_test = torch.tensor(adata_test.obs["age_numerical"].values, dtype=torch.float32)
    x_train = torch.tensor(x_tr_sc, dtype=torch.float32)
    x_test = torch.tensor(x_te_sc, dtype=torch.float32)

    return adata_train, adata_test, x_train, t_train, x_test, t_test
