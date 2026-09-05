from __future__ import annotations

import os
import logging
from dataclasses import dataclass
from pathlib import Path

import scanpy as sc
import pandas as pd
import anndata as ad
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

from pipeline.config import DataConfig

logger = logging.getLogger(__name__)

# ==============================================================================
# Helper functions for data creation
# ==============================================================================

def load_brainspan(data_dir):
    print("Loading BrainSpan data...")
    rows = pd.read_csv(os.path.join(data_dir, "rows_metadata.csv"))
    cols = pd.read_csv(os.path.join(data_dir, "columns_metadata.csv"))
    expr_path = os.path.join(data_dir, "expression_matrix.csv")
    expr = pd.read_csv(expr_path, header=None, index_col=0)
    
    rows = rows.set_index("row_num")
    gene_names = rows.loc[expr.index, "gene_symbol"]
    expr.index = gene_names
    cols = cols.set_index("column_num")
    expr.columns = cols.index 
    expr = expr.T
    
    obs = cols.loc[expr.index]
    obs["dataset"] = "BrainSpan"
    
    def parse_age(age_str):
        try:
            if "pcw" in age_str: return -0.5 
            if "mos" in age_str: return float(age_str.replace(" mos", "")) / 12
            if "yrs" in age_str: return float(age_str.replace(" yrs", ""))
        except: pass
        return 0.0

    obs["age_numerical"] = obs["age"].apply(parse_age)
    obs.index = obs["donor_id"].astype(str) + "_" + obs["structure_acronym"] + "_" + obs["age"] + "_" + obs.index.astype(str)
    
    adata = sc.AnnData(X=expr.values, obs=obs, var=pd.DataFrame(index=expr.columns))
    adata.var_names_make_unique(join='-')
    adata.var_names_make_unique(join='-')
    return adata

def load_gtex(gtex_expr_path, sample_meta_path, subject_meta_path):
    print("Loading GTEx data...")
    df = pd.read_csv(gtex_expr_path, sep="\t", skiprows=2, index_col=1)
    df = df.drop(columns=["Name"])
    expr = df.T
    
    print("Loading metadata...")
    sample_meta = pd.read_csv(sample_meta_path, sep="\t", index_col="SAMPID")
    subject_meta = pd.read_csv(subject_meta_path, sep="\t", index_col="SUBJID")

    sample_ids = expr.index
    obs = pd.DataFrame(index=sample_ids)
    obs["subject_id"] = ["-".join(x.split("-")[:2]) for x in sample_ids]
    obs["dataset"] = "GTEx"
    
    obs["tissue"] = obs.index.map(sample_meta["SMTS"])
    obs["tissue_detail"] = obs.index.map(sample_meta["SMTSD"])
    obs["age_range"] = obs["subject_id"].map(subject_meta["AGE"])
    obs["sex"] = obs["subject_id"].map(subject_meta["SEX"]).map({1: 'Male', 2: 'Female'})

    def parse_age(age_str):
        try:
            start, end = map(int, str(age_str).split('-'))
            return (start + end) / 2.0
        except: return np.nan
    obs["age_numerical"] = obs["age_range"].apply(parse_age)

    adata = sc.AnnData(X=expr.values, obs=obs, var=pd.DataFrame(index=expr.columns))
    adata.var_names_make_unique(join='-')
    adata.var_names_make_unique(join='-')
    print(f"Loaded AnnData with {adata.n_obs} samples and {adata.n_vars} genes.")
    return adata

def filter_adata_by_tissue(adata, target_tissues, use_detail=False, copy=True):
    obs_col = "tissue_detail" if use_detail else "tissue"
    if obs_col not in adata.obs.columns:
        raise KeyError(f"adata.obs に '{obs_col}' 列が見つかりません。")
    if isinstance(target_tissues, str):
        target_tissues = [target_tissues]
    adata_sub = adata[adata.obs[obs_col].isin(target_tissues)]
    if adata_sub.n_obs == 0:
        return None
    if copy:
        adata_sub = adata_sub.copy()
    print(f"Filtered: {adata_sub.n_obs} samples remain ({', '.join(target_tissues)}).")
    return adata_sub

def compute_embeddings_and_save(adata, filename):
    print(f"Computing embeddings for {filename}...")
    tmp = adata.copy()
    sc.pp.log1p(tmp)
    try:
        sc.pp.highly_variable_genes(tmp, n_top_genes=2000)
        tmp = tmp[:, tmp.var.highly_variable]
    except Exception as e:
        print(f"Skipping HVG selection for {filename}: {e}")
    
    sc.tl.pca(tmp, svd_solver='arpack')
    sc.pp.neighbors(tmp, n_neighbors=10, n_pcs=40)
    sc.tl.umap(tmp)
    
    adata.obsm['X_pca'] = tmp.obsm['X_pca']
    adata.obsm['X_umap'] = tmp.obsm['X_umap']
    
    adata.write(filename)
    print(f"Saved {filename} with UMAP layout.")


def _prepare_and_integrate_data(cfg: DataConfig):
    """
    データが存在しない場合に、Rawデータからh5adを生成し、
    統一名称（tissue_detail, structure_acronym）を組み込んだ統合ファイルを作成する。
    """
    if not os.path.exists(cfg.raw_gtex_expr_file):
        raise FileNotFoundError(f"Raw data not found at {cfg.raw_gtex_expr_file}. Please check data paths.")

    Path(cfg.data_root).mkdir(parents=True, exist_ok=True)

    adata_bs = load_brainspan(cfg.raw_brainspan_dir)
    adata_gtex = load_gtex(cfg.raw_gtex_expr_file, cfg.raw_gtex_sample_meta_file, cfg.raw_gtex_subject_meta_file)

    compute_embeddings_and_save(adata_bs, os.path.join(cfg.data_root, "brainspan.h5ad"))
    compute_embeddings_and_save(adata_gtex, cfg.gtex_all_h5ad)

    adata_gtex_brain = filter_adata_by_tissue(adata_gtex, target_tissues="Brain", use_detail=False)
    compute_embeddings_and_save(adata_gtex_brain, cfg.gtex_brain_h5ad)

    # 共通遺伝子の抽出
    common_genes = np.intersect1d(adata_bs.var_names, adata_gtex_brain.var_names)
    print(f"Found {len(common_genes)} common genes.")
    adata_bs = adata_bs[:, common_genes]
    adata_gtex_brain = adata_gtex_brain[:, common_genes]

    # データの結合
    adata = ad.concat(
        [adata_bs, adata_gtex_brain], 
        label="batch", 
        keys=["BrainSpan", "GTEx"],
        join="outer",
        merge="unique"
    )

    # --- 統合データに対する統一名称（tissue_detail, structure_acronym）の設定 ---
    if 'tissue_detail' in adata.obs.columns and 'structure_name' in adata.obs.columns:
        bs_mask = adata.obs['dataset'] == 'BrainSpan'
        if pd.api.types.is_categorical_dtype(adata.obs['tissue_detail']):
            adata.obs['tissue_detail'] = adata.obs['tissue_detail'].astype(str)
            adata.obs['tissue_detail'] = adata.obs['tissue_detail'].replace('nan', np.nan)
        adata.obs.loc[bs_mask, 'tissue_detail'] = adata.obs.loc[bs_mask, 'structure_name'].astype(str)

    gtex_to_acronym = {
        'Brain - Frontal Cortex (BA9)': 'DFC',
        'Brain - Anterior cingulate cortex (BA24)': 'MFC',
        'Brain - Cerebellum': 'CB',
        'Brain - Cerebellar Hemisphere': 'CBC',
        'Brain - Hippocampus': 'HIP',
        'Brain - Amygdala': 'AMY',
        'Brain - Putamen (basal ganglia)': 'STR',
        'Brain - Caudate (basal ganglia)': 'STR',
        'Brain - Nucleus accumbens (basal ganglia)': 'STR',
        'Brain - Cortex': 'Ocx'
    }
    if 'structure_acronym' in adata.obs.columns:
        adata.obs['structure_acronym'] = adata.obs['structure_acronym'].astype(str)
        adata.obs.loc[adata.obs['structure_acronym'] == 'nan', 'structure_acronym'] = None

        gtex_mask = adata.obs['dataset'] == 'GTEx'
        mapped_acronyms = adata.obs.loc[gtex_mask, 'tissue_detail'].map(gtex_to_acronym)
        valid_map = mapped_acronyms.notna()
        adata.obs.loc[gtex_mask & valid_map, 'structure_acronym'] = mapped_acronyms[valid_map]

    # 対数変換など
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5, batch_key="batch")
    
    print("Done integrating data!")
    sc.tl.pca(adata, svd_solver='arpack')
    sc.pp.neighbors(adata, n_neighbors=10, n_pcs=40)
    sc.tl.umap(adata)
    
    sc.pl.umap(adata, color=["dataset", "age_numerical"], save="_integration_check.png")
    
    adata.write(cfg.brain_integrated_h5ad)
    print(f"Done! Saved to '{cfg.brain_integrated_h5ad}' with UMAP layout and unified regions.")


# ==============================================================================
# Filtering & Loading (Pipeline Core)
# ==============================================================================

def filter_low_variance_genes(x: torch.Tensor | np.ndarray, percentile: float = 30.0):
    x_np = x.numpy() if isinstance(x, torch.Tensor) else x
    variances = np.var(x_np, axis=0)
    threshold = np.percentile(variances, percentile)
    mask = variances >= threshold
    return mask, variances

def filter_protein_coding_genes(adata, hgnc_protein_coding_file="data/protein-coding_gene.txt"):
    try:
        hgnc_df = pd.read_csv(hgnc_protein_coding_file, sep='\t', dtype=str)
        protein_coding_genes = set(hgnc_df['symbol'].dropna())
        valid_genes = [g for g in adata.var_names if g in protein_coding_genes]
        adata_filtered = adata[:, valid_genes].copy()
        print(f"Filtered to protein-coding genes. New shape: {adata_filtered.shape}")
        return adata_filtered
    except Exception as e:
        print(f"Warning: Failed to filter protein coding genes. Proceeding without filtering. Error: {e}")
        return adata

def load_data(cfg: DataConfig):
    if cfg.use_integrated_data:
        brain_path = Path(cfg.brain_integrated_h5ad)
    else:
        brain_path = Path(cfg.gtex_brain_h5ad)
    all_path = Path(cfg.gtex_all_h5ad)

    filtered_brain_path = Path(str(brain_path).replace('.h5ad', '_filtered.h5ad'))

    # データが存在しない場合は新規作成
    if not all_path.exists() or not brain_path.exists():
        print("Required H5AD files not found. Starting data creation...")
        _prepare_and_integrate_data(cfg)

    # すでにフィルタリング済み（ComBat+低分散除外等）のファイルが存在する場合はそれを読み込む
    if filtered_brain_path.exists():
        print(f"Loading previously filtered dataset from {filtered_brain_path}")
        adata_brain = ad.read_h5ad(str(filtered_brain_path))
    else:
        print(f"Loading base dataset from {brain_path} and applying filters...")
        adata_brain = ad.read_h5ad(str(brain_path))
        
        # 1. ComBat (バッチ補正)
        if cfg.use_integrated_data:
            print("Performing batch correction (ComBat)...")
            adata_brain_before_combat = adata_brain.copy()
            sc.pp.combat(adata_brain, key='batch')
            
            # --- EVALUATE COMBAT EFFECT ON EXACT WORKFLOW DATA ---
            try:
                print("Evaluating ComBat effect on final workflow data...")
                if cfg.are_all_data_used_for_train:
                    adata_train_bef = adata_brain_before_combat.copy()
                else:
                    test_mask_tmp = (adata_brain.obs["age_numerical"] >= cfg.test_age_min) & (adata_brain.obs["age_numerical"] <= cfg.test_age_max)
                    adata_train_bef = adata_brain_before_combat[~test_mask_tmp].copy()
                
                adata_train_bef = adata_train_bef[:, adata_brain.var_names].copy()
                x_tr_sc_bef = adata_train_bef.X.toarray() if hasattr(adata_train_bef.X, "toarray") else adata_train_bef.X

                tmp_bef = ad.AnnData(X=x_tr_sc_bef, obs=adata_brain.obs.copy())
                sc.tl.pca(tmp_bef, svd_solver='arpack', n_comps=20)
                sc.pp.neighbors(tmp_bef, n_neighbors=10, n_pcs=20)
                sc.tl.umap(tmp_bef)

                x_tr_sc_aft = adata_brain.X.toarray() if hasattr(adata_brain.X, "toarray") else adata_brain.X
                tmp_aft = ad.AnnData(X=x_tr_sc_aft, obs=adata_brain.obs.copy())
                sc.tl.pca(tmp_aft, svd_solver='arpack', n_comps=20)
                sc.pp.neighbors(tmp_aft, n_neighbors=10, n_pcs=20)
                sc.tl.umap(tmp_aft)

                def _calc_sil(t_adata, col):
                    m = t_adata.obs[col].notna() & (t_adata.obs[col] != "nan") & (t_adata.obs[col] != "None")
                    s = t_adata[m]
                    if s.obs[col].nunique() < 2: return np.nan
                    return silhouette_score(s.obsm['X_pca'], s.obs[col])

                sil_batch_bef = _calc_sil(tmp_bef, 'batch')
                sil_region_bef = _calc_sil(tmp_bef, cfg.region_column)
                sil_batch_aft = _calc_sil(tmp_aft, 'batch')
                sil_region_aft = _calc_sil(tmp_aft, cfg.region_column)

                logger.info(f"[ComBat Eval] Before - Batch Silhouette: {sil_batch_bef:.4f}, Region Silhouette: {sil_region_bef:.4f}")
                logger.info(f"[ComBat Eval] After  - Batch Silhouette: {sil_batch_aft:.4f}, Region Silhouette: {sil_region_aft:.4f}")

                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                sc.pl.umap(tmp_bef, color='batch', ax=axes[0], show=False, title=f'Before ComBat (Batch Sil: {sil_batch_bef:.3f})')
                sc.pl.umap(tmp_aft, color='batch', ax=axes[1], show=False, title=f'After ComBat (Batch Sil: {sil_batch_aft:.3f})')
                out_path = os.path.join(cfg.data_root, "combat_evaluation_plot_exact.png")
                plt.tight_layout()
                plt.savefig(out_path, dpi=300)
                plt.close(fig)
                logger.info(f"Saved EXACT ComBat evaluation plot to {out_path}")
            except Exception as e:
                print(f"Failed exact post-combat eval: {e}")
        
        # 2. Z-score スケーリング (外れ値クリップ込み)
        sc.pp.scale(adata_brain, max_value=cfg.scale_max_value)
        
        # [NEW] Subset by target_region if specified
        if getattr(cfg, "target_region", None) is not None:
            region_col = getattr(cfg, "region_column", "structure_acronym")
            print(f"Subsetting data for region: {cfg.target_region}")
            mask = adata_brain.obs[region_col] == cfg.target_region
            adata_brain = adata_brain[mask].copy()
            if len(adata_brain) == 0:
                print(f"Warning: No data found for region {cfg.target_region}")

        # 3. タンパク質コード遺伝子フィルタリング
        if cfg.filtering.filter_protein_coding_genes_file_path:
            adata_brain = filter_protein_coding_genes(adata_brain, cfg.filtering.filter_protein_coding_genes_file_path)
            
        # 4. 低分散遺伝子の除外（データ全体で実行）
        if cfg.filtering.filter_low_variance:
            x_np = adata_brain.X.toarray() if hasattr(adata_brain.X, "toarray") else adata_brain.X
            mask, _ = filter_low_variance_genes(x_np, cfg.filtering.variance_percentile)
            adata_brain = adata_brain[:, mask].copy()

        # ソートして保存
        adata_brain = adata_brain[adata_brain.obs.sort_values("age_numerical").index].copy()
        
        print(f"Saving filtered dataset to {filtered_brain_path}")
        adata_brain.write(str(filtered_brain_path))

    # --- Train / Test 分割 ---
    test_mask = (adata_brain.obs["age_numerical"] >= cfg.test_age_min) & (
        adata_brain.obs["age_numerical"] <= cfg.test_age_max
    )
    if cfg.are_all_data_used_for_train:
        adata_train = adata_brain.copy()
    else:
        adata_train = adata_brain[~test_mask].copy()
    adata_test = adata_brain[test_mask].copy()

    # --- Tensor 変換 ---
    x_tr_sc = adata_train.X.toarray() if hasattr(adata_train.X, "toarray") else adata_train.X
    x_te_sc = adata_test.X.toarray() if hasattr(adata_test.X, "toarray") else adata_test.X

    t_train = torch.tensor(adata_train.obs["age_numerical"].values, dtype=torch.float32)
    t_test = torch.tensor(adata_test.obs["age_numerical"].values, dtype=torch.float32)
    x_train = torch.tensor(x_tr_sc, dtype=torch.float32)
    x_test = torch.tensor(x_te_sc, dtype=torch.float32)

    return adata_train, adata_test, x_train, t_train, x_test, t_test
