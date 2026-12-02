from __future__ import annotations

import os
import logging
import traceback
import anndata as ad
from pathlib import Path

import scanpy as sc
import pandas as pd

import numpy as np
import torch
import matplotlib.pyplot as plt

from pipeline.config import DataConfig
from pipeline.utils.status import (
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NORMAL,
    report_status,
)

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
            if "pcw" in age_str:
                return -0.5
            if "mos" in age_str:
                return float(age_str.replace(" mos", "")) / 12
            if "yrs" in age_str:
                return float(age_str.replace(" yrs", ""))
            report_status(
                "data.load_brainspan.parse_age",
                STATUS_DEGRADED,
                f"Unrecognized BrainSpan age format '{age_str}'; returning NaN.",
                fallback_used=True,
                fallback_reason="unrecognized_age_format",
                logger_obj=logger,
            )
        except (ValueError, TypeError) as ve:
            report_status(
                "data.load_brainspan.parse_age",
                STATUS_DEGRADED,
                f"Error parsing BrainSpan age '{age_str}': {ve}; returning NaN.",
                fallback_used=True,
                fallback_reason="age_parse_error",
                logger_obj=logger,
            )
        return np.nan

    obs["age_numerical"] = obs["age"].apply(parse_age)
    obs.index = (
        obs["donor_id"].astype(str)
        + "_"
        + obs["structure_acronym"]
        + "_"
        + obs["age"]
        + "_"
        + obs.index.astype(str)
    )

    adata = sc.AnnData(X=expr.values, obs=obs, var=pd.DataFrame(index=expr.columns))
    adata.var_names_make_unique(join="-")
    adata.var_names_make_unique(join="-")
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
    obs["sex"] = (
        obs["subject_id"].map(subject_meta["SEX"]).map({1: "Male", 2: "Female"})
    )

    def parse_age(age_str):
        try:
            start, end = map(int, str(age_str).split("-"))
            return (start + end) / 2.0
        except (ValueError, TypeError) as ve:
            report_status(
                "data.load_gtex.parse_age",
                STATUS_DEGRADED,
                f"Error parsing GTEx age range '{age_str}': {ve}; returning NaN.",
                fallback_used=True,
                fallback_reason="age_parse_error",
                logger_obj=logger,
            )
            return np.nan

    obs["age_numerical"] = obs["age_range"].apply(parse_age)

    adata = sc.AnnData(X=expr.values, obs=obs, var=pd.DataFrame(index=expr.columns))
    adata.var_names_make_unique(join="-")
    adata.var_names_make_unique(join="-")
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

    sc.tl.pca(tmp, svd_solver="arpack")
    sc.pp.neighbors(tmp, n_neighbors=10, n_pcs=40)
    sc.tl.umap(tmp)

    adata.obsm["X_pca"] = tmp.obsm["X_pca"]
    adata.obsm["X_umap"] = tmp.obsm["X_umap"]

    adata.write(filename)
    print(f"Saved {filename} with UMAP layout.")


def _prepare_and_integrate_data(cfg: DataConfig):
    """
    データが存在しない場合に、Rawデータからh5adを生成し、
    統一名称（tissue_detail, structure_acronym）を組み込んだ統合ファイルを作成する。
    """
    if not os.path.exists(cfg.raw_gtex_expr_file):
        raise FileNotFoundError(
            f"Raw data not found at {cfg.raw_gtex_expr_file}. Please check data paths."
        )

    Path(cfg.data_root).mkdir(parents=True, exist_ok=True)

    adata_bs = load_brainspan(cfg.raw_brainspan_dir)
    adata_gtex = load_gtex(
        cfg.raw_gtex_expr_file,
        cfg.raw_gtex_sample_meta_file,
        cfg.raw_gtex_subject_meta_file,
    )

    compute_embeddings_and_save(adata_bs, os.path.join(cfg.data_root, "brainspan.h5ad"))
    compute_embeddings_and_save(adata_gtex, cfg.gtex_all_h5ad)

    adata_gtex_brain = filter_adata_by_tissue(
        adata_gtex, target_tissues="Brain", use_detail=False
    )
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
        merge="unique",
    )

    # --- 統合データに対する統一名称（tissue_detail, structure_acronym）の設定 ---
    if "tissue_detail" in adata.obs.columns and "structure_name" in adata.obs.columns:
        bs_mask = adata.obs["dataset"] == "BrainSpan"
        if pd.api.types.is_categorical_dtype(adata.obs["tissue_detail"]):
            adata.obs["tissue_detail"] = adata.obs["tissue_detail"].astype(str)
            adata.obs["tissue_detail"] = adata.obs["tissue_detail"].replace(
                "nan", np.nan
            )
        adata.obs.loc[bs_mask, "tissue_detail"] = adata.obs.loc[
            bs_mask, "structure_name"
        ].astype(str)

    gtex_to_acronym = {
        "Brain - Frontal Cortex (BA9)": "DFC",
        "Brain - Anterior cingulate cortex (BA24)": "MFC",
        "Brain - Cerebellum": "CB",
        "Brain - Cerebellar Hemisphere": "CBC",
        "Brain - Hippocampus": "HIP",
        "Brain - Amygdala": "AMY",
        "Brain - Putamen (basal ganglia)": "STR",
        "Brain - Caudate (basal ganglia)": "STR",
        "Brain - Nucleus accumbens (basal ganglia)": "STR",
        "Brain - Cortex": "Ocx",
    }
    if "structure_acronym" in adata.obs.columns:
        adata.obs["structure_acronym"] = adata.obs["structure_acronym"].astype(str)
        adata.obs.loc[adata.obs["structure_acronym"] == "nan", "structure_acronym"] = (
            None
        )

        gtex_mask = adata.obs["dataset"] == "GTEx"
        mapped_acronyms = adata.obs.loc[gtex_mask, "tissue_detail"].map(gtex_to_acronym)
        valid_map = mapped_acronyms.notna()
        adata.obs.loc[gtex_mask & valid_map, "structure_acronym"] = mapped_acronyms[
            valid_map
        ]

    # 対数変換など
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(
        adata, min_mean=0.0125, max_mean=3, min_disp=0.5, batch_key="batch"
    )

    print("Done integrating data!")
    sc.tl.pca(adata, svd_solver="arpack")
    sc.pp.neighbors(adata, n_neighbors=10, n_pcs=40)
    sc.tl.umap(adata)

    sc.pl.umap(adata, color=["dataset", "age_numerical"], save="_integration_check.png")

    adata.write(cfg.brain_integrated_h5ad)
    print(
        f"Done! Saved to '{cfg.brain_integrated_h5ad}' with UMAP layout and unified regions."
    )


# ==============================================================================
# Filtering & Loading (Pipeline Core)
# ==============================================================================


def filter_low_variance_genes(x: torch.Tensor | np.ndarray, percentile: float = 30.0):
    x_np = x.numpy() if isinstance(x, torch.Tensor) else x
    variances = np.var(x_np, axis=0)
    threshold = np.percentile(variances, percentile)
    mask = variances >= threshold
    return mask, variances


def filter_protein_coding_genes(
    adata, hgnc_protein_coding_file="data/protein-coding_gene.txt"
):
    if not hgnc_protein_coding_file or not os.path.exists(hgnc_protein_coding_file):
        report_status(
            "data.filter_protein_coding_genes",
            STATUS_FAILED,
            f"Protein-coding gene filter file not found: '{hgnc_protein_coding_file}'.",
            fallback_used=False,
            fallback_reason="missing_protein_coding_file",
            logger_obj=logger,
        )
        raise FileNotFoundError(
            f"Protein-coding gene filter file not found: '{hgnc_protein_coding_file}'."
        )
    try:
        hgnc_df = pd.read_csv(hgnc_protein_coding_file, sep="\t", dtype=str)
        protein_coding_genes = set(hgnc_df["symbol"].dropna())
        valid_genes = [g for g in adata.var_names if g in protein_coding_genes]
        adata_filtered = adata[:, valid_genes].copy()
        report_status(
            "data.filter_protein_coding_genes",
            STATUS_NORMAL,
            f"Filtered to protein-coding genes ({adata.n_vars} -> {adata_filtered.n_vars}).",
            logger_obj=logger,
        )
        return adata_filtered
    except Exception as e:
        report_status(
            "data.filter_protein_coding_genes",
            STATUS_FAILED,
            f"Failed to filter protein coding genes from '{hgnc_protein_coding_file}': {e}",
            fallback_used=False,
            fallback_reason="protein_coding_filter_error",
            logger_obj=logger,
        )
        raise


def evaluate_combat_artifacts(adata_pre, adata_post, suffix, cfg):

    gtex_mask = adata_pre.obs["batch"] == "GTEx"
    if not gtex_mask.any():
        return

    x_pre = (
        adata_pre.X[gtex_mask].toarray()
        if hasattr(adata_pre.X, "toarray")
        else adata_pre.X[gtex_mask]
    )
    x_post = (
        adata_post.X[gtex_mask].toarray()
        if hasattr(adata_post.X, "toarray")
        else adata_post.X[gtex_mask]
    )

    var_pre = np.var(x_pre, axis=0)
    var_post = np.var(x_post, axis=0)

    epsilon = 1e-6
    vif = (var_post + epsilon) / (var_pre + epsilon)

    df = pd.DataFrame(
        {
            "Gene": adata_pre.var_names,
            "GTEx_Var_Pre": var_pre,
            "GTEx_Var_Post": var_post,
            "Variance_Inflation_Factor": vif,
        }
    )

    df = df[df["GTEx_Var_Pre"] > 0.05]
    df = df.sort_values("Variance_Inflation_Factor", ascending=False)

    out_csv = os.path.join(cfg.data_root, f"combat_artifact_report_{suffix}.csv")
    df.to_csv(out_csv, index=False)
    print(f"[{suffix}] Artifact report saved to {out_csv}. Top destroyed genes:")
    print(df.head(5))


def load_data(cfg: DataConfig):
    if cfg.use_integrated_data:
        brain_path = Path(cfg.brain_integrated_h5ad)
    else:
        brain_path = Path(cfg.gtex_brain_h5ad)
    all_path = Path(cfg.gtex_all_h5ad)

    filtered_brain_path = Path(cfg.h5ad_path)
    preprocessing_warnings: list[str] = []
    preprocessing_cached = False

    # データが存在しない場合は新規作成
    if not all_path.exists() or not brain_path.exists():
        print("Required H5AD files not found. Starting data creation...")
        _prepare_and_integrate_data(cfg)

    # すでにフィルタリング済み（ComBat+低分散除外等）のファイルが存在する場合はそれを読み込む
    if filtered_brain_path.exists():
        preprocessing_cached = True
        print(f"Loading previously filtered dataset from {filtered_brain_path}")
        adata_brain = ad.read_h5ad(str(filtered_brain_path))
        
        qc_csv_path = Path(filtered_brain_path).with_suffix(".qc.csv")
        if qc_csv_path.exists():
            qc_df = pd.read_csv(qc_csv_path, index_col=0)
            print("\n=== Data QC Report ===")
            print(qc_df[["Initial", "Final"]])
            print("======================\n")
        
        qc_path = Path(filtered_brain_path).with_suffix(".qc.json")
        if qc_path.exists():
            import json
            with open(qc_path, "r") as f:
                qc_data = json.load(f)
            print("\n=== Data QC Report ===")
            print(f"Initial: {qc_data.get('initial_cells')} cells, {qc_data.get('initial_genes')} genes")
            print(f"Final: {qc_data.get('final_cells')} cells, {qc_data.get('final_genes')} genes")
            print(f"Kept Regions ({len(qc_data.get('kept_regions', []))}): {qc_data.get('kept_regions')}")
            print(f"Dropped Regions ({len(qc_data.get('dropped_regions', []))}): {qc_data.get('dropped_regions')}")
            print("======================\n")
    else:
        print(f"Loading base dataset from {brain_path} and applying filters...")
        adata_brain = ad.read_h5ad(str(brain_path))
        
        import json
        adata_brain_initial_cells = adata_brain.n_obs
        adata_brain_initial_genes = adata_brain.n_vars

        import json
        
        qc_steps = {}
        def _get_region_counts(ad):
            return ad.obs[cfg.region_column].value_counts(dropna=False).to_dict()
            
        qc_steps["Initial"] = _get_region_counts(adata_brain)

        # === 1. 事前フィルタリング ===
        if getattr(cfg.filtering, "filter_protein_coding_genes_file_path", None):
            print("Filtering protein coding genes BEFORE ComBat...")
            adata_brain = filter_protein_coding_genes(
                adata_brain, cfg.filtering.filter_protein_coding_genes_file_path
            )
        qc_steps["After_ProteinCoding"] = _get_region_counts(adata_brain)

        if getattr(cfg.filtering, "filter_mitochondrial_genes", True):
            print("Filtering mitochondrial genes (MT-) BEFORE ComBat...")
            mt_mask = ~adata_brain.var_names.str.startswith("MT-")
            adata_brain = adata_brain[:, mt_mask].copy()
        qc_steps["After_MT"] = _get_region_counts(adata_brain)

        if getattr(cfg.filtering, "filter_low_variance", True):
            print("Filtering low variance genes BEFORE ComBat...")
            x_np = (
                adata_brain.X.toarray()
                if hasattr(adata_brain.X, "toarray")
                else adata_brain.X
            )
            mask, _ = filter_low_variance_genes(x_np, cfg.filtering.variance_percentile)
            adata_brain = adata_brain[:, mask].copy()
        qc_steps["After_Variance"] = _get_region_counts(adata_brain)

        # Drop cells with NaN region before batch correction
        valid_mask = adata_brain.obs[cfg.region_column].notna() & (adata_brain.obs[cfg.region_column] != "nan")
        adata_brain = adata_brain[valid_mask].copy()
        qc_steps["After_DropNaN"] = _get_region_counts(adata_brain)
        
        # Filter by min_cells_per_region
        min_cells = getattr(cfg, "min_cells_per_region", 50)
        if min_cells > 0:
            counts = adata_brain.obs[cfg.region_column].value_counts()
            valid_count_regions = counts[counts >= min_cells].index.tolist()
            adata_brain = adata_brain[adata_brain.obs[cfg.region_column].isin(valid_count_regions)].copy()
            qc_steps[f"After_MinCells_{min_cells}"] = _get_region_counts(adata_brain)
        
        # 共通領野（GTExとBrainSpan両方に存在する領野）と独自領野に分ける
        cross_tab = pd.crosstab(
            adata_brain.obs[cfg.region_column], adata_brain.obs["batch"]
        )
        shared_regions = cross_tab[(cross_tab > 0).all(axis=1)].index.tolist()
        unique_regions = cross_tab[~(cross_tab > 0).all(axis=1)].index.tolist()
        
        retain_unique = getattr(cfg, "retain_unique_regions", False)
        if not retain_unique:
            print(f"Dropping {len(unique_regions)} unique regions: {unique_regions}")
            unique_regions = []
        
        adata_shared = adata_brain[adata_brain.obs[cfg.region_column].isin(shared_regions)].copy()
        adata_unique = adata_brain[adata_brain.obs[cfg.region_column].isin(unique_regions)].copy()

        # 1. Batch Correction
        if cfg.use_integrated_data:
            correction_method = getattr(cfg, "batch_correction_method", "combat")
            adata_shared_before = adata_shared.copy()

            if correction_method == "combat" and len(shared_regions) > 0:
                scope = getattr(cfg, "batch_correction_scope", "global")

                if scope == "global":
                    covariates = getattr(cfg, "combat_covariates", [])
                    print(f"Global ComBat on shared regions with covariates: {covariates}")
                    if not covariates:
                        covariates = None
                    sc.pp.combat(adata_shared, key="batch", covariates=covariates)

                elif scope == "regional":
                    covariates = [
                        c
                        for c in getattr(cfg, "combat_covariates", [])
                        if c != "structure_acronym"
                    ]
                    print(f"Regional ComBat on shared regions with covariates: {covariates}")
                    if not covariates:
                        covariates = None

                    corrected_adatas = []
                    for region in shared_regions:
                        print(f"  Running ComBat for region: {region}")
                        adata_reg = adata_shared[
                            adata_shared.obs[cfg.region_column] == region
                        ].copy()
                        sc.pp.combat(adata_reg, key="batch", covariates=covariates)
                        corrected_adatas.append(adata_reg)

                    adata_shared = ad.concat(corrected_adatas)
                    adata_shared = adata_shared[
                        adata_shared_before.obs_names
                    ].copy()
                    
            elif correction_method == "none":
                print("Skipping preprocessing batch correction. Relying on downstream models.")
            elif correction_method == "combat":
                print("No shared regions found for ComBat. Skipping.")
            else:
                raise ValueError(f"Unknown batch_correction_method: {correction_method}")
            
            # 再統合
            print(f"Re-integrating {adata_unique.n_obs} cells from unique regions...")
            adata_brain = ad.concat([adata_shared, adata_unique])
            adata_brain_before_combat = ad.concat([adata_shared_before, adata_unique])
            

            # --- EVALUATE BATCH CORRECTION EFFECT ON EXACT WORKFLOW DATA ---
            try:
                suffix = getattr(cfg, "suffix", "unknown")
                print(
                    f"Evaluating {correction_method} effect on final workflow data..."
                )
                if cfg.are_all_data_used_for_train:
                    adata_train_bef = adata_brain_before_combat.copy()
                else:
                    test_mask_tmp = (
                        adata_brain.obs["age_numerical"] >= cfg.test_age_min
                    ) & (adata_brain.obs["age_numerical"] <= cfg.test_age_max)
                    adata_train_bef = adata_brain_before_combat[~test_mask_tmp].copy()

                adata_train_bef = adata_train_bef[:, adata_brain.var_names].copy()
                x_tr_sc_bef = (
                    adata_train_bef.X.toarray()
                    if hasattr(adata_train_bef.X, "toarray")
                    else adata_train_bef.X
                )

                tmp_bef = ad.AnnData(X=x_tr_sc_bef, obs=adata_brain.obs.copy())
                sc.tl.pca(tmp_bef, svd_solver="arpack", n_comps=20)
                sc.pp.neighbors(tmp_bef, n_neighbors=10, n_pcs=20)
                sc.tl.umap(tmp_bef)

                x_tr_sc_aft = (
                    adata_brain.X.toarray()
                    if hasattr(adata_brain.X, "toarray")
                    else adata_brain.X
                )
                tmp_aft = ad.AnnData(X=x_tr_sc_aft, obs=adata_brain.obs.copy())
                sc.tl.pca(tmp_aft, svd_solver="arpack", n_comps=20)
                sc.pp.neighbors(tmp_aft, n_neighbors=10, n_pcs=20)
                sc.tl.umap(tmp_aft)

                def _calc_sil(t_adata, col):
                    from sklearn.metrics import silhouette_score

                    m = (
                        t_adata.obs[col].notna()
                        & (t_adata.obs[col] != "nan")
                        & (t_adata.obs[col] != "None")
                    )
                    s = t_adata[m]
                    if s.obs[col].nunique() < 2:
                        return np.nan
                    return silhouette_score(s.obsm["X_pca"], s.obs[col])

                sil_batch_bef = _calc_sil(tmp_bef, "batch")
                sil_region_bef = _calc_sil(tmp_bef, cfg.region_column)
                sil_batch_aft = _calc_sil(tmp_aft, "batch")
                sil_region_aft = _calc_sil(tmp_aft, cfg.region_column)

                logger.info(
                    f"[{suffix} Eval] Before - Batch Silhouette: {sil_batch_bef:.4f}, Region Silhouette: {sil_region_bef:.4f}"
                )
                logger.info(
                    f"[{suffix} Eval] After  - Batch Silhouette: {sil_batch_aft:.4f}, Region Silhouette: {sil_region_aft:.4f}"
                )

                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                sc.pl.umap(
                    tmp_bef,
                    color="batch",
                    ax=axes[0],
                    show=False,
                    title=f"Before {correction_method} (Batch Sil: {sil_batch_bef:.3f})",
                )
                sc.pl.umap(
                    tmp_aft,
                    color="batch",
                    ax=axes[1],
                    show=False,
                    title=f"After {correction_method} (Batch Sil: {sil_batch_aft:.3f})",
                )
                out_path = os.path.join(
                    cfg.data_root, f"batch_correction_eval_{suffix}.png"
                )
                plt.tight_layout()
                plt.savefig(out_path, dpi=300)
                plt.close(fig)
                logger.info(f"Saved EXACT evaluation plot to {out_path}")

                # VIF Evaluation
                evaluate_combat_artifacts(
                    adata_brain_before_combat, adata_brain, suffix, cfg
                )

            except Exception as e:
                traceback.print_exc()
                msg = f"Failed exact post-correction eval: {e}"
                preprocessing_warnings.append(msg)
                report_status(
                    "data.load_data.combat_eval",
                    STATUS_DEGRADED,
                    msg,
                    fallback_used=True,
                    fallback_reason="combat_eval_failed",
                    logger_obj=logger,
                )

        # 2. Z-score スケーリング (外れ値クリップ込み)
        sc.pp.scale(adata_brain, max_value=cfg.scale_max_value)

        # ソートして保存
        adata_brain = adata_brain[
            adata_brain.obs.sort_values("age_numerical").index
        ].copy()

        print(f"Saving filtered dataset to {filtered_brain_path}")
        adata_brain.write(str(filtered_brain_path))

        qc_steps["Final"] = _get_region_counts(adata_brain)
        
        qc_df = pd.DataFrame(qc_steps).fillna(0).astype(int)
        qc_csv_path = Path(filtered_brain_path).with_suffix(".qc.csv")
        qc_df.to_csv(qc_csv_path)
        print(f"Detailed QC report saved to {qc_csv_path}")
        print("\n=== Region Retention Summary ===")
        print(qc_df[["Initial", "Final"]])
        print("================================")

    # [FIX] Subset by target_region if specified (Moved outside cache block)
    if getattr(cfg, "target_region", None) is not None:
        region_col = getattr(cfg, "region_column", "structure_acronym")
        print(f"Subsetting data for region: {cfg.target_region}")
        mask = adata_brain.obs[region_col] == cfg.target_region
        adata_brain = adata_brain[mask].copy()
        if len(adata_brain) == 0:
            raise ValueError(
                f"No data found for region '{cfg.target_region}' in column '{region_col}'. Cannot proceed."
            )

    # --- Train / Test 分割 (Pillar A: ドナー層化隔離 / 複数年齢窓 Hold-out 対応) ---
    from pipeline.core.ablation_splits import (
        compute_ablation_test_mask,
        resolve_unified_donor_ids,
        restandardize_train_test_arrays,
    )

    adata_brain.obs["unified_donor_id"] = resolve_unified_donor_ids(
        adata_brain.obs, preferred_col=getattr(cfg, "donor_column", "donor_id")
    )
    split_strategy = str(getattr(cfg, "split_strategy", "none") or "none").lower().strip()
    is_holdout_active = (split_strategy != "none") or (
        not getattr(cfg, "are_all_data_used_for_train", True)
    )

    if not is_holdout_active:
        adata_train = adata_brain.copy()
        adata_test = adata_brain.copy()
        x_tr_sc = (
            adata_train.X.toarray()
            if hasattr(adata_train.X, "toarray")
            else np.asarray(adata_train.X, dtype=np.float32)
        )
        x_te_sc = (
            adata_test.X.toarray()
            if hasattr(adata_test.X, "toarray")
            else np.asarray(adata_test.X, dtype=np.float32)
        )
    else:
        test_mask, split_info = compute_ablation_test_mask(
            adata_brain.obs,
            split_strategy=split_strategy,
            age_col=getattr(cfg, "age_column", "age_numerical"),
            test_age_min=getattr(cfg, "test_age_min", 30.0),
            test_age_max=getattr(cfg, "test_age_max", 40.0),
            holdout_windows=getattr(cfg, "holdout_windows", None),
            donor_col=getattr(cfg, "donor_column", "donor_id"),
            donor_holdout_frac=getattr(cfg, "donor_holdout_frac", 0.2),
            random_holdout_frac=getattr(cfg, "random_holdout_frac", 0.5),
            cv_n_folds=getattr(cfg, "cv_n_folds", 5),
            cv_fold_index=getattr(cfg, "cv_fold_index", 0),
            seed=getattr(cfg, "seed", 42),
            are_all_data_used_for_train=False,
        )
        train_mask = ~test_mask
        adata_train = adata_brain[train_mask].copy()
        adata_test = adata_brain[test_mask].copy()
        adata_train.uns["ablation_split_info"] = split_info
        adata_test.uns["ablation_split_info"] = split_info
        print(
            f"[Split: {split_info.get('split_strategy')}] "
            f"Train={split_info.get('n_train_samples')} samples ({split_info.get('n_train_donors')} donors), "
            f"Test={split_info.get('n_test_samples')} samples ({split_info.get('n_test_donors')} donors), "
            f"DonorOverlap={split_info.get('donor_overlap_count')}"
        )

        x_full = (
            adata_brain.X.toarray()
            if hasattr(adata_brain.X, "toarray")
            else np.asarray(adata_brain.X, dtype=np.float32)
        )
        is_zero_shot_regional = bool(
            getattr(cfg, "global_model_regional_inference", False)
            and getattr(cfg, "target_region", None) is not None
        )
        if (
            getattr(cfg, "standardize_on_train_only", True)
            and not is_zero_shot_regional
            and np.sum(train_mask) >= 2
            and np.sum(test_mask) > 0
        ):
            x_tr_sc, x_te_sc, _, _ = restandardize_train_test_arrays(
                x_full,
                train_mask,
                scale_max_value=getattr(cfg, "scale_max_value", 10.0),
            )
            adata_train.X = x_tr_sc.copy()
            adata_test.X = x_te_sc.copy()
        else:
            x_tr_sc = x_full[train_mask]
            x_te_sc = x_full[test_mask]

    prep_status = STATUS_DEGRADED if preprocessing_warnings else STATUS_NORMAL
    prep_record = {
        "status": prep_status,
        "cached": preprocessing_cached,
        "warnings": preprocessing_warnings,
    }
    adata_train.uns["preprocessing_status"] = prep_record
    adata_test.uns["preprocessing_status"] = prep_record
    report_status(
        "data.load_data",
        prep_status,
        f"Loaded data (cached={preprocessing_cached}): train={x_tr_sc.shape}, test={x_te_sc.shape}",
        fallback_used=bool(preprocessing_warnings),
        fallback_reason=("combat_eval_failed" if preprocessing_warnings else None),
        logger_obj=logger,
    )

    # --- Tensor 変換 ---
    age_col = getattr(cfg, "age_column", "age_numerical")
    t_train = torch.tensor(adata_train.obs[age_col].values, dtype=torch.float32)
    t_test = torch.tensor(adata_test.obs[age_col].values, dtype=torch.float32)
    x_train = torch.tensor(x_tr_sc, dtype=torch.float32)
    x_test = torch.tensor(x_te_sc, dtype=torch.float32)

    return adata_train, adata_test, x_train, t_train, x_test, t_test

