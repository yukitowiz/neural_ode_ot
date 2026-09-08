import re

with open("pipeline/core/data.py", "r") as f:
    content = f.read()

# Replace the evaluate_combat_artifacts function somewhere at the top
eval_func = """
def evaluate_combat_artifacts(adata_pre, adata_post, suffix, cfg):
    import pandas as pd
    import numpy as np
    import os
    
    gtex_mask = adata_pre.obs['batch'] == 'GTEx'
    if not gtex_mask.any(): return
    
    x_pre = adata_pre.X[gtex_mask].toarray() if hasattr(adata_pre.X, "toarray") else adata_pre.X[gtex_mask]
    x_post = adata_post.X[gtex_mask].toarray() if hasattr(adata_post.X, "toarray") else adata_post.X[gtex_mask]
    
    var_pre = np.var(x_pre, axis=0)
    var_post = np.var(x_post, axis=0)
    
    epsilon = 1e-6
    vif = (var_post + epsilon) / (var_pre + epsilon)
    
    df = pd.DataFrame({
        'Gene': adata_pre.var_names,
        'GTEx_Var_Pre': var_pre,
        'GTEx_Var_Post': var_post,
        'Variance_Inflation_Factor': vif
    })
    
    df = df[df['GTEx_Var_Pre'] > 0.05]
    df = df.sort_values('Variance_Inflation_Factor', ascending=False)
    
    out_csv = os.path.join(cfg.data_root, f"combat_artifact_report_{suffix}.csv")
    df.to_csv(out_csv, index=False)
    print(f"[{suffix}] Artifact report saved to {out_csv}. Top destroyed genes:")
    print(df.head(5))

def load_data(cfg: DataConfig):"""

content = content.replace("def load_data(cfg: DataConfig):", eval_func)

# We need to replace the batch correction block
# from `        # 1. Batch Correction` to `        # 2. Z-score`

new_batch_correction = """        # (事前準備) age_group 共変量の作成
        if "age_group" in getattr(cfg, "combat_covariates", []):
            import pandas as pd
            bins = [-2.0, 2.0, 12.0, 20.0, 40.0, 60.0, 150.0]
            labels = ['infant', 'child', 'teen', 'young_adult', 'adult', 'senior']
            adata_brain.obs['age_group'] = pd.cut(adata_brain.obs['age_numerical'], bins=bins, labels=labels)
            if adata_brain.obs['age_group'].isna().any():
                adata_brain.obs['age_group'] = adata_brain.obs['age_group'].cat.add_categories(['unknown']).fillna('unknown')

        # 共通領野（GTExとBrainSpan両方に存在する領野）のみに絞り込む
        import pandas as pd
        cross_tab = pd.crosstab(adata_brain.obs[cfg.region_column], adata_brain.obs['batch'])
        valid_regions = cross_tab[(cross_tab > 0).all(axis=1)].index.tolist()
        adata_brain = adata_brain[adata_brain.obs[cfg.region_column].isin(valid_regions)].copy()

        # 1. Batch Correction
        if cfg.use_integrated_data:
            correction_method = getattr(cfg, "batch_correction_method", "combat")
            adata_brain_before_combat = adata_brain.copy()
            
            if correction_method == "combat":
                scope = getattr(cfg, "batch_correction_scope", "global")
                
                if scope == "global":
                    covariates = getattr(cfg, "combat_covariates", [])
                    print(f"Global ComBat with covariates: {covariates}")
                    if not covariates: covariates = None
                    sc.pp.combat(adata_brain, key='batch', covariates=covariates)
                    
                elif scope == "regional":
                    covariates = [c for c in getattr(cfg, "combat_covariates", []) if c != "structure_acronym"]
                    print(f"Regional ComBat with covariates: {covariates}")
                    if not covariates: covariates = None
                    
                    corrected_adatas = []
                    for region in valid_regions:
                        print(f"  Running ComBat for region: {region}")
                        adata_reg = adata_brain[adata_brain.obs[cfg.region_column] == region].copy()
                        sc.pp.combat(adata_reg, key='batch', covariates=covariates)
                        corrected_adatas.append(adata_reg)
                    
                    import anndata as ad
                    adata_brain = ad.concat(corrected_adatas)
                    adata_brain = adata_brain[adata_brain_before_combat.obs_names].copy()
            elif correction_method == "none":
                print("Skipping preprocessing batch correction. Relying on downstream models.")
            else:
                raise ValueError(f"Unknown batch_correction_method: {correction_method}")
            
            # --- EVALUATE BATCH CORRECTION EFFECT ON EXACT WORKFLOW DATA ---
            try:
                suffix = getattr(cfg, "suffix", "unknown")
                print(f"Evaluating {correction_method} effect on final workflow data...")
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
                    from sklearn.metrics import silhouette_score
                    m = t_adata.obs[col].notna() & (t_adata.obs[col] != "nan") & (t_adata.obs[col] != "None")
                    s = t_adata[m]
                    if s.obs[col].nunique() < 2: return np.nan
                    return silhouette_score(s.obsm['X_pca'], s.obs[col])

                sil_batch_bef = _calc_sil(tmp_bef, 'batch')
                sil_region_bef = _calc_sil(tmp_bef, cfg.region_column)
                sil_batch_aft = _calc_sil(tmp_aft, 'batch')
                sil_region_aft = _calc_sil(tmp_aft, cfg.region_column)

                logger.info(f"[{suffix} Eval] Before - Batch Silhouette: {sil_batch_bef:.4f}, Region Silhouette: {sil_region_bef:.4f}")
                logger.info(f"[{suffix} Eval] After  - Batch Silhouette: {sil_batch_aft:.4f}, Region Silhouette: {sil_region_aft:.4f}")

                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                sc.pl.umap(tmp_bef, color='batch', ax=axes[0], show=False, title=f'Before {correction_method} (Batch Sil: {sil_batch_bef:.3f})')
                sc.pl.umap(tmp_aft, color='batch', ax=axes[1], show=False, title=f'After {correction_method} (Batch Sil: {sil_batch_aft:.3f})')
                out_path = os.path.join(cfg.data_root, f"batch_correction_eval_{suffix}.png")
                plt.tight_layout()
                plt.savefig(out_path, dpi=300)
                plt.close(fig)
                logger.info(f"Saved EXACT evaluation plot to {out_path}")
                
                # VIF Evaluation
                evaluate_combat_artifacts(adata_brain_before_combat, adata_brain, suffix, cfg)
                
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"Failed exact post-correction eval: {e}")
"""

import re
# Use regex to find the block between "        # 1. Batch Correction" and "        # 2. Z-score"
pattern = re.compile(r'        # 1\. Batch Correction.*?        # 2\. Z-score', re.DOTALL)
content = pattern.sub(new_batch_correction + '\n        # 2. Z-score', content)

with open("pipeline/core/data.py", "w") as f:
    f.write(content)
