import anndata as ad
import scanpy as sc
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

def filter_low_variance_genes(adata, percentile=70.0):
    x_np = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
    variances = np.var(x_np, axis=0)
    threshold = np.percentile(variances, percentile)
    mask = variances >= threshold
    return adata[:, mask].copy()

def get_silhouette(adata, label_col):
    # filter out nans
    mask = adata.obs[label_col].notna() & (adata.obs[label_col] != "nan") & (adata.obs[label_col] != "None")
    sub_adata = adata[mask]
    
    # Subsample for speed and balance
    if len(sub_adata) > 5000:
        sc.pp.subsample(sub_adata, n_obs=5000, random_state=42)
    
    # Need at least 2 classes
    if sub_adata.obs[label_col].nunique() < 2:
        return np.nan
        
    return silhouette_score(sub_adata.obsm['X_pca'], sub_adata.obs[label_col])

def main():
    print("Loading data...")
    adata = ad.read_h5ad("data/brain_aging_integrated.h5ad", backed=False)
    adata = filter_low_variance_genes(adata, percentile=70.0)
    
    # Fill structure acronyms for GTEx exactly as in our pipeline
    if 'structure_name' in adata.obs.columns and 'structure_acronym' in adata.obs.columns:
        bs_mask = adata.obs['dataset'] == 'BrainSpan'
        mapping = adata.obs[bs_mask][['structure_name', 'structure_acronym']].drop_duplicates().dropna()
        name_to_acronym = dict(zip(mapping['structure_name'], mapping['structure_acronym']))
        
        adata.obs['structure_acronym'] = adata.obs['structure_acronym'].astype(str)
        adata.obs.loc[adata.obs['structure_acronym'] == 'nan', 'structure_acronym'] = None
        missing_mask = adata.obs['structure_acronym'].isna() | (adata.obs['structure_acronym'] == 'None')
        adata.obs.loc[missing_mask, 'structure_acronym'] = adata.obs.loc[missing_mask, 'structure_name'].map(name_to_acronym)

    # --- BEFORE COMBAT ---
    print("\n--- Before ComBat ---")
    adata_before = adata.copy()
    sc.pp.scale(adata_before, max_value=10)
    sc.tl.pca(adata_before, svd_solver='arpack', n_comps=20)
    
    sil_batch_before = get_silhouette(adata_before, 'batch')
    sil_region_before = get_silhouette(adata_before, 'structure_acronym')
    
    print(f"Batch Silhouette Score:  {sil_batch_before:.4f} (Closer to 0 is better, perfect mixing)")
    print(f"Region Silhouette Score: {sil_region_before:.4f} (Higher is better, meaning biological variation is preserved)")

    # --- AFTER COMBAT ---
    print("\n--- After ComBat ---")
    adata_after = adata.copy()
    sc.pp.combat(adata_after, key='batch')
    sc.pp.scale(adata_after, max_value=10)
    sc.tl.pca(adata_after, svd_solver='arpack', n_comps=20)
    
    sil_batch_after = get_silhouette(adata_after, 'batch')
    sil_region_after = get_silhouette(adata_after, 'structure_acronym')
    
    print(f"Batch Silhouette Score:  {sil_batch_after:.4f} (Closer to 0 is better, perfect mixing)")
    print(f"Region Silhouette Score: {sil_region_after:.4f} (Higher is better, meaning biological variation is preserved)")

if __name__ == "__main__":
    main()
