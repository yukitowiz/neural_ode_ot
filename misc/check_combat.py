import scanpy as sc
import numpy as np
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

adata = sc.read_h5ad("data/brain_aging_integrated_filtered.h5ad", backed='r')
adata = adata.to_memory()

# PCA
sc.tl.pca(adata, svd_solver='arpack', n_comps=20)

# Calculate silhouette score for batch
mask = adata.obs['batch'].notna() & (adata.obs['batch'] != "nan")
s = adata[mask]
if s.obs['batch'].nunique() > 1:
    sil_batch = silhouette_score(s.obsm['X_pca'], s.obs['batch'])
    print(f"Batch Silhouette Score (Lower is better mixing): {sil_batch:.4f}")
else:
    print("Not enough batches to calculate silhouette.")

# Calculate silhouette score for region
region_col = "structure_acronym"
mask = adata.obs[region_col].notna() & (adata.obs[region_col] != "nan") & (adata.obs[region_col] != "None")
s = adata[mask]
if s.obs[region_col].nunique() > 1:
    sil_region = silhouette_score(s.obsm['X_pca'], s.obs[region_col])
    print(f"Region Silhouette Score (Higher is better separation): {sil_region:.4f}")
else:
    print("Not enough regions to calculate silhouette.")
