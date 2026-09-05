import anndata as ad
import scanpy as sc
import numpy as np

print("Loading data...")
adata = ad.read_h5ad("data/brain_aging_integrated.h5ad", backed=False)

sc.pp.subsample(adata, n_obs=2000, random_state=42)
print("Pre-scale NaN count:", np.isnan(adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X).sum())

sc.pp.scale(adata, max_value=10, zero_center=True)
x = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X
print("Post-scale NaN count:", np.isnan(x).sum())
