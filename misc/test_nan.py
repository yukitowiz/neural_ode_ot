import anndata as ad
import scanpy as sc
import numpy as np

print("Loading data...")
adata_brain = ad.read_h5ad("data/brain_aging_integrated.h5ad", backed=False)

print("Pre-scale NaN count:", np.isnan(adata_brain.X.toarray() if hasattr(adata_brain.X, 'toarray') else adata_brain.X).sum())

sc.pp.scale(adata_brain, max_value=10)
x = adata_brain.X.toarray() if hasattr(adata_brain.X, 'toarray') else adata_brain.X
print("Post-scale NaN count:", np.isnan(x).sum())
