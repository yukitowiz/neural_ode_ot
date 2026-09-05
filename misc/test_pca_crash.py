import anndata as ad
import scanpy as sc
import numpy as np

print("Loading data...")
adata = ad.read_h5ad("data/brain_aging_integrated.h5ad", backed=False)

print("Scaling...")
sc.pp.scale(adata, max_value=10)

print("Running PCA...")
sc.tl.pca(adata, svd_solver='arpack', n_comps=20)
print("Success!")
