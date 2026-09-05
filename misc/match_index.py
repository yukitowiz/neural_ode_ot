import anndata as ad
import pandas as pd
integrated = ad.read_h5ad("data/brain_aging_integrated.h5ad", backed='r')
gtex = ad.read_h5ad("data/gtex_brain.h5ad", backed='r')
print("Integrated GTEx samples:", (integrated.obs['dataset'] == 'GTEx').sum())
print("Original GTEx samples:", len(gtex))
shared = set(integrated.obs[integrated.obs['dataset'] == 'GTEx'].index).intersection(gtex.obs.index)
print("Shared indices:", len(shared))
