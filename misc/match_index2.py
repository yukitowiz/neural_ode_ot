import anndata as ad
import pandas as pd
integrated = ad.read_h5ad("data/brain_aging_integrated.h5ad", backed='r')
gtex = ad.read_h5ad("data/gtex.h5ad", backed='r')
print("Original GTEx all samples:", len(gtex))
shared = set(integrated.obs[integrated.obs['dataset'] == 'GTEx'].index).intersection(gtex.obs.index)
print("Shared indices with gtex.h5ad:", len(shared))
