import sys
import anndata as ad
import pandas as pd

print("Loading data...")
adata = ad.read_h5ad("data/brain_aging_integrated.h5ad")

print("\n--- Available Columns ---")
print(adata.obs.columns.tolist())

print("\n--- Structure Acronym (Region) Distribution ---")
print(pd.crosstab(adata.obs['batch'], adata.obs['structure_acronym']))

print("\n--- Sex Distribution ---")
if 'sex' in adata.obs.columns:
    print(pd.crosstab(adata.obs['batch'], adata.obs['sex']))
elif 'gender' in adata.obs.columns:
    print(pd.crosstab(adata.obs['batch'], adata.obs['gender']))

