import scanpy as sc
import os

adata = sc.read_h5ad('data_hgc/brain_aging_integrated_filtered.h5ad', backed='r')
print("Total cells:", len(adata))
print("Datasets:", adata.obs['dataset'].value_counts() if 'dataset' in adata.obs else "No dataset col")
print("NaN structure acronyms:", adata.obs['structure_acronym'].isna().sum())
