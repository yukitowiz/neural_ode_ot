import scanpy as sc
import os

if os.path.exists('data_hgc/brain_aging_integrated_filtered.h5ad'):
    adata = sc.read_h5ad('data_hgc/brain_aging_integrated_filtered.h5ad', backed='r')
    if 'structure_acronym' in adata.obs.columns:
        print(adata.obs['structure_acronym'].value_counts())
    else:
        print("structure_acronym column NOT FOUND in data_hgc/brain_aging_integrated_filtered.h5ad")
        print("Columns available:", list(adata.obs.columns))
else:
    print("File not found.")
