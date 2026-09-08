import scanpy as sc
adata = sc.read_h5ad('data/brain_aging_integrated_filtered.h5ad', backed='r')
print("Current data - Dataset Value counts:")
print(adata.obs['dataset'].value_counts(dropna=False))
print("Current data - Structure Acronym counts:")
print(adata.obs['structure_acronym'].value_counts(dropna=False))
