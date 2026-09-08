import scanpy as sc
adata = sc.read_h5ad('data_hgc/brain_aging_integrated_filtered.h5ad', backed='r')
print("Dataset NaN count:", adata.obs['dataset'].isna().sum())
print("Value counts including NaN:")
print(adata.obs['dataset'].value_counts(dropna=False))
