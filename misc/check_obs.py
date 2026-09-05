import anndata as ad
adata = ad.read_h5ad("data/brain_aging_integrated.h5ad", backed='r')
print("Columns in obs:")
print(adata.obs.columns.tolist())
for col in ["tissue_detail", "region", "structure_acronym"]:
    if col in adata.obs.columns:
        print(f"\nValue counts for {col}:")
        print(adata.obs[col].value_counts().head(20))
