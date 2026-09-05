import anndata as ad
import pandas as pd
adata = ad.read_h5ad("data/brain_aging_integrated.h5ad", backed='r')
df = adata.obs
gtex_df = df[df['dataset'] == 'GTEx']
print("GTEx missing structure_name count:", gtex_df['structure_name'].isna().sum())
print("GTEx total count:", len(gtex_df))
