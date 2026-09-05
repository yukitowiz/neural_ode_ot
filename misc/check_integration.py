import anndata as ad
import pandas as pd
adata = ad.read_h5ad("data/brain_aging_integrated.h5ad", backed='r')
df = adata.obs
print("Value counts for dataset:")
print(df['dataset'].value_counts())
print("\nStructure Acronym by dataset:")
print(df.groupby(['dataset', 'structure_acronym']).size().unstack(fill_value=0))
print("\nMissing structure_acronym in GTEx?:")
if 'GTEx' in df['dataset'].unique():
    print(df[df['dataset'] == 'GTEx']['structure_acronym'].isna().sum())
    print("GTEx sample of structure_acronym:")
    print(df[df['dataset'] == 'GTEx']['structure_acronym'].head())
