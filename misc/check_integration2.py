import anndata as ad
import pandas as pd
adata = ad.read_h5ad("data/brain_aging_integrated.h5ad", backed='r')
df = adata.obs
print("GTEx sample of structure_name:")
print(df[df['dataset'] == 'GTEx']['structure_name'].value_counts())
print("\nBrainSpan sample of structure_name:")
print(df[df['dataset'] == 'BrainSpan']['structure_name'].value_counts())

for col in df.columns:
    if df[df['dataset'] == 'GTEx'][col].notna().any():
        print(f"GTEx has {col}")
