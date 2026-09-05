import anndata as ad
import pandas as pd
adata = ad.read_h5ad("data/brain_aging_integrated.h5ad", backed='r')
df = adata.obs
mapping = df[df['dataset'] == 'BrainSpan'][['structure_name', 'structure_acronym']].drop_duplicates().dropna()
print(mapping)
