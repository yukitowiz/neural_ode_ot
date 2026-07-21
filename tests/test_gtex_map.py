import anndata as ad
import pandas as pd
gtex = ad.read_h5ad("data/gtex.h5ad", backed='r')
print("tissue_detail unique values for brain:")
print([t for t in gtex.obs['tissue_detail'].unique() if "Brain" in str(t)])
