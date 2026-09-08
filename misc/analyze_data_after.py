import sys
import anndata as ad
import pandas as pd
import numpy as np

print("Loading data...")
adata = ad.read_h5ad("data/brain_aging_integrated_filtered.h5ad")

def analyze_gene(gene_name):
    if gene_name not in adata.var_names:
        print(f"Gene {gene_name} not found.")
        return
    
    idx = adata.var_names.get_loc(gene_name)
    expr = adata.X[:, idx].toarray().flatten() if hasattr(adata.X, "toarray") else adata.X[:, idx]
    
    df = adata.obs[['batch', 'age_numerical']].copy()
    df['expr'] = expr
    
    print(f"\n--- Post-ComBat Analysis for {gene_name} ---")
    for b in df['batch'].unique():
        sub = df[df['batch'] == b]
        print(f"Batch: {b} | N: {len(sub)} | Mean: {sub['expr'].mean():.4f} | Var: {sub['expr'].var():.4f}")

analyze_gene("DCX")

