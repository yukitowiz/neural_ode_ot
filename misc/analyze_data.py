import sys
import anndata as ad
import pandas as pd
import numpy as np

print("Loading data...")
adata = ad.read_h5ad("data/brain_aging_integrated.h5ad")
print(adata)
print("Obs columns:", adata.obs.columns.tolist())
print("Batches:", adata.obs['batch'].value_counts().to_dict())

def analyze_gene(gene_name):
    if gene_name not in adata.var_names:
        print(f"Gene {gene_name} not found.")
        return
    
    idx = adata.var_names.get_loc(gene_name)
    expr = adata.X[:, idx].toarray().flatten() if hasattr(adata.X, "toarray") else adata.X[:, idx]
    
    df = adata.obs[['batch', 'age_numerical', 'structure_acronym']].copy()
    df['expr'] = expr
    
    print(f"\n--- Analysis for {gene_name} ---")
    for b in df['batch'].unique():
        sub = df[df['batch'] == b]
        print(f"Batch: {b} | N: {len(sub)} | Mean: {sub['expr'].mean():.4f} | Var: {sub['expr'].var():.4f} | Max: {sub['expr'].max():.4f} | Min: {sub['expr'].min():.4f}")
        
    print("\nAge groups in BrainSpan:")
    bs = df[df['batch'] == 'BrainSpan']
    bs_infant = bs[bs['age_numerical'] < 2]
    bs_adult = bs[bs['age_numerical'] >= 20]
    print(f"  Infant (<2y) | N: {len(bs_infant)} | Mean: {bs_infant['expr'].mean():.4f} | Var: {bs_infant['expr'].var():.4f}")
    print(f"  Adult (>=20y) | N: {len(bs_adult)} | Mean: {bs_adult['expr'].mean():.4f} | Var: {bs_adult['expr'].var():.4f}")

analyze_gene("DCX")
analyze_gene("GAPDH")
analyze_gene("MAP2")
analyze_gene("GFAP")

