import anndata as ad
import scanpy as sc
import matplotlib.pyplot as plt
import os
import numpy as np

def filter_low_variance_genes(adata, percentile=30.0):
    x_np = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
    variances = np.var(x_np, axis=0)
    threshold = np.percentile(variances, percentile)
    mask = variances >= threshold
    return adata[:, mask].copy()

def main():
    print("Loading integrated data...")
    adata = ad.read_h5ad("data/brain_aging_integrated.h5ad", backed=False)
    
    # Filter genes to speed up computation
    adata = filter_low_variance_genes(adata, percentile=70.0)
    
    # Save original counts
    adata.raw = adata
    
    # --- BEFORE COMBAT ---
    print("Processing BEFORE ComBat...")
    adata_before = adata.copy()
    sc.pp.normalize_total(adata_before, target_sum=1e4)
    sc.pp.log1p(adata_before)
    sc.pp.scale(adata_before, max_value=10)
    
    print("Running PCA before ComBat...")
    sc.tl.pca(adata_before, svd_solver='arpack')
    print("Running UMAP before ComBat...")
    sc.pp.neighbors(adata_before, n_neighbors=10, n_pcs=30)
    sc.tl.umap(adata_before)
    
    # --- COMBAT ---
    print("Running ComBat...")
    # ComBat needs raw expression data (not scaled/log), but often log1p is passed.
    # Scanpy's combat works on log-normalized data.
    # To mimic pipeline/core/data.py: "sc.pp.combat(adata_brain, key='batch')" on raw data?
    # Wait, in pipeline/core/data.py, sc.pp.combat is called BEFORE sc.pp.scale.
    # Let's apply combat on the raw data (which is what pipeline/core/data.py does).
    adata_after = adata.copy()
    sc.pp.combat(adata_after, key='batch')
    
    # Process after combat
    print("Processing AFTER ComBat...")
    sc.pp.normalize_total(adata_after, target_sum=1e4)
    sc.pp.log1p(adata_after)
    sc.pp.scale(adata_after, max_value=10)
    
    print("Running PCA after ComBat...")
    sc.tl.pca(adata_after, svd_solver='arpack')
    print("Running UMAP after ComBat...")
    sc.pp.neighbors(adata_after, n_neighbors=10, n_pcs=30)
    sc.tl.umap(adata_after)
    
    # --- PLOTTING ---
    print("Plotting results...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    sc.pl.umap(adata_before, color='batch', ax=axes[0], show=False, title='Before ComBat')
    sc.pl.umap(adata_after, color='batch', ax=axes[1], show=False, title='After ComBat')
    
    out_file = "combat_correction_plot.png"
    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    print(f"Saved plot to {out_file}")

if __name__ == "__main__":
    main()
