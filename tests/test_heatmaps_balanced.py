import os
import shutil
import tempfile
import numpy as np
import pandas as pd
import anndata as ad
import pytest
from pipeline.visualization.heatmaps import (
    plot_hierarchical_clustermap_stratified_sindy_annotated,
    plot_hierarchical_clustermap_kinematic_balanced_sindy_annotated,
)

def test_balanced_clustermaps():
    temp_dir = tempfile.mkdtemp()
    try:
        # Dummy data: G=50 genes, T=20 timepoints, N=5 samples
        G = 50
        T = 20
        N = 5
        pred_x_node = np.random.randn(T, N, G)
        
        # Add some intentional patterns
        # 15 decrease genes
        pred_x_node[:, :, :15] += np.linspace(3, 0, T)[:, None, None]
        # 15 increase genes
        pred_x_node[:, :, 15:30] += np.linspace(0, 3, T)[:, None, None]
        
        var_names = [f"Gene_{i}" for i in range(G)]
        adata_train = ad.AnnData(X=np.random.randn(N, G), var=pd.DataFrame(index=var_names))
        cluster_labels = np.array([i % 4 for i in range(G)])
        
        # Test Option A
        plot_hierarchical_clustermap_stratified_sindy_annotated(
            pred_x_node=pred_x_node,
            adata_train=adata_train,
            out_dir=temp_dir,
            cluster_labels=cluster_labels,
            n_per_category=5,
        )
        assert os.path.exists(os.path.join(temp_dir, "hierarchical_clustermap_stratified_sindy_annotated.png"))
        
        # Test Option B
        plot_hierarchical_clustermap_kinematic_balanced_sindy_annotated(
            pred_x_node=pred_x_node,
            adata_train=adata_train,
            out_dir=temp_dir,
            cluster_labels=cluster_labels,
            target_total=20,
        )
        assert os.path.exists(os.path.join(temp_dir, "hierarchical_clustermap_kinematic_balanced_sindy_annotated.png"))
    finally:
        shutil.rmtree(temp_dir)
