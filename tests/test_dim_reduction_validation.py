import os
import shutil
import pytest
import numpy as np
import anndata as ad
from pipeline.analysis.dim_reduction_validation import (
    calculate_pca_explained_variance,
    calculate_cophenetic_correlation,
    evaluate_dimension_reduction,
)

@pytest.fixture
def mock_adata():
    np.random.seed(42)
    n_genes = 50
    n_samples = 100
    
    # Generate random features
    X = np.random.randn(n_samples, n_genes)
    
    # Create AnnData
    adata = ad.AnnData(X=X)
    adata.var_names = [f"Gene_{i}" for i in range(n_genes)]
    adata.obs_names = [f"Sample_{i}" for i in range(n_samples)]
    adata.obs["age_numerical"] = np.random.uniform(20, 80, size=n_samples)
    
    return adata


def test_calculate_pca_explained_variance(mock_adata):
    features = mock_adata.X.T  # Genes x Samples
    stats = calculate_pca_explained_variance(features, standardize=True, n_components_scree=5)
    
    assert "pc1_variance" in stats
    assert "pc2_variance" in stats
    assert "cumulative_variance" in stats
    assert "embedding" in stats
    assert "scree_variances" in stats
    
    emb = stats["embedding"]
    assert emb.shape == (50, 2)  # N_genes x 2
    assert len(stats["scree_variances"]) == 5


def test_calculate_cophenetic_correlation(mock_adata):
    features = mock_adata.X.T
    coph_result = calculate_cophenetic_correlation(features, metric="cosine", linkage_method="average")
    
    assert "cophenetic_corr" in coph_result
    assert "linkage_matrix" in coph_result
    assert "condensed_dist" in coph_result
    assert "coph_dists" in coph_result
    
    # Check bounds
    assert -1.0 <= coph_result["cophenetic_corr"] <= 1.0


def test_evaluate_dimension_reduction(mock_adata, tmp_path):
    output_dir = str(tmp_path / "test_output")
    
    # Provide known markers
    known_markers = ["Gene_0", "Gene_1"]
    novel_markers = ["Gene_2", "Gene_3"]
    
    results = evaluate_dimension_reduction(
        adata=mock_adata,
        output_dir=output_dir,
        logger=None,
        standardize_pca=True,
        known_markers=known_markers,
        novel_markers=novel_markers,
        n_dendrogram_clusters=3,
        umap_n_neighbors=5,
        umap_min_dist=0.1,
    )
    
    assert "pca_pc1_variance" in results
    assert "pca_pc2_variance" in results
    assert "pca_cumulative_variance" in results
    assert "cophenetic_corr_cosine" in results
    
    val_dir = os.path.join(output_dir, "validation")
    assert os.path.exists(val_dir)
    assert os.path.exists(os.path.join(val_dir, "validation_pca_scatter.png"))
    assert os.path.exists(os.path.join(val_dir, "validation_scree_plot.png"))
    assert os.path.exists(os.path.join(val_dir, "validation_dendrogram_cosine.png"))
    assert os.path.exists(os.path.join(val_dir, "validation_cophenetic_scatter_cosine.png"))
    assert os.path.exists(os.path.join(val_dir, "validation_umap_dendrogram_labels.png"))
    assert os.path.exists(os.path.join(val_dir, "dimension_reduction_report.md"))
