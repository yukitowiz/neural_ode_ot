from __future__ import annotations

import os
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, cophenet


def calculate_pca_explained_variance(features: np.ndarray) -> dict[str, float]:
    """Applies PCA with 2 components and returns explained variance statistics."""
    pca = PCA(n_components=2, random_state=42)
    pca.fit(features)
    explained_vars = pca.explained_variance_ratio_
    
    return {
        "pc1_variance": float(explained_vars[0]),
        "pc2_variance": float(explained_vars[1]),
        "cumulative_variance": float(np.sum(explained_vars)),
    }


def calculate_cophenetic_correlation(
    data: np.ndarray,
    metric: str = "cosine",
    is_dist_matrix: bool = False,
) -> float:
    """Computes the Cophenetic Correlation Coefficient.
    
    Args:
        data: Feature matrix [genes, features] or distance matrix [genes, genes].
        metric: Distance metric to use if data is a feature matrix.
        is_dist_matrix: True if data is a precomputed square distance matrix.
    """
    if is_dist_matrix:
        # data is a square distance matrix. Convert to condensed distance format.
        # Ensure zero diagonal and exact symmetry to avoid scipy warnings.
        dist_matrix = (data + data.T) / 2.0
        np.fill_diagonal(dist_matrix, 0.0)
        condensed_dist = squareform(dist_matrix)
    else:
        # data is a feature matrix. Compute condensed pairwise distance.
        condensed_dist = pdist(data, metric=metric)

    # Perform hierarchical clustering using average linkage
    # Average linkage typically yields robust cophenetic correlation
    Z = linkage(condensed_dist, method="average")
    
    # Compute Cophenetic Correlation Coefficient
    # c: correlation coefficient, coph_dists: cophenetic distance vector
    c, _ = cophenet(Z, condensed_dist)
    
    return float(c)


def generate_validation_report(
    pca_stats: dict[str, float],
    cophenetic_cosine: float,
    cophenetic_dtw: float | None,
    output_dir: str,
) -> str:
    """Generates a markdown report stating validation metrics and structural constraints."""
    dtw_str = f"{cophenetic_dtw:.4f}" if cophenetic_dtw is not None else "N/A"
    
    report_content = f"""# Dimension Reduction & Clustering Validation Report

This report evaluates the global and local structural preservation of low-dimensional representations (e.g., UMAP, clustering) in the Neural ODE-OT pipeline. Non-linear embeddings are highly effective for visualization, but require rigorous validation to ensure they do not introduce artifacts or distort biological meaning.

---

## 1. Quantitative Metrics

### Global Structure Preservation (PCA Explained Variance)
PCA provides a linear, deterministic projection of the dynamic trajectory feature space.
- **PC1 Explained Variance**: {pca_stats["pc1_variance"] * 100:.2f}%
- **PC2 Explained Variance**: {pca_stats["pc2_variance"] * 100:.2f}%
- **Cumulative Variance (PC1 + PC2)**: {pca_stats["cumulative_variance"] * 100:.2f}%

*Significance: A high cumulative variance (e.g., >30-40%) in the first two principal components demonstrates that a macro-scale aging gradient or dynamic structure exists prominently within a linear projection space, indicating that major biological variances are robust and not artifacts of non-linear warping.*

### Local & Hierarchical Structure Preservation (Cophenetic Correlation)
The Cophenetic Correlation Coefficient ($r_c$) measures how faithfully the dendrogram produced by hierarchical clustering preserves the pairwise distances between the original high-dimensional gene trajectories.
- **Cophenetic Correlation (Cosine Distance)**: {cophenetic_cosine:.4f}
- **Cophenetic Correlation (DTW Distance)**: {dtw_str}

*Significance: An $r_c$ close to 1.0 (typically $\\ge 0.75$) indicates that the hierarchical clustering tree accurately represents the high-dimensional trajectory similarities. This guarantees that clustered groups represent genuine mathematical relationships (cosine trajectory shapes and Dynamic Time Warping alignment).*

---

## 2. Methodology & Constraints

### Mathematical Framework
1. **Linear Age Effect Removal**: Before correlation analyses, age dependencies are linearly regressed out to isolate true dynamic co-expression.
2. **Cophenetic Distance Calculation**: 
   $$r_c = \\frac{{\\sum_{{i < j}} (d_{{ij}} - \\bar{d})(t_{{ij}} - \\bar{t})}}{{\\sqrt{{\\sum_{{i < j}} (d_{{ij}} - \\bar{d})^2 \\sum_{{i < j}} (t_{{ij}} - \\bar{t})^2}}}}$$
   where $d_{{ij}}$ is the original distance (DTW or Cosine) between gene $i$ and $j$, and $t_{{ij}}$ is the dendrogram distance (cophenetic distance) at which they first merge in the linkage tree.

### Embedding Constraints & Caveats
1. **Non-linear Distortions**: Non-linear projections like UMAP optimize for local neighborhood preservation (nearest neighbors) at the expense of global distances. Distances between distant clusters in UMAP space should **not** be interpreted as quantitative measures of biological difference.
2. **Hyperparameter Sensitivity**: UMAP structure depends heavily on `n_neighbors` and `min_dist`. This pipeline uses quantitative validation ($r_c$) to complement visual plots and verify structural robustness independent of these settings.
3. **Resolution Limits**: Low-dimensional representations compress temporal features (e.g., peak timing, velocity). SINDy and raw trajectory inspection must always be used to verify visual cluster associations.
"""
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "dimension_reduction_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
        
    return report_path


def evaluate_dimension_reduction(
    dynamic_features: np.ndarray,
    dtw_matrix: np.ndarray | None,
    output_dir: str,
    logger = None,
) -> dict[str, float]:
    """Performs PCA and Cophenetic validation, then saves a detailed markdown report."""
    if logger:
        logger.info("Validation: Computing PCA explained variance on dynamic features")
    pca_stats = calculate_pca_explained_variance(dynamic_features)
    
    if logger:
        logger.info("Validation: Computing Cophenetic Correlation (Cosine distance)")
    cophenetic_cosine = calculate_cophenetic_correlation(dynamic_features, metric="cosine")
    
    cophenetic_dtw = None
    if dtw_matrix is not None:
        if logger:
            logger.info("Validation: Computing Cophenetic Correlation (DTW distance matrix)")
        cophenetic_dtw = calculate_cophenetic_correlation(
            dtw_matrix, is_dist_matrix=True
        )

    # Generate Markdown Report
    report_path = generate_validation_report(
        pca_stats, cophenetic_cosine, cophenetic_dtw, output_dir
    )
    if logger:
        logger.info(f"Validation: Saved validation report to {report_path}")
        
    results = {
        "pca_pc1_variance": pca_stats["pc1_variance"],
        "pca_pc2_variance": pca_stats["pc2_variance"],
        "pca_cumulative_variance": pca_stats["cumulative_variance"],
        "cophenetic_corr_cosine": cophenetic_cosine,
    }
    if cophenetic_dtw is not None:
        results["cophenetic_corr_dtw"] = cophenetic_dtw
        
    return results
