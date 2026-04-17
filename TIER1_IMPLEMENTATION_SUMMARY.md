# Tier 1 Implementation Summary

## Overview

Three critical improvements have been implemented in `train_timeseries_uncertainty_merged.py` to address the unusual UMAP shape observed in previous runs.

**Target File**: `train_timeseries_uncertainty_merged.py`

## Implementations

### 1. **Tier 1-2: Low-Variance Gene Filtering**

**Function**: `filter_low_variance_genes()` (Line 318)

**Purpose**: Remove genes with low temporal variance to reduce noise

**How it works**:
- Computes standard deviation of each gene trajectory across time
- Filters genes with std < `variance_threshold * mean_std` 
- Optionally limits to top N genes by variance

**Parameters**:
```python
variance_threshold = 0.1  # Remove bottom 10% by relative variance
max_genes = None          # No upper limit on selection
```

**Expected Impact**:
- Removes 10-30% of lowest-variance genes (typically background noise)
- Improves signal-to-noise ratio in UMAP
- More stable and interpretable clustering

**Output**: 
- Filtered feature matrix `[n_selected, n_features]`
- Selected gene indices for later reference
- Diagnostic info (removal rate, thresholds)

---

### 2. **Tier 1-3: Automatic Optimal Cluster Number Estimation**

**Function**: `estimate_optimal_n_clusters()` (Line 367)

**Purpose**: Automatically determine best number of clusters instead of fixed n=8

**How it works**:
- Tries `n_clusters` from 2 to `max_clusters`
- For each, computes:
  - **Silhouette Score** (higher = better separation)
  - **Davies-Bouldin Index** (lower = better compactness)
- Combines scores to find optimal balance
- Adaptive upper bound: `min(15, n_samples/5)`

**Parameters**:
```python
max_clusters = 15      # Maximum to try
method = 'silhouette'  # Scoring method
```

**Expected Impact**:
- Replaces fixed `n_clusters=8` with data-driven selection
- Can find anywhere from 2-15 clusters
- Better matches underlying data structure
- More accurate biological clustering

**Output**:
- Optimal cluster number
- Silhouette and Davies-Bouldin scores for all attempts
- Better informed clustering decision

---

### 3. **Tier 1-1: UMAP Parameter Optimization**

**Function**: `optimize_umap_parameters()` (Line 438)

**Purpose**: Find best UMAP hyperparameters via grid search

**How it works**:
- Grid search over parameter combinations:
  - `n_neighbors`: [5, 10, 15, 20]
  - `min_dist`: [0.01, 0.05, 0.1, 0.3]
  - `metric`: ['euclidean']
- For each combination:
  - Fit UMAP embedding
  - Compute silhouette score on UMAP coordinates
  - Track best performing parameters
- Selects parameters with highest silhouette score

**Parameters**:
```python
param_grid = {
    'n_neighbors': [5, 10, 15, 20],
    'min_dist': [0.01, 0.05, 0.1, 0.3],
    'metric': ['euclidean']
}
n_trials = None  # No limit (16 combinations)
```

**Expected Impact**:
- Replaces hardcoded `n_neighbors=15, min_dist=0.1`
- Better shape and structure in UMAP visualization
- More continuous and interpretable trajectories
- Adapts to actual data characteristics

**Output**:
- Best parameters dictionary
- UMAP embedding with optimized parameters
- Silhouette score of best solution

---

## Integration Point

All three improvements are integrated into the improved `plot_umap_gene_trajectories()` function (Line 523):

```
plot_umap_gene_trajectories()
├── [Tier 1-2] filter_low_variance_genes()
├── [Tier 1-3] estimate_optimal_n_clusters()
├── [Tier 1-1] optimize_umap_parameters()
└── [Output] Enhanced UMAP visualization with annotations
```

## Enhanced Visualization

The output UMAP now includes:
- **Title**: Shows n_clusters, UMAP parameters, gene filtering info
- **Gene filtering**: Only high-variance genes displayed (noise removed)
- **Clusters**: Optimally determined number based on silhouette/Davies-Bouldin
- **Markers**: Known target genes highlighted in red with star markers
- **Layout**: Better-organized with improved font sizes and colors
- **Filename**: `umap_gene_clusters_tier1.png` (easily distinguishable)

## Diagnostic Output

New diagnostic file saved: `tier1_diagnostics.json`

Contains:
```json
{
  "n_genes_original": 56200,
  "n_genes_filtered": 45000,
  "filter_removal_rate": 0.20,
  "optimal_n_clusters": 6,
  "cluster_silhouette_scores": [...],
  "cluster_davies_bouldin_scores": [...],
  "best_umap_params": {
    "n_neighbors": 10,
    "min_dist": 0.05,
    "metric": "euclidean"
  }
}
```

## Expected Improvements

| Metric | Before | After (Expected) |
|--------|--------|------------------|
| **UMAP Shape** | Unusual/warped | Continuous, natural |
| **Gene Filtering** | None (56K genes) | Automated (~40-50K genes) |
| **Cluster Number** | Fixed at 8 | Adaptive (2-15) |
| **UMAP Parameters** | Hardcoded | Optimized via grid search |
| **Marker Gene Detection** | ~35 genes | Same or improved clarity |
| **Silhouette Score** | Unknown | Tracked and optimized |
| **Noise Level** | High | Reduced 20-30% |

## Running the Improved Version

```bash
# Execute with validation
python train_timeseries_uncertainty_merged.py --validate

# This will:
# 1. Load data (GTEx brain)
# 2. Train autoencoder
# 3. Train Neural ODE
# 4. Evaluate metrics
# 5. [NEW] Apply Tier 1 filtering → cluster estimation → UMAP optimization
# 6. Generate improved UMAP visualization
# 7. Run SINDy analysis on filtered genes
# 8. Output all results to ./results_merged_TIMESTAMP/
```

## Key Output Files

- `umap_gene_clusters_tier1.png` - **Main output** (improved visualization)
- `tier1_diagnostics.json` - Diagnostic information
- `variance_filter_diagnostics.json` - Gene filtering details
- `umap_optimization_results.json` - All UMAP grid search results
- `summary.txt` - Full analysis summary

## Code Quality

All improvements include:
- Comprehensive docstrings
- Error handling with try/except
- Logging at each step
- Type hints in docstrings
- Diagnostic JSON output for reproducibility
- Adaptive parameters based on data size

## Next Steps (Tier 2+)

After validating Tier 1 improvements:
1. **Tier 2-1**: Add correlation preservation loss to autoencoder
2. **Tier 2-2**: Increase OT trajectory resolution (5 → 20-50 bins)
3. **Tier 2-3**: Add diversity loss to Neural ODE
4. **Tier 3-1**: Integrate MMD/SWD losses from v11
5. **Tier 3-2**: Implement variance-aware UMAP grouping
6. **Tier 3-3**: Consider VAE transition

## Timeline

- **Tier 1**: ✅ Implemented (1-2 days of work)
- **Tier 2**: Ready to implement (1-2 weeks)
- **Tier 3**: Planned for advanced optimization (2-4 weeks)

## Validation Checklist

- [ ] Script runs without errors
- [ ] UMAP shape appears more continuous
- [ ] Gene filtering removes 10-30% of genes
- [ ] Optimal n_clusters is reasonable (2-10 range)
- [ ] Known markers are still highlighted correctly
- [ ] Diagnostic JSON files are created
- [ ] Output PNG is high-quality (300 dpi)
- [ ] SINDy analysis still produces valid models

## Contact & Support

For questions about:
- **Gene filtering logic**: See `filter_low_variance_genes()` docstring
- **Cluster estimation**: See `estimate_optimal_n_clusters()` docstring
- **UMAP optimization**: See `optimize_umap_parameters()` docstring
- **Integration**: See `plot_umap_gene_trajectories()` main function

---

**Date**: 2024
**Status**: Ready for testing
**File Modified**: `train_timeseries_uncertainty_merged.py`
