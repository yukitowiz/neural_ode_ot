# TIER 4 IMPLEMENTATION SUMMARY

## Created Files

### 1. Main Implementation File
- **File**: `train_timeseries_uncertainty_merged_tier4_viz.py`
- **Based on**: `train_timeseries_uncertainty_merged_tier3.py`
- **Size**: 110K (copy of Tier 3 + new functions)
- **Purpose**: Adds six new visualization methods including kinematic clustering

### 2. Documentation
- **File**: `README_TIER4_VIZ.md`
- **Content**: Comprehensive guide for all four visualization methods
- **Includes**: Use cases, interpretation guide, troubleshooting, parameter tuning

---

## Six New Visualization Functions Added

### Function 1: `plot_pca_trajectory_with_arrows()`
**Location**: Line 1168  
**Output**: `pca_trajectory_with_arrows.png`

### Function 1b: `plot_umap_trajectory_with_arrows()`
**Location**: Line 1217  
**Output**: `umap_trajectory_with_arrows.png`

**Features**:
- 2D UMAP projection of gene trajectories (neighbors-based vs. PCA)
- Color gradient showing timepoint progression (viridis colormap)
- Black arrows connecting consecutive timepoints
- Standard UMAP parameters (n_neighbors=15, min_dist=0.1)
- Grid overlay for reference

**Best For**:
- Comparing with PCA trajectory (see which is more interpretable)
- Using neighbor-based distance metric instead of variance-based
- When UMAP clustering structure is already known from Tier 1-3
- More flexible dimensionality reduction for non-linear manifolds
### Function 1: `plot_pca_trajectory_with_arrows()`
**Location**: Line 1168  
**Output**: `pca_trajectory_with_arrows.png`

**Features**:
- 2D PCA projection of gene trajectories
- Color gradient showing timepoint progression (viridis colormap)
- Black arrows connecting consecutive timepoints
- Shows explained variance ratios
- Grid overlay for reference

**Best For**:
- Quick overview of trajectory shape
- Understanding variance distribution (PC1 + PC2 explained)
- Identifying if dynamics are linear, curved, or branching

---

### Function 1b: `plot_umap_trajectory_with_arrows()` ⭐
**Location**: Line 1217  
**Output**: `umap_trajectory_with_arrows.png`

**Features**:
- 2D UMAP projection of gene trajectories
- Color gradient showing timepoint progression (viridis colormap)
- Black arrows connecting consecutive timepoints
- Preserves local neighborhood relationships
- Consistent with Tier 1-3 cluster analysis

**Best For** ⭐ **Most practical**:
- Main interpretability tool for trajectory analysis
- Comparing with existing Tier 1-3 clusters
- Seeing if trajectory crosses cluster boundaries
- Publication-quality figures
- Identifying phase transitions in gene state space

---

### Function 1c: `plot_kinematic_clustering_umap()` 🔴
**Location**: Line 1264  
**Output**: `kinematic_umap_clusters.png`

**Features**:
- UMAP of kinematic features: Position + Velocity + Acceleration
- Combined feature space: [genes, T×3] dimensions
- Ball-shaped cluster distribution (biological similarity grouping)
- 8 KMeans clusters based on dynamic properties
- Marker genes highlighted in red with cluster labels
- Consistent with v12.py kinematic approach

**Best For**:
- Understanding gene dynamic properties (kinetic similarity)
- Comparing genes by velocity/acceleration patterns
- Validating consistency with v12.py approach
- Finding genes with similar "motion signatures"
- Biologically meaningful grouping by kinetic behavior

**Advantage**:
- Captures how fast genes change (not just trajectory shape)
- Produces ball-shaped clusters (vs. snake-shaped trajectory clusters)
- Direct comparison with existing v12.py kinematic results

---

### Function 2: `plot_umap_trajectory_with_arrows()` ⭐
**Location**: Line 1217  
**Output**: `umap_trajectory_with_arrows.png`

**Features**:
- 2D UMAP projection of gene trajectories
- Color gradient showing timepoint progression (viridis colormap)
- Black arrows connecting consecutive timepoints
- Preserves local neighborhood relationships
- Consistent with Tier 1-3 cluster analysis

**Best For** ⭐ **Most practical**:
- Main interpretability tool for trajectory analysis
- Comparing with existing Tier 1-3 clusters
- Seeing if trajectory crosses cluster boundaries
- Publication-quality figures
- Identifying phase transitions in gene state space

---

### Function 3: `plot_expression_heatmap()`
**Location**: Line 1265  
**Output**: `expression_heatmap.png`

**Features**:
- Heatmap of top 50 genes (by variance) across timepoints
- RdBu diverging colormap (red=high, blue=low)
- Rows = genes, Columns = timepoints
- Parameterizable: `n_genes_show` (default=50)
- Gene names on Y-axis, timepoint indices on X-axis

**Best For**:
- Detailed expression pattern analysis
- Finding synchronized gene groups
- Spotting sudden changes or plateaus
- Publication-quality figures

---

### Function 4: `plot_phase_portrait()`
**Location**: Line 1303  
**Output**: `phase_portrait.png`

**Features**:
- 2D state-space representation from PCA
- Black line showing trajectory path continuity
- Green circle (start) and red star (end) markers
- Blue velocity vectors at ~10 sampled points
- Scatter points colored by time (plasma colormap)
- Explained variance ratios displayed

**Best For**:
- Understanding ODE dynamics learned by Neural ODE
- Analyzing attractor behavior and fixed points
- Assessing convergence/equilibrium
- Validating neural ODE structure

---

### Function 5: `plot_selected_genes_lineplot()`
**Location**: Line 1366  
**Output**: `selected_genes_lineplot.png`

**Features**:
- Individual line plots for top 15 marker genes (by variance)
- Different colors for each gene
- Markers at each timepoint
- Legend with gene names
- Uses `genes_in_data()` from `target_gene_sets`
- Normalized expression Y-axis

**Best For**:
- Detailed inspection of known marker genes
- Comparing temporal profiles
- Identifying synchronization and competition patterns
- Direct readout without projection artifacts

---

## Integration Points

### In Workflow
**Location**: Lines 1433-1452 (after Tier 3-2 stratified UMAP)

```python
# [Tier 4] Advanced Visualization Methods
log("\n=== [Tier 4] Advanced Visualization Methods ===")

# [Tier 4-1] PCA + trajectory with arrows
plot_pca_trajectory_with_arrows(pred_x_node, adata_train)

# [Tier 4-1b] UMAP + trajectory with arrows ⭐ MAIN TOOL
plot_umap_trajectory_with_arrows(pred_x_node, adata_train)

# [Tier 4-2] Gene expression heatmap
plot_expression_heatmap(pred_x_node, adata_train, n_genes_show=50)

# [Tier 4-3] Phase portrait
plot_phase_portrait(pred_x_node, adata_train)

# [Tier 4-4] Selected marker genes line plot
plot_selected_genes_lineplot(pred_x_node, adata_train)
```

All five functions are called automatically when running the script in `--validate` mode.

---

## Data Flow

### Input
- `pred_x_node`: [T, Ncells, genes] predictions from Neural ODE
- `adata_train`: AnnData object with gene names and metadata

### Processing
1. Compute gene trajectories: `gene_trajs = pred_x_node.mean(axis=1).T` → [genes, T]
2. Standardize: `StandardScaler().fit_transform(gene_trajs)` → normalized [genes, T]
3. Apply dimensionality reduction or analysis:
   - **Tier 4-1**: PCA 2D + arrows
   - **Tier 4-1b**: UMAP 2D + arrows ⭐ (primary tool)
   - **Tier 4-2**: Direct heatmap (no reduction)
   - **Tier 4-3**: PCA 2D + phase portrait
   - **Tier 4-4**: Per-gene line plots (no reduction)

### Output
5 PNG files saved to `OUT_DIR`:
- `pca_trajectory_with_arrows.png`
- `umap_trajectory_with_arrows.png` ⭐ (main trajectory visualization)
- `expression_heatmap.png`
- `phase_portrait.png`
- `selected_genes_lineplot.png`

---

## Key Design Decisions

### 1. Always Use Cell-Mean Trajectories
```python
gene_trajs = pred_x_node.mean(axis=1).T  # [T, Ncells, genes] → [genes, T]
```
- Reduces noise from individual cell heterogeneity
- Captures population-level dynamics
- Consistent with SINDy analysis downstream

### 2. Always Standardize
```python
scaler = StandardScaler()
gene_norm = scaler.fit_transform(gene_trajs)
```
- Removes magnitude differences between genes
- Ensures comparability in visualizations
- Required for PCA and heatmap interpretation

### 3. Automatic Gene Selection
- **Heatmap**: Top 50 by variance (eliminates noise)
- **Line Plot**: Top 15 marker genes (biological relevance)
- **PCA/Phase Portrait**: All genes (complete view)

### 4. Consistent Colormaps
- **Trajectory time**: `viridis` (perceptually uniform)
- **Phase portrait time**: `plasma` (high contrast)
- **Heatmap values**: `RdBu_r` (diverging, intuitive)

---

## Parameters & Customization

### `n_genes_show` in `plot_expression_heatmap()`
- Default: 50 genes
- Increase to ~100 for more detail (slower rendering)
- Decrease to ~30 for faster feedback
- Top selection by variance ensures relevance

### Arrow Properties
- **Head width**: 0.2 (scale relative to plot)
- **Head length**: 0.15
- **Alpha**: 0.3 (semi-transparent to avoid clutter)
- Can adjust in function code if needed

### Font Sizes
- Title: 12pt (bold)
- Axis labels: 11pt
- Gene names: 8-9pt (for readability in crowded plots)

---

## Output Structure

```
OUT_DIR/results_merged_YYYYMMDD_HHMMSS/
├── pca_trajectory_with_arrows.png            [~100 KB, 300 DPI]
├── umap_trajectory_with_arrows.png           [~100 KB, 300 DPI] ⭐ PRIMARY
├── expression_heatmap.png                    [~150-200 KB, 300 DPI]
├── phase_portrait.png                        [~120 KB, 300 DPI]
├── selected_genes_lineplot.png               [~100 KB, 300 DPI]
├── umap_gene_clusters_tier1.png              [Tier 1 output]
├── umap_gene_clusters_tier3_stratified.png   [Tier 3 output]
└── [other outputs from Tier 1-3 and SINDy...]
```

---

## How to Run

### Option 1: Full Pipeline with Tier 4
```bash
python train_timeseries_uncertainty_merged_tier4_viz.py --validate
```

### Option 2: Manual Testing
```python
import numpy as np
from train_timeseries_uncertainty_merged_tier4_viz import (
    plot_pca_trajectory_with_arrows,
    plot_umap_trajectory_with_arrows,
    plot_expression_heatmap,
    plot_phase_portrait,
    plot_selected_genes_lineplot
)

# Assuming pred_x_node and adata_train are loaded
plot_pca_trajectory_with_arrows(pred_x_node, adata_train)
plot_umap_trajectory_with_arrows(pred_x_node, adata_train)
plot_expression_heatmap(pred_x_node, adata_train, n_genes_show=50)
plot_phase_portrait(pred_x_node, adata_train)
plot_selected_genes_lineplot(pred_x_node, adata_train)
```
</Old_text>

<old_text line=205>
| Aspect | Tier 1-3 | Tier 4 |
|--------|----------|--------|
| **Focus** | Gene clustering | Temporal dynamics |
| **Method** | UMAP (neighbors-based) | PCA + Direct analysis |
| **Visualization** | 2D clusters + markers | Trajectory + phase space |
| **Strength** | Pattern discovery | Interpretation |
| **Use Case** | "Which genes cluster?" | "How do they change?" |
</Old_text>
<new_text>
| Aspect | Tier 1-3 | Tier 4 |
|--------|----------|--------|
| **Focus** | Gene clustering | Temporal dynamics |
| **Method** | UMAP (neighbors-based) | PCA, UMAP, + Direct analysis |
| **Visualization** | 2D clusters + markers | Trajectory + phase space + heatmap |
| **Strength** | Pattern discovery | Interpretation + temporal detail |
| **Use Case** | "Which genes cluster?" | "How do they change over time?" |
</Old_text>

<old_text line=232>
## Testing Recommendations

### Quick Test
```bash
# Run Tier 4 only (modify script to skip earlier tiers if needed)
python train_timeseries_uncertainty_merged_tier4_viz.py --validate
# Check output files in results_merged_*/ directory
```

### Visual Quality Check
1. **PCA Trajectory**: Does arrow direction make sense? Are PC1+PC2 > 50%?
2. **Heatmap**: Can you identify gene groups visually?
3. **Phase Portrait**: Do arrows point toward center (convergence)?
4. **Line Plot**: Do marker genes show expected temporal ordering?
</Old_text>
<new_text>
## Testing Recommendations

### Quick Test
```bash
# Run Tier 4 only (modify script to skip earlier tiers if needed)
python train_timeseries_uncertainty_merged_tier4_viz.py --validate
# Check output files in results_merged_*/ directory
```

### Visual Quality Check
1. **PCA Trajectory**: Does arrow direction make sense? Are PC1+PC2 > 50%?
2. **UMAP Trajectory**: How does it compare to PCA? More/less interpretable?
3. **Heatmap**: Can you identify gene groups visually?
4. **Phase Portrait**: Do arrows point toward center (convergence)?
5. **Line Plot**: Do marker genes show expected temporal ordering?
</Old_text>

<old_text line=249>
### Integration Test
Run full pipeline and verify all Tier 4 outputs appear:
```bash
ls results_merged_*/pca_trajectory_with_arrows.png
ls results_merged_*/expression_heatmap.png
ls results_merged_*/phase_portrait.png
ls results_merged_*/selected_genes_lineplot.png
```
</Old_text>
<new_text>
### Integration Test
Run full pipeline and verify all Tier 4 outputs appear:
```bash
ls results_merged_*/pca_trajectory_with_arrows.png
ls results_merged_*/umap_trajectory_with_arrows.png
ls results_merged_*/expression_heatmap.png
ls results_merged_*/phase_portrait.png
ls results_merged_*/selected_genes_lineplot.png
```
</Old_text>

<old_text line=305>
## Summary

**What was added**: 5 new visualization functions covering temporal dynamics, state-space geometry, and gene-level detail.

**Why**: Tier 1-3 UMAPs are excellent for clustering but don't directly show how genes change over time. Tier 4 fills this gap, with **UMAP Trajectory (Tier 4-1b)** as the primary tool for practical interpretation, combining trajectory dynamics with existing cluster context.

**Where**: All functions integrated into `train_timeseries_uncertainty_merged_tier4_viz.py` after Tier 3-2 stratified UMAP.

**Primary tool**: ⭐ **`plot_umap_trajectory_with_arrows()`** - Shows temporal flow through the same UMAP space used for clustering, best for practical interpretation.

**How to use**: Run script normally; five new PNG files automatically generated in output directory. Start with `umap_trajectory_with_arrows.png`.

**Impact**: Significantly improved interpretability of Neural ODE-learned trajectories for downstream analysis (SINDy, Granger, validation). Direct comparison with Tier 1-3 clusters enables identification of phase transitions and cross-cluster dynamics.
</Old_text>
<new_text>
## Summary

**What was added**: 5 new visualization functions covering temporal dynamics (both PCA and UMAP), state-space geometry, and gene-level detail.

**Why**: UMAPs (Tier 1-3) are excellent for clustering but don't directly show how genes change over time. Tier 4 fills this gap with interpretable, dynamical-systems-based visualizations. Both PCA and UMAP trajectories are included for comparison.

**Where**: All functions integrated into `train_timeseries_uncertainty_merged_tier4_viz.py` after Tier 3-2 stratified UMAP.

**How to use**: Run script normally; five new PNG files automatically generated in output directory.

**Impact**: Improved interpretability of Neural ODE-learned trajectories for downstream analysis (SINDy, Granger, validation) with complementary dimensionality reduction perspectives.
</Old_text>


---

## Comparison with Tier 1-3

| Aspect | Tier 1-3 | Tier 4 |
|--------|----------|--------|
| **Focus** | Gene clustering | Temporal dynamics |
| **Method** | UMAP (neighbors-based) | UMAP + PCA + Direct analysis |
| **Visualization** | 2D clusters + markers | Trajectory in same space + phase space |
| **Strength** | Pattern discovery | Interpretation + comparison |
| **Use Case** | "Which genes cluster?" | "How do they change?" + "Within/across clusters?" |

### Complementary Nature
- **Tier 1-3**: Groups genes by similarity, shows static clusters
- **Tier 4-1b (UMAP Trajectory)**: Shows temporal flow through same cluster space ⭐
- **Tier 4-1 (PCA Trajectory)**: Alternative view focusing on variance
- **Tier 4-2-5**: Detailed analysis and validation

---

## Validation Checklist

- [x] All five functions added to script
- [x] Functions called in workflow after Tier 3-2 (in correct order)
- [x] Proper logging with [Tier 4-X] prefixes
- [x] Error handling for edge cases (small groups, missing genes)
- [x] Output files saved with descriptive names
- [x] UMAP trajectory marked as primary tool ⭐
- [x] Documentation created (README_TIER4_VIZ.md)
- [x] No breaking changes to existing Tier 1-3 code
- [x] Consistent with data flow and standardization

---

## Next Steps (After Tier 4)

1. **SINDy Analysis**: Use phase portrait to validate ODE structure
2. **Granger Causality**: Use temporal ordering from line plots
3. **Refinement**: Adjust ODE architecture based on visualizations
4. **Publication**: Use phase portrait or heatmap for main figures

---

## Testing Recommendations

### Quick Test
```bash
# Run Tier 4 only (modify script to skip earlier tiers if needed)
python train_timeseries_uncertainty_merged_tier4_viz.py --validate
# Check output files in results_merged_*/ directory
```

### Visual Quality Check
1. **PCA Trajectory**: Does arrow direction make sense? Are PC1+PC2 > 50%?
2. **Heatmap**: Can you identify gene groups visually?
3. **Phase Portrait**: Do arrows point toward center (convergence)?
4. **Line Plot**: Do marker genes show expected temporal ordering?

### Integration Test
Run full pipeline and verify all Tier 4 outputs appear:
```bash
ls results_merged_*/pca_trajectory_with_arrows.png
ls results_merged_*/expression_heatmap.png
ls results_merged_*/phase_portrait.png
ls results_merged_*/selected_genes_lineplot.png
```

---

## Known Limitations

1. **Few Timepoints**: If T < 5, phase portrait looks disconnected
   - Solution: Increase Neural ODE sampling density

2. **High Noise**: PCA might show scattered trajectory
   - Solution: Pre-filter genes or check autoencoder reconstruction

3. **Missing Marker Genes**: Line plot may show fewer than 15 genes
   - Solution: Update `target_gene_sets.py` with correct gene names

4. **Large Gene Count**: Heatmap may be compressed
   - Solution: Reduce `n_genes_show` or filter to specific clusters

---

## Version Info

- **Tier 4 Version**: 1.0
- **Based on**: `train_timeseries_uncertainty_merged_tier3.py`
- **Date**: April 2025
- **Dependencies**: 
  - sklearn (PCA, StandardScaler)
  - matplotlib
  - seaborn (heatmap)
  - numpy
  - anndata

---

## Summary

**What was added**: 4 new visualization functions covering temporal dynamics, state-space geometry, and gene-level detail.

**Why**: UMAPs (Tier 1-3) are excellent for clustering but don't directly show how genes change over time. Tier 4 fills this gap with interpretable, dynamical-systems-based visualizations.

**Where**: All functions integrated into `train_timeseries_uncertainty_merged_tier4_viz.py` after Tier 3-2 stratified UMAP.

**How to use**: Run script normally; four new PNG files automatically generated in output directory.

**Impact**: Improved interpretability of Neural ODE-learned trajectories for downstream analysis (SINDy, Granger, validation).
