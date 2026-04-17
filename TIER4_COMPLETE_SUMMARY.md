# TIER 4: Complete Summary - Advanced Visualization Methods

## Overview

Tier 4 adds **6 complementary visualization methods** to understand gene expression trajectories from Neural ODE models. These methods work alongside existing Tier 1-3 UMAP clustering to reveal both **temporal dynamics** and **kinetic properties** of gene expression.

---

## Six Visualization Methods

### ✅ Method 1: PCA Trajectory with Arrows
**File**: `pca_trajectory_with_arrows.png`
- **What**: 2D PCA projection showing temporal flow with arrows
- **Input**: Gene trajectories [genes, T]
- **View**: Variance-based dimensionality reduction
- **Use**: Quick overview; verify PC1+PC2 explains >50%

### ✅ Method 1b: UMAP Trajectory with Arrows ⭐ PRIMARY
**File**: `umap_trajectory_with_arrows.png`
- **What**: 2D UMAP projection showing temporal flow (same space as Tier 1-3)
- **Input**: Gene trajectories [genes, T]
- **View**: Neighbor-based dimensionality reduction
- **Use**: **Most practical**; compare with Tier 1-3 clusters; see if trajectory crosses boundaries
- **Why Primary**: Combines trajectory dynamics with existing cluster context

### ✅ Method 1c: Kinematic Clustering UMAP 🔴 NEW
**File**: `kinematic_umap_clusters.png`
- **What**: UMAP of kinematic features (Position + Velocity + Acceleration)
- **Input**: Kinematic features [genes, T×3]
- **Processing**: 
  ```
  x_traj = pred_x_mean.T                    # Position
  v_traj = np.gradient(x_traj, axis=1)      # Velocity
  a_traj = np.gradient(v_traj, axis=1)      # Acceleration
  features = np.hstack([x_traj, v_traj, a_traj])
  ```
- **Output**: 8 KMeans clusters, ball-shaped distribution
- **Use**: Understand gene dynamic properties; validate v12.py approach
- **Why Different**: Shows *kinetic similarity* not *temporal flow*
  - **Trajectory UMAPs (1b)**: Snake-shaped (time flows along trajectory)
  - **Kinematic UMAP (1c)**: Ball-shaped (genes grouped by speed/acceleration)

### ✅ Method 2: Expression Heatmap
**File**: `expression_heatmap.png`
- **What**: Heatmap of top 50 genes across timepoints (RdBu colormap)
- **Input**: Gene trajectories [genes, T], filtered by variance
- **Use**: Find synchronized gene groups; spot sudden changes

### ✅ Method 3: Phase Portrait
**File**: `phase_portrait.png`
- **What**: State-space visualization with velocity vectors
- **Input**: Gene trajectories → PCA 2D + velocity arrows
- **Features**: Start (green), End (red), Flow arrows (blue)
- **Use**: Validate ODE dynamics; check for equilibrium

### ✅ Method 4: Marker Gene Line Plot
**File**: `selected_genes_lineplot.png`
- **What**: Individual line plots of top 15 marker genes
- **Input**: Marker genes from `target_gene_sets`
- **Use**: Verify temporal ordering; identify synchronization

---

## Data Flow & Key Insight

```
Neural ODE predictions: pred_x_node [T, Ncells, genes]
                            ↓
                     Mean over cells
                            ↓
               Gene trajectories [genes, T]
                            ↓
        ┌──────────────────┬──────────────────┬──────────────────┐
        ↓                  ↓                  ↓                  ↓
   [Trajectory]      [Trajectory]       [Kinematic]        [Heatmap]
   PCA view          UMAP view          (Pos+Vel+Acc)      Direct
   (1)                (1b) ⭐             (1c) 🔴            (2)
   Snake-shaped      Snake-shaped       Ball-shaped        Pattern
   (variance)        (neighbors)        (dynamics)         (time×gene)
```

---

## Quick Comparison Table

| Method | Shape | Focus | Use Case |
|--------|-------|-------|----------|
| **PCA Trajectory** | Snake | Variance | Quick check |
| **UMAP Trajectory ⭐** | Snake | Neighbors + Tier 1-3 context | **Best for interpretation** |
| **Kinematic 🔴** | Ball | Dynamic properties | Validate v12.py, find similar genes |
| **Heatmap** | Grid | Time×Gene patterns | Find synchronized groups |
| **Phase Portrait** | Curve | ODE dynamics | Validate Neural ODE |
| **Line Plot** | Lines | Marker genes | Direct validation |

---

## Execution Order in Pipeline

```python
# All run automatically in --validate mode
log("=== [Tier 4] Advanced Visualization Methods ===")

plot_pca_trajectory_with_arrows(pred_x_node, adata_train)
# → pca_trajectory_with_arrows.png

plot_umap_trajectory_with_arrows(pred_x_node, adata_train)
# → umap_trajectory_with_arrows.png

plot_kinematic_clustering_umap(pred_x_node, adata_train)
# → kinematic_umap_clusters.png (NEW!)

plot_expression_heatmap(pred_x_node, adata_train)
# → expression_heatmap.png

plot_phase_portrait(pred_x_node, adata_train)
# → phase_portrait.png

plot_selected_genes_lineplot(pred_x_node, adata_train)
# → selected_genes_lineplot.png
```

---

## Output Files

All 6 PNGs saved in `OUT_DIR/results_merged_YYYYMMDD_HHMMSS/`:

```
✅ pca_trajectory_with_arrows.png            [~100 KB]
✅ umap_trajectory_with_arrows.png           [~100 KB] ← PRIMARY
✅ kinematic_umap_clusters.png               [~100 KB] ← NEW (v12.py style)
✅ expression_heatmap.png                    [~150 KB]
✅ phase_portrait.png                        [~120 KB]
✅ selected_genes_lineplot.png               [~100 KB]
```

---

## Why 6 Methods, Not Just 1?

Different questions need different visualizations:

1. **"How much variance is explained?"** → PCA Trajectory
2. **"Do genes follow Tier 1-3 clusters?"** → UMAP Trajectory ⭐
3. **"Which genes are kinetically similar?"** → Kinematic UMAP 🔴
4. **"Which genes turn on/off together?"** → Heatmap
5. **"Is the learned ODE reasonable?"** → Phase Portrait
6. **"Do known markers follow expectations?"** → Line Plot

---

## Recommended Workflow

```
Step 1: Run full pipeline
        python train_timeseries_uncertainty_merged_tier4_viz.py --validate

Step 2: Start with UMAP Trajectory (umap_trajectory_with_arrows.png)
        - Compare with Tier 1-3 clusters
        - Do arrows cross cluster boundaries?

Step 3: Check PCA Trajectory (pca_trajectory_with_arrows.png)
        - Is PC1+PC2 > 50%?
        - How does it differ from UMAP?

Step 4: Compare Kinematic UMAP (kinematic_umap_clusters.png)
        - Are biologically similar genes co-clustered?
        - Does this match v12.py results?

Step 5: Use Heatmap to find specific patterns

Step 6: Validate with Phase Portrait and Line Plot

Step 7: Feed findings to SINDy/Granger analysis
```

---

## Key Implementation Details

### Kinematic Features (NEW in 1c)
```python
# Same as v12.py approach
x_traj = pred_x_mean.T                # [genes, T]
v_traj = np.gradient(x_traj, axis=1)  # [genes, T]
a_traj = np.gradient(v_traj, axis=1)  # [genes, T]
kinematic = np.hstack([x_traj, v_traj, a_traj])  # [genes, 3T]
```

### Standardization (All methods)
```python
scaler = StandardScaler()
normalized = scaler.fit_transform(data)
```

### UMAP Parameters (All UMAP methods)
- `n_neighbors=15` (balanced local-global)
- `min_dist=0.1` (moderate spacing)
- `metric='euclidean'`
- `random_state=42` (reproducible)

### KMeans (Kinematic UMAP only)
- `n_clusters=8` (biological clusters)
- `random_state=42`
- `n_init=5` (robust initialization)

---

## File Locations in Code

| Function | File | Line | Output |
|----------|------|------|--------|
| `plot_pca_trajectory_with_arrows()` | tier4_viz.py | 1168 | pca_trajectory_with_arrows.png |
| `plot_umap_trajectory_with_arrows()` | tier4_viz.py | 1217 | umap_trajectory_with_arrows.png |
| `plot_kinematic_clustering_umap()` | tier4_viz.py | 1264 | kinematic_umap_clusters.png ⭐ NEW |
| `plot_expression_heatmap()` | tier4_viz.py | 1337 | expression_heatmap.png |
| `plot_phase_portrait()` | tier4_viz.py | 1373 | phase_portrait.png |
| `plot_selected_genes_lineplot()` | tier4_viz.py | 1436 | selected_genes_lineplot.png |

Workflow integration: Line 1505-1520

---

## Interpretation Examples

### Example 1: "Genes follow Tier 1-3 clusters"
**UMAP Trajectory**: Arrow flow stays within one cluster region
→ Indicates coordinated gene program; no cross-cluster transitions

### Example 2: "Genes cross cluster boundaries"
**UMAP Trajectory**: Arrows jump between distant cluster regions
→ Indicates phase transition; genes switch between programs

### Example 3: "Kinetically similar genes"
**Kinematic UMAP**: Neuronal genes (NTRK2, HOMER1) cluster together
→ Similar velocity/acceleration patterns → likely co-regulated

### Example 4: "Synchronization detected"
**Heatmap**: Vertical band of red across multiple genes at timepoint T
→ Genes co-activated at same moment → check for common regulators

---

## Benefits Over Single Visualization

- **PCA alone**: Biased by high-variance genes
- **UMAP alone**: Loses variance information
- **Trajectory alone**: Misses kinetic properties
- **Heatmap alone**: No dimensionality reduction
- **Phase portrait alone**: Abstract, hard to interpret genes
- **Line plot alone**: Can't see full picture

**Tier 4 solution**: 6 complementary views → comprehensive understanding

---

## Backward Compatibility

✅ **All existing Tier 1-3 plots still generated**:
- `umap_gene_clusters_tier1.png`
- `umap_gene_clusters_tier3_stratified.png`

✅ **All existing SINDy outputs still generated**

✅ **Only ADDED new files** (no deletion/overwrite)

---

## Version Info

- **Tier 4 Version**: 2.0 (with Kinematic Clustering)
- **Main File**: `train_timeseries_uncertainty_merged_tier4_viz.py`
- **Size**: ~110 KB
- **New Functions**: 6 total (added `plot_kinematic_clustering_umap()`)
- **Date**: April 2025

---

## Quick Start

```bash
# Full pipeline with all Tier 4 visualizations
python train_timeseries_uncertainty_merged_tier4_viz.py --validate

# Check output
ls results_merged_*/tier4_viz_output/
```

All 6 PNG files generated automatically ✅
