# Methodology Comparison: v12.py vs merged_tier4_viz.py

## Kinematic Ablation Note

Acceleration is treated as an ablation target in both scripts. The comparison should be read as:
- position only: baseline static expression
- position + velocity: first-order kinematics
- position + velocity + acceleration: full kinematic model

This is important because acceleration is not yet a universally established biological feature. Its value should be justified by empirical improvement in separation, stability, or interpretability rather than assumed a priori.

## Executive Summary

| Aspect | v12.py | merged_tier4_viz.py |
|--------|--------|-------------------|
| **Primary Goal** | Kinematic gene profiling + SDE modeling | Neural ODE + OT trajectory learning + visualization |
| **Core Innovation** | Kinematic clustering (pos+vel+acc) | 6-method visualization suite + Tier 4 |
| **ODE Type** | SDE (Stochastic) | Neural ODE (Deterministic) |
| **Trajectory Smoothing** | Inherent in SDE | Optimal Transport interpolation |
| **Output Focus** | Marker gene ranking + uncertainty bands | Comprehensive trajectory understanding |
| **Scalability** | Medium (~500-1000 genes) | High (~5000+ genes) |
| **Uncertainty Quantification** | MC Dropout + SDE sampling | Deterministic + optional uncertainty |

---

## I. Input Data Processing

### v12.py
```
Raw scRNA-seq counts
       ↓
Log-transform + normalize (scanpy)
       ↓
Select marker genes
       ↓
Compute kinematic features (pos, vel, acc)
       ↓
Ablation:
  - pos only
  - pos + vel
  - pos + vel + acc
       ↓
UMAP clustering on kinematic space
```

### merged_tier4_viz.py
```
Raw scRNA-seq counts
       ↓
Autoencoder encoding → latent space
       ↓
Pseudotime or time annotation
       ↓
All genes (or filtered by variance)
       ↓
Multiple visualization methods
```

**Difference**: v12 emphasizes marker genes; Tier4 uses all genes, and both can now test whether acceleration adds value through ablation

---

## II. Core Methodologies

### 1. Kinematic Feature Extraction

| Component | v12.py | Tier4 |
|-----------|--------|-------|
| **Position** | x(t) = expression | x(t) = pred_x_mean.T |
| **Velocity** | v(t) = dx/dt | v(t) = gradient(x, axis=1) |
| **Acceleration** | a(t) = d²x/dt² | a(t) = gradient(v, axis=1) |
| **Combination** | np.hstack([x,v,a]) | np.hstack([x,v,a]) (Tier 4-K only) |
| **Used for** | UMAP clustering | UMAP clustering (Kinematic UMAP) |

**Implementation Details**:
- v12.py: Direct gradient computation on pre-filtered gene expression
- Tier4-K: Same approach, but applied post-Neural ODE predictions

---

### 2. Dimensionality Reduction

| Method | v12.py | Tier4 |
|--------|--------|-------|
| **UMAP** | Primary (kinematic space) | Secondary (Tier 4-1b, trajectory view) |
| **PCA** | Optional (variance plots) | Primary in Phase Portrait (Tier 4-3) |
| **Autoencoder** | Not used | Core (VAE, Tier 3) |
| **UMAP Parameters** | Optimized (n_neighbors search) | Fixed (n_neighbors=15, min_dist=0.1) |

**Design Philosophy**:
- v12: Optimize UMAP for marker gene clarity
- Tier4: Keep UMAP consistent with Tier 1-3 for comparison

---

### 3. Trajectory Modeling

| Aspect | v12.py | Tier4 |
|--------|--------|-------|
| **ODE Type** | SDE (stochastic) | Neural ODE (deterministic) |
| **Smoothing** | SDE inherent dynamics | OT interpolation |
| **Uncertainty** | Built-in (diffusion term) | MC Dropout optional |
| **Equation Form** | dx = f(x,t)dt + σ dW | dx/dt = f(x,t) |
| **Implementation** | Direct SDE solver | torchdiffeq solver |

**Ref**: 
- SDE: Strogatz (1994), Risken (1989)
- Neural ODE: Chen et al. (2019)
- OT: Cuturi (2013)

---

### 4. System Identification

| Method | v12.py | Tier4 |
|--------|--------|-------|
| **SINDy** | Yes (equation discovery) | Yes (same library) |
| **Granger Causality** | Yes | Yes (optional) |
| **SINDy Configuration** | Multiple grid searches | Comprehensive grid search |
| **Equation Sparsity** | Controlled | Automated selection |

**Common Reference**: Brunton et al. (2016), Kaptanoglu et al. (2021)

---

## III. Visualization Methods

### v12.py Visualizations
1. Kinematic UMAP clustering
2. Marker gene ranking panels
3. Uncertainty bands (MC Dropout)
4. SDE diagnostics
5. Neighbor trajectory comparison
6. Cluster summary panels
7. Marker trajectory violin plots

**Total Methods**: ~7 specific to v12

### merged_tier4_viz.py Visualizations (Tier 4 only)
1. PCA Trajectory with Arrows (Tier 4-1)
2. UMAP Trajectory with Arrows (Tier 4-1b)
3. Kinematic Clustering UMAP (Tier 4-K) ← v12 equivalent
4. Expression Heatmap (Tier 4-2)
5. Phase Portrait (Tier 4-3)
6. Marker Gene Line Plot (Tier 4-4)

**Plus All Tier 1-3 Visualizations**:
- Tier 1: Optimized UMAP clustering
- Tier 3: Stratified UMAP by variance

**Total Methods**: 6 (Tier 4) + prior tiers

---

## IV. Loss Functions & Training Objectives

### v12.py
| Loss | Purpose | Reference |
|------|---------|-----------|
| Reconstruction | Autoencoder fidelity | Standard VAE |
| Covariance | Preserve gene-gene correlations | Custom |
| SDE likelihood | Fit ODE parameters | Diffusion process |
| Marker ranking | Identify important genes | Custom |

### merged_tier4_viz.py
| Loss | Purpose | Reference |
|------|---------|-----------|
| Pearson Correlation | Direct profile comparison | Classical |
| Correlation Preservation | Gene-gene structure | Custom |
| Diversity | Prevent mode collapse | Chen et al. (2017) |
| MMD | Distribution matching | Gretton et al. (2012) |
| Sliced Wasserstein | OT-based matching | Kolouri et al. (2016) |
| Combined Distribution | Multi-objective | Custom |

---

## V. Uncertainty Quantification

### v12.py
```
Method: MC Dropout
Implementation:
  - Multiple forward passes with dropout
  - Compute mean and std of trajectories
  - Visualize as uncertainty bands

Advantage: Directly from SDE modeling

Ablation context:
  - Compare pos, pos+vel, and pos+vel+acc
  - Check whether acceleration changes uncertainty-sensitive clustering
Reference: Gal & Ghahramani (2016)
```

### merged_tier4_viz.py
```
Method: Deterministic Neural ODE (default)
Optional:
  - Can add MC Dropout similarly
  - Or use Bayesian Neural Networks

Focus: On trajectory smoothness rather than stochasticity
Reference: Chen et al. (2019)
```

---

## VI. Gene Selection Strategy

### v12.py
```
Focus on marker genes:
  - From target_gene_sets (predefined)
  - Rank by kinematic features
  - Prioritize biological relevance
  - Output: Top marker genes with scores
```

### merged_tier4_viz.py
```
Tier 4-2: Filter by variance
  - Top 50 genes for heatmap
  - Removes noise automatically

Tier 4-4: Predefined marker genes
  - Same as v12.py approach
  - Used in line plot visualization

Emphasis: All genes first, then focus on markers
```

---

## VII. Computational Pipeline

### v12.py Pipeline
```
1. Load & preprocess data
2. Compute kinematic features
3. UMAP clustering (optimized params)
4. Marker gene ranking
5. SDE model fitting
6. MC Dropout sampling (uncertainty)
7. SINDy equation discovery
8. Granger causality testing
9. Comprehensive plots & tables
```

**Complexity**: Moderate (focused on markers)
**Runtime**: ~10-20 min for 1000 cells × 1000 genes

### merged_tier4_viz.py Pipeline
```
Tier 1:
  1. Load & preprocess data
  2. Filter low-variance genes
  3. Estimate optimal clusters
  4. Optimize UMAP parameters
  5. Generate cluster plot

Tier 3:
  6. Train VAE (Tier 3 specific)
  7. Stratified UMAP by variance

Tier 4:
  8. PCA trajectory
  9. UMAP trajectory
  10. Kinematic UMAP (v12 style)
  11. Expression heatmap
  12. Phase portrait
  13. Marker line plot

Downstream:
  14. SINDy fitting
  15. Granger causality (optional)
```

**Complexity**: High (comprehensive)
**Runtime**: ~30-60 min for 1000 cells × 5000 genes

---

## VIII. When to Use Which

### Use v12.py If:
- ✅ Focus on specific marker genes
- ✅ Need uncertainty quantification (SDE-based)
- ✅ Want compact marker ranking output
- ✅ Interested in stochastic dynamics
- ✅ Need MC Dropout uncertainty bands
- ✅ Working with smaller gene sets (~500-1000)
- ✅ Prioritize publication-ready marker plots

**Best For**: Focused marker gene analysis, mechanistic studies

### Use merged_tier4_viz.py If:
- ✅ Want comprehensive multi-perspective analysis
- ✅ Need to understand whole trajectory shape
- ✅ Interest in comparing 6 different visualizations
- ✅ Want trajectory + kinematic views (Tier 4-1b + 4-K)
- ✅ Need OT-smoothed trajectories
- ✅ Working with larger gene sets (~5000+)
- ✅ Prefer modular tier-based workflow

**Best For**: Exploratory trajectory analysis, systems-level understanding

### Use BOTH For:
- Cross-validation: kinematic UMAP in both should show similar patterns
- Complementary insights: v12 markers + Tier4 trajectory context
- Robustness: Compare SDE vs Neural ODE approaches

---

## IX. Technical Differences

### Neural ODE vs SDE

| Aspect | Neural ODE (Tier4) | SDE (v12) |
|--------|-------------------|----------|
| **Determinism** | Deterministic | Stochastic |
| **Equation** | dx/dt = f(x,t) | dx = f(x,t)dt + σdW |
| **Uncertainty** | External (MC Dropout) | Inherent (diffusion) |
| **Smoothness** | Guaranteed by ODE | By diffusion process |
| **Interpretability** | Direct ODE structure | SDE reveals noise level |
| **Scalability** | Better for large dims | Limited by SDE solver |
| **Computational Cost** | Moderate | Higher (SDE sampling) |

---

### Optimal Transport in Tier4

**What it does**:
```
Timepoint T1 → OT plan → Timepoint T2
     ↓
Smooth interpolation through latent space
     ↓
Neural ODE learns continuous dynamics
```

**Why useful**:
- Avoids artificial jumps between timepoints
- Mathematically grounded in optimal transport theory
- Enables smooth phase portrait visualization

**Reference**: Cuturi (2013), Herrmann et al. (2019)

---

## X. Output Comparison

### v12.py Outputs
```
results_exp_YYYYMMDD/
├── kinematic_umap_clusters.png
├── marker_gene_ranks.csv
├── uncertainty_bands_[gene].png
├── sindy_equations.txt
├── granger_network.json
├── cluster_summary_panels/
└── [24+ plots total]
```

**Focus**: Marker genes + uncertainty

### merged_tier4_viz.py Outputs
```
results_merged_YYYYMMDD/
├── umap_gene_clusters_tier1.png
├── umap_gene_clusters_tier3_stratified.png
├── pca_trajectory_with_arrows.png
├── umap_trajectory_with_arrows.png
├── kinematic_umap_clusters.png          ← Same as v12!
├── expression_heatmap.png
├── phase_portrait.png
├── selected_genes_lineplot.png
├── sindy_equations.txt
├── granger_network.json
└── [40+ plots total from all tiers]
```

**Focus**: Complete trajectory understanding + all Tiers

---

## XI. Key Algorithmic Differences

### Gene Feature Space

**v12.py**:
### v12.py
```
Input: scRNA-seq counts [cells, genes]
       ↓
Feature: Kinematic [genes, 3T]
         (concatenate pos+vel+acc)
       ↓
Ablation comparison:
  - pos
  - pos+vel
  - pos+vel+acc
       ↓
Clustering: KMeans on kinematic space
```

**Tier4**:
### merged_tier4_viz.py
```
Phase 1 (input → latent):
  Input: [cells, genes]
       ↓
  Encode: Autoencoder → [cells, latent_dim]
       ↓
  OT: Interpolate between timepoints
       ↓
  Neural ODE: Learn continuous dx/dt

Phase 2 (multiple views):
  View 1: Trajectory UMAP [genes, T]
  View 2: Kinematic UMAP [genes, 3T]
  View 3: PCA trajectory [genes, T]
  View 4: Phase portrait (PCA)
  View 5: Heatmap (time × gene)
  View 6: Line plots (marker genes)

Ablation support:
  - kinematic_umap_pos.png
  - kinematic_umap_pos_vel.png
  - kinematic_umap_full.png
```

---

## XII. Complementary Use Case

### Recommended Combined Workflow

```
Step 1: Run v12.py
   └─ Get marker gene rankings
   └─ Understand uncertainty via SDE
   └─ Identify key driver genes

Step 2: Run merged_tier4_viz.py
   └─ Get full trajectory context
   └─ See where markers fit in whole picture
   └─ Understand kinetic similarity via Tier 4-K

Step 3: Cross-validation
   └─ Do Tier 4-K kinematic clusters match v12 kinematic UMAP?
   └─ Are top v12 markers in expected Tier 4 clusters?
   └─ Do trajectories look similar (allowing for ODE vs SDE)?

Step 4: SINDy inference
   └─ Both scripts do this
   └─ Compare discovered equations
   └─ More confidence if consistent
```

---

## XIII. Methodological Innovations

### v12.py Innovations
1. **Kinematic Clustering**: Combining pos+vel+acc for gene similarity
2. **Marker Ranking**: Systematic ranking of biological relevance
3. **SDE Dynamics**: Explicit stochasticity in trajectory modeling

### Tier4 Innovations
1. **6-Method Visualization**: Comprehensive trajectory perspectives
2. **Kinematic UMAP as Tier 4-K**: Brings v12 method to Tier4 framework
3. **Tier-Based Organization**: Modular, progressively detailed analysis
4. **OT Smoothing**: Mathematically grounded trajectory interpolation

---

## XIV. Literature-Based Differences

| Aspect | v12.py | Tier4 |
|--------|--------|-------|
| **RNA Velocity** | Inspired by La Manno et al. (2018) | Not primary |
| **Neural ODE** | Not used | Core (Chen et al., 2019) |
| **UMAP** | McInnes et al. (2018) | McInnes et al. (2018) |
| **Optimal Transport** | Not used | Cuturi (2013), Herrmann et al. (2019) |
| **Uncertainty** | Gal & Ghahramani (2016) MC Dropout | Optional |
| **SINDy** | Brunton et al. (2016) | Brunton et al. (2016) |

---

## XV. Maintenance & Extension

### v12.py
- Focused codebase (~2400 lines)
- Easier to modify marker ranking logic
- SDE-specific improvements available
- MC Dropout easily configurable

### merged_tier4_viz.py
- Larger codebase (~2500+ lines post-Tier4)
- Tier-based structure allows modular updates
- Easy to add new Tier 4 visualization methods
- Tier 1-3 stable; Tier 4 extensible

---

## XVI. Recommended Citation Strategy

### If publishing results from v12.py:
```
1. La Manno et al. (2018) - RNA velocity
2. McInnes et al. (2018) - UMAP
3. Brunton et al. (2016) - SINDy
4. Gal & Ghahramani (2016) - MC Dropout
```

### If publishing results from merged_tier4_viz.py:
```
1. Chen et al. (2019) - Neural ODE
2. Cuturi (2013) - Optimal Transport
3. McInnes et al. (2018) - UMAP
4. Brunton et al. (2016) - SINDy
5. Kingma & Welling (2014) - VAE
```

### If using both approaches:
```
Reference both, explain complementary nature:
  "We employed two approaches for trajectory analysis:
   (1) Kinematic feature clustering (v12.py) for marker-focused analysis
   (2) Neural ODE with optimal transport (merged_tier4_viz.py) for 
       comprehensive trajectory understanding"
```

---

## XVII. Quick Decision Tree

```
Do you want to understand...?

Q1: Specific marker genes deeply?
  YES → v12.py (marker ranking, uncertainty)
  NO  → Go to Q2

Q2: Full trajectory shape + multiple perspectives?
  YES → merged_tier4_viz.py (Tiers 1-4)
  NO  → Go to Q3

Q3: Comparison of kinetic vs temporal clustering?
  YES → Use BOTH (v12 kinematic UMAP + Tier 4-K)
  NO  → Choose based on computational budget

Q4: Limited time/compute?
  YES → v12.py (faster, focused)
  NO  → merged_tier4_viz.py (comprehensive)
```

---

**Document Version**: 1.0  
**Created**: April 2025  
**Comparison Scope**: Core methodologies + practical usage
