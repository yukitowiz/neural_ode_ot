# Phase 3: Advanced UMAP Optimization & Visualization

## Overview

Phase 3 provides advanced visualization and analysis techniques that build upon the solid foundation of Phase 1 (high-resolution OT) and Phase 2 (gene filtering & correlation preservation). Phase 3 focuses on:

1. **UMAP Parameter Optimization** - Grid search with Silhouette-based scoring
2. **Stratified UMAP by Gene Variance** - Multi-scale visualization
3. **VAE Integration** - Probabilistic latent space modeling (optional)
4. **Advanced Trajectory Metrics** - Enhanced visualization diagnostics

---

## Architecture: Standalone Phase 3 Script

Unlike Phase 1/2 (integrated into `train_timeseries_uncertainty_v12.py`), Phase 3 is implemented as a **standalone script**:

- **Script:** `train_timeseries_uncertainty_phase3.py`
- **Purpose:** Post-process Phase 1/2 outputs with advanced visualization
- **Design:** Modular, can run independently after Phase 1/2 completion

This separation ensures:
- ✅ Phase 1/2 stability (no modifications)
- ✅ Phase 3 can be iterated without re-running expensive Phase 1/2
- ✅ Easy to skip Phase 3 if not needed
- ✅ Cleaner code organization

---

## Components Implemented

### 1. UMAP Parameter Optimization

**Function:** `optimize_umap_parameters()`

**What it does:**
- Grid search over n_neighbors, min_dist, and metric
- Evaluates each combination using Silhouette coefficient
- Selects parameters with highest clustering quality

**Parameter Grid (Default):**
```yaml
n_neighbors: [5, 10, 15, 20, 30]
min_dist: [0.01, 0.05, 0.1, 0.2, 0.3]
metric: ["euclidean", "cosine"]
```

**Scoring Metric:**
- Silhouette score on k-means clusters in UMAP space
- Higher silhouette = better cluster separation
- Default: 32 combinations (reduced from 50 via random sampling if needed)

**Output:**
- `best_params`: Dict with optimal n_neighbors, min_dist, metric
- `best_embedding`: UMAP embedding using optimal params
- `results_df`: CSV with all trial results (for analysis)

**Expected Improvement:**
- UMAP visualization clarity: Better cluster separation
- Trustworthiness/Continuity: Improved manifold quality
- Interpretability: Markers should be more visually distinct

### 2. Stratified UMAP by Gene Variance

**Function:** `plot_umap_stratified_variance()`

**Concept:**
- Genes have different noise/signal characteristics
- High-variance genes: Strong biological signal
- Mid-variance genes: Mixed signal
- Low-variance genes: Mostly noise

**Implementation:**
- Compute gene variance over time
- Divide into 3 groups: top 33%, middle 33%, bottom 33%
- Apply adaptive UMAP params to each group:
  - **High variance:** n_neighbors=15, min_dist=0.01 (fine detail)
  - **Mid variance:** n_neighbors=5, min_dist=0.05 (medium)
  - **Low variance:** n_neighbors=3, min_dist=0.1 (coarse)

**Output:**
- 3-panel figure showing stratified UMAP
- Each panel: genes in that variance tier, colored by local clusters
- Markers highlighted in red

**Why it matters:**
- High-variance genes reveal cell type structure
- Mid-variance genes show intermediate programs
- Low-variance genes are noise (for reference)
- Better biological interpretation than single UMAP

### 3. Variational Autoencoder (VAE)

**Class:** `VariationalAutoencoder`

**Architecture:**
```
Input (genes)
  ↓
Dense(input_dim → hidden_dim=128)
  ↓
Split to:
  - μ (mu): mean of latent distribution
  - log(σ²): log-variance of latent distribution
  ↓
Reparameterization trick: z = μ + σ·ε
  ↓
Dense(latent_dim → hidden_dim → input_dim)
  ↓
Output (reconstructed genes)
```

**Training Objective:**
```
Loss = Reconstruction_Loss + β·KL_Divergence
     = BCE(x, x_recon) + β·KL(q(z|x) || p(z))
```

**Benefits over standard Autoencoder:**
- Probabilistic latent space: p(z) ~ N(0, I)
- Generative model: Can sample new cells from p(z)
- Regularization: KL term prevents posterior collapse
- Interpretability: Latent dimensions have statistical meaning

**Configuration:**
```yaml
vae_latent_dim: 32          # Latent dimensionality
vae_epochs: 50              # Training epochs
vae_kl_weight: 0.1          # Weight on KL divergence
learning_rate: 0.001        # Adam learning rate
```

**Output:**
- `vae_model.pt`: Trained VAE weights
- `vae_loss_history.pdf`: Training loss curve
- Can be used for generative analysis, interpolation, etc.

---

## Implementation Details

### File Structure

```
neural_ode_ot/
├── train_timeseries_uncertainty_phase3.py    (NEW - 564 lines)
├── experiments/
│   ├── configs/
│   │   └── phase3_advanced_visualization.yaml (NEW)
│   └── runs/
│       └── phase3_advanced_YYYYMMDD_HHMMSS/  (Output)
├── PHASE3_IMPLEMENTATION_SUMMARY.md           (This file)
└── PHASE1_2_3_EXECUTION_GUIDE.md             (Full pipeline guide)
```

### Key Classes & Functions

| Component | Type | Purpose |
|-----------|------|---------|
| `VariationalAutoencoder` | Class | VAE model |
| `optimize_umap_parameters()` | Function | UMAP grid search |
| `plot_umap_stratified_variance()` | Function | Stratified visualization |
| `train_vae()` | Function | VAE training loop |
| `plot_umap_optimized()` | Function | Best UMAP plot |
| `run_phase3()` | Function | Main pipeline |

### Dependencies Added

```python
from sklearn.metrics import silhouette_score  # UMAP scoring
import torch                                    # VAE training
import torch.nn as nn, optim, F                # Neural network
```

---

## How to Run Phase 3

### Basic Usage

```bash
cd neural_ode_ot

# Run Phase 3 with default settings (UMAP optimization + stratified UMAP)
.pixi/envs/default/bin/python train_timeseries_uncertainty_phase3.py \
    --phase12_dir experiments/runs/phase2_gene_filter_YYYYMMDD_HHMMSS \
    --stratified_umap

# With all features
.pixi/envs/default/bin/python train_timeseries_uncertainty_phase3.py \
    --phase12_dir experiments/runs/phase2_gene_filter_YYYYMMDD_HHMMSS \
    --umap_optimization \
    --stratified_umap \
    --vae
```

### Full Command

```bash
cd neural_ode_ot
export PHASE2_DIR="experiments/runs/phase2_gene_filter_20250417_120000"
export PHASE3_DIR="experiments/runs/phase3_advanced_$(date +%Y%m%d_%H%M%S)"

.pixi/envs/default/bin/python train_timeseries_uncertainty_phase3.py \
    --phase12_dir "$PHASE2_DIR" \
    --out_dir "$PHASE3_DIR" \
    --umap_optimization \
    --stratified_umap \
    --vae

echo "Phase 3 output: $PHASE3_DIR"
```

### Expected Runtime

- UMAP optimization: 3-5 minutes (32 combinations)
- Stratified UMAP: 1-2 minutes
- VAE training: 2-5 minutes (if enabled)
- **Total:** 5-12 minutes (depending on options enabled)

---

## Output Structure

### Plots

```
experiments/runs/phase3_advanced_YYYYMMDD_HHMMSS/
├── plots/
│   ├── umap_phase3_optimized.pdf           # Best UMAP embedding
│   ├── umap_stratified_variance.pdf        # 3-panel variance stratification
│   └── vae_loss_history.pdf                # VAE training loss (if VAE enabled)
├── metrics_phase3.json                     # Phase 3 metrics summary
├── umap_optimization_results.csv           # Grid search results
└── vae_model.pt                            # Trained VAE (if enabled)
```

### CSV Outputs

**umap_optimization_results.csv:**
```
n_neighbors,min_dist,metric,silhouette_score
5,0.01,euclidean,0.4523
5,0.05,euclidean,0.4612
...
20,0.1,euclidean,0.5234  ← Best
...
```

### JSON Outputs

**metrics_phase3.json:**
```json
{
  "phase": 3,
  "timestamp": "2025-04-17T12:00:00",
  "phase12_dir": "experiments/runs/phase2_gene_filter_20250417_110000",
  "umap_optimization_completed": true,
  "stratified_umap_completed": true,
  "vae_training_completed": true,
  "inherited_metrics": {
    "sindy_cluster_0_max_coeff": 8.5,
    "forward_simulation_bounded": "yes",
    ...
  }
}
```

---

## Configuration

### Default Phase 3 Config

Located in `train_timeseries_uncertainty_phase3.py`:

```python
PHASE3_CONFIG = {
    "umap_optimization_enabled": True,
    "umap_param_grid": {
        "n_neighbors": [5, 10, 15, 20, 30],
        "min_dist": [0.01, 0.05, 0.1, 0.2, 0.3],
        "metric": ["euclidean", "cosine"]
    },
    "stratified_umap_enabled": True,
    "vae_enabled": False,  # Opt-in
    "vae_latent_dim": 32,
    "vae_epochs": 50,
    "vae_kl_weight": 0.1,
}
```

### Custom Configuration

Create YAML file: `experiments/configs/phase3_custom.yaml`

```yaml
phase3:
    umap_optimization_enabled: true
    umap_param_grid:
        n_neighbors: [10, 15, 20]      # Reduced search space
        min_dist: [0.05, 0.1, 0.2]
        metric: ["euclidean"]
    
    stratified_umap_enabled: true
    
    vae_enabled: true
    vae_config:
        latent_dim: 16                  # Smaller latent space
        hidden_dim: 64
        epochs: 100                     # More training
        kl_weight: 0.05                 # Less regularization
```

---

## Validation Checklist

### After Running Phase 3

- [ ] Output directory created: `phase3_advanced_YYYYMMDD_HHMMSS/`
- [ ] All plots generated:
  - [ ] `plots/umap_phase3_optimized.pdf` (readable, clusters visible)
  - [ ] `plots/umap_stratified_variance.pdf` (3 panels, each shows genes in variance tier)
  - [ ] `plots/vae_loss_history.pdf` (if VAE enabled - loss decreasing)
- [ ] CSV generated: `umap_optimization_results.csv` (sorted by silhouette_score)
- [ ] JSON generated: `metrics_phase3.json` (contains Phase 2 metrics + Phase 3 flags)
- [ ] No errors in console output (warnings OK)

### Quality Checks

**UMAP Optimization:**
- Best silhouette score should be > 0.3 (good clustering)
- n_neighbors often in range 10-20 (adaptive to dataset)
- min_dist often in range 0.01-0.1 (fine structure)

**Stratified UMAP:**
- High variance panel: Clear clusters visible
- Mid variance panel: More scattered, fewer clusters
- Low variance panel: Mostly noise pattern

**VAE (if enabled):**
- Loss should decrease over 50 epochs
- Final loss typically 0.1-0.5 (depends on gene count)
- Reconstruction loss should dominate KL loss

---

## Integration with Phase 1 & 2

### Data Flow

```
Phase 1 (v12)
  ├─ Input: Raw GTEx data
  ├─ Process: High-res OT + smoothing
  └─ Output: metrics.json + plots + predictions
       ↓
Phase 2 (v12)
  ├─ Input: Phase 1 outputs
  ├─ Process: Gene filtering + covariance loss
  └─ Output: metrics.json + plots + predictions
       ↓
Phase 3 (phase3.py)
  ├─ Input: Phase 2 metrics + raw data
  ├─ Process: UMAP optimization + visualization
  └─ Output: UMAP plots + optimization results
```

### Metrics Inheritance

Phase 3 inherits all Phase 2 metrics:
- SINDy equations quality
- Forward simulation success
- Marker gene rankings
- scTRAM continuity scores

Phase 3 adds:
- UMAP parameter optimization results
- Silhouette scores
- Stratified variance analysis
- VAE loss curves (optional)

---

## Expected Improvements Over Phase 2

| Aspect | Phase 2 | Phase 3 Expected |
|--------|---------|------------------|
| UMAP parameters | Default/fixed | Optimized via grid search |
| UMAP clustering clarity | Baseline | Improved (silhouette > 0.3) |
| Marker visibility | Good | Excellent (stratified view) |
| Multi-scale view | No | Yes (3-tier variance viz) |
| Generative capability | None | Yes (VAE sampling) |
| Latent space quality | Deterministic | Probabilistic (VAE) |

---

## Troubleshooting

### Issue: "Phase 1/2 directory not found"

**Solution:**
```bash
# Check directory name
ls experiments/runs/ | grep phase
# Use correct name in --phase12_dir
```

### Issue: UMAP optimization very slow

**Solution:**
- Reduce parameter grid:
  ```bash
  # Create custom config with fewer combos
  n_neighbors: [10, 15, 20]
  min_dist: [0.05, 0.1]
  ```
- Or skip UMAP optimization, use stratified UMAP only

### Issue: VAE loss becomes NaN

**Solution:**
- Reduce `vae_kl_weight` from 0.1 → 0.01
- Increase `vae_epochs` for more training stability
- Check data normalization (should be [0, 1])

### Issue: Stratified UMAP shows identical plots

**Solution:**
- Gene variance is too uniform
- Try using Phase 2 filtered genes (higher variance)
- Check that gene filtering was enabled in Phase 2

---

## Advanced Usage

### Iterative Tuning

```bash
# Run 1: Quick test with defaults
python train_timeseries_uncertainty_phase3.py \
    --phase12_dir <phase2_dir> \
    --stratified_umap

# Examine results, then run 2: Full optimization
python train_timeseries_uncertainty_phase3.py \
    --phase12_dir <phase2_dir> \
    --umap_optimization \
    --stratified_umap

# Run 3: Add VAE for generative analysis
python train_timeseries_uncertainty_phase3.py \
    --phase12_dir <phase2_dir> \
    --umap_optimization \
    --stratified_umap \
    --vae
```

### Batch Processing

```python
# phase3_batch.py
from train_timeseries_uncertainty_phase3 import run_phase3
import glob

phase2_dirs = glob.glob("experiments/runs/phase2_*")

for phase2_dir in phase2_dirs:
    out_dir = phase2_dir.replace("phase2_", "phase3_")
    run_phase3(phase2_dir, out_dir)
    print(f"Completed: {out_dir}")
```

---

## Next Steps After Phase 3

### If Phase 3 Succeeds ✓
- Compile final results (Phase 1 + 2 + 3)
- Generate comparison report across all phases
- Analyze VAE latent space (if trained)
- Write final summary of biological insights

### If Phase 3 Partially Succeeds
- Adjust UMAP parameter grid
- Try different gene stratification thresholds
- Consider Phase 3b (custom analysis)

### Publication Ready?
If all phases succeed:
- Phase 1: Validates OT trajectory quality
- Phase 2: Confirms marker gene ranking
- Phase 3: Demonstrates visualization quality
- Ready for manuscript figures!

---

## Implementation Status

| Component | Status | Location |
|-----------|--------|----------|
| UMAP optimization | ✅ COMPLETE | `optimize_umap_parameters()` |
| Stratified UMAP | ✅ COMPLETE | `plot_umap_stratified_variance()` |
| VAE class | ✅ COMPLETE | `VariationalAutoencoder` |
| VAE training | ✅ COMPLETE | `train_vae()` |
| Phase 3 main pipeline | ✅ COMPLETE | `run_phase3()` |
| Config file | ✅ COMPLETE | `phase3_advanced_visualization.yaml` |
| Script syntax | ✅ VALIDATED | 564 lines |
| Ready to execute | ✅ YES | - |

---

## Summary

Phase 3 provides sophisticated visualization and analysis tools that capitalize on the robust foundation of Phase 1/2:

1. **UMAP Optimization** - Finds parameters maximizing clustering quality
2. **Stratified Visualization** - Multi-scale view of gene variance tiers
3. **VAE Integration** - Probabilistic latent space with generative capabilities

**Design Philosophy:** Standalone script allows Phase 3 iteration without re-running expensive Phase 1/2 computations.

**Time to Run:** 5-12 minutes depending on options enabled

**Expected Output:** Publication-quality figures with optimized UMAP parameters and multi-scale visualization

---

**Status:** Phase 3 implementation complete. Ready for execution after Phase 1/2 completes.

**Last Updated:** 2025-04-17