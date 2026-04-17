# Phase 1: High-Resolution OT Trajectory Implementation

## Overview
Phase 1 addresses the critical numerical instability in SINDy equations and missing visualization plots by improving the Optimal Transport (OT) trajectory quality. The key insight from the previous experiment (exp_001_baseline) was that:

- SINDy coefficients were extremely large (max: 56.38)
- Forward simulation failed in all clusters due to "Input contains infinity or a value too large"
- Many visualization plots were missing (violin plots, neighbor trajectories, etc.)
- UMAP clustering was unclear

**Root Cause:** The OT trajectories were too coarse (num_bins=5) and lacked smoothing, causing numerical instability when SINDy tried to fit equations.

**Solution:** Implement high-resolution OT with adaptive regularization and trajectory smoothing.

---

## Changes Made to `train_timeseries_uncertainty_v12.py`

### 1. Import Addition
- Added `from scipy.signal import savgol_filter` for trajectory smoothing

### 2. OT Trajectory High-Resolution Enhancement (Lines ~1435-1515)

#### a) Increased Time Binning
```python
num_bins = 30  # Increased from 5 to 30
```
- 6x increase in temporal resolution
- More granular capture of expression dynamics

#### b) Cell Count Normalization (Min-Sampling Strategy)
```python
# Calculate minimum cells per bin
min_cells_per_bin = min(len(z) for each bin)

# Resample each bin to min_cells_per_bin
Z_binned_normalized = [resample(z_b, min_cells_per_bin) for z_b in Z_binned]
```
**Why:** 
- Prevents imbalanced optimal transport due to unequal cell distributions
- Ensures fair coupling between consecutive time bins
- Stabilizes Sinkhorn algorithm convergence

#### c) Adaptive Sinkhorn Regularization
```python
sinkhorn_eps_start = 0.1
sinkhorn_eps_end = 0.05  # 50% reduction

# Linear interpolation over time
alpha = i / (num_transitions - 1)
sinkhorn_eps = sinkhorn_eps_start * (1 - alpha) + sinkhorn_eps_end * alpha
```
**Why:**
- Coarse regularization early (smooth OT transport)
- Fine regularization later (sharper trajectory refinement)
- Better convergence and reduced numerical artifacts

#### d) Savitzky-Golay Smoothing
```python
window_length = min(5, len(ot_trajectories_z) // 2 * 2 + 1)
for each latent dimension and cell:
    traj_smooth = savgol_filter(traj_1d, window_length=5, polyorder=2)
```
**Why:**
- Removes noise while preserving trajectory dynamics
- Quadratic (polyorder=2) smoothing respects acceleration/deceleration
- Stabilizes numerical derivatives (used by SINDy)
- Reduces coefficient magnitudes in discovered equations

---

## Expected Improvements

### Quantitative Metrics
| Metric | Previous (exp_001) | Expected Phase 1 |
|--------|-------------------|------------------|
| SINDy Max Coefficient | 56.38 | < 10.0 |
| Forward Simulation Success | 0/7 clusters | 6-7/7 clusters |
| Smoothness (lower is better) | 2.0471 | 1.5–2.0 |
| Plots Generated | ~8-10/15 | 13-15/15 |

### Qualitative Improvements
1. **SINDy Stability:** Discovered equations should have reasonable coefficients
2. **Visualization:** All plots should generate successfully (violin plots, neighbor trajectories, etc.)
3. **UMAP Clarity:** More distinct cluster separation due to more stable embeddings
4. **Target Gene Ranking:** Known markers should rank higher (improved signal-to-noise)

---

## How to Run Phase 1

### Command
```bash
cd neural_ode_ot
python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/exp_001_baseline.yaml \
    --out_dir experiments/runs/phase1_ot_hires_$(date +%Y%m%d_%H%M%S)
```

### Expected Output Directory Structure
```
experiments/runs/phase1_ot_hires_20260417_HHMMSS/
├── config.yaml                          # Copy of input config
├── metrics.json                         # Quantitative metrics
├── sindy_equations.txt                  # Discovered equations
├── summary.txt                          # Text summary
├── plots/
│   ├── umap_gene_trajectories.pdf
│   ├── cluster_summary_panel.pdf
│   ├── marker_ranking_panel.pdf
│   ├── ranked_gene_table.pdf
│   ├── gene_rank_histogram.pdf
│   ├── target_gene_rank_table.pdf
│   ├── uncertainty_bands.pdf
│   ├── similarity_heatmap.pdf
│   ├── marker_summary.pdf
│   ├── global_ranked_genes.pdf
│   ├── marker_trajectory_comparison.pdf
│   ├── cluster_comparison_heatmap.pdf
│   ├── sde_diagnostics.pdf              # SDE-specific (if model_type="sde")
│   ├── neighbor_trajectories.pdf
│   └── marker_trajectory_violin.pdf
├── git_info.json                        # Git version info
└── [other intermediate outputs]
```

---

## Validation Checklist

After Phase 1 completes, verify:

### 1. Metrics Check (`metrics.json`)
```python
import json
with open('metrics.json') as f:
    m = json.load(f)
    
print(f"SINDy max coeff: {m.get('sindy_cluster_0_max_coeff', 'N/A')}")
# Should be < 10.0 (previously 56.38)

print(f"Forward sim success: {m.get('forward_simulation_bounded', 'N/A')}")
# Should be "yes" (previously "no")

print(f"Smoothness: {m.get('smoothness', 'N/A')}")
# Should be 1.5-2.0 (previously 2.0471)
```

### 2. Plot Availability
Check that all expected plots in `plots/` directory exist:
- `umap_gene_trajectories.pdf` ✓
- `neighbor_trajectories.pdf` ✓
- `marker_trajectory_violin.pdf` ✓
- Others ✓

### 3. SINDy Equations Quality (`sindy_equations.txt`)
- Coefficients should be reasonable (single-digit magnitudes)
- Example:
  ```
  dx₀/dt = 0.23 * x₀ + 0.12 * x₁ - 0.05 * x₀²
  ```
  (NOT `dx₀/dt = 56.38 * x₀ + ...`)

### 4. Target Marker Ranking
Check that known markers (BDNF, ARC, etc.) appear in top 100 genes:
- Previously BDNF was #27108, ARC was #51620 (very poor)
- Expected: Top 50-200 range

---

## Next Steps After Phase 1

### If Phase 1 Succeeds ✓
Proceed to Phase 2:
- Implement low-variance gene filtering
- Add correlation preservation loss to autoencoder
- Run comparative experiments

### If Phase 1 Partially Succeeds
- Investigate which clusters still have large coefficients
- Consider increasing window_length in Savitzky-Golay smoothing
- Reduce num_bins slightly (e.g., 20) for better averaging

### If Phase 1 Fails
Debug with:
1. Check OT convergence: Print Sinkhorn error norms
2. Visualize raw OT trajectories before smoothing
3. Try progressive smoothing (polyorder=1 first)
4. Review cell distribution across bins

---

## Technical Notes

### Why Savitzky-Golay over other smoothing?
- Preserves trajectory features (critical for SINDy)
- Polynomial filters respect dynamics (acceleration matters)
- Robust to outliers compared to simple moving average
- Window size (5) balances noise reduction and feature preservation

### Why Adaptive Regularization?
- Early regularization: Initial OT is rough, needs smoothing
- Late regularization: Later stages need precision for trajectory refinement
- Linear interpolation: Smooth transition avoids discontinuities

### Why Cell Normalization?
- Optimal transport is more robust with balanced masses
- Sinkhorn algorithm handles equal distributions better
- Removes artifacts from cluster size imbalance

---

## Implementation Status
- ✅ Code changes applied to `train_timeseries_uncertainty_v12.py`
- ✅ Savitzky-Goyal import added
- ✅ OT pipeline enhanced (lines ~1435-1515)
- ⏳ Awaiting test run

---

## References
- Savitzky-Golay: Scipy documentation
- Optimal Transport: Cuturi & Peyré (2016)
- SINDy: Brunton et al. (2016)
- Previous analysis: See `TIER1_COMPLETION_REPORT.md`, `V12_TIER_APPLICATION_PLAN.md`
