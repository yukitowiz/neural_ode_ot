# Phase 1 & Phase 2: Implementation Status Summary

## Hybrid Embedding Diagnostics Note

When interpreting the ODE pipeline, read the `model_hybrid` diagnostics first. The runner now reports latent age gradient, age regression, reconstruction and covariance preservation, Phase 1 vs Phase 2 similarity, cluster coherence, marker recovery, stability across seeds, and trustworthiness / neighborhood preservation. These outputs help determine whether the learned latent space is biologically meaningful before comparing downstream ODE or SINDy results.

## Overview

Before reading the downstream OT / NODE / SINDy results, inspect the hybrid diagnostics files produced by the new embedding analysis stage:
- `hybrid_embedding_diagnostics.csv`
- `hybrid_embedding_diagnostics.png`
- `hybrid_embedding_phase_comparison.png`
- `hybrid_latent_cluster_umap.png`
- `hybrid_marker_recovery.csv`
- `hybrid_cluster_seed_stability.csv`

Phase 1 と Phase 2 の実装が **完了** し、実行可能な状態になりました。

- ✅ **Phase 1**: High-Resolution OT Trajectory Enhancement
- ✅ **Phase 2**: Low-Variance Gene Filtering & Correlation Preservation

---

## Phase 1: High-Resolution OT Trajectory

### Implementation Status: ✅ COMPLETE

**Modified File:** `train_timeseries_uncertainty_v12.py` (Lines ~1432-1515)

**Changes:**
1. ✅ Increased time binning: `num_bins = 5 → 30` (6x resolution)
2. ✅ Cell normalization: Min-sampling strategy for balanced OT
3. ✅ Adaptive Sinkhorn regularization: `0.1 → 0.05` (gradual decrease)
4. ✅ Savitzky-Golay smoothing: `scipy.signal.savgol_filter` applied to trajectories
5. ✅ Import added: `from scipy.signal import savgol_filter`

**Configuration:** Uses existing `experiments/configs/exp_001_baseline.yaml`

**Expected Outcomes:**
- SINDy max coefficient: 56.38 → < 10.0 ✓
- Forward simulation success: 0/7 → 6-7/7 clusters ✓
- Missing plots: Should now generate ✓
- Smoothness: 2.0471 → 1.5-2.0 ✓

**Validation Checklist:**
```
[ ] metrics.json shows SINDy max coeff < 10.0
[ ] forward_simulation_bounded = "yes"
[ ] All 13-15 plots present in plots/ directory
[ ] UMAP appears more structured
```

---

## Phase 2: Low-Variance Gene Filtering & Correlation Preservation

### Implementation Status: ✅ COMPLETE

**Modified File:** `train_timeseries_uncertainty_v12.py`

**Components Added:**

1. ✅ **Default Config Extension** (Lines ~95-99)
   ```yaml
   gene_filtering:
       filter_low_variance: false
       variance_percentile: 30
       n_hvg: null
   ```

2. ✅ **Utility Function** (Lines ~325-346)
   - `filter_low_variance_genes(X_scaled, variance_percentile=30, min_var_threshold=None)`
   - Filters genes by variance percentile
   - Returns boolean mask and variance array

3. ✅ **Gene Filtering Integration** (Lines ~1410-1423)
   - Applied after data loading
   - Removes bottom 30% (keeps top 70%) by default
   - Cascaded to X_train, X_test, X_all, and adata objects

4. ✅ **Covariance Loss Function** (Lines ~1451-1473)
   - `compute_covariance_loss(x_true, x_recon, weight=0.1)`
   - Preserves gene-gene correlations
   - Computes MSE of covariance matrices

5. ✅ **Autoencoder Fine-tuning Integration** (Lines ~1491-1505)
   - Adds covariance loss to Phase 2 (Brain Data) training
   - Controlled by `node.use_covariance_loss` and `node.cov_loss_weight`

**Configuration File:** `experiments/configs/phase2_ot_gene_filter.yaml` (NEW)

```yaml
gene_filtering:
    filter_low_variance: true
    variance_percentile: 30

node:
    use_covariance_loss: true
    cov_loss_weight: 0.1
```

**Expected Outcomes:**
- Genes retained: 20,000 → ~14,000 (70%) ✓
- Target marker ranking: Improved (BDNF, ARC closer to top) ✓
- Latent space structure: Better organized ✓
- Gene correlations: Preserved in reconstruction ✓

**Validation Checklist:**
```
[ ] metrics.json shows num_genes_retained ~14,000
[ ] Top target genes include known markers (BDNF, ARC, etc.)
[ ] SINDy max coeff remains < 10.0
[ ] Covariance loss component visible in training logs
[ ] UMAP appears more structured than Phase 1
```

---

## Code Quality Verification

### Syntax Check
✅ **PASSED** - `python -m py_compile train_timeseries_uncertainty_v12.py`

### File Structure
```
neural_ode_ot/
├── train_timeseries_uncertainty_v12.py  (Modified - Phase 1 & 2)
├── experiments/
│   ├── configs/
│   │   ├── exp_001_baseline.yaml        (Phase 1 config)
│   │   └── phase2_ot_gene_filter.yaml   (Phase 2 config - NEW)
│   └── runs/
│       └── (Output directories will be created here)
├── PHASE1_IMPLEMENTATION_SUMMARY.md     (NEW)
├── PHASE2_IMPLEMENTATION_SUMMARY.md     (NEW)
├── PHASE1_2_EXECUTION_GUIDE.md          (NEW)
└── PHASE1_2_STATUS.md                   (This file)
```

---

## Execution Instructions

### Hybrid Diagnostics Checklist
After running the ODE pipeline, the recommended reading order is:

1. `hybrid_embedding_diagnostics.csv`
2. `hybrid_embedding_diagnostics.png`
3. `hybrid_embedding_phase_comparison.png`
4. `hybrid_latent_cluster_umap.png`
5. `hybrid_marker_recovery.csv`
6. `hybrid_cluster_seed_stability.csv`

### Practical interpretation
- A clear latent age gradient and nontrivial age regression indicate that the representation is time-aware.
- Improved reconstruction and covariance preservation after Phase 2 indicate that fine-tuning refined the manifold rather than destroying it.
- Reasonable CKA / SVCCA values suggest Phase 1 and Phase 2 remain aligned at a coarse representational level.
- Non-degenerate cluster coherence and marker recovery support downstream candidate ranking.
- Low trustworthiness or weak similarity metrics should down-weight strong biological claims.

## Execution Instructions

### Quick Start

**Phase 1:**
```bash
cd neural_ode_ot
.pixi/envs/default/bin/python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/exp_001_baseline.yaml \
    --out_dir experiments/runs/phase1_ot_hires_$(date +%Y%m%d_%H%M%S)
```

**Phase 2:**
```bash
cd neural_ode_ot
.pixi/envs/default/bin/python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/phase2_ot_gene_filter.yaml \
    --out_dir experiments/runs/phase2_gene_filter_$(date +%Y%m%d_%H%M%S)
```

### Expected Runtime
- Phase 1: 5-15 minutes
- Phase 2: 10-20 minutes
- **Total:** ~30-40 minutes

### Output Structure
```
experiments/runs/phase1_ot_hires_YYYYMMDD_HHMMSS/
├── config.yaml
├── metrics.json
├── sindy_equations.txt
├── summary.txt
├── plots/
│   ├── umap_gene_trajectories.pdf
│   ├── marker_ranking_panel.pdf
│   ├── target_gene_rank_table.pdf
│   ├── cluster_summary_panel.pdf
│   ├── uncertainty_bands.pdf
│   ├── similarity_heatmap.pdf
│   ├── marker_trajectory_violin.pdf
│   ├── neighbor_trajectories.pdf
│   ├── gene_rank_histogram.pdf
│   ├── ranked_gene_table.pdf
│   ├── global_ranked_genes.pdf
│   ├── marker_trajectory_comparison.pdf
│   ├── cluster_comparison_heatmap.pdf
│   ├── marker_summary.pdf
│   └── sde_diagnostics.pdf (if applicable)
└── git_info.json
```

---

## Key Improvements Over Previous Baseline

### Issue 1: SINDy Numerical Instability
- **Before:** Coefficients: 56.38, Forward sim failed (0/7 clusters)
- **Phase 1:** Should fix via high-res OT + smoothing
- **Phase 2:** Maintains fix while improving marker ranking

### Issue 2: Poor Marker Gene Ranking
- **Before:** BDNF #27108, ARC #51620 (extremely poor)
- **Phase 1:** Modest improvement expected from better signal
- **Phase 2:** Significant improvement via filtering + covariance loss

### Issue 3: Missing Visualization Plots
- **Before:** ~8/15 plots missing (SINDy/NODE failures)
- **Phase 1:** Should generate all 15 plots (dependency fixed)
- **Phase 2:** All plots maintained with better quality

---

## Configuration Flexibility

### Phase 1 Parameters (Fixed in Code)
- `num_bins = 30`
- `sinkhorn_eps: 0.1` (adaptive: 0.1 → 0.05)
- Window length: 5 (Savitzky-Golay)

### Phase 2 Adjustable Parameters
Can be modified in config files:

**Conservative (Less Aggressive Filtering):**
```yaml
gene_filtering:
    variance_percentile: 20  # Keep top 80%
node:
    cov_loss_weight: 0.05    # Lighter covariance penalty
```

**Aggressive (More Aggressive Filtering):**
```yaml
gene_filtering:
    variance_percentile: 40  # Keep top 60%
node:
    cov_loss_weight: 0.2     # Stronger covariance penalty
```

---

## Validation & Comparison

### Metrics to Check

**Phase 1 Success Criteria:**
```json
{
  "sindy_cluster_0_max_coeff": "< 10.0",
  "forward_simulation_bounded": "yes",
  "smoothness": "1.5-2.0",
  "scTRAM_local_continuity": "> 0.5"
}
```

**Phase 2 Success Criteria (vs Phase 1):**
```json
{
  "num_genes_retained": "~12,000-16,000",
  "sindy_cluster_0_max_coeff": "< 10.0 (maintained)",
  "top_target_genes": "includes known markers",
  "marker_ranking_improved": "true"
}
```

### Comparison Script (Optional)
A comparison utility is documented in `PHASE1_2_EXECUTION_GUIDE.md` for side-by-side analysis.

---

## Troubleshooting

### Phase 1 Issues

**Q: OOM Error**
A: Reduce num_bins in code or use GPU

**Q: SINDy coefficients still large**
A: Increase Savitzky-Golay window or reduce sinkhorn_eps

**Q: Forward simulation still fails**
A: Check OT convergence, verify trajectory quality

### Phase 2 Issues

**Q: Covariance loss becomes NaN**
A: Reduce cov_loss_weight or check gene selection

**Q: Target markers still rank low**
A: Increase filtering (variance_percentile) or covariance weight

**Q: Too many genes removed**
A: Reduce variance_percentile (e.g., 30 → 20)

---

## Documentation References

1. **PHASE1_IMPLEMENTATION_SUMMARY.md** - Detailed Phase 1 explanation
2. **PHASE2_IMPLEMENTATION_SUMMARY.md** - Detailed Phase 2 explanation
3. **PHASE1_2_EXECUTION_GUIDE.md** - Complete execution workflow
4. **V12_TIER_APPLICATION_PLAN.md** - Context from previous work

---

## Next Steps

### After Phase 2 Success
Proceed to **Phase 3** (if needed):
- UMAP parameter optimization (n_neighbors, min_dist)
- Distributional matching losses (MMD/SWD)
- Variance-stratified UMAP visualization
- Advanced trajectory analysis

### If Either Phase Fails
1. Review metrics in `metrics.json`
2. Check log output for errors
3. Adjust configuration parameters
4. Re-run with modified settings

---

## Status Summary

| Component | Status | Location |
|-----------|--------|----------|
| Phase 1 Implementation | ✅ COMPLETE | train_timeseries_uncertainty_v12.py |
| Phase 2 Implementation | ✅ COMPLETE | train_timeseries_uncertainty_v12.py |
| Phase 1 Config | ✅ COMPLETE | exp_001_baseline.yaml |
| Phase 2 Config | ✅ COMPLETE | phase2_ot_gene_filter.yaml |
| Syntax Validation | ✅ PASSED | - |
| Documentation | ✅ COMPLETE | See references above |
| Ready to Execute | ✅ YES | - |

---

## Summary

Both Phase 1 and Phase 2 are fully implemented and ready for execution. The code has been validated for syntax, configurations are prepared, and comprehensive documentation has been created.

**Next Action:** Execute Phase 1, validate results, then execute Phase 2 for comprehensive improvement.

---

**Last Updated:** 2025-04-17  
**Implementation By:** Assistant  
**Status:** ✅ READY FOR EXECUTION