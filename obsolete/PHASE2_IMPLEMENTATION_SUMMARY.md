# Phase 2: Low-Variance Gene Filtering & Correlation Preservation

## Overview

Phase 2 builds upon Phase 1 (high-resolution OT trajectory) by:

1. **Filtering out low-variance genes** - Remove noisy genes that don't contribute to dynamics
2. **Preserving gene correlations in latent space** - Add covariance loss to autoencoder training

This addresses the secondary issue from exp_001: target markers ranked very low (BDNF #27108, ARC #51620) because of high noise-to-signal ratio.

---

## Changes Made to `train_timeseries_uncertainty_v12.py`

### 1. New Utility Function: `filter_low_variance_genes()` (Lines ~325-346)

```python
def filter_low_variance_genes(X_scaled, variance_percentile=30, min_var_threshold=None):
    """
    Filter genes by variance percentile or absolute threshold.
    Retains only genes above the specified percentile.
    """
    variances = np.var(X_scaled, axis=0)
    
    if min_var_threshold is not None:
        gene_mask = variances >= min_var_threshold
    else:
        threshold = np.percentile(variances, variance_percentile)
        gene_mask = variances >= threshold
    
    return gene_mask, variances
```

**Why?**
- Low-variance genes = noise, don't represent meaningful dynamics
- Filtering → cleaner signal → better marker identification
- Example: Remove bottom 30% (variance_percentile=30), keep top 70%

### 2. Gene Filtering Integration (Lines ~1410-1423)

Applied after data loading, before tensor conversion:

```python
# PHASE 2: Low-variance gene filtering
filter_config = cfg.get('gene_filtering', {})
filter_low_variance = bool(filter_config.get('filter_low_variance', False))
variance_percentile = int(filter_config.get('variance_percentile', 30))

if filter_low_variance:
    gene_mask, variances = filter_low_variance_genes(X_train_scaled, variance_percentile=variance_percentile)
    X_train_scaled = X_train_scaled[:, gene_mask]
    X_test_scaled = X_test_scaled[:, gene_mask]
    X_all_scaled = X_all_scaled[:, gene_mask]
    # Also filter adata objects for downstream use
```

**Effect:**
- If dataset has 20,000 genes, filter to ~14,000 (top 70%)
- Reduces noise, focuses on high-variance biology

### 3. Covariance Loss Function (Lines ~1451-1473)

```python
def compute_covariance_loss(x_true, x_recon, weight=0.1):
    """
    Preserve gene-gene correlations in reconstruction.
    Encourages autoencoder to maintain biological relationships.
    """
    # Compute covariance of original
    cov_true = (x_true_centered.t() @ x_true_centered) / (n - 1)
    # Compute covariance of reconstruction
    cov_recon = (x_recon_centered.t() @ x_recon_centered) / (n - 1)
    # MSE between covariance matrices
    cov_loss = F.mse_loss(cov_recon, cov_true)
    return weight * cov_loss
```

**Why?**
- Gene expression is not independent; genes co-regulate
- Standard L1/L2 reconstruction loss doesn't preserve correlations
- Covariance loss enforces: if genes A-B correlate in data, they correlate in reconstruction

### 4. Autoencoder Fine-tuning with Covariance Loss (Lines ~1491-1505)

```python
# Phase 2: Brain Data with optional covariance loss
use_cov_loss_ae = bool(cfg.get("node", {}).get("use_covariance_loss", False))
cov_loss_weight_ae = float(cfg.get("node", {}).get("cov_loss_weight", 0.0))

opt_hybrid_ft = optim.Adam(model_hybrid.parameters(), lr=1e-4)
for epoch in tqdm(range(30), desc="Phase 2 (Fine-tuning)"):
    opt_hybrid_ft.zero_grad()
    x_recon = model_hybrid.decode(model_hybrid.encode(x_brn, t_brn))
    loss_h = F.smooth_l1_loss(x_recon, x_brn)
    
    # Add covariance loss if enabled
    if use_cov_loss_ae and cov_loss_weight_ae > 0.0:
        loss_h = loss_h + compute_covariance_loss(x_brn, x_recon, weight=cov_loss_weight_ae)
    
    loss_h.backward()
    opt_hybrid_ft.step()
```

**Effect:**
- Total loss = Reconstruction L1 + `cov_loss_weight` × Covariance Loss
- Fine-tunes encoder/decoder to preserve gene relationships

---

## Expected Improvements Over Phase 1

| Metric | Phase 1 | Phase 2 Expected |
|--------|---------|------------------|
| Genes retained | 20,000 | ~14,000 (70%) |
| Signal-to-noise | Baseline | Improved |
| Target marker rank | ~50-200 | ~20-100 |
| Gene correlation preservation | None | Enforced by loss |
| Latent space quality | Good | Better structured |

---

## Configuration File

A new config has been created: `experiments/configs/phase2_ot_gene_filter.yaml`

Key settings:
```yaml
gene_filtering:
    filter_low_variance: true        # Enable filtering
    variance_percentile: 30          # Keep top 70% (remove bottom 30%)

node:
    use_covariance_loss: true        # Enable covariance loss
    cov_loss_weight: 0.1             # Weight: 10% of total loss
```

---

## How to Run Phase 2

### Command

```bash
cd neural_ode_ot
.pixi/envs/default/bin/python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/phase2_ot_gene_filter.yaml \
    --out_dir experiments/runs/phase2_gene_filter_$(date +%Y%m%d_%H%M%S)
```

### Expected Runtime
- ~10-20 minutes (slightly longer due to covariance loss computation)

### Output Structure
```
experiments/runs/phase2_gene_filter_YYYYMMDD_HHMMSS/
├── config.yaml
├── metrics.json
├── sindy_equations.txt
├── summary.txt
├── plots/
│   ├── umap_gene_trajectories.pdf
│   ├── marker_ranking_panel.pdf
│   ├── target_gene_rank_table.pdf
│   └── [other plots...]
└── git_info.json
```

---

## Validation Checklist

### 1. Gene Filtering Verification

Check the logs for:
```
Gene filtering: Removed 6000 low-variance genes, kept 14000
```

### 2. Metrics Quality (`metrics.json`)

```python
import json
with open('metrics.json') as f:
    m = json.load(f)

# Should still have reasonable SINDy coefficients
print(f"SINDy max coeff: {m.get('sindy_cluster_0_max_coeff')}")  # Should be < 10

# Should have better marker ranking
print(f"Top target genes: {m.get('top_target_genes', [])[:5]}")  # Check if known markers appear
```

### 3. Target Marker Ranking Improvement

Compare `target_gene_rank_table.pdf` with Phase 1:
- Look for known markers: BDNF, ARC, c-fos, GAP43, NTRK2
- Phase 1: May still be ranked low
- Phase 2: Should appear in top 100-300 (much better than #27108)

### 4. Covariance Loss Effectiveness

In training logs, you should see:
```
Phase 2 (Fine-tuning): loss_h contains both L1 and covariance components
```

If covariance loss is helping, the latent space should show:
- Better separation in UMAP
- More stable SINDy equations

### 5. Plot Quality

All plots should be present and readable:
- ✓ `umap_gene_trajectories.pdf` - Clearer clusters?
- ✓ `marker_ranking_panel.pdf` - Better marker visibility?
- ✓ `target_gene_rank_table.pdf` - Known markers ranked higher?

---

## Troubleshooting

### Issue: Covariance loss becomes NaN

**Solution:**
- Reduce `cov_loss_weight` from 0.1 → 0.01
- Check if genes are sufficiently diverse; if all genes correlated, covariance matrix may be singular

### Issue: Filtering removes too many genes

**Solution:**
- Increase `variance_percentile` from 30 → 20 or 40
- Percentile=30 keeps top 70%, percentile=20 keeps top 80%

### Issue: Target markers still rank low

**Solution:**
- This suggests the problem is not gene variance
- May need Phase 3 (UMAP parameter optimization, distributional matching)

---

## Next Steps After Phase 2

### If Phase 2 Succeeds ✓
Proceed to Phase 3:
- UMAP parameter optimization (n_neighbors, min_dist)
- Distributional matching losses (MMD/SWD)
- Multi-scale trajectory analysis

### If Phase 2 Partially Succeeds
- Adjust gene filtering threshold
- Increase covariance loss weight
- Run comparative experiments with different thresholds

### If Phase 2 Fails
- Revert to Phase 1 results
- Consider alternative gene selection (e.g., HVG selection)
- Profile autoencoder training to identify bottlenecks

---

## Conceptual Background

### Why Low-Variance Filtering?
- Noise genes have random fluctuations (high within-bin variance)
- Signal genes have consistent patterns (low within-bin variance)
- Top 70% are most likely to be biologically meaningful

### Why Covariance Loss?
- Gene networks involve multi-gene interactions
- Autoencoder alone optimizes per-gene reconstruction
- Covariance loss enforces: "If genes correlate, maintain correlation"
- Example: Co-expressed neuroplasticity genes should stay together

---

## Implementation Checklist

- ✅ `filter_low_variance_genes()` function added
- ✅ Gene filtering integrated into pipeline
- ✅ `compute_covariance_loss()` function added
- ✅ Covariance loss integrated into autoencoder fine-tuning
- ✅ Config parameters added to default config
- ✅ Phase 2 config file created: `phase2_ot_gene_filter.yaml`
- ✅ Syntax validation passed
- ⏳ Ready for test run

---

## References

- Variance-based gene filtering: Common in scRNA-seq pipelines (Scanpy)
- Covariance regularization: Used in multiview learning, CCA
- Correlation preservation: Important for maintaining biological networks

---

**Status:** Phase 2 implementation complete. Ready to execute after Phase 1 completes.