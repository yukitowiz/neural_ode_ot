# Phase 1, 2, 3: Complete Execution & Integration Guide

For a short overview of the `model_hybrid` outputs, also see `experiments/notes/hybrid_diagnostics_summary.md`.

## Hybrid Diagnostics Run Checklist

For a short overview, also see `experiments/notes/hybrid_diagnostics_summary.md`.

After running the ODE pipeline, inspect the `model_hybrid` diagnostics before interpreting downstream OT / NODE / SINDy outputs.

### Primary files to review
1. `hybrid_embedding_diagnostics.csv`
2. `hybrid_embedding_diagnostics.png`
3. `hybrid_embedding_phase_comparison.png`
4. `hybrid_latent_cluster_umap.png`
5. `hybrid_marker_recovery.csv`
6. `hybrid_cluster_seed_stability.csv`

### What each file tells you
- `hybrid_embedding_diagnostics.csv`
  - Quantitative summary of latent age gradient, reconstruction quality, covariance preservation, Phase 1 vs Phase 2 similarity, cluster structure, stability, and trustworthiness.
- `hybrid_embedding_diagnostics.png`
  - Compact visual summary of PCA / UMAP age gradients, reconstruction fidelity, and phase-to-phase comparison.
- `hybrid_embedding_phase_comparison.png`
  - Side-by-side Phase 1 vs Phase 2 latent organization, useful for checking whether fine-tuning refines rather than destroys the representation.
- `hybrid_latent_cluster_umap.png`
  - Latent clusters projected in UMAP space; useful for judging cluster coherence and separability.
- `hybrid_marker_recovery.csv`
  - Whether known markers are recovered among representative genes.
- `hybrid_cluster_seed_stability.csv`
  - Stability of clustering across random seeds.

### Practical interpretation rules
- **Good sign**: clear latent age gradient, decent age regression, and reconstruction improvement after Phase 2.
- **Good sign**: Phase 1 → Phase 2 similarity remains high enough to preserve useful structure, while age specificity improves.
- **Good sign**: cluster silhouette / explained variance are non-degenerate and marker recovery is nontrivial.
- **Caution**: very low trustworthiness or very low CKA / SVCCA suggests unstable latent geometry.
- **Caution**: if the latent space does not encode age or cluster structure, downstream biological interpretation should be down-weighted.

### Recommended reading order
1. Read `hybrid_embedding_diagnostics.csv`
2. Inspect `hybrid_embedding_diagnostics.png`
3. Compare Phase 1 and Phase 2 using `hybrid_embedding_phase_comparison.png`
4. Check `hybrid_latent_cluster_umap.png`
5. Review `hybrid_marker_recovery.csv`
6. Review `hybrid_cluster_seed_stability.csv`

## Hybrid Embedding Diagnostics Note

When interpreting the ODE pipeline, read the `model_hybrid` diagnostics first. The runner now reports latent age gradient, age regression, reconstruction and covariance preservation, Phase 1 vs Phase 2 similarity, cluster coherence, marker recovery, stability across seeds, and trustworthiness / neighborhood preservation. These outputs help determine whether the learned latent space is biologically meaningful before comparing downstream ODE or SINDy results.

## Overview

This guide provides **step-by-step instructions** for executing the complete three-phase pipeline:

- **Phase 1:** High-Resolution OT Trajectory (High-quality dynamics capture)
- **Phase 2:** Low-Variance Gene Filtering + Correlation Preservation (Signal enhancement)
- **Phase 3:** Advanced UMAP Optimization & Visualization (Publication-quality figures)

**Total Duration:** ~1-2 hours (5-15 min Phase 1, 10-20 min Phase 2, 5-12 min Phase 3 + validation)

---

## Quick Start (TL;DR)

### One-Command Execution

```bash
cd neural_ode_ot

# Phase 1
PHASE1_DIR="experiments/runs/phase1_ot_hires_$(date +%Y%m%d_%H%M%S)"
.pixi/envs/default/bin/python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/exp_001_baseline.yaml \
    --out_dir "$PHASE1_DIR" && \
echo "Phase 1 complete: $PHASE1_DIR"

# Phase 2 (after Phase 1)
PHASE2_DIR="experiments/runs/phase2_gene_filter_$(date +%Y%m%d_%H%M%S)"
.pixi/envs/default/bin/python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/phase2_ot_gene_filter.yaml \
    --out_dir "$PHASE2_DIR" && \
echo "Phase 2 complete: $PHASE2_DIR"

# Phase 3 (after Phase 2)
PHASE3_DIR="experiments/runs/phase3_advanced_$(date +%Y%m%d_%H%M%S)"
.pixi/envs/default/bin/python train_timeseries_uncertainty_phase3.py \
    --phase12_dir "$PHASE2_DIR" \
    --out_dir "$PHASE3_DIR" \
    --umap_optimization \
    --stratified_umap && \
echo "Phase 3 complete: $PHASE3_DIR"
```

---

## Detailed Workflow

### Prerequisites

✅ **Verify all components are in place:**

```bash
cd neural_ode_ot

# Check Python environment
.pixi/envs/default/bin/python --version

# Check required data files
ls -lh data/gtex*.h5ad

# Check scripts
ls -1 train_timeseries_uncertainty_v12.py train_timeseries_uncertainty_phase3.py

# Check configs
ls -1 experiments/configs/exp_001_baseline.yaml \
        experiments/configs/phase2_ot_gene_filter.yaml \
        experiments/configs/phase3_advanced_visualization.yaml
```

Expected output:
```
✓ Python 3.9+ available
✓ data/gtex.h5ad (7.3G)
✓ data/gtex_brain.h5ad (1.2G)
✓ train_timeseries_uncertainty_v12.py exists
✓ train_timeseries_uncertainty_phase3.py exists
✓ All config files present
```

---

## Phase 1: High-Resolution OT Trajectory

### What Phase 1 Does

- Increases OT temporal resolution: 5 → 30 time bins (6x improvement)
- Applies cell count normalization (min-sampling strategy)
- Adaptive Sinkhorn regularization (0.1 → 0.05 gradual decrease)
- Savitzky-Golay trajectory smoothing (noise reduction)

**Goal:** Fix SINDy numerical instability (coefficients 56.38 → < 10)

### Execution

```bash
cd neural_ode_ot

# Create timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PHASE1_DIR="experiments/runs/phase1_ot_hires_${TIMESTAMP}"

# Run Phase 1
echo "Starting Phase 1 execution..."
.pixi/envs/default/bin/python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/exp_001_baseline.yaml \
    --out_dir "$PHASE1_DIR"

echo "Phase 1 complete: $PHASE1_DIR"
```

**Expected Runtime:** 5-15 minutes

**Console Output (Expected):**
```
Train samples: torch.Size([...]), Test samples: torch.Size([...])
Phase 1 (Pre-training): 100%|████████| 30/30 [...]
Phase 2 (Fine-tuning): 100%|████████| 30/30 [...]
[Phase 1] OT high-resolution processing...
NODE Training: 100%|████████| 150/150 [...]
[評価] EMD: X.XXXX, Smoothness: X.XXXX, scTRAM: X.XXXXe-XX
```

### Phase 1 Validation

```bash
cd neural_ode_ot

# Check output directory
ls -la "$PHASE1_DIR"

# Expected files
echo "Checking Phase 1 outputs..."
test -f "$PHASE1_DIR/metrics.json" && echo "✓ metrics.json" || echo "✗ metrics.json MISSING"
test -f "$PHASE1_DIR/config.yaml" && echo "✓ config.yaml" || echo "✗ config.yaml MISSING"
test -d "$PHASE1_DIR/plots" && echo "✓ plots/" && ls "$PHASE1_DIR/plots" | wc -l && echo "plots files" || echo "✗ plots/ MISSING"

# Check metrics
python3 << 'EOF'
import json
import sys

phase1_dir = sys.argv[1] if len(sys.argv) > 1 else "PHASE1_DIR_HERE"
try:
    with open(f"{phase1_dir}/metrics.json") as f:
        m = json.load(f)
    
    print("\n=== Phase 1 Metrics ===")
    print(f"SINDy max coeff: {m.get('sindy_cluster_0_max_coeff', 'N/A')}")
    print(f"  → Should be < 10.0")
    print(f"Forward simulation: {m.get('forward_simulation_bounded', 'N/A')}")
    print(f"  → Should be 'yes'")
    print(f"Smoothness: {m.get('smoothness', 'N/A')}")
    print(f"  → Should be 1.5-2.0")
    print(f"scTRAM continuity: {m.get('scTRAM_local_continuity', 'N/A')}")
    print(f"  → Should be > 0.5")
    
    # Validation
    checks = [
        m.get('sindy_cluster_0_max_coeff', float('inf')) < 10,
        m.get('forward_simulation_bounded') == 'yes',
        1.5 <= m.get('smoothness', 0) <= 2.5
    ]
    
    if all(checks):
        print("\n✓ Phase 1 PASSED")
    else:
        print("\n✗ Phase 1 check failed")
        print(f"  Checks: {checks}")
except Exception as e:
    print(f"Error: {e}")
EOF
```

### Phase 1 Success Criteria

| Metric | Target | Status |
|--------|--------|--------|
| SINDy max coefficient | < 10.0 | ✓ Pass / ✗ Fail |
| Forward simulation | yes | ✓ Pass / ✗ Fail |
| Smoothness | 1.5-2.0 | ✓ Pass / ✗ Fail |
| Plots generated | ≥ 13/15 | ✓ Pass / ✗ Fail |
| scTRAM continuity | > 0.5 | ✓ Pass / ✗ Fail |

---

## Phase 2: Low-Variance Gene Filtering + Correlation Preservation

### What Phase 2 Does

- Filters out bottom 30% variance genes (removes noise)
- Retains ~14,000 high-variance genes from 20,000
- Adds covariance loss to autoencoder fine-tuning
- Preserves gene-gene correlations in reconstruction

**Goal:** Improve target marker ranking and latent space structure

### Execution

```bash
cd neural_ode_ot

# Create timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PHASE2_DIR="experiments/runs/phase2_gene_filter_${TIMESTAMP}"

# Run Phase 2
echo "Starting Phase 2 execution..."
.pixi/envs/default/bin/python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/phase2_ot_gene_filter.yaml \
    --out_dir "$PHASE2_DIR"

echo "Phase 2 complete: $PHASE2_DIR"
```

**Expected Runtime:** 10-20 minutes (slightly longer than Phase 1)

**Console Output (Expected):**
```
Gene filtering: Removed 6000 low-variance genes, kept 14000
Train samples: torch.Size([...]), Test samples: torch.Size([...])
Phase 1 (Pre-training): 100%|████████| 30/30 [...]
Phase 2 (Fine-tuning): 100%|████████| 30/30 [...]
  (covariance loss component visible in loss values)
[Phase 1] OT high-resolution processing...
NODE Training: 100%|████████| 150/150 [...]
```

### Phase 2 Validation

```bash
cd neural_ode_ot

# Check outputs
echo "Checking Phase 2 outputs..."
test -f "$PHASE2_DIR/metrics.json" && echo "✓ metrics.json" || echo "✗ MISSING"

# Compare with Phase 1
python3 << 'EOF'
import json
import sys

phase1_dir = sys.argv[1] if len(sys.argv) > 1 else "PHASE1_DIR"
phase2_dir = sys.argv[2] if len(sys.argv) > 2 else "PHASE2_DIR"

try:
    with open(f"{phase1_dir}/metrics.json") as f:
        m1 = json.load(f)
    with open(f"{phase2_dir}/metrics.json") as f:
        m2 = json.load(f)
    
    print("\n=== Phase 1 vs Phase 2 Comparison ===")
    print(f"SINDy max coeff:")
    print(f"  Phase 1: {m1.get('sindy_cluster_0_max_coeff', 'N/A')}")
    print(f"  Phase 2: {m2.get('sindy_cluster_0_max_coeff', 'N/A')}")
    
    print(f"Top target genes:")
    print(f"  Phase 1: {m1.get('top_target_genes', [])[:5]}")
    print(f"  Phase 2: {m2.get('top_target_genes', [])[:5]}")
    
    if m2.get('sindy_cluster_0_max_coeff', float('inf')) < 10:
        print("\n✓ Phase 2 PASSED")
    else:
        print("\n✗ Phase 2 check failed")
except Exception as e:
    print(f"Error: {e}")
EOF
```

### Phase 2 Success Criteria

| Metric | Target | Status |
|--------|--------|--------|
| SINDy max coefficient | < 10.0 | ✓ Pass / ✗ Fail |
| Genes retained | 12,000-16,000 | ✓ Pass / ✗ Fail |
| Top markers improved | vs Phase 1 | ✓ Yes / ✗ No |
| Covariance loss active | visible in logs | ✓ Yes / ✗ No |

---

## Phase 3: Advanced UMAP Optimization & Visualization

### What Phase 3 Does

- Grid search UMAP parameters (n_neighbors, min_dist, metric)
- Scores via Silhouette coefficient
- Stratified UMAP by gene variance (3 panels)
- Optional VAE training for generative modeling

**Goal:** Publication-quality figures with optimized visualization

### Execution

```bash
cd neural_ode_ot

# Create timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PHASE3_DIR="experiments/runs/phase3_advanced_${TIMESTAMP}"

# Run Phase 3
echo "Starting Phase 3 execution..."
.pixi/envs/default/bin/python train_timeseries_uncertainty_phase3.py \
    --phase12_dir "$PHASE2_DIR" \
    --out_dir "$PHASE3_DIR" \
    --umap_optimization \
    --stratified_umap

echo "Phase 3 complete: $PHASE3_DIR"
```

**Expected Runtime:** 5-12 minutes

**Console Output (Expected):**
```
[Phase 3] Optimizing UMAP parameters (32 combinations)...
UMAP optimization: 100%|████████| 32/32 [...]
[Phase 3] Best UMAP: n_neighbors=15, min_dist=0.1, silhouette=0.4523
[Phase 3] Generating stratified UMAP by gene variance...
[Phase 3] Saved optimized UMAP to ...
[Phase 3] Saved stratified UMAP to ...
```

### Phase 3 Validation

```bash
cd neural_ode_ot

# Check outputs
echo "Checking Phase 3 outputs..."
test -f "$PHASE3_DIR/metrics_phase3.json" && echo "✓ metrics_phase3.json" || echo "✗ MISSING"
test -f "$PHASE3_DIR/umap_optimization_results.csv" && echo "✓ umap_optimization_results.csv" || echo "✗ MISSING"
test -f "$PHASE3_DIR/plots/umap_phase3_optimized.pdf" && echo "✓ umap_phase3_optimized.pdf" || echo "✗ MISSING"
test -f "$PHASE3_DIR/plots/umap_stratified_variance.pdf" && echo "✓ umap_stratified_variance.pdf" || echo "✗ MISSING"

# Check best UMAP parameters
echo ""
echo "=== Phase 3 UMAP Optimization Results ==="
head -5 "$PHASE3_DIR/umap_optimization_results.csv"
```

### Phase 3 Success Criteria

| Metric | Target | Status |
|--------|--------|--------|
| UMAP optimized | best params found | ✓ Yes / ✗ No |
| Silhouette score | > 0.3 | ✓ Pass / ✗ Fail |
| Stratified UMAP | 3 panels generated | ✓ Yes / ✗ No |
| All plots readable | no errors | ✓ Yes / ✗ No |

---

## Full Pipeline Validation Script

Create `validate_all_phases.py`:

```python
#!/usr/bin/env python3
import json
import os
import sys

def validate_phase(phase_num, phase_dir):
    """Validate a single phase output."""
    print(f"\n{'='*60}")
    print(f"Phase {phase_num} Validation: {phase_dir}")
    print('='*60)
    
    # Check files exist
    required_files = {
        'metrics.json': f'{phase_dir}/metrics.json',
        'config.yaml': f'{phase_dir}/config.yaml',
        'plots': f'{phase_dir}/plots'
    }
    
    all_exist = True
    for name, path in required_files.items():
        exists = os.path.exists(path)
        status = "✓" if exists else "✗"
        print(f"{status} {name}: {path}")
        if not exists:
            all_exist = False
    
    # Load metrics
    if os.path.exists(required_files['metrics.json']):
        with open(required_files['metrics.json']) as f:
            metrics = json.load(f)
        
        print(f"\nKey Metrics:")
        print(f"  SINDy max coeff: {metrics.get('sindy_cluster_0_max_coeff', 'N/A')}")
        print(f"  Forward sim: {metrics.get('forward_simulation_bounded', 'N/A')}")
        print(f"  Smoothness: {metrics.get('smoothness', 'N/A'):.4f}" if isinstance(metrics.get('smoothness'), (int, float)) else f"  Smoothness: {metrics.get('smoothness', 'N/A')}")
    
    # Count plots
    if os.path.exists(required_files['plots']):
        plot_count = len([f for f in os.listdir(required_files['plots']) if f.endswith('.pdf')])
        print(f"\n✓ Plots generated: {plot_count}")
    
    return all_exist

def main():
    if len(sys.argv) < 3:
        print("Usage: python validate_all_phases.py <phase1_dir> <phase2_dir> [phase3_dir]")
        sys.exit(1)
    
    phase1_dir = sys.argv[1]
    phase2_dir = sys.argv[2]
    phase3_dir = sys.argv[3] if len(sys.argv) > 3 else None
    
    # Validate Phase 1
    p1_ok = validate_phase(1, phase1_dir)
    
    # Validate Phase 2
    p2_ok = validate_phase(2, phase2_dir)
    
    # Validate Phase 3 if provided
    p3_ok = True
    if phase3_dir:
        p3_ok = validate_phase(3, phase3_dir)
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print('='*60)
    print(f"Phase 1: {'✓ PASS' if p1_ok else '✗ FAIL'}")
    print(f"Phase 2: {'✓ PASS' if p2_ok else '✗ FAIL'}")
    if phase3_dir:
        print(f"Phase 3: {'✓ PASS' if p3_ok else '✗ FAIL'}")
    
    overall = p1_ok and p2_ok and (p3_ok if phase3_dir else True)
    print(f"\nOverall: {'✓ ALL PASSED' if overall else '✗ FAILURES DETECTED'}")
    
    return 0 if overall else 1

if __name__ == '__main__':
    sys.exit(main())
```

### Run Validation

```bash
cd neural_ode_ot
python3 validate_all_phases.py "$PHASE1_DIR" "$PHASE2_DIR" "$PHASE3_DIR"
```

---

## Expected Results Summary

### After Phase 1

```
SINDy max coefficient: < 10.0 ✓
Forward simulation: yes ✓
Smoothness: 1.5-2.0 ✓
scTRAM continuity: > 0.5 ✓
Plots: 13-15/15 ✓
```

### After Phase 2 (improvement over Phase 1)

```
Genes retained: ~14,000 (70% of 20,000) ✓
Target markers ranked: Top 100-300 (vs #27108 before) ✓
SINDy stability: Maintained < 10.0 ✓
Covariance preservation: Active in loss ✓
```

### After Phase 3 (publication-ready)

```
UMAP parameters: Optimized via grid search ✓
Silhouette score: > 0.3 (good clustering) ✓
Stratified view: 3 panels by variance ✓
Markers visibility: Excellent ✓
```

---

## Timeline & Expectations

| Phase | Duration | Input | Output | Key Metric |
|-------|----------|-------|--------|-----------|
| **Phase 1** | 5-15 min | Raw GTEx data | OT trajectories | SINDy coeff < 10 |
| **Phase 2** | 10-20 min | Phase 1 output | Filtered + correlated | Markers ranked high |
| **Phase 3** | 5-12 min | Phase 2 output | UMAP + visualization | Publication figures |
| **Total** | 20-47 min | — | Complete analysis | Full pipeline ✓ |

---

## Troubleshooting

### Phase 1 Issues

**OOM (Out of Memory):**
```bash
# Reduce num_bins in code or use GPU
# For now, reduce batch size by filtering data first
```

**SINDy coefficients still large:**
```
→ Check: savgol_filter window length
→ Try: Reduce sinkhorn_eps in config (0.1 → 0.05)
```

### Phase 2 Issues

**Covariance loss becomes NaN:**
```yaml
# Reduce weight
node:
    cov_loss_weight: 0.01  # from 0.1
```

**Too many genes removed:**
```yaml
# Increase variance threshold
gene_filtering:
    variance_percentile: 20  # from 30 (keep 80% instead of 70%)
```

### Phase 3 Issues

**UMAP optimization very slow:**
```bash
# Reduce parameter grid
# Edit train_timeseries_uncertainty_phase3.py
umap_param_grid:
    n_neighbors: [10, 15, 20]      # from [5,10,15,20,30]
    min_dist: [0.05, 0.1]          # from [0.01,0.05,0.1,0.2,0.3]
```

---

## Files Reference

| File | Purpose | Type |
|------|---------|------|
| `train_timeseries_uncertainty_v12.py` | Phase 1 & 2 main script | Python |
| `train_timeseries_uncertainty_phase3.py` | Phase 3 advanced viz | Python |
| `exp_001_baseline.yaml` | Phase 1 config | YAML |
| `phase2_ot_gene_filter.yaml` | Phase 2 config | YAML |
| `phase3_advanced_visualization.yaml` | Phase 3 config | YAML |
| `PHASE1_IMPLEMENTATION_SUMMARY.md` | Phase 1 details | Doc |
| `PHASE2_IMPLEMENTATION_SUMMARY.md` | Phase 2 details | Doc |
| `PHASE3_IMPLEMENTATION_SUMMARY.md` | Phase 3 details | Doc |

---

## Advanced Usage

### Custom Configurations

Create `phase2_aggressive.yaml`:
```yaml
gene_filtering:
    variance_percentile: 40
node:
    cov_loss_weight: 0.2
```

Run:
```bash
python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/phase2_aggressive.yaml \
    --out_dir experiments/runs/phase2_aggressive_$(date +%Y%m%d_%H%M%S)
```

### Batch Execution Script

Create `run_all_phases.sh`:
```bash
#!/bin/bash
set -e

cd neural_ode_ot

# Phase 1
PHASE1=$(date +%Y%m%d_%H%M%S)
PHASE1_DIR="experiments/runs/phase1_ot_hires_${PHASE1}"
echo "=== Phase 1 ==="
.pixi/envs/default/bin/python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/exp_001_baseline.yaml \
    --out_dir "$PHASE1_DIR"

# Phase 2
PHASE2=$(date +%Y%m%d_%H%M%S)
PHASE2_DIR="experiments/runs/phase2_gene_filter_${PHASE2}"
echo "=== Phase 2 ==="
.pixi/envs/default/bin/python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/phase2_ot_gene_filter.yaml \
    --out_dir "$PHASE2_DIR"

# Phase 3
PHASE3=$(date +%Y%m%d_%H%M%S)
PHASE3_DIR="experiments/runs/phase3_advanced_${PHASE3}"
echo "=== Phase 3 ==="
.pixi/envs/default/bin/python train_timeseries_uncertainty_phase3.py \
    --phase12_dir "$PHASE2_DIR" \
    --out_dir "$PHASE3_DIR" \
    --umap_optimization \
    --stratified_umap

# Validate
echo "=== Validation ==="
python3 validate_all_phases.py "$PHASE1_DIR" "$PHASE2_DIR" "$PHASE3_DIR"

echo "All phases complete!"
echo "  Phase 1: $PHASE1_DIR"
echo "  Phase 2: $PHASE2_DIR"
echo "  Phase 3: $PHASE3_DIR"
```

Run:
```bash
chmod +x run_all_phases.sh
./run_all_phases.sh
```

---

## Success Definition

### ✓ Full Success
- All 3 phases complete without errors
- All validation criteria met
- Publication-quality figures generated
- SINDy equations numerically stable
- Target markers ranked in top 100-300

### ⚠ Partial Success
- Phase 1 & 2 complete, Phase 3 optional
- Core functionality working
- Minor issues in visualization only

### ✗ Needs Debugging
- Phase 1 or 2 fails
- Review diagnostic output
- Check data integrity
- Adjust parameters per troubleshooting guide

---

## Next Steps

**After Complete Success:**
1. Compile Phase 1/2/3 results into final report
2. Generate comparison tables across phases
3. Extract top marker genes for validation
4. Prepare manuscript figures
5. Archive complete run for reproducibility

---

**Status:** Complete guide ready for execution  
**Last Updated:** 2025-04-17
