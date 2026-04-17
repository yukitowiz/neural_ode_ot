# Phase 1 & Phase 2: Complete Execution & Comparison Guide

## Quick Start

### Phase 1: High-Resolution OT Trajectory
```bash
cd neural_ode_ot
.pixi/envs/default/bin/python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/exp_001_baseline.yaml \
    --out_dir experiments/runs/phase1_ot_hires_$(date +%Y%m%d_%H%M%S)
```

### Phase 2: Low-Variance Gene Filtering + Covariance Loss
```bash
cd neural_ode_ot
.pixi/envs/default/bin/python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/phase2_ot_gene_filter.yaml \
    --out_dir experiments/runs/phase2_gene_filter_$(date +%Y%m%d_%H%M%S)
```

---

## Phase 1: High-Resolution OT Trajectory

### What It Does
Solves numerical instability in SINDy by improving OT trajectory quality:
- **num_bins: 5 → 30** (6x higher temporal resolution)
- **Cell normalization:** Min-sampling strategy for balanced OT
- **Adaptive regularization:** Sinkhorn eps gradually decreases (0.1 → 0.05)
- **Smoothing:** Savitzky-Golay filter on latent trajectories

### Why It Matters
Previous experiment (exp_001_baseline) showed:
- SINDy coefficients: 56.38 (extreme → indicates numerical instability)
- Forward simulation: Failed in all 7 clusters
- Missing plots: Violin plots, neighbor trajectories didn't generate

### Expected Improvements
| Metric | Before | Target |
|--------|--------|--------|
| SINDy max coeff | 56.38 | < 10.0 |
| Forward sim success | 0/7 clusters | 6-7/7 clusters |
| Plots generated | ~8/15 | 13-15/15 |
| Smoothness | 2.0471 | 1.5-2.0 |
| scTRAM continuity | 0.0050 | > 0.5 |

### Metrics to Check After Phase 1
```python
import json

with open('metrics.json') as f:
    m = json.load(f)

print("=== Phase 1 Validation ===")
print(f"SINDy max coefficient: {m.get('sindy_cluster_0_max_coeff')}")
print(f"Forward simulation success: {m.get('forward_simulation_bounded')}")
print(f"Smoothness: {m.get('smoothness')}")
print(f"scTRAM local continuity: {m.get('scTRAM_local_continuity')}")
print(f"scTRAM sequential EMD: {m.get('scTRAM_sequential_emd')}")

# Expected output:
# SINDy max coefficient: < 10.0 ✓
# Forward simulation success: yes ✓
# Smoothness: 1.5-2.0 ✓
```

### Files Generated
- `config.yaml` - Input configuration copy
- `metrics.json` - Quantitative metrics
- `sindy_equations.txt` - Discovered equations
- `summary.txt` - Text summary
- `plots/` - All visualization outputs
- `git_info.json` - Git version tracking

---

## Phase 2: Low-Variance Gene Filtering + Covariance Loss

### What It Does
Improves marker gene ranking and latent space structure:
- **Gene filtering:** Keep only top 70% variance genes (remove noise)
- **Covariance loss:** Preserve gene-gene correlations in autoencoder
- **Config-controlled:** Easy to adjust thresholds

### Why It Matters
Previous experiment showed:
- Target markers ranked very low: BDNF #27108, ARC #51620
- Signal-to-noise ratio poor
- Autoencoder doesn't preserve biological correlations

### Expected Improvements
| Metric | Phase 1 | Phase 2 Target |
|--------|---------|----------------|
| Genes retained | 20,000 | ~14,000 (70%) |
| BDNF rank | #27108 | #50-200 |
| ARC rank | #51620 | #50-200 |
| Latent space structure | Baseline | Improved |
| Gene correlation preservation | None | Enforced |

### Metrics to Check After Phase 2
```python
import json

with open('metrics.json') as f:
    m = json.load(f)

print("=== Phase 2 Validation ===")
print(f"Number of genes retained: {m.get('num_genes_retained')}")
print(f"SINDy max coefficient: {m.get('sindy_cluster_0_max_coeff')}")
print(f"Top target genes: {m.get('top_target_genes', [])[:10]}")

# Expected output:
# Number of genes retained: ~14000 ✓
# SINDy max coefficient: < 10.0 ✓
# Top target genes: ['BDNF', 'ARC', 'GAP43', ...] ✓
```

### Files Generated
Same as Phase 1, with improved marker rankings and plots

---

## Running Both Phases: Complete Workflow

### Step 1: Run Phase 1
```bash
cd neural_ode_ot
export TIMESTAMP=$(date +%Y%m%d_%H%M%S)
export PHASE1_DIR="experiments/runs/phase1_ot_hires_${TIMESTAMP}"

.pixi/envs/default/bin/python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/exp_001_baseline.yaml \
    --out_dir "$PHASE1_DIR"

echo "Phase 1 output: $PHASE1_DIR"
```

Expected runtime: 5-15 minutes

### Step 2: Validate Phase 1
```bash
cd neural_ode_ot

# Check metrics
python3 << 'EOF'
import json
import os

with open("$PHASE1_DIR/metrics.json") as f:
    m = json.load(f)

print("Phase 1 Results:")
print(f"  SINDy max coeff: {m.get('sindy_cluster_0_max_coeff')} (should be < 10)")
print(f"  Forward sim: {m.get('forward_simulation_bounded')} (should be 'yes')")
print(f"  Smoothness: {m.get('smoothness')} (should be 1.5-2.0)")

# Check if Phase 1 succeeded
if (m.get('sindy_cluster_0_max_coeff', float('inf')) < 10 and
    m.get('forward_simulation_bounded') == 'yes'):
    print("\n✓ Phase 1 PASSED - Proceed to Phase 2")
else:
    print("\n✗ Phase 1 FAILED - Review metrics")
EOF
```

### Step 3: Run Phase 2
```bash
cd neural_ode_ot
export TIMESTAMP=$(date +%Y%m%d_%H%M%S)
export PHASE2_DIR="experiments/runs/phase2_gene_filter_${TIMESTAMP}"

.pixi/envs/default/bin/python train_timeseries_uncertainty_v12.py \
    --config experiments/configs/phase2_ot_gene_filter.yaml \
    --out_dir "$PHASE2_DIR"

echo "Phase 2 output: $PHASE2_DIR"
```

Expected runtime: 10-20 minutes (slightly longer due to covariance loss)

### Step 4: Validate Phase 2
```bash
cd neural_ode_ot

python3 << 'EOF'
import json

with open("$PHASE2_DIR/metrics.json") as f:
    m = json.load(f)

print("Phase 2 Results:")
print(f"  Genes retained: {m.get('num_genes_filtered', 'N/A')}")
print(f"  SINDy max coeff: {m.get('sindy_cluster_0_max_coeff')}")
print(f"  Top target genes: {m.get('top_target_genes', [])[:5]}")

# Check if Phase 2 succeeded
if m.get('sindy_cluster_0_max_coeff', float('inf')) < 10:
    print("\n✓ Phase 2 PASSED")
else:
    print("\n✗ Phase 2 FAILED - Review metrics")
EOF
```

---

## Comparing Phase 1 vs Phase 2

### Create Comparison Script

```python
# compare_phases.py
import json
import os
import sys

def load_metrics(run_dir):
    with open(os.path.join(run_dir, 'metrics.json')) as f:
        return json.load(f)

def compare_phases(phase1_dir, phase2_dir):
    m1 = load_metrics(phase1_dir)
    m2 = load_metrics(phase2_dir)
    
    metrics_to_compare = [
        ('sindy_cluster_0_max_coeff', 'SINDy Max Coefficient (lower is better)'),
        ('smoothness', 'Smoothness (lower is better)'),
        ('scTRAM_local_continuity', 'scTRAM Local Continuity (higher is better)'),
        ('scTRAM_sequential_emd', 'scTRAM Sequential EMD (lower is better)'),
        ('forward_simulation_bounded', 'Forward Simulation Success'),
    ]
    
    print("=" * 80)
    print("Phase 1 vs Phase 2 Comparison")
    print("=" * 80)
    
    for metric_key, metric_name in metrics_to_compare:
        v1 = m1.get(metric_key, 'N/A')
        v2 = m2.get(metric_key, 'N/A')
        
        print(f"\n{metric_name}:")
        print(f"  Phase 1: {v1}")
        print(f"  Phase 2: {v2}")
        
        # Determine improvement
        if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            if metric_name.endswith('(lower is better)'):
                if v2 < v1:
                    improvement = f"↓ {((v1-v2)/v1*100):.1f}% improvement"
                else:
                    improvement = f"↑ {((v2-v1)/v1*100):.1f}% worse"
            else:  # higher is better
                if v2 > v1:
                    improvement = f"↑ {((v2-v1)/v1*100):.1f}% improvement"
                else:
                    improvement = f"↓ {((v1-v2)/v1*100):.1f}% worse"
            print(f"  Change: {improvement}")
    
    # Target markers comparison
    print("\n" + "=" * 80)
    print("Target Gene Rankings (Top 10):")
    print("=" * 80)
    
    top1 = m1.get('top_target_genes', [])[:10]
    top2 = m2.get('top_target_genes', [])[:10]
    
    print(f"\nPhase 1 Top Markers: {top1}")
    print(f"Phase 2 Top Markers: {top2}")
    
    # Improvement summary
    print("\n" + "=" * 80)
    print("Overall Summary:")
    print("=" * 80)
    
    max_coeff_1 = m1.get('sindy_cluster_0_max_coeff', float('inf'))
    max_coeff_2 = m2.get('sindy_cluster_0_max_coeff', float('inf'))
    
    phase1_score = sum([
        1 if max_coeff_1 < 10 else 0,
        1 if m1.get('forward_simulation_bounded') == 'yes' else 0,
        1 if m1.get('scTRAM_local_continuity', 0) > 0.5 else 0,
    ])
    
    phase2_score = sum([
        1 if max_coeff_2 < 10 else 0,
        1 if m2.get('forward_simulation_bounded') == 'yes' else 0,
        1 if m2.get('scTRAM_local_continuity', 0) > 0.5 else 0,
    ])
    
    print(f"Phase 1 Quality Score: {phase1_score}/3")
    print(f"Phase 2 Quality Score: {phase2_score}/3")
    
    if phase2_score > phase1_score:
        print("\n✓ Phase 2 is an improvement")
    elif phase2_score == phase1_score:
        print("\n= Phase 2 is equivalent")
    else:
        print("\n✗ Phase 2 is worse - may need adjustment")

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python compare_phases.py <phase1_dir> <phase2_dir>")
        sys.exit(1)
    
    compare_phases(sys.argv[1], sys.argv[2])
```

### Run Comparison
```bash
cd neural_ode_ot
python3 compare_phases.py "$PHASE1_DIR" "$PHASE2_DIR"
```

---

## Visual Comparison: Plots

### Checking Plots Quality

#### Phase 1 Output
```
phase1_ot_hires_YYYYMMDD_HHMMSS/plots/
├── umap_gene_trajectories.pdf
├── marker_ranking_panel.pdf
├── target_gene_rank_table.pdf
├── cluster_summary_panel.pdf
└── ... (13-15 total plots)
```

#### Phase 2 Output
```
phase2_gene_filter_YYYYMMDD_HHMMSS/plots/
├── umap_gene_trajectories.pdf      (Should be clearer)
├── marker_ranking_panel.pdf        (Should show higher-ranked markers)
├── target_gene_rank_table.pdf      (Should be more concentrated at top)
├── cluster_summary_panel.pdf       (May show better separation)
└── ... (13-15 total plots)
```

### Visual Inspection Checklist

**Phase 1:**
- [ ] UMAP shows clustering (even if subtle)
- [ ] Marker ranking plot exists
- [ ] Neighbor trajectories plot exists
- [ ] All 13-15 expected plots present

**Phase 2:**
- [ ] UMAP shows clearer clustering than Phase 1
- [ ] Known markers (BDNF, ARC) appear in ranking plot
- [ ] Target gene rank table concentrated in top 200
- [ ] All plots present and readable

---

## Configuration Options

### Phase 1 Config (exp_001_baseline.yaml)
- `num_bins`: Fixed at 30 in code
- `sinkhorn_eps`: 0.1 (adaptive in code: 0.1 → 0.05)
- `filter_low_variance`: false (no filtering)

### Phase 2 Config (phase2_ot_gene_filter.yaml)
- `num_bins`: Fixed at 30 in code (same as Phase 1)
- `sinkhorn_eps`: 0.1 (same as Phase 1)
- `filter_low_variance`: **true** (enable filtering)
- `variance_percentile`: 30 (keep top 70%)
- `use_covariance_loss`: **true** (enable covariance loss)
- `cov_loss_weight`: 0.1 (10% of total loss)

### Custom Configs

#### More Aggressive Filtering
```yaml
# phase2_aggressive_filter.yaml
gene_filtering:
    filter_low_variance: true
    variance_percentile: 40  # Keep top 60% (more aggressive)

node:
    use_covariance_loss: true
    cov_loss_weight: 0.2     # Higher weight
```

#### Conservative Filtering
```yaml
# phase2_conservative_filter.yaml
gene_filtering:
    filter_low_variance: true
    variance_percentile: 20  # Keep top 80% (less aggressive)

node:
    use_covariance_loss: true
    cov_loss_weight: 0.05    # Lower weight
```

---

## Troubleshooting

### Phase 1 Issues

#### Problem: OOM (Out of Memory)
**Solution:**
- Reduce `num_bins` from 30 → 20 in code
- Run on GPU if available

#### Problem: SINDy coefficients still large (> 10)
**Solution:**
- Increase Savitzky-Golay window_length in code (5 → 7)
- Reduce `sinkhorn_eps` in config (0.1 → 0.05)

#### Problem: Forward simulation still fails
**Solution:**
- Check if trajectories are NaN: Add debug print in code
- Verify OT convergence by checking M (cost matrix)

### Phase 2 Issues

#### Problem: Covariance loss becomes NaN
**Solution:**
- Reduce `cov_loss_weight` from 0.1 → 0.01
- Check if remaining genes are too correlated

#### Problem: Target markers still rank low
**Solution:**
- Increase filtering: `variance_percentile` 30 → 40
- Higher covariance weight: 0.1 → 0.2

#### Problem: Number of genes too low after filtering
**Solution:**
- Reduce filtering: `variance_percentile` 30 → 20
- Or disable filtering and use Phase 1 results

---

## Expected Timeline

| Phase | Duration | Status |
|-------|----------|--------|
| Phase 1 | 5-15 min | Ready to run |
| Phase 1 Validation | < 1 min | Quick check |
| Phase 2 | 10-20 min | Ready to run |
| Phase 2 Validation | < 1 min | Quick check |
| Comparison | < 1 min | Quick check |
| **Total** | **~30-40 min** | Complete analysis |

---

## Success Criteria

### Phase 1 Success
```
✓ SINDy max coefficient < 10.0
✓ Forward simulation success == "yes"
✓ Smoothness 1.5-2.0
✓ scTRAM local continuity > 0.5
✓ All 13-15 plots generated
```

### Phase 2 Success
```
✓ All Phase 1 criteria maintained
✓ Genes retained: ~12,000-16,000
✓ Top target genes include known markers
✓ Covariance preservation active (logs show cov_loss component)
✓ UMAP appears clearer/more structured
```

---

## Next Steps

### If Both Phases Succeed
→ Proceed to Phase 3:
- UMAP parameter optimization
- Distributional matching (MMD/SWD)
- Advanced trajectory analysis

### If Phase 1 Succeeds, Phase 2 Fails
→ Revert to Phase 1, adjust Phase 2 config:
- Reduce filtering aggressiveness
- Lower covariance loss weight

### If Phase 1 Fails
→ Debug OT trajectory:
- Check cell distribution across bins
- Verify Sinkhorn convergence
- Try reducing num_bins to 20

---

## Implementation Status
- ✅ Phase 1 code integrated
- ✅ Phase 2 code integrated
- ✅ Configs created
- ✅ Validation scripts ready
- ⏳ Ready for execution

**Last Updated:** 2025-04-17