# exp_000: GAM Baseline for Lifespan Gene Expression Trajectories

## Overview

**exp_000** is a baseline implementation using **Generalized Additive Models (GAM)** for extracting gene expression trajectories across the lifespan. This represents the state-of-the-art non-neural, traditional statistical approach used in contemporary neuroscience research.

### Reference Methods

- **Bethlehem et al. 2022**: "Brain charts for the human lifespan" (Nature 604, 525–533)
- **Dear et al. 2024**: "Cortical gene expression architecture links healthy neurodevelopment..." (Nat Neurosci 27, 1075–1086)

Both papers use smooth spline-based methods (GAM, LOWESS, or similar) to model developmental and lifespan trajectories without deep neural networks.

## Rationale

GAM is selected as a baseline because:

1. **Interpretability**: Simple, smooth basis functions (splines) directly model trajectory shapes
2. **Biological validity**: Appropriate for modeling multi-phase trajectories (development → stability → aging)
3. **Computational efficiency**: CPU-based, no GPU required
4. **Reproducibility**: Well-established statistical method with clear assumptions
5. **Comparison point**: Enables fair comparison with Neural ODE + SINDy approaches

## Method

### General Additive Model (GAM)

Each gene's expression trajectory is modeled as:

```
E[gene_expression_i | age] = β₀ + Σ f_j(age)
```

Where:
- `f_j` are smooth basis functions (cubic B-splines)
- `age` is the independent variable (0-100 years)
- Smoothness is controlled by regularization parameter `lam`

### Implementation Details

| Component | Configuration | Purpose |
|-----------|---------------|---------|
| **Spline basis** | 15 basis functions | Balance smoothness and complexity |
| **Smoothing parameter (λ)** | 0.6 | Moderate regularization to prevent overfitting |
| **Spline order** | 3 (cubic) | Standard choice for biological trajectories |
| **Age normalization** | [0, 1] | Numerical stability |
| **Continuity** | C² (smooth to 2nd derivative) | Ensures realistic trajectories |

### Trajectory Quality Metrics

1. **Smoothness**: ∫(d²y/dx²)² dx (Lower is smoother)
2. **Continuity**: Absence of discontinuities across age range
3. **R² score**: Goodness of fit on training data (per gene)
4. **Variance**: Total expression variance across lifespan

## Running exp_000

### Prerequisites

```bash
pip install pygam scanpy anndata pyyaml matplotlib pandas numpy scipy scikit-learn
```

### Basic Execution

```bash
# Using default configuration
python train_gam_baseline.py \
  --out_dir experiments/runs/exp_000_baseline_$(date +%Y%m%d_%H%M%S)

# With custom configuration
python train_gam_baseline.py \
  --config experiments/configs/exp_000_gam_baseline.yaml \
  --out_dir experiments/runs/exp_000_custom_run
```

### Configuration File

See `experiments/configs/exp_000_gam_baseline.yaml` for customizable parameters:

```yaml
gam:
  n_splines: 15              # Increase for more flexibility
  lam: 0.6                   # 0=wiggly, 1=very smooth
  spline_order: 3            # 3=cubic (recommended)
  max_iter: 100              # Fitting iterations

trajectory:
  n_timepoints: 100          # Resolution of output trajectory
  age_range: [0, 100]        # Age span in years
```

## Output Structure

```
experiments/runs/exp_000_gam_baseline_YYYYMMDD_HHMMSS/
├── summary.txt                        # Main results report
├── metrics.json                       # Numerical metrics
├── known_markers_trajectories.csv     # Known marker statistics
├── novel_candidates.csv               # Novel candidate rankings
└── plots/
    ├── trajectory_BDNF.png            # Individual gene plots
    ├── trajectory_CAMK2A.png
    └── ... (one per known marker)
```

### Key Output Files

#### summary.txt
High-level summary of analysis:
- GAM configuration used
- Trajectory metrics (smoothness, continuity)
- Known marker validation results
- Top 20 novel candidates

#### metrics.json
Machine-readable metrics:
```json
{
  "method": "gam",
  "metrics": {
    "smoothness": 0.0245,
    "continuity": 0.9876,
    "trajectory_variance": 0.3421
  },
  "n_genes_analyzed": 19987,
  "n_known_markers": 38,
  "n_candidates": 19949
}
```

#### known_markers_trajectories.csv
Per-gene statistics for 38 known neuroplasticity markers:
```
gene,mean_expression,max_expression,min_expression,trajectory_variance,dynamic_range
BDNF,0.45,0.89,0.12,0.067,0.77
CAMK2A,0.38,0.72,0.08,0.054,0.64
...
```

#### novel_candidates.csv
Ranked list of candidate genes by trajectory characteristics:
```
gene,variance,dynamic_range,smoothness,composite_score
SIRT3,0.068,0.75,0.0012,0.287
MPV17,0.056,0.68,0.0010,0.271
...
```

For a short overview of the `model_hybrid` outputs, also see `experiments/notes/hybrid_diagnostics_summary.md`.


## Hybrid Embedding Diagnostics for Neural ODE Comparison

Before interpreting the GAM baseline against Neural ODE / SINDy models, it is useful to confirm that the neural hybrid encoder-decoder stage learns a biologically meaningful latent space. The current pipeline reports a set of **hybrid embedding diagnostics** for the `model_hybrid` stage in the ODE runner, and these diagnostics should be read alongside the GAM baseline.

### What to look for in the hybrid diagnostics

1. **Latent age gradient**
   - PCA and UMAP projections should show smooth age organization.
   - Strong gradients indicate that the learned representation is time-aware.

2. **Age regression on latent**
   - `latent_age_r2`, `latent_age_rmse`, `latent_age_mae`, and `latent_age_spearman`
   - Good values mean that age is recoverable from the latent space.

3. **Reconstruction / covariance preservation**
   - `recon_rmse_train`, `recon_mae_train`
   - `covariance_mse_train`
   - These quantify whether expression structure and gene-gene relationships are preserved.

4. **Phase 1 vs Phase 2 comparison**
   - The pipeline now reports Phase 1 and Phase 2 embeddings separately.
   - `phase1_phase2_latent_cka` / `phase1_phase2_latent_svcca` indicate whether refinement is stable rather than destructive.
   - Phase-specific reconstruction errors show whether fine-tuning improves or harms the learned manifold.

5. **Cluster coherence / marker recovery / stability**
   - `latent_cluster_silhouette`
   - `latent_cluster_explained_variance`
   - `hybrid_marker_recovery.csv`
   - `hybrid_cluster_seed_stability.csv`
   - These are useful sanity checks before trusting downstream candidate ranking.

6. **Trustworthiness / neighborhood preservation**
   - `trustworthiness_train` and `trustworthiness_all`
   - These indicate whether local geometry is preserved in latent space.

### Recommended reading order for hybrid outputs

1. `hybrid_embedding_diagnostics.csv`
2. `hybrid_embedding_diagnostics.png`
3. `hybrid_embedding_phase_comparison.png`
4. `hybrid_latent_cluster_umap.png`
5. `hybrid_marker_recovery.csv`
6. `hybrid_cluster_seed_stability.csv`

### How this helps interpretation

- If the hybrid latent space shows a clean age gradient and good age regression, the ODE pipeline has a strong developmental basis.
- If Phase 1 to Phase 2 similarity remains high while reconstruction improves, fine-tuning is likely refining rather than overwriting the representation.
- If cluster coherence and marker recovery are good, downstream candidate extraction is more credible.
- If trustworthiness is poor or CKA/SVCCA collapses, the latent structure may be too unstable for strong biological claims.

## Comparison with Neural ODE Approaches

| Aspect | GAM (exp_000) | Neural ODE + SINDy (exp_027/028) |
|--------|---------------|--------------------------------|
| **Model** | Statistical (splines) | Parametric (learned ODE) |
| **Interpretability** | Direct (smooth functions) | Equations (SINDy terms) |
| **Computation** | CPU, seconds | GPU, minutes |
| **Flexibility** | Limited to smoothness | Learns complex dynamics |
| **Uncertainty** | Bootstrap resampling | Monte Carlo dropout |
| **Domain knowledge** | Limited | Can incorporate trapping penalty |
| **Scalability** | All genes | Limited by SINDy (currently top_k) |

## Expected Results

### Known Markers
- Most known neuroplasticity markers should show smooth trajectories
- Expected variance range: 0.04–0.08
- R² scores typically: 0.7–0.95

### Novel Candidates
- ~19,900 candidate genes ranked by trajectory characteristics
- Top candidates: SIRT3, MPV17, ZNF391, ZER1, FBXL15
- Score range: 0.15–0.35

### Validation
- Compare with exp_027/028 marker rankings
- Should show similar top-ranking markers (JUN, BDNF, TP53)
- Differences highlight value of neural ODE approach

## Interpretation Guide

### High Trajectory Variance → Dynamic Gene
- Genes with variance > 0.06 show significant lifespan changes
- Candidates for regulatory or marker roles

### High Dynamic Range → Large Amplitude Changes
- Genes with max/min ratio > 3.0 show dramatic shifts
- Potentially aging-related or developmental switches

### Low Smoothness → Noisy Data or Multiple Phases
- Genes with high second-derivative energy may have phase transitions
- Consider if real biology (e.g., critical developmental windows)

## Known Limitations

1. **No dynamics modeling**: GAM captures static smooth curves, not differential equations
2. **Age binning artifacts**: Depends on input age distribution
3. **No multivariate relationships**: Each gene fitted independently
4. **Scale-dependent**: Requires proper data standardization
5. **Spline artifacts**: Edge effects at age boundaries (0 and 100 years)

## Future Improvements

- [ ] Include hierarchical GAM (account for tissue/cell-type effects)
- [ ] Tensor product GAM for multi-tissue modeling
- [ ] Incorporate uncertainty directly in GAM fitting
- [ ] Compare with LOWESS smoothing variant
- [ ] Cross-validation for optimal spline selection

## Citation

If using this baseline in publications, cite:

```bibtex
@article{Bethlehem2022,
  title={Brain charts for the human lifespan},
  author={Bethlehem, R.A.I. and others},
  journal={Nature},
  volume={604},
  pages={525--533},
  year={2022}
}

@article{Dear2024,
  title={Cortical gene expression architecture links healthy neurodevelopment 
         to the imaging, transcriptomics and genetics of autism and schizophrenia},
  author={Dear, R. and others},
  journal={Nat Neurosci},
  volume={27},
  pages={1075--1086},
  year={2024}
}
```

## Troubleshooting

### pygam not found
```bash
pip install pygam
```

### Memory issues with large datasets
```python
# In config: reduce n_splines
gam:
  n_splines: 10  # Default 15
```

### Poor GAM fit (R² < 0.5)
```yaml
gam:
  lam: 0.3        # Less smoothing (more wiggly)
  n_splines: 20   # More basis functions
```

### No age information
- Script will assign random ages [0, 100]
- Provide age in `adata.obs['age']` for better results

---

**Version**: 1.0  
**Last Updated**: 2026-04-18  
**Status**: Reference baseline for exp_000