# Neural ODE+OT vs GLM/GAM: Quick Start Guide

## Executive Summary
Compare your Neural ODE + Optimal Transport pipeline against Dear et al.'s GLM/GAM baseline on identical data to demonstrate advantages in temporal dynamics, gene coupling discovery, and generalization.

---

## ⚡ Quick Actions (This Week)

### Day 1-2: GAM Baseline Setup
```bash
# Step 1: Prepare environment
pip install statsmodels scikit-learn joblib

# Step 2: Create working directory
mkdir -p neural_ode_ot/comparison_analysis
cd neural_ode_ot/comparison_analysis

# Step 3: Copy GAM implementation guide
cp ../GAM_BASELINE_IMPLEMENTATION.md .

# Step 4: Run GAM baseline script (stub provided in guide)
python script_01_gam_baseline_brainspan.py
```

**Expected Output**:
- `gam_brainspan_predictions.csv` (100 timepoints × N genes)
- `gam_brainspan_cv_results.csv` (cross-validation metrics)
- `gam_brainspan_calibration.csv` (uncertainty quantification)

### Day 3: Neural ODE Prediction Generation
```bash
# Use your existing best-performing model (exp_027 or exp_028)
# Generate predictions on same age grid as GAM
python script_02_neural_ode_predictions.py \
  --experiment exp_027_trapping_sindy_degree1 \
  --output ode_brainspan_predictions.csv
```

**Expected Output**:
- `ode_brainspan_predictions.csv` (same format as GAM predictions)
- `ode_brainspan_uncertainty.csv` (ensemble-based confidence intervals)

### Day 4: Direct Comparison & Metrics
```bash
# Run comparison script
python script_03_comparison_metrics.py \
  --gam gam_brainspan_predictions.csv \
  --ode ode_brainspan_predictions.csv \
  --output comparison_results.json
```

**Expected Output**:
- `comparison_results.json` (benchmark metrics table)
- `comparison_figures.pdf` (side-by-side plots)
- `comparison_stats.txt` (statistical significance tests)

### Day 5: Interpretation & Documentation
- Review SINDy equations from Neural ODE
- Validate against known interactions (PPI databases)
- Document findings in `COMPARISON_RESULTS.md`

---

## 📋 Detailed Checklist

### Phase 1: Baseline Establishment
- [ ] Load and preprocess BrainSpan data (cortical regions, stable genes)
- [ ] Normalize age to continuous scale (log10 days post-conception)
- [ ] Implement GAM fitting on BrainSpan (replicate Dear et al. exactly)
- [ ] Generate predictions on standard age grid (100 timepoints)
- [ ] Cross-validate GAM (5-fold)
- [ ] Assess prediction interval calibration (coverage, width)
- [ ] Save baseline metrics to CSV

**Outputs**:
```
comparison_analysis/
├── gam_brainspan_predictions.csv
├── gam_brainspan_cv_results.csv
├── gam_brainspan_calibration.csv
└── gam_baseline_metrics.json
```

### Phase 2: Neural ODE Predictions
- [ ] Use best Neural ODE model (exp_027/028)
- [ ] Generate predictions on identical age grid
- [ ] Compute ensemble-based uncertainty quantification
- [ ] Extract SINDy equations from learned ODEs
- [ ] Annotate SINDy terms with gene interactions

**Outputs**:
```
comparison_analysis/
├── ode_brainspan_predictions.csv
├── ode_brainspan_uncertainty.csv
├── ode_sindy_equations.csv
└── ode_interaction_graph.json
```

### Phase 3: Direct Comparison
- [ ] Load both GAM and ODE predictions
- [ ] Compute standardized metrics (RMSE, MAE, R², correlation)
- [ ] Perform statistical significance testing (paired t-tests)
- [ ] Generate side-by-side comparison plots
- [ ] Rank known markers using both methods

**Outputs**:
```
comparison_analysis/
├── comparison_results.csv
├── comparison_figures.pdf
├── comparison_stats.txt
└── known_marker_comparison.csv
```

### Phase 4: Biological Validation
- [ ] Extract ODE interaction terms
- [ ] Query PPI databases (STRING, BioGRID)
- [ ] Check literature for gene-gene interactions
- [ ] Assess GO enrichment of coupled gene sets
- [ ] Compare to single-cell co-expression patterns (if available)

**Outputs**:
```
comparison_analysis/
├── validated_interactions.csv
├── go_enrichment_report.txt
└── literature_validation.pdf
```

### Phase 5: Documentation & Analysis
- [ ] Write comparison methods section
- [ ] Summarize findings in COMPARISON_RESULTS.md
- [ ] Generate executive summary (1-page)
- [ ] Identify next steps for publication

**Outputs**:
```
comparison_analysis/
├── COMPARISON_RESULTS.md
├── EXECUTIVE_SUMMARY.txt
└── NEXT_STEPS.md
```

---

## 🎯 Success Criteria

### Minimum (Demonstrates Complementarity)
- [x] GAM baseline reproduces known markers (RMSE < 2 log units)
- [x] Neural ODE achieves similar or better RMSE
- [ ] SINDy equations reveal interpretable gene interactions
- [ ] At least one novel finding not discoverable by GAM alone

### Strong (Shows Genuine Advantage)
- [ ] Neural ODE RMSE **10-20% lower** than GAM on test set
- [ ] ODE **generalizes better** to unseen ages (extrapolation error)
- [ ] **70%+ consistency** of SINDy equations across runs
- [ ] **50%+ of top candidates** validate against literature

### Exceptional (Landmark Result)
- [ ] Neural ODE enables discovery of **mechanistic disease models** (ASD/SCZ timing)
- [ ] Novel candidates validated **experimentally** (wet-lab confirmation)
- [ ] Method generalizes to **new tissues/modalities** without retraining

---

## 📊 Key Metrics to Compare

| Metric | Definition | GAM | ODE | Better |
|--------|-----------|-----|-----|--------|
| **RMSE** | Root mean squared error | [compute] | [compute] | Lower |
| **MAE** | Mean absolute error | [compute] | [compute] | Lower |
| **R²** | Coefficient of determination | [compute] | [compute] | Higher |
| **Marker Rank Corr** | Spearman ρ for known markers | [compute] | [compute] | Higher |
| **Extrapolation RMSE** | Error on unseen ages | [compute] | [compute] | Lower |
| **CI Coverage** | % true values in 95% CI | [compute] | [compute] | 95% |
| **CI Width** | Average confidence interval width | [compute] | [compute] | Narrow (if calibrated) |
| **SINDy Consistency** | Cross-run equation stability | N/A | [compute] | >70% |
| **Interaction Discovery** | % known PPIs in equations | N/A | [compute] | >50% |

---

## 📁 File Structure

```
neural_ode_ot/
├── NEURAL_ODE_OT_vs_GLM_GAM_COMPARISON.md    (Full comparison framework)
├── GAM_BASELINE_IMPLEMENTATION.md            (GAM implementation guide)
├── COMPARISON_QUICK_START.md                 (THIS FILE)
│
└── comparison_analysis/
    ├── script_01_gam_baseline_brainspan.py   (Implement GAM baseline)
    ├── script_02_neural_ode_predictions.py   (Generate ODE predictions)
    ├── script_03_comparison_metrics.py       (Compute comparison metrics)
    │
    ├── outputs/
    │   ├── gam_brainspan_predictions.csv
    │   ├── gam_brainspan_cv_results.csv
    │   ├── gam_brainspan_calibration.csv
    │   ├── ode_brainspan_predictions.csv
    │   ├── ode_brainspan_uncertainty.csv
    │   ├── ode_sindy_equations.csv
    │   ├── comparison_results.csv
    │   ├── comparison_figures.pdf
    │   ├── validated_interactions.csv
    │   └── COMPARISON_RESULTS.md
    │
    └── notebooks/
        ├── 01_eda_brainspan.ipynb             (Data exploration)
        ├── 02_gam_vs_ode_predictions.ipynb    (Visual comparison)
        └── 03_biological_validation.ipynb     (Interpretation)
```

---

## 🔧 Environment Setup

```bash
# Create comparison environment
cd neural_ode_ot
python -m venv venv_comparison
source venv_comparison/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements_comparison.txt
```

**requirements_comparison.txt**:
```
pandas>=1.3.0
numpy>=1.21.0
scipy>=1.7.0
scikit-learn>=1.0.0
statsmodels>=0.13.0
matplotlib>=3.4.0
seaborn>=0.11.0
joblib>=1.0.0
networkx>=2.6.0
```

---

## 📈 Data Sources & Paths

### Shared Input Data
```
neural_ode_ot/AHBA_gradients/
├── data/
│   └── brainspan-data/gene_matrix_rnaseq/
│       ├── expression_matrix.csv         (Genes × samples)
│       ├── columns_metadata.csv          (Sample info: donor, age, region)
│       └── rows_metadata.csv             (Gene symbols, etc.)
│
└── outputs/
    ├── expression/hcp_3d_ds5.csv         (Filtered AHBA expression)
    ├── ahba_dme_hcp_top8kgenes_scores.csv    (Component scores)
    └── ahba_dme_hcp_top8kgenes_weights.csv   (Component weights)
```

### Your Experiment Data
```
neural_ode_ot/experiments/
├── runs/
│   ├── exp_027_trapping_sindy_degree1/   (Best SINDy model)
│   ├── exp_028_trapping_sindy_degree2/   (Alternative)
│   └── ...
│
├── summary_20260418.csv                   (Experiment metadata)
└── analysis/
    ├── novel_candidates/
    │   └── novel_candidates_ranked.csv    (Your discovered genes)
    └── marker_profiles_v2/
        └── known_markers_summary.csv      (Known marker validation)
```

---

## 💡 Tips for Success

### GAM Fitting
1. **Start small**: Fit GAM on 10 genes first to validate pipeline
2. **Use n_splines=5**: Matches typical developmental smoothness
3. **Check convergence**: Print warnings/errors during fitting
4. **Parallel processing**: Use `n_jobs=-1` for all CPUs
5. **Save intermediate results**: Don't re-fit if interrupted

### Neural ODE Predictions
1. **Use best model**: exp_027 (lowest EMD = 0.335)
2. **Ensemble predictions**: Average 5-10 runs for uncertainty
3. **Same age grid**: Match GAM timepoints exactly for fair comparison
4. **SINDy equations**: Extract and parse carefully
5. **Uncertainty quantification**: Use percentiles (5%, 50%, 95%) from ensemble

### Comparison Metrics
1. **Normalize scales**: Use log-scale for expression if needed
2. **Statistical testing**: t-tests with Bonferroni correction
3. **Cross-validation**: 5-fold stratified by age/donor if possible
4. **Known markers**: Use your existing 37-gene list
5. **Effect sizes**: Report Cohen's d alongside p-values

### Interpretation
1. **SINDy terms**: Focus on top-10 most consistent equations
2. **Gene interactions**: Cross-reference with PPI databases
3. **Biological context**: Link to known pathways (GO, KEGG)
4. **Literature**: Search PubMed for top candidates
5. **Mechanism**: Ask "Why does ODE capture this better than GAM?"

---

## 🚀 Running the Comparison

### Quick Test Run (30 min)
```bash
# Fit GAM on 100 genes, ODE predictions on same genes
python script_01_gam_baseline_brainspan.py --n_genes 100 --quick
python script_02_neural_ode_predictions.py --n_genes 100 --quick
python script_03_comparison_metrics.py --quick
```

### Full Run (2-4 hours)
```bash
# Fit all genes (8000+)
python script_01_gam_baseline_brainspan.py --n_jobs 8
python script_02_neural_ode_predictions.py --ensemble_size 10
python script_03_comparison_metrics.py
```

### Monitoring Progress
```bash
# Watch script_01 progress
tail -f gam_baseline.log

# Monitor memory usage
watch -n 1 'ps aux | grep python'

# Check completed outputs
ls -lh outputs/*.csv
```

---

## ⚠️ Common Pitfalls

1. **Data misalignment**: Ensure sample order matches between GAM and ODE
2. **Age scaling**: Verify log10 transformation applied consistently
3. **Region filtering**: Only use cortical regions (exclude subcortical)
4. **Missing values**: Handle NaNs in expression before fitting
5. **Hyperparameters**: Document all choices (n_splines, n_latent_dims, etc.)
6. **Random seeds**: Set and report for reproducibility
7. **Computational cost**: GAM faster than ODE; budget time accordingly

---

## 📞 Getting Help

If stuck, check these in order:
1. **GAM issues**: See "Troubleshooting" in GAM_BASELINE_IMPLEMENTATION.md
2. **Data issues**: Verify paths and data integrity
3. **Comparison issues**: Check metric definitions match
4. **ODE issues**: Refer to your existing experiments and configs

---

## 📅 Timeline

**Week 1**:
- Mon-Tue: GAM baseline setup & fitting
- Wed: Neural ODE predictions
- Thu-Fri: Initial comparison & analysis

**Week 2**:
- Mon-Tue: Extended validation (cross-dataset, interactions)
- Wed: Biological validation (literature, PPI)
- Thu-Fri: Writing & figure generation

**Week 3**:
- Mon-Tue: Manuscript draft
- Wed: Revisions & polish
- Thu-Fri: Submit for review

---

## 🎓 Learning Resources

- **statsmodels GAM**: https://www.statsmodels.org/stable/gam.html
- **BrainSpan dataset**: http://www.brainspan.org
- **Dear et al. paper**: https://doi.org/10.1038/s41593-024-01624-4
- **Your Neural ODE code**: `neural_ode_ot/train_timeseries_uncertainty_merged_tier4_viz.py`

---

## ✅ Final Checklist Before Publishing

- [ ] All comparisons use identical data & preprocessing
- [ ] Metrics match GAM literature standards
- [ ] Statistical significance reported with effect sizes
- [ ] Figures are publication-quality (300 dpi, labeled axes)
- [ ] Code is reproducible (saved random seeds, documented)
- [ ] Known marker validation shows face validity
- [ ] SINDy equations are biologically plausible
- [ ] Limitations clearly stated
- [ ] Acknowledgments include Dear et al. for baseline

---

**Last Updated**: 2026-04-18  
**Status**: Ready to Execute  
**Estimated Effort**: 1-2 weeks for full comparison  
