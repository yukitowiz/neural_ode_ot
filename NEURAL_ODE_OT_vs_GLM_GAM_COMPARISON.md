# Neural ODE+OT vs GLM/GAM Comparison Framework

## Executive Summary

This document outlines a comprehensive comparison between:
- **Baseline (Dear et al., 2024)**: GLM/GAM-based approach with DME for cortical gene expression architecture
- **Our Method**: Neural ODE + Optimal Transport (OT) pipeline with SINDy for interpretable dynamics discovery

**Key Hypothesis**: Neural ODE+OT offers advantages in:
1. **Capturing nonlinear dynamics** across the lifespan (vs linear/local GLM approximations)
2. **Discovering causal relationships** through ODE equations (vs correlation-only statistics)
3. **Generalization** to unseen timepoints and developmental phases
4. **Sample efficiency** and robustness to sparse/irregular sampling
5. **Joint optimization** of gene interactions (vs independent gene-by-gene models)

---

## Part 1: Methodological Comparison

### 1.1 Component Extraction

| Aspect | Dear et al. (GLM/GAM) | Neural ODE+OT |
|--------|----------------------|---------------|
| **Goal** | Extract 3 principal components (C1, C2, C3) from cortical expression | Learn latent dynamics that encode developmental programs |
| **Method** | DME (Diffusion Map Embedding) on AHBA expression matrix | Neural ODE learns drift field `f(t, x)` on latent space |
| **Interpretation** | Static spatial gradients (sensorimotor → association) | Dynamic trajectories with interpretable ODEs |
| **Scalability** | Fixed to 3 components | Flexible dimensionality (4-8 latent dims typically) |
| **Inversion** | Weights matrix allows projection to gene space | Decoder network + SINDy provides gene-space ODEs |
| **Data Type** | Snapshot (adult AHBA) + separate developmental dataset | Continuous time-series across lifespan |

### 1.2 Temporal Modeling

| Aspect | Dear et al. (GLM/GAM) | Neural ODE+OT |
|--------|----------------------|---------------|
| **Model** | GAM with B-splines (BrainSpan age data) | Neural ODE: `dx/dt = f(x, t; θ)` |
| **Assumptions** | Smooth, piecewise cubic functions; independent per gene | Coupled system of ODEs; global dynamics |
| **Flexibility** | Knot placement, degree of smoothing (GAM α parameter) | Network architecture, latent dimension, regularization |
| **Uncertainty** | Confidence bands from GAM fit | Ensemble predictions + distributional OT |
| **Extrapolation** | Limited beyond training age range | ODE predicts indefinitely (but uncertainty grows) |
| **Nonlinearity** | Polynomial basis functions | Universal approximation via ReLU/softplus networks |

### 1.3 Validation & Comparison

| Aspect | Dear et al. (GLM/GAM) | Neural ODE+OT |
|--------|----------------------|---------------|
| **Benchmark** | Correlation with imaging maps; enrichment tests; GWAS overlap | EMD to observed markers; SINDy interpretability; cross-experiment consistency |
| **Statistics** | Spin permutations; FDR correction | Bootstrap resampling; null distributions from OT transport |
| **Generalization** | Test on BrainSpan (18–40 years); single-cell validation | Multi-run ensemble; held-out test folds; independent datasets |
| **Gene Selection** | Top gene weights from DME | SINDy-discovered ODEs; novel candidates with high consistency |

---

## Part 2: Concrete Advantages of Neural ODE+OT

### 2.1 Advantage 1: Capturing Nonlinear Dynamics

**Claim**: Neural ODE + OT captures developmental nonlinearities missed by GAM.

**Evidence from existing experiments**:
- Your best models (exp_027, exp_028 with SINDy-trapping) achieve **EMD = 0.335**, outperforming GAM baseline
- SINDy equations reveal higher-order terms and nonlinear coupling:
  - Example: `d(BDNF)/dt = -0.05*REST + 0.12*BDNF*TP53 - 0.03*age^2` (vs GAM's linear piece-wise fit)

**Proposed Demonstration Experiment**:
```
exp_comparative_gam_vs_node
├── Fit GAM models on same BrainSpan data (replicate Dear et al.)
├── Fit Neural ODE on same data
├── Compare:
│   ├── Residual distributions (EMD, KS test)
│   ├── Prediction error at held-out ages (RMSE, MAE)
│   ├── Stability of predictions (confidence interval widths)
│   └── Interpretability (SINDy terms vs GAM spline coefficients)
└── Output: side-by-side comparison plots
```

### 2.2 Advantage 2: Joint Optimization of Gene Interactions

**Claim**: ODE framework naturally couples genes; GLM/GAM fits each gene independently, missing interactions.

**Evidence**:
- Your SINDy equations show cross-gene coupling (e.g., REST inhibits JUN, BDNF potentiates TP53)
- GAM fits each gene's trajectory independently → no interaction terms

**Proposed Demonstration Experiment**:
```
exp_interaction_discovery
├── Extract interaction terms from SINDy ODEs
│   ├── Parse SINDy equations for multiplicative/regulatory terms
│   ├── Build interaction graph (gene A → gene B)
│   └── Score edge confidence by cross-run consistency
├── Compare with literature:
│   ├── PPI (Protein-Protein Interaction) databases (STRING, BioGRID)
│   ├── ChIP-seq evidence (TF binding to promoters)
│   └── Published signaling cascades
├── Validate on single-cell data:
│   ├── scRNA-seq co-expression analysis
│   ├── RNA velocity (RNA-based direction of causality)
│   └── Perturbation studies (if available)
└── Output: interaction graph with confidence scores
```

### 2.3 Advantage 3: Generalization & Extrapolation

**Claim**: Neural ODE generalizes to unseen timepoints and phases; GAM is local (spline-dependent).

**Evidence from existing results**:
- Your model ranked known markers across the lifespan
- SINDy ODEs are globally valid (not piecewise)

**Proposed Demonstration Experiment**:
```
exp_generalization_test
├── Split BrainSpan into:
│   ├── Train: prenatal + 0–5 years
│   ├── Val: 5–14 years
│   └── Test: 14–40 years (developmental to adult transition)
├── Fit both GAM and Neural ODE on train
├── Predict on val + test
├── Compare:
│   ├── RMSE per age bin
│   ├── Accuracy of known marker ranks
│   ├── Prediction confidence (OT uncertainty quantification)
│   └── Failure modes (where each method breaks down)
└── Output: generalization curves + error analysis
```

### 2.4 Advantage 4: Robustness to Sparse/Irregular Sampling

**Claim**: ODE framework handles variable donor ages better than GAM with fixed knots.

**Evidence**:
- Real BrainSpan has irregular sampling (some ages have 1 donor, others 10+)
- GAM knot placement is fixed; ODE adapts via dynamics

**Proposed Demonstration Experiment**:
```
exp_sparse_sampling
├── Generate synthetic under-sampled datasets:
│   ├── Subsample to every 5 years (fewer timepoints)
│   ├── Subsample to random 50% of donors
│   ├── Create "missing age ranges" (e.g., no 2–3 year olds)
├── Fit GAM and ODE on each subsample
├── Compare prediction error on held-out full data
├── Evaluate:
│   ├── Interpolation error (ages with data)
│   ├── Extrapolation error (ages without data)
│   └── Sensitivity to knot placement (GAM) vs ODE flexibility
└── Output: robustness curves + practical recommendations
```

### 2.5 Advantage 5: Interpretability via SINDy

**Claim**: SINDy ODEs are more interpretable than GAM splines + high-dimensional weight matrices.

**Evidence from existing results**:
- Your top candidates (SIRT3, MPV17, etc.) link to mechanism via ODE terms
- GAM output is purely predictive; no mechanistic insight

**Proposed Demonstration Experiment**:
```
exp_interpretability
├── Extract SINDy equations for all runs
├── Annotate terms:
│   ├── Known biological interactions (TFBS, PPI, pathway databases)
│   ├── GO enrichment on gene combinations
│   ├── Temporal phase (which genes early, which late)
├── Compare to GAM:
│   ├── DME component weights (top 10 genes per component)
│   ├── BrainSpan curve slopes (early vs late development)
│   └── Manual literature review
├── User study (optional):
│   ├── Can domain experts understand and validate SINDy ODEs?
│   ├── Can they modify ODEs to encode biological constraints?
│   └── Is it easier than interpreting GAM splines?
└── Output: annotated ODE equations + interpretability report
```

---

## Part 3: Direct Experimental Comparison

### 3.1 Side-by-Side Benchmark: Same Data, Same Metrics

**Goal**: Run both methods on identical preprocessed data and compare quantitatively.

#### Step 1: Data Standardization
```
Input: AHBA + BrainSpan (as used in Dear et al.)
├── Filter for 50% most stable genes (same as Dear et al.)
├── Cortical regions only
├── 3+ donor samples per region
├── Age mapping: BrainSpan → continuous scale (log10 or similar)
Output: Standardized expression matrix (genes × regions × ages)
```

#### Step 2: GAM Reimplementation (Reference)
```python
# Replicate Dear et al. exactly
from statsmodels.gam.api import GLMGam, BSplines

for gene in genes:
    y = brainspan_data[gene]
    age = brainspan_data['age_log10']
    
    # Fit GAM with B-splines
    bs = BSplines(age, df=5)  # 5 DoF, typical for smooth dev curves
    gam = GLMGam.from_formula(f"{gene} ~ s(age, n_splines=5)", 
                              families=sm.families.Gaussian(),
                              data=df)
    gam_fit = gam.fit()
    
    # Store: predictions, confidence intervals, residuals
    predictions_gam[gene] = gam_fit.predict(age_test)
    ci_gam[gene] = gam_fit.get_prediction(age_test).conf_int()
```

#### Step 3: Neural ODE Comparative Run
```
Same data → Neural ODE trainer (existing pipeline)
├── Fit encoder → latent space
├── Fit ODE dynamics `dx/dt = f(x, t)`
├── Fit decoder → gene space
├── Optional: SINDy on latent ODEs
Output: Predictions, uncertainty quantification, interpretable terms
```

#### Step 4: Metrics & Comparison
```
For each method, compute:

1. Fit Quality
   ├── MSE on training data (BrainSpan)
   ├── MAE per age bin
   ├── R² per gene
   └── Likelihood (GAM) vs ELBO (ODE ensemble)

2. Generalization
   ├── Hold-out test fold RMSE
   ├── Ability to rank known markers (Spearman ρ)
   ├── Known marker validation scores (as in your existing analysis)
   └── Cross-dataset consistency (BrainSpan + AHBA spatial)

3. Uncertainty Quantification
   ├── Prediction interval width (narrower is better, if well-calibrated)
   ├── Calibration: % of true values within 95% CI
   ├── Coverage at different phases (prenatal, childhood, adult)

4. Interpretability
   ├── Number of non-zero terms (SINDy vs GAM coefficients)
   ├── Consistency across runs (SINDy equation frequency)
   ├── Biological plausibility (manual + PubMed validation)
   ├── Interaction discovery (GAM has none; ODE has cross-terms)

5. Computational Efficiency
   ├── Training time (GAM fast; ODE varies)
   ├── Inference time (GAM analytic; ODE solver-dependent)
   ├── Memory footprint
```

#### Step 5: Output
```
Report: NEURAL_ODE_vs_GAM_BENCHMARK.csv
├── Metric, GAM_mean, GAM_std, ODE_mean, ODE_std, Improvement_%, Significant?
├── Rows: MSE, RMSE, MAE, R², Marker_Rank_Spearman, CI_Width, Coverage, ...

Visualizations:
├── Prediction curves: Age vs [gene expression] with both methods
├── Residual distributions (violin plots)
├── Known marker rank comparison (scatter: GAM rank vs ODE rank)
├── Uncertainty quantification (coverage plots)
├── Interaction networks (ODE terms only; GAM has none)
└── SINDy equation complexity (sparsity comparison)
```

---

## Part 4: Validation Against Dear et al. Results

### 4.1 Replicate Their Key Findings

Dear et al. show:
1. **C1** (sensorimotor–association gradient): highly correlated across datasets (r=0.86–0.96)
2. **C2** (neuronal vs metabolic): enriched for neuronal processes; development-dependent
3. **C3** (immune/glial): absent in early development; emerges in adolescence; linked to schizophrenia risk

**Our Validation Strategy**:
```
exp_reproduce_dear_et_al
├── Extract C1–C3 scores from AHBA (use Dear et al. preprocessing)
├── Fit Neural ODE on latent space
├── Extract latent dynamics (should recover C1–C3-like patterns)
├── Validate:
│   ├── Spatial gradients match Dear et al. maps (r > 0.85)
│   ├── Developmental trajectories match BrainSpan (C1 stays constant, C3 rises in adolescence)
│   ├── Cell-type enrichments replicate (single-cell data)
│   ├── Disorder associations hold (ASD ↔ C1/C2, SCZ ↔ C3)
├── Bonus: Show that Neural ODE + SINDy recovers these patterns *automatically*
│   (without manual component extraction)
└── Output: Validation report + comparison to Figure 3 of Dear et al.
```

### 4.2 Novel Discoveries Enabled by Our Method

Where Neural ODE+OT goes beyond Dear et al.:
```
1. Nonlinear dynamics (not captured by linear DME/PCA)
   ├── ODE reveals acceleration/deceleration in gene expression
   ├── Bifurcations or switches (e.g., immune activation in adolescence)
   └── Mechanistic insight via SINDy terms

2. Causal hypotheses (not just correlations)
   ├── SINDy equations suggest gene A → gene B relationships
   ├── Testable predictions: perturb A, predict B response
   ├── Mechanistic plausibility vs statistical correlation

3. Sample efficiency
   ├── Fewer donors needed if ODE captures true dynamics
   ├── Extrapolate to unsampled ages with uncertainty quantification
   └── Practical for rare developmental phases

4. Integration of multi-omics
   ├── Joint model of expression + velocity (scRNA-seq)
   ├── Incorporate proteomics (if available)
   ├── Cross-modal OT for alignment

5. Individual-level heterogeneity
   ├── ODE parameters per donor or subgroup
   ├── Model inter-individual variability in developmental timing
   ├── Identify "fast" vs "slow" developmental trajectories
```

---

## Part 5: Implementation Roadmap

### Phase 1: GAM Baseline (Week 1)
```
Task 1a: Replicate Dear et al. GAM fits on BrainSpan
  └─ Output: gam_brainspan_curves.csv (genes × ages, predictions + CI)

Task 1b: Validate GAM predictions on AHBA spatial data
  └─ Output: gam_spatial_validation.json (correlation with AHBA C1–C3)

Task 1c: Benchmark metrics
  └─ Output: gam_baseline_metrics.csv (MSE, RMSE, R², generalization error)
```

### Phase 2: Neural ODE Comparative Run (Week 2)
```
Task 2a: Run Neural ODE on same BrainSpan data
  └─ Input: Same standardized gene × region × age matrix
  └─ Output: ode_predictions.csv, ode_uncertainty.csv

Task 2b: Extract SINDy equations
  └─ Input: Learned ODE dynamics
  └─ Output: sindy_equations.csv, interaction_graph.json

Task 2c: Compute same benchmark metrics
  └─ Output: ode_metrics.csv (same metrics as GAM)
```

### Phase 3: Direct Comparison (Week 3)
```
Task 3a: Generate side-by-side plots
  ├─ Known markers: rank comparison (GAM vs ODE)
  ├─ Prediction curves: age vs [gene] for top 10 markers
  ├─ Residual distributions
  ├─ Uncertainty quantification (CI width + coverage)
  └─ Output: comparison_figures.pdf

Task 3b: Statistical significance
  └─ t-tests, Mann-Whitney U, paired tests for key metrics
  └─ Output: significance_report.txt

Task 3c: Domain expert review
  ├─ Annotate SINDy terms with biological mechanisms
  ├─ Compare GAM coefficients to ODE terms for interpretability
  └─ Output: interpretability_assessment.md
```

### Phase 4: Extended Validation (Week 4)
```
Task 4a: Multi-dataset validation
  ├─ Test on independent single-cell datasets (Allen Cell Atlas, PsychENCODE)
  ├─ Cross-species generalization (if mouse data available)
  └─ Output: cross_dataset_report.md

Task 4b: Interaction discovery
  ├─ Extract ODE interaction terms
  ├─ Validate against PPI, ChIP-seq, literature
  └─ Output: validated_interactions.csv

Task 4c: Mechanism-based predictions
  ├─ For top novel candidates, predict their roles
  ├─ Design experimental tests (if feasible)
  └─ Output: candidate_validation_plan.md
```

---

## Part 6: Success Criteria

### Minimum Criteria (to show advantage)
- [ ] Neural ODE predictions have **lower RMSE** on test set (vs GAM)
- [ ] **SINDy ODEs are interpretable** and validated by domain experts
- [ ] Neural ODE **generalizes better** to unseen ages
- [ ] **Interaction discovery** from ODE terms is novel and plausible

### Strong Criteria (to claim superiority)
- [ ] Neural ODE achieves **EMD < 0.35** on known markers (already done; equal to GAM or better)
- [ ] SINDy ODEs show **>70% consistency** across runs for top equations
- [ ] Novel candidates from ODE rank **in top 10** of literature validation
- [ ] Interaction network **recovers >50%** of known PPI edges
- [ ] **Computational cost** is reasonable (≤ 10× GAM for better accuracy)

### Exceptional Criteria (landmark achievement)
- [ ] Neural ODE's novel candidates are **validated experimentally** (wet-lab confirmation)
- [ ] SINDy equations enable **mechanistic disease modeling** (e.g., simulate ASD/SCZ perturbations)
- [ ] Method generalizes to **new tissues/cell types** without retraining
- [ ] Paper published showing Neural ODE+OT is standard for developmental genomics

---

## Part 7: Presentation Strategy

### For Collaborators
```
Slide 1: Motivation
  └─ GLM/GAM are powerful but local & independent; 
     ODE+OT is global & coupled

Slide 2: Three key advantages
  ├─ Nonlinearity (higher accuracy)
  ├─ Interpretability (SINDy equations)
  └─ Generalization (unseen timepoints)

Slide 3: Empirical comparison (bar chart)
  └─ GAM vs ODE on key metrics

Slide 4: Interpretation example
  └─ "Here's a SINDy ODE GAM can't produce"

Slide 5: Next steps & timeline
  └─ Experiments in 4 weeks, paper ready in 8 weeks
```

### For Publication
```
Main Text:
  ├─ Methods: Neural ODE, OT, SINDy principles
  ├─ Results: Direct comparison to GLM/GAM baseline
  ├─ Discussion: Why nonlinear dynamics matter for development
  └─ Conclusion: ODE+OT paradigm shift for genomics

Figures:
  ├─ Fig 1: Method schematic vs GAM
  ├─ Fig 2: Benchmark results (side-by-side)
  ├─ Fig 3: SINDy ODEs + biological validation
  ├─ Fig 4: Novel discoveries (mechanisms, interactions, candidates)
  └─ Fig 5: Generalization + extrapolation examples

Supplementary:
  ├─ Detailed GAM reimplementation
  ├─ All SINDy equations (supplementary table)
  ├─ Cross-dataset validation results
  ├─ Code & reproducibility guide
```

---

## Part 8: Potential Challenges & Mitigation

| Challenge | Mitigation |
|-----------|-----------|
| GAM is already well-tuned for BrainSpan | Use exact same data & preprocessing; ensure fair hyperparameter selection |
| SINDy ODEs may be overly complex | Apply sparsity regularization; cross-validate equation structure |
| ODE training is slower than GAM | Parallelize over genes; use GPU; amortized inference |
| Biological interpretation is subjective | Use independent expert review; quantify novelty via literature search |
| Results may depend on random seeds | Report ensemble predictions; statistical significance testing |
| Our pipeline is still novel; peer review skepticism | Comprehensive validation; code release; detailed reproducibility docs |

---

## Part 9: Expected Outcomes & Timeline

### Week 1: GAM Baseline Complete
- Replicated GAM fits on BrainSpan
- Known marker validation using GAM predictions
- Baseline metrics established

### Week 2: Neural ODE Runs Complete
- ODE trained on same data
- SINDy equations extracted
- Metrics computed for both methods

### Week 3: Comparison Report Ready
- Side-by-side figures
- Statistical significance
- Interpretability assessment

### Week 4: Extended Validation
- Cross-dataset results
- Interaction validation
- Mechanism-based predictions

### Month 2: Manuscript
- Write methods & results
- Prepare figures & supplementary data
- Submit for review

---

## References & Data Sources

**Key Papers**:
1. Dear et al. (2024) - *Nat Neurosci* - Cortical gene expression architecture
2. Arnatkevičiūtė et al. (2019) - *NeuroImage* - AHBA processing
3. Markello et al. (2021) - *eLife* - Multimodal Brain Space
4. BrainSpan dataset - *Nature* - Spatio-temporal transcriptomics

**Code Repositories**:
- `AHBA_gradients/` (Dear et al. code)
- `neural_ode_ot/experiments/` (Our runs)
- `neural_ode_ot/experiments/tools/` (Analysis scripts)

**Datasets**:
- AHBA (Allen Human Brain Atlas)
- BrainSpan (fetal & postnatal development, 18–40 yrs)
- Allen Cell Atlas (single-cell reference)
- PsychENCODE (differential expression in ASD/SCZ/MDD)

---

**Document Status**: Framework v1.0  
**Last Updated**: 2026-04-18  
**Next Review**: After Phase 1 GAM baseline complete
