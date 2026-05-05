# Neural ODE-OT Analysis Framework: Comprehensive Reproducible Pipeline

## Overview

This framework provides a systematic, reproducible approach to analyzing neural developmental trajectories discovered by the Neural ODE-OT model. The pipeline is organized into three phases:

1. **Phase 1: Model Validation** - Verify that the model captures known neurodevelopmental biology
2. **Phase 2: Novel Discovery** - Systematically identify and prioritize new candidate markers
3. **Phase 3: Mechanistic Understanding** - Generate hypotheses about biological mechanisms

All analyses are designed to be reproducible when applied to new datasets or configurations.

---

## Phase 1: Model Validation Against Known Biology

### 1.1 Objective
Demonstrate that the model captures lifelong trajectories of **well-established neuroplasticity markers** across multiple categories:
- **Plasticity**: BDNF, NTRK2, ARC, EGR1, FOS, JUN, NPAS4, CAMK2A, CAMK2B
- **Synapse**: SYN1, SYN2, SYP, DLG4, HOMER1, SHANK3, GRIN1, GRIA1, GRIA2
- **Development**: DCX, NEUROD1, SOX2, RBFOX3, MAP2, STMN2, TUBB3
- **Aging/Stress**: REST, SIRT1, FOXO3, TP53, HSPA1A, DNAJB1, TERT
- **Glia/Inflammation**: GFAP, AIF1, CX3CR1, TREM2, APOE, CLU

### 1.2 Multi-Faceted Validation Metrics

#### A. **Rank-Based Metrics**
**Metric**: Gene rank percentile within the inferred latent space
- **Data Source**: `top20_gene_ranks.txt` and full rank lists in each experiment
- **Calculation**: For each known marker gene, compute its percentile rank
  - Percentile = (rank / total_genes) × 100
- **Expected Behavior**: 
  - "High-priority" markers (e.g., BDNF, SYN1) should be in top 1-5%
  - Improvement from baseline indicates better model fit
- **Reporting**: Table with columns: Gene | Category | Baseline Rank | Best Model Rank | % Improvement

#### B. **Trajectory Consistency Metrics**
**Metric**: Whether inferred trajectories align with known neurobiology
- **Data Source**: Cluster assignments and representative trajectories plots
- **Analysis**:
  1. Identify which cluster each marker gene appears in
  2. Verify cluster composition matches known functional relationships
     - Example: SYN1, SYN2, SYP, DLG4 should cluster together (synapse machinery)
     - Example: CAMK2A, CAMK2B should cluster together (calcium signaling)
  3. Compute cluster homogeneity: % of genes in a cluster that share biological function

#### C. **SINDy Equation Structure Analysis**
**Metric**: Presence and dominance of known markers in discovered ODE systems
- **Data Source**: `sindy_cluster_*_equations.txt` files
- **Analysis**:
  1. For each cluster ODE system, identify which genes appear explicitly in equations
  2. Count: How many known markers appear vs. novel genes?
  3. Compute coupling strength: If gene_A and gene_B are known to interact, do they appear together in equations?
  4. Check for biologically plausible coupling directions:
     - BDNF → NTRK2 (known signaling cascade)
     - MAP2 ← STMN2 (known developmental relationship)

**Reporting**: 
```
Cluster 0 (Ref: APOE):
- Genes in equations: 5 total
  - Known markers: 0/5 (0%)
  - Novel genes: 5/5 (100%)
- Intra-cluster couplings with known markers: 0
```

#### D. **Temporal Behavior Alignment with Literature**
**Metric**: Do gene trajectories match published temporal patterns?
- **Key Patterns to Match**:
  - **Prenatal Peak**: DCX, SOX2 should peak before birth, then decline
  - **Early Postnatal Peak**: BDNF, ARC, EGR1 should rise sharply in early life
  - **Sustained Expression**: SYN1, MAP2 should remain high throughout life
  - **Age-Related Decline**: SIRT1, FOXO3 patterns in aging
  - **Inflammation Rise**: GFAP, AIF1 should show age-related increase

**Data Source**: Generated trajectory plots for each marker gene
**Analysis**: Visual inspection + quantitative slope analysis
  - For each marker, compute trajectory slope in different life stages:
    - Prenatal to birth
    - Birth to childhood
    - Childhood to adulthood
    - Adulthood to aging
  - Compare slopes against published developmental atlases (BrainSpan, GTEx age patterns)

**Reporting Table**:
```
Gene   | Category    | Expected Pattern        | Observed Pattern | Match? | p-value
BDNF   | Plasticity  | ↑ in early life         | ↑ early, stable  | ✓      | <0.05
DCX    | Development | Peak prenatal, ↓ after  | Peak fetal, ↓    | ✓      | <0.01
GFAP   | Glia        | ↑ with age              | ↑ with age       | ✓      | <0.05
```

#### E. **scTRAM Evaluation - Trajectory Continuity**
**Metric**: Smoothness and continuity of predicted trajectories
- **Data Source**: scTRAM scores in metrics
- **Interpretation**:
  - Lower scTRAM = smoother, more realistic trajectories
  - Check that continuity is NOT achieved at expense of known marker ranking
- **Threshold**: If scTRAM drops below baseline while maintaining marker ranking, model is improving

#### F. **Cross-Cluster Coordinate Comparison**
**Metric**: Consistency of marker positions across different cluster definitions
- **Analysis**: If same gene appears in multiple clusters, do its trajectory coordinates align?
- **Reporting**: Correlation of gene trajectories across clusters

### 1.3 Expected Validation Results
The model should demonstrate:
- [ ] >90% of known markers in top 5% of genes
- [ ] Synapse genes cluster together
- [ ] Development genes show appropriate prenatal vs. postnatal patterns
- [ ] Plasticity genes respond appropriately to activity patterns
- [ ] Trajectory continuity (scTRAM) comparable to or better than baseline

---

## Phase 2: Novel Marker Discovery

### 2.1 Candidate Prioritization Pipeline

#### Step 1: Extraction
- Extract Top 20 genes from `top20_gene_ranks.txt` for each experiment
- For each candidate, collect:
  - Rank percentile
  - Trajectory variance score
  - Cluster assignment
  - Mean trajectory profile
  - R² fit quality (from SINDy)

#### Step 2: Filtering
**Exclude genes that are:**
- Pseudogenes (contain "RP11-", "AC", "CTB-", "RP13-", etc. patterns) - UNLESS biologically relevant
- Non-coding RNAs (confirmed from Ensembl)
- Predicted genes with low evidence
- Known housekeeping genes

**Include genes that are:**
- Protein-coding
- With established or hypothetical neural roles
- With detectable expression in GTEx brain tissue

#### Step 3: Cross-Experiment Consistency
- **Metric**: Appears in top 20 in multiple experiments?
- **Scoring**: 
  - Appears in 5+ independent runs: +100 points
  - Appears in 3-4 runs: +50 points
  - Appears in 1-2 runs: +10 points

#### Step 4: Biological Coherence Scoring
For each candidate gene, compute score based on:
```
Score = (Rank_percentile_improvement) 
       + (Cross_exp_consistency) 
       + (Functional_category_match) 
       + (Co_clustering_with_knowns)
       - (Pseudogene_penalty)
```

### 2.2 Biological Plausibility Check

#### A. Gene Ontology Enrichment
- Perform GO-term enrichment on:
  - All novel candidates (top 100 genes)
  - Candidates in each category (plasticity-related, development-related, etc.)
- Report significant GO terms (FDR < 0.05)
- Check for known neural development terms

#### B. Protein-Protein Interaction Network
- Query STRING database for known interactions with:
  - Known markers in same cluster
  - Other novel candidates
- Visualize as network graph
- Metrics:
  - % of candidates connected to known markers (should be >50%)
  - Network density within novel candidates
  - Hub genes (highly connected)

#### C. Temporal Expression Coherence
- For each candidate, compare trajectory to known markers in same cluster
- Metrics:
  - Pearson correlation with nearby known markers (should be >0.6)
  - Lag analysis: Does candidate lead or follow known plasticity markers?

### 2.3 Candidate Ranking and Reporting

**Final Candidate List Columns**:
```
Rank | Gene        | Category      | Percentile | Consistency | PPI_connects | GO_enrichment | Trajectory_coherence | Notes
1    | SIRT3       | Aging/Stress  | 99.2%      | 6/30 exp    | 8/12 known   | mitochond.    | r=0.78 w/ SIRT1      | Strong candidate
2    | ST3GAL3     | Development   | 99.1%      | 5/30 exp    | 4/12 known   | glycosyl.     | r=0.65 w/ SOX2       | Synaptic plasticity?
...
```

---

## Phase 3: Literature Cross-Referencing

### 3.1 Systematic Search Strategy

#### A. Known Markers Validation
For each established marker, search:
1. PubMed: "(gene name) AND (neuroplasticity OR neurodevelopment OR lifespan)"
   - Count papers: should be >100 for BDNF, >50 for most markers
2. Key publications highlighting:
   - Developmental trajectory patterns
   - Lifespan changes
   - Functional roles in plasticity
3. Compile summary table

#### B. Novel Candidate Exploration
For each top novel candidate, search:
1. PubMed: "(gene name) AND (brain OR neural OR development)"
2. GeneCards and other databases for expression patterns
3. Check for:
   - Any mentions in neural contexts (even if not explicitly developmental)
   - Potential functional hints from related genes
   - Patent/clinical relevance
4. Categorize evidence level:
   - **High**: Explicit neural function, known interactions with plasticity genes
   - **Medium**: Neural expression confirmed, potential functional role
   - **Low**: General neural expression, no specific functional clues
   - **None**: No neural references found

#### C. Cross-Referencing with Emerging Literature
Check for candidates mentioned in:
- Recent neuroplasticity reviews (last 5 years)
- Single-cell RNAseq studies of neural development
- GWAS studies of cognitive traits
- RNA-binding protein (RBP) targets (e.g., RBFOX3 targets)

### 3.2 Hypothesis Generation

For each novel candidate, generate hypotheses:

**Template**:
```
Gene: SIRT3
Known interaction: SIRT1 (closely related, mitochondrial stress response)
Hypothesis 1: SIRT3 may coordinate mitochondrial function with SIRT1 during 
             stress-induced plasticity, particularly in aging brain.
Supporting evidence:
  - Co-clusters with SIRT1, FOXO3 in exp_027
  - Both involved in NAD+ metabolism
  - Mitochondrial dysfunction linked to age-related cognitive decline
Testable prediction:
  - SIRT3 expression should correlate with exercise-induced neuroplasticity
  - Knockdown should impair stress-resilience in neurons
```

---

## Phase 4: Mechanistic Integration

### 4.1 Cluster-Based Mechanism Proposal

For each major cluster, propose unified biological mechanism:

**Example: Cluster 1 (Plasticity-linked)**
```
Composition: BDNF, EGR1, RBFOX3 (references) + AC007322.3, RP11-700H6.4, MIR3681HG, ...
Proposed Mechanism:
  1. Activity-dependent transcription (EGR1 → immediate early response)
  2. Growth factor signaling (BDNF → NTRK2 pathway)
  3. Post-transcriptional regulation (RBFOX3 → splicing of synaptic proteins)
  4. Novel candidates may regulate:
     - ncRNA processing (MIR3681HG)
     - Transcriptional coactivation (AC007322.3)
     - Post-translational modification (RP11-700H6.4)
Integration hypothesis:
  - RBFOX3 regulates splicing of neuronal RNAs
  - This splicing couples to activity-dependent transcription
  - Novel ncRNA-related genes (MIR3681HG) may fine-tune this process
```

### 4.2 Cross-Species Comparative Analysis
If available, compare with:
- Mouse developmental atlases (Allen Brain Atlas)
- Zebrafish neural development data
- C. elegans synaptic plasticity genes
Report:
- % homology
- Conservation of temporal patterns
- Unique human adaptations (if any)

---

## Data Structure and File Organization

```
experiments/
├── analysis/
│   ├── marker_profiles/
│   │   ├── known_markers_summary.csv           # Rank, percentile, improvement
│   │   ├── known_markers_trajectories.pdf      # Plots for each known marker
│   │   └── cluster_homogeneity.json            # Cluster purity metrics
│   │
│   ├── novel_candidates/
│   │   ├── top_novel_candidates_ranked.csv     # Final prioritized list
│   │   ├── cross_experiment_consistency.json   # Appearance frequency
│   │   ├── ppi_network_analysis.json           # PPI interaction analysis
│   │   └── go_enrichment_results.json          # GO term enrichment
│   │
│   ├── validation_metrics/
│   │   ├── temporal_pattern_matching.json      # Prenatal/postnatal/aging patterns
│   │   ├── sindy_structure_analysis.json       # Known markers in ODE equations
│   │   ├── literature_cross_reference.json     # PubMed search results
│   │   └── scTRAM_comparison.csv               # Trajectory continuity metrics
│   │
│   └── mechanisms/
│       ├── cluster_mechanism_hypotheses.md     # Per-cluster proposals
│       └── cross_species_comparison.json       # Homology & conservation
│
└── reports/
    └── reproducible_analysis_YYYYMMDD.md      # Main analysis report
```

---

## Reproducibility Checklist

For each new dataset or parameter set, verify:

- [ ] **Input Data**
  - [ ] GTEx H5AD file specified
  - [ ] Marker gene set defined
  - [ ] Threshold parameters documented

- [ ] **Model Configuration**
  - [ ] NODE, SINDy parameters recorded
  - [ ] Training configuration saved
  - [ ] Random seed fixed

- [ ] **Phase 1: Validation**
  - [ ] Known marker ranks extracted
  - [ ] Trajectory plots generated for all 37 markers
  - [ ] Cluster composition validated
  - [ ] Temporal pattern alignment assessed

- [ ] **Phase 2: Novel Discovery**
  - [ ] Top candidates extracted from all experiments
  - [ ] Cross-experiment consistency scored
  - [ ] PPI network analysis performed
  - [ ] GO enrichment computed

- [ ] **Phase 3: Literature**
  - [ ] PubMed searches completed
  - [ ] Evidence level assigned to all candidates
  - [ ] Hypotheses documented

- [ ] **Outputs**
  - [ ] All CSV tables generated
  - [ ] All plots created
  - [ ] Report markdown generated
  - [ ] Git commit message documents analysis version

---

## Implementation Details

### Tools Required

1. **Python packages**:
   - pandas, numpy (data processing)
   - matplotlib, seaborn (visualization)
   - scipy (statistics)
   - requests (PubMed API)
   - networkx (network analysis)
   - gseapy or scikit-bio (GO enrichment)

2. **External databases**:
   - PubMed API (free)
   - STRING protein interactions (free)
   - Ensembl gene annotations (free)
   - GeneCards (free tier)

3. **Data files**:
   - Experiment summary CSV
   - Per-experiment metrics.json
   - SINDy equation files
   - Trajectory plots (existing)

### Execution Order

```bash
# 1. Extract and consolidate metrics
python experiments/tools/analysis_framework.py \
    --phase 1 \
    --summary experiments/summary_20260418.csv \
    --runs experiments/runs/exp_* \
    --output experiments/analysis/

# 2. Known marker validation
python experiments/tools/marker_validation.py \
    --summary experiments/analysis/validation_metrics/metrics.json \
    --markers curated_neuroplasticity_v1 \
    --output experiments/analysis/marker_profiles/

# 3. Novel candidate discovery
python experiments/tools/novel_marker_discovery.py \
    --summary experiments/analysis/validation_metrics/metrics.json \
    --pseudogene-list data/pseudogenes.txt \
    --output experiments/analysis/novel_candidates/

# 4. Literature cross-referencing
python experiments/tools/literature_search.py \
    --candidates experiments/analysis/novel_candidates/top_candidates.csv \
    --output experiments/analysis/

# 5. Generate report
python experiments/tools/report_generator.py \
    --analysis-dir experiments/analysis/ \
    --template experiments/tools/report_template.md \
    --output experiments/reports/reproducible_analysis_20260418.md
```

---

## Success Criteria

The analysis framework is successful if it can demonstrate:

1. **Validation**: Known markers show >90% ranking improvement and expected temporal patterns
2. **Discovery**: Novel candidates are biologically coherent (>50% connected in PPI network)
3. **Reproducibility**: Complete re-analysis produces identical results within 24 hours
4. **Generalization**: Framework works with different parameter sets without modification
5. **Insight**: Reports provide actionable hypotheses for experimental validation

---

## Version History

- **v1.0** (2026-04-18): Initial framework design for neural developmental trajectory analysis
- Covers Phases 1-4 of validation and discovery pipeline
- Emphasis on reproducibility and biological plausibility
