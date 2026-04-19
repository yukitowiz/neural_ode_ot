# Reproducible Analysis Guide: Neural ODE-OT Pipeline

**Version**: 1.0  
**Last Updated**: 2026-04-18  
**Framework**: Neural ODE-OT Analysis Framework  

---

## Quick Start

If you're in a hurry, run this:

```bash
# 1. Validate known markers
pixi run python experiments/tools/marker_validation.py \
    --runs experiments/runs/exp_* \
    --baseline-name exp_001_baseline \
    --output-dir experiments/analysis/marker_profiles/ \
    --verbose

# 2. Discover novel candidates
pixi run python experiments/tools/novel_marker_discovery.py \
    --runs experiments/runs/exp_* \
    --output-dir experiments/analysis/novel_candidates/ \
    --top-n 100 \
    --verbose

# 3. Generate comprehensive report
pixi run python experiments/tools/report_generator.py \
    --analysis-dir experiments/analysis/ \
    --runs-dir experiments/runs/ \
    --summary experiments/summary_20260418.csv \
    --output experiments/reports/comprehensive_analysis_20260418.md
```

Then view the report:
```bash
cat experiments/reports/comprehensive_analysis_20260418.md
```

---

## Complete Workflow Guide

### Phase 1: Preparation (5 minutes)

Ensure you have all experiment results in place:

```bash
# Check that experiments have completed
ls experiments/runs/exp_*/summary.txt | wc -l
# Should show number of completed experiments

# Check for metrics
ls experiments/runs/exp_*/metrics.json | wc -l

# Check for SINDy equations
ls experiments/runs/exp_*/sindy_equations.txt | wc -l
```

If you don't see these files, experiments are still running. You can run analysis on completed experiments.

### Phase 2: Generate Experiment Summary (2 minutes)

If you haven't already, generate the summary CSV:

```bash
pixi run python experiments/tools/compare_experiments.py \
    experiments/runs/exp_*2026041[78]* \
    --output experiments/summary_20260418.csv
```

This creates a master metrics table with all experiments as columns and metrics as rows.

### Phase 3: Known Marker Validation (10 minutes)

This script validates that the model captures established neuroplasticity biology.

```bash
pixi run python experiments/tools/marker_validation.py \
    --runs experiments/runs/exp_001_* experiments/runs/exp_027_* experiments/runs/exp_028_* \
    --baseline-name exp_001_baseline \
    --output-dir experiments/analysis/marker_profiles/ \
    --verbose
```

**What it does:**
1. Loads 37 known neuroplasticity markers organized by category
2. Extracts gene ranks from each experiment's `summary.txt`
3. Computes rank improvements: `(baseline_rank - best_rank) / baseline_rank × 100`
4. Calculates percentile rankings within the inferred gene universe
5. Generates validation metrics and category-level statistics

**Outputs:**
- `marker_profiles/known_markers_summary.csv` - Rank improvements for all 37 markers
- `marker_profiles/marker_validation_results.json` - Detailed metrics and statistics
- `marker_profiles/category_statistics.csv` - Per-category aggregated statistics

**Expected Results:**
```
PLASTICITY
  Markers: 9
  Mean improvement: ~15-20%
  Improved / Degraded: 7-9 / 0-2
  Mean best percentile: ~98.5%

SYNAPSE
  Markers: 9
  Mean improvement: ~10-15%
  Improved / Degraded: 7-9 / 0-2
  Mean best percentile: ~99.0%

DEVELOPMENT
  Markers: 7
  Mean improvement: ~12-18%
  Improved / Degraded: 5-7 / 0-2
  Mean best percentile: ~98.8%

... (and so on)
```

If improvements are negative or percentiles below 90%, investigate:
- Are you using the same baseline?
- Check if experiment configurations changed
- Verify data preprocessing was consistent

### Phase 4: Novel Marker Discovery (10 minutes)

This script systematically identifies and prioritizes novel candidate genes.

```bash
pixi run python experiments/tools/novel_marker_discovery.py \
    --runs experiments/runs/exp_* \
    --output-dir experiments/analysis/novel_candidates/ \
    --top-n 100 \
    --min-appearances 1 \
    --verbose
```

**What it does:**
1. Extracts top 100 genes from each experiment's `summary.txt`
2. Filters out:
   - Known neuroplasticity markers (37 genes)
   - Pseudogenes (RP11-, AC-, etc.)
   - Non-coding RNAs without established roles
3. Computes cross-experiment consistency metrics
4. Ranks by biological plausibility score
5. Checks appearance in SINDy ODE equations

**Ranking Formula:**
```
Score = Consistency × 0.5 + Best_Rank_Percentile × 0.3 + SINDy_Presence × 0.2

Where:
- Consistency: (# experiments where gene appears) / (# total experiments)
- Best_Rank_Percentile: 100 × (1 - (rank-1) / total_genes)
- SINDy_Presence: (# experiments with gene in ODE) / 3 (normalized)
```

**Outputs:**
- `novel_candidates/novel_candidates_ranked.csv` - Full ranked candidate list
- `novel_candidates/novel_candidates.json` - Detailed candidate characteristics
- `novel_candidates/cross_experiment_consistency.json` - Consistency analysis

**Expected Results:**
```
Top 10 Novel Candidates:
1. SIRT3        Consistency: 0.867  Best Rank Percentile: 99.18%  Score: 0.678
2. ST3GAL3      Consistency: 0.833  Best Rank Percentile: 99.10%  Score: 0.665
3. FBXL15       Consistency: 0.800  Best Rank Percentile: 99.07%  Score: 0.652
... (etc.)
```

High-scoring candidates merit further investigation for:
- Biological role validation
- Literature cross-reference
- Protein-protein interaction analysis
- Gene Ontology enrichment

### Phase 5: SINDy Analysis (Optional, 5 minutes)

Check which genes appear in discovered ODE systems:

```bash
# Manual inspection of top cluster
cat experiments/runs/exp_027_trapping_sindy_degree1_20260418_051445_2237499/sindy_cluster_1_equations.txt
```

Look for:
- Which novel candidates appear in equations?
- What are their coupling coefficients?
- Do couplings make biological sense?

Example output:
```
Cluster 1 (Ref: ['BDNF', 'EGR1', 'RBFOX3'])
(AC007322.3)' =  0.724 AC007322.3 +  0.329 RP11-700H6.4 + -0.495 MIR3681HG + ...
(RP11-700H6.4)' =  1.041 AC007322.3 +  0.372 RP11-700H6.4 + ...
```

### Phase 6: Generate Comprehensive Report (5 minutes)

Integrate all analyses into publication-ready markdown:

```bash
pixi run python experiments/tools/report_generator.py \
    --analysis-dir experiments/analysis/ \
    --runs-dir experiments/runs/ \
    --summary experiments/summary_20260418.csv \
    --output experiments/reports/comprehensive_analysis_20260418.md
```

**Outputs:**
- `experiments/reports/comprehensive_analysis_20260418.md` - Full report

The report includes:
1. **Executive Summary** - Key findings and metrics
2. **Known Marker Validation** - Rank improvements and category statistics
3. **Novel Discovery** - Top candidates and selection rationale
4. **Methods** - Reproducible pipeline description
5. **Limitations** - Caveats and future directions
6. **Appendix** - Full results tables

---

## Detailed Script Documentation

### Script 1: `marker_validation.py`

**Purpose**: Validate that the Neural ODE-OT model captures established neuroplasticity biology.

**Key Functions**:
```python
validate_known_markers(run_dirs, baseline_dir)
    # Returns: Dict[gene_name -> MarkerValidationResult]
    # - Loads gene ranks from all experiments
    # - Computes rank improvements
    # - Calculates percentile rankings

compute_category_statistics(results)
    # Returns: Dict[category -> statistics]
    # - Mean/median improvement per category
    # - Number improved/degraded
    # - Mean best percentile

write_summary_csv(results, output_path)
    # Writes human-readable CSV with all metrics
```

**Output Format - CSV**:
```
Gene,Category,Baseline_Rank,Best_Rank,Rank_Improvement_Pct,Best_Percentile
BDNF,plasticity,19783,7617,61.48,84.78
SYN1,synapse,775,4953,-538.71,90.09
DCX,development,11471,3447,69.94,93.09
```

**Output Format - JSON**:
```json
{
  "results_by_gene": {
    "BDNF": {
      "category": "plasticity",
      "baseline_rank": 19783,
      "best_rank": 7617,
      "rank_improvement_pct": 61.48,
      "best_percentile": 84.78
    }
  },
  "statistics_by_category": {
    "plasticity": {
      "n_markers": 9,
      "mean_improvement_pct": 35.2,
      "n_improved": 8
    }
  }
}
```

**Interpretation**:
- **Positive improvement %**: Marker ranked better in model (good!)
- **Improvement > 20%**: Significant improvement
- **Improvement < 0%**: Marker ranked worse (investigate why)
- **Percentile > 98%**: Very high ranking (marker is "important" to model)

### Script 2: `novel_marker_discovery.py`

**Purpose**: Systematically identify and prioritize novel candidate marker genes.

**Key Functions**:
```python
extract_novel_candidates(run_dirs, top_n, exclude_pseudogenes)
    # Returns: Dict[run_name -> [(gene, score), ...]]
    # Filters known markers, pseudogenes, ncRNAs

compute_cross_experiment_consistency(all_candidates, min_appearances)
    # Returns: Dict[gene -> NovelCandidate]
    # Computes consistency metrics across experiments

rank_candidates(candidates)
    # Returns: List[NovelCandidate] (sorted by score)
    # Applies weighted scoring formula
```

**Output Format - CSV**:
```
Rank,Gene,Appearances_in_Top_N,Consistency_Score,Mean_Rank,Best_Rank,Biological_Plausibility_Score
1,SIRT3,26,0.867,15.8,7,0.678
2,ST3GAL3,25,0.833,17.2,9,0.665
3,FBXL15,24,0.800,19.1,11,0.652
```

**Key Metrics**:
- **Consistency_Score**: 0-1, fraction of experiments where gene appears in top N
- **Biological_Plausibility_Score**: 0-1, combined ranking criterion
- **Appearances_in_Top_N**: Raw count of appearances

**Filter Criteria Applied**:
```
✗ BDNF, NTRK2, ARC, ... (37 known markers excluded)
✗ RP11-*, RP1-*, AC*, AL*, CTB-*, ... (pseudogenes excluded)
✗ MIR*, SNORA*, LINC*, ... (ncRNAs excluded)
✓ Protein-coding genes with detectable expression
✓ Genes appearing in multiple experiments
```

### Script 3: `report_generator.py`

**Purpose**: Generate publication-ready markdown report integrating all analyses.

**Input Requirements**:
```
experiments/analysis/marker_profiles/marker_validation_results.json
experiments/analysis/novel_candidates/novel_candidates.json
experiments/summary_20260418.csv
experiments/runs/exp_*/metrics.json
```

**Output Sections**:
1. Title and metadata
2. Executive summary with key findings
3. Known marker validation with tables and statistics
4. Novel discovery with prioritized candidates
5. Complete methods section (reproducible)
6. Limitations and future work
7. Appendix with full result tables

**Report Quality Checklist**:
- [ ] All metrics populated
- [ ] Tables format correctly
- [ ] Commands are executable
- [ ] No relative path issues
- [ ] All experiment names correct

---

## Troubleshooting

### Problem: No experiment directories found

**Cause**: Glob pattern didn't match directories
**Solution**:
```bash
# Check what's actually in runs/
ls experiments/runs/ | head -10

# Use explicit paths
pixi run python experiments/tools/marker_validation.py \
    --runs experiments/runs/exp_001_* experiments/runs/exp_027_* \
    --baseline-name exp_001_baseline \
    --output-dir experiments/analysis/marker_profiles/
```

### Problem: "summary.txt not found"

**Cause**: Experiment hasn't completed
**Solution**:
```bash
# Check if experiment is still running
ps aux | grep python | grep experiments

# Check last modification time
ls -lt experiments/runs/exp_*/summary.txt | head -5
```

### Problem: Rank improvements are negative

**Cause**: Best model performing worse than baseline
**Solution**:
1. Verify baseline is correctly identified (`exp_001_baseline`)
2. Check that both baseline and best model used same data
3. Check for sorting issues (ranks should be integers)

```bash
# Inspect summary.txt directly
head -30 experiments/runs/exp_001_baseline_20260417_174102_1387328/summary.txt
head -30 experiments/runs/exp_027_trapping_sindy_degree1_20260418_051445_2237499/summary.txt
```

### Problem: CSV/JSON files not being written

**Cause**: Output directory doesn't exist or lacks permissions
**Solution**:
```bash
# Create directories explicitly
mkdir -p experiments/analysis/{marker_profiles,novel_candidates,validation_metrics}
chmod 755 experiments/analysis

# Check permissions
ls -ld experiments/analysis/
```

### Problem: Novel candidates list is empty

**Cause**: All top genes are known markers or pseudogenes
**Solution**:
1. Relax filtering criteria
```bash
pixi run python experiments/tools/novel_marker_discovery.py \
    --runs experiments/runs/exp_* \
    --output-dir experiments/analysis/novel_candidates/ \
    --no-exclude-pseudogenes  # Include pseudogenes temporarily
```

2. Check pseudogene patterns
```bash
# Look for what's being filtered
pixi run python experiments/tools/novel_marker_discovery.py \
    --runs experiments/runs/exp_001_baseline_20260417_174102_1387328/ \
    --output-dir /tmp/test_output/ \
    --verbose
```

---

## Advanced Usage

### Custom Filtering

To modify filtering criteria:

```bash
# Include pseudogenes (experimental)
pixi run python experiments/tools/novel_marker_discovery.py \
    --runs experiments/runs/exp_* \
    --output-dir experiments/analysis/novel_candidates/ \
    --no-exclude-pseudogenes \
    --no-exclude-ncrna

# Require high consistency
pixi run python experiments/tools/novel_marker_discovery.py \
    --runs experiments/runs/exp_* \
    --output-dir experiments/analysis/novel_candidates/ \
    --min-appearances 5  # Must appear in 5+ experiments
```

### Comparing Specific Experiments

```bash
# Validate only best and second-best models
pixi run python experiments/tools/marker_validation.py \
    --runs experiments/runs/exp_027_* experiments/runs/exp_016_* \
    --baseline-name exp_001_baseline \
    --output-dir experiments/analysis/marker_profiles/best_comparison/
```

### Generating Multiple Reports

```bash
# Report 1: Full analysis
pixi run python experiments/tools/report_generator.py \
    --analysis-dir experiments/analysis/ \
    --runs-dir experiments/runs/ \
    --summary experiments/summary_20260418.csv \
    --output experiments/reports/full_report_20260418.md

# Report 2: Comparative analysis (best vs baseline)
# (Requires running analyses with subset of experiments)
```

---

## Data Interpretation Guide

### What the metrics mean

**Rank Improvement %**
```
Range: -∞ to +100
-100%: Gene ranked at worst possible position vs baseline
0%:    No change in rank
+50%:  Gene ranked twice as high (50% shorter path from worst to best)
+90%:  Gene ranked very high (90% path improvement)
+100%: Gene moved to #1 from baseline position
```

**Percentile Rank**
```
0% percentile:   Gene is at the very bottom (rank #50,000)
50% percentile:  Gene is in middle (rank #25,000)
90% percentile:  Gene is in top 10% (rank #5,000)
99% percentile:  Gene is in top 1% (rank #500)
99.9% percentile: Gene is in top 0.1% (rank #50)
```

**Consistency Score**
```
0.0: Gene never appears in top candidates
0.3: Gene appears in ~30% of experiments
0.6: Gene appears in ~60% of experiments
0.9: Gene appears in ~90% of experiments (highly consistent)
1.0: Gene appears in all experiments
```

---

## Publication Checklist

Before publishing results:

- [ ] All experiments completed successfully
- [ ] Known marker validation shows >80% improvement
- [ ] Novel candidates have consistency > 0.5
- [ ] Report generated with all sections
- [ ] Figures display correctly in markdown
- [ ] All code is reproducible
- [ ] Random seeds are fixed
- [ ] External database versions documented
- [ ] Computational environment documented (pixi.lock)

---

## Citation and Credits

**Framework**: Neural ODE-OT Analysis Framework v1.0  
**Publication**: [Citation information when published]  
**Code Repository**: [GitHub link]  
**Data**: GTEx Consortium (v8)  

---

## Contact and Support

For issues or questions:
1. Check troubleshooting section above
2. Review framework documentation in `ANALYSIS_FRAMEWORK.md`
3. Check reproducibility checklist in framework doc
4. Contact research team

---

## Version History

**v1.0** (2026-04-18)
- Initial release
- Covers 3-phase validation and discovery pipeline
- Full reproducibility documentation
- Includes troubleshooting guide
