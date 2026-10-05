# Lifelong Brain Transcriptome Simulation and Visualization

## Purpose

This bundle extends the small numerical benchmark into a transcriptome-scale benchmark:

- approximately 20,000 synthetic protein-coding genes;
- BrainSpan/GTEx-like or controlled age-density scenarios;
- AnnData/H5AD outputs;
- ground-truth trajectories on a dense age grid;
- space for model predictions and uncertainty layers;
- figures for sampling design, expression landscapes, selected gene trajectories,
  error distributions, and uncertainty versus local sampling density.

## Installation

```bash
pip install numpy pandas scipy matplotlib anndata h5py
```

For the comparison models in the earlier benchmark:

```bash
pip install scikit-learn torch torchdiffeq
```

## Dataset generation

```bash
python simulate_lifelong_anndata.py \
  --output-root simulated_anndata \
  --n-genes 20000 \
  --n-samples 1000 \
  --replicates 3 \
  --scenarios brainspan_gtex_like uniform early_sparse adult_sparse central_gap
```

This creates one pair of files per scenario/replicate:

```text
observations.h5ad
truth_grid.h5ad
```

To match the exact age distribution of the real datasets, provide a CSV:

```text
age_years,dataset,region,sex
-0.42,BrainSpan,cortex,M
25,GTEx,cortex,F
...
```

Run:

```bash
python simulate_lifelong_anndata.py \
  --age-template-csv real_age_template.csv \
  --scenarios brainspan_gtex_like
```

## Adding model outputs

After fitting a model, place dense-grid predictions in `truth_grid.h5ad`:

```python
import anndata as ad

truth = ad.read_h5ad("truth_grid.h5ad")
truth.layers["pred__neural_ode"] = predicted_mean.astype("float32")
truth.layers["std__neural_ode"] = predicted_std.astype("float32")
truth.layers["pred__matern_gp"] = gp_mean.astype("float32")
truth.layers["std__matern_gp"] = gp_std.astype("float32")
truth.layers["pred__spline"] = spline_mean.astype("float32")
truth.write_h5ad("truth_grid_with_predictions.h5ad", compression="gzip")
```

Predictions must have shape `n_grid x n_genes`, with genes in exactly the same order as `truth.var_names`.

## Figures

```bash
python visualize_lifelong_benchmark.py \
  --observations observations.h5ad \
  --truth-grid truth_grid_with_predictions.h5ad \
  --metrics gene_metrics.csv \
  --output figures
```

Produced figures:

1. `figure_01_age_design.png`: chronological and transformed age density by dataset.
2. `figure_02_expression_landscape.png`: heatmap of top-variable genes ordered by age.
3. `figure_03_gene_trajectory_gallery.png`: selected genes with observations, truth,
   model trajectories, and uncertainty bands.
4. `figure_04_model_error_summary.png`: ISE, GapISE, and DISE distributions.
5. `figure_05_error_uncertainty_vs_density.png`: error and uncertainty versus distance
   to the nearest observed age.
6. `selected_genes.csv`: genes selected because of high true variance, high error,
   high gap error, high uncertainty, or stable-control behavior.

## Recommended figure extensions

For publication, add:

- gap-width versus GapISE with a log-log regression line;
- empirical coverage versus nominal coverage;
- seed-ensemble and donor-bootstrap ribbons shown separately;
- heatmap of trajectory disagreement across seeds;
- ranking stability of peak age and adult slope;
- per-trajectory-family performance;
- per-age-stage performance;
- BrainSpan-like versus GTEx-like residual panels.

## Memory notes

A 1,000 x 20,000 float32 matrix is about 80 MB before compression. The counts layer
is stored as CSR sparse data; the observed and dense-grid expression matrices are
float32 and HDF5-compressed. If sample counts or grid size become substantially larger,
use fewer grid points or write scenario files separately, as this generator does.
