# Lifelong transcriptome minimax/WFR simulation bundle

## What changed

This version aligns the simulation with the updated theory report.

- The primary estimand is the cross-sectional mean function `m_g(t)`.
- Sampling geometry is recorded: maximum gap, fill distance, separation distance, mesh ratio, and local density.
- Dataset-age confounding is controllable rather than hidden inside the generator.
- Nested conditions estimate empirical proxies for approximation/optimization, sampling/estimation, observation noise, and dataset confounding.
- Neural ODE variants W0-W4 separate ordinary fitting, velocity penalty, Jacobian penalty, WFR-like first-order action, and higher-order action.
- W3 is explicitly a **WFR-like regularizer**, not an exact WFR model unless the latent state has a justified nonnegative-measure interpretation.
- Figures cover representative genes, uncertainty, sampling density, W0-W4 ablation, and transcriptome-scale error distributions.

## Files

- `simulate_lifelong_anndata.py`: 20k-gene AnnData simulation.
- `sampling_geometry.py`: design geometry and largest-gap utilities.
- `models.py`: spline, Matérn GP, and W0-W4 Neural ODE.
- `run_benchmark.py`: model fitting, prediction-layer export, metrics.
- `metrics.py`: ISE, GapISE, DISE, feature recovery, coverage.
- `run_experiment_grid.py`: nested empirical risk-component conditions.
- `run_risk_decomposition.py`: aggregate risk-component increments.
- `visualize_lifelong_benchmark.py`: publication-oriented figures.

## Install

```bash
pip install -r requirements.txt
```

## 1. Generate transcriptome-scale scenarios

```bash
python simulate_lifelong_anndata.py \
  --output-root simulated_anndata \
  --n-genes 20000 \
  --n-samples 1000 \
  --replicates 10 \
  --scenarios brainspan_gtex_like uniform early_sparse adult_sparse central_gap
```

For an exact empirical age design, pass a CSV containing at least `age_years,dataset`:

```bash
python simulate_lifelong_anndata.py \
  --output-root empirical_design \
  --n-genes 20000 \
  --n-samples 1000 \
  --replicates 10 \
  --age-template-csv real_age_template.csv \
  --scenarios brainspan_gtex_like
```

## 2. Fit the comparison models

Start with a small panel and few epochs as a smoke test:

```bash
python run_benchmark.py \
  --observations simulated_anndata/brainspan_gtex_like/replicate_000/observations.h5ad \
  --truth-grid simulated_anndata/brainspan_gtex_like/replicate_000/truth_grid.h5ad \
  --output results_quick \
  --gene-panel 64 \
  --gp-genes 16 \
  --epochs 20 \
  --seeds 2
```

Main run:

```bash
python run_benchmark.py \
  --observations simulated_anndata/brainspan_gtex_like/replicate_000/observations.h5ad \
  --truth-grid simulated_anndata/brainspan_gtex_like/replicate_000/truth_grid.h5ad \
  --output results_main \
  --gene-panel 2000 \
  --gp-genes 300 \
  --epochs 500 \
  --seeds 10 \
  --models spline gp W0 W1 W2 W3 W4
```

The Neural ODE code is intentionally self-contained and uses fixed-grid RK4. For the production 20k-gene model, connect the existing project model/decoder while retaining the same output-layer convention.

## 3. Visualize

```bash
python visualize_lifelong_benchmark.py \
  --observations simulated_anndata/brainspan_gtex_like/replicate_000/observations.h5ad \
  --predictions results_main/truth_grid_with_predictions.h5ad \
  --metrics results_main/gene_metrics.csv \
  --output results_main/figures
```

## 4. Nested risk-component conditions

```bash
python run_experiment_grid.py \
  --output-root risk_grid \
  --n-genes 20000 \
  --n-samples 1000 \
  --replicates 10
```

After benchmarking each condition, concatenate the gene-level metrics and add a `condition` column. Then run:

```bash
python run_risk_decomposition.py \
  --metrics all_conditions_metrics.csv \
  --output empirical_risk_components.csv
```

The increments are empirical proxies, not mathematically orthogonal components. They should be reported with replicate uncertainty.

## Recommended execution order

1. Run the small smoke test.
2. Run all sampling scenarios with `spline`, `W0`, `W2`, and `W3` first.
3. Promote WFR-like analysis only if W3 improves GapISE and coverage and outperforms W1/W2 without severe oversmoothing.
4. Add W4 only if first-order WFR-like action cannot match the expected higher-order gap scaling.
5. Use GP on a stratified 2k-3k gene audit panel, not necessarily all 20k genes.
