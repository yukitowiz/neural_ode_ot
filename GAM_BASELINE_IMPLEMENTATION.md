# GAM Baseline Implementation Guide

## Overview

This document provides step-by-step instructions to implement the GLM/GAM baseline from Dear et al. (2024) for fair comparison with our Neural ODE+OT pipeline. The goal is to replicate their temporal modeling on BrainSpan data and establish benchmark metrics.

---

## Part 1: Environment & Dependencies

### Required Packages

```bash
pip install statsmodels scikit-learn pandas numpy scipy matplotlib seaborn
pip install -U statsmodels  # Ensure GAM module is available
```

### Python Version
- Python 3.9+
- statsmodels >= 0.13.0

### Data Directory Structure
```
neural_ode_ot/
├── data/
│   ├── brainspan/
│   │   ├── expression_matrix.csv
│   │   ├── columns_metadata.csv
│   │   └── rows_metadata.csv
│   └── ahba/
│       └── hcp_3d_ds5.csv
├── GAM_BASELINE_IMPLEMENTATION.md  (this file)
└── scripts/
    ├── 01_gam_baseline_brainspan.py
    ├── 02_gam_validation_ahba.py
    └── 03_gam_benchmark_metrics.py
```

---

## Part 2: BrainSpan Data Preparation

### 2.1 Load and Preprocess BrainSpan

The BrainSpan dataset contains:
- **expression_matrix.csv**: Gene expression (rows=genes, columns=samples)
- **columns_metadata.csv**: Sample metadata (donor, brain region, age, PMI, etc.)
- **rows_metadata.csv**: Gene metadata (gene symbol, entrez ID, etc.)

```python
import pandas as pd
import numpy as np
from scipy.stats import zscore

def load_brainspan_data(base_dir="../AHBA_gradients/data/brainspan-data/gene_matrix_rnaseq/"):
    """
    Load BrainSpan expression matrix and metadata
    
    Returns
    -------
    expression : pd.DataFrame
        Gene expression matrix (genes × samples)
    metadata_cols : pd.DataFrame
        Sample metadata (age, region, donor, etc.)
    metadata_rows : pd.DataFrame
        Gene metadata (symbol, entrez_id, etc.)
    """
    
    # Load expression matrix (rows=genes, columns=samples)
    expr = pd.read_csv(f"{base_dir}/expression_matrix.csv", header=None, index_col=0)
    
    # Load column metadata (sample info)
    cols = pd.read_csv(f"{base_dir}/columns_metadata.csv")
    
    # Load row metadata (gene info)
    rows = pd.read_csv(f"{base_dir}/rows_metadata.csv")
    
    # Set column indices to sample IDs
    expr.columns = cols.index
    
    # Set row indices to gene symbols
    expr.index = rows['gene_symbol'].values
    
    return expr, cols, rows

def filter_brainspan_cortical(expr, metadata, 
                              min_donors=1, 
                              exclude_regions=None):
    """
    Filter BrainSpan for cortical regions only
    
    Parameters
    ----------
    expr : pd.DataFrame
        Expression matrix
    metadata : pd.DataFrame
        Sample metadata
    min_donors : int
        Minimum number of donors per region
    exclude_regions : list
        Regions to exclude (e.g., subcortical)
    
    Returns
    -------
    expr_filt : pd.DataFrame
        Filtered expression matrix
    metadata_filt : pd.DataFrame
        Filtered metadata
    """
    
    # Define cortical regions (exclude cerebellum, subcortical structures)
    if exclude_regions is None:
        exclude_regions = ['cerebellum', 'striatum', 'thalamus', 'hippocampus', 
                          'amygdala', 'ventricle', 'white matter']
    
    # Filter metadata
    mask = ~metadata['structure_acronym'].str.lower().str.contains(
        '|'.join(exclude_regions), na=False
    )
    metadata_filt = metadata[mask].copy()
    
    # Filter for regions with sufficient donor samples
    region_counts = metadata_filt.groupby('structure_acronym')['donor_id'].nunique()
    valid_regions = region_counts[region_counts >= min_donors].index
    metadata_filt = metadata_filt[metadata_filt['structure_acronym'].isin(valid_regions)]
    
    # Filter expression matrix
    expr_filt = expr.loc[:, metadata_filt.index]
    
    print(f"Filtered BrainSpan: {expr_filt.shape[0]} genes × {expr_filt.shape[1]} samples")
    print(f"Regions: {len(valid_regions)}")
    print(f"Age range: {metadata_filt['age'].min()} to {metadata_filt['age'].max()}")
    
    return expr_filt, metadata_filt

def normalize_age(metadata, method='log10'):
    """
    Convert age to continuous numeric scale
    
    Parameters
    ----------
    metadata : pd.DataFrame
        With 'age' column (e.g., '8 pcw', '4 mons', '3 yrs')
    method : str
        'log10', 'linear', or 'rank'
    
    Returns
    -------
    metadata : pd.DataFrame
        With new 'age_numeric' and 'age_log10' columns
    """
    
    def parse_age_string(age_str):
        """Convert age string to days post-conception"""
        if pd.isna(age_str):
            return np.nan
        
        age_str = str(age_str).strip().lower()
        
        # Parse pcw (post-conception weeks)
        if 'pcw' in age_str:
            weeks = float(age_str.replace('pcw', '').strip())
            days = weeks * 7
        # Parse mons (months post-birth, assume ~30.4 days/month)
        elif 'mons' in age_str or 'mon' in age_str:
            months = float(age_str.replace('mons', '').replace('mon', '').strip())
            days = 280 + months * 30.4  # 280 days gestation + post-birth months
        # Parse yrs (years post-birth)
        elif 'yrs' in age_str or 'yr' in age_str:
            years = float(age_str.replace('yrs', '').replace('yr', '').strip())
            days = 280 + years * 365.25
        else:
            return np.nan
        
        return days
    
    # Parse ages to numeric (days post-conception)
    metadata['age_days'] = metadata['age'].apply(parse_age_string)
    
    # Also convert to years post-conception for interpretability
    metadata['age_years'] = (metadata['age_days'] - 280) / 365.25  # Subtract gestation
    
    # Apply log transform if requested
    if method == 'log10':
        # Shift to avoid log(0) for prenatal; use 1 day as minimum
        metadata['age_log10'] = np.log10(np.maximum(metadata['age_days'], 1))
    elif method == 'linear':
        metadata['age_numeric'] = metadata['age_years']
    elif method == 'rank':
        metadata['age_numeric'] = metadata['age_years'].rank()
    
    return metadata

# Example usage
if __name__ == "__main__":
    expr, cols, rows = load_brainspan_data()
    expr_filt, metadata_filt = filter_brainspan_cortical(expr, cols, min_donors=1)
    metadata_filt = normalize_age(metadata_filt, method='log10')
    
    print("\nMetadata sample:")
    print(metadata_filt[['donor_id', 'structure_acronym', 'age', 'age_log10']].head(10))
```

### 2.2 Gene Selection (Match Dear et al.)

Dear et al. use the "50% most stable genes" (based on CV across donors). Replicate this:

```python
def select_stable_genes(expr, metadata, percentile=50, min_samples=5):
    """
    Select genes by expression stability (low CV across donors)
    
    Parameters
    ----------
    expr : pd.DataFrame
        Expression matrix (genes × samples)
    metadata : pd.DataFrame
        Sample metadata with 'donor_id'
    percentile : int
        Keep top (100 - percentile) most stable genes
    min_samples : int
        Minimum samples per gene
    
    Returns
    -------
    expr_stable : pd.DataFrame
        Filtered expression matrix
    gene_stats : pd.DataFrame
        Gene statistics (mean, cv, stable)
    """
    
    # Compute CV per gene across all samples
    gene_means = expr.mean(axis=1)
    gene_stds = expr.std(axis=1)
    gene_cv = gene_stds / (gene_means + 1e-6)  # Avoid division by zero
    
    # Also compute cross-donor CV (stability measure)
    donor_expr = {}
    for donor in metadata['donor_id'].unique():
        donor_mask = metadata['donor_id'] == donor
        donor_expr[donor] = expr.iloc[:, donor_mask].mean(axis=1)
    
    donor_df = pd.DataFrame(donor_expr)
    cross_donor_cv = donor_df.std(axis=1) / (donor_df.mean(axis=1) + 1e-6)
    
    # Select stable genes (low cross-donor CV)
    threshold = np.percentile(cross_donor_cv, percentile)
    stable_mask = cross_donor_cv <= threshold
    
    expr_stable = expr[stable_mask]
    
    gene_stats = pd.DataFrame({
        'gene': expr.index[stable_mask],
        'mean_expr': gene_means[stable_mask],
        'cv': gene_cv[stable_mask],
        'cross_donor_cv': cross_donor_cv[stable_mask],
        'stable': True
    })
    
    print(f"Selected {expr_stable.shape[0]} stable genes (top {100-percentile}%)")
    
    return expr_stable, gene_stats

```

---

## Part 3: GAM Model Implementation

### 3.1 Single Gene GAM

```python
from statsmodels.gam.api import GLMGam, BSplines
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Gaussian
import warnings
warnings.filterwarnings('ignore')

def fit_gam_single_gene(gene_name, 
                        expr_values,
                        age_values, 
                        donor_ids=None,
                        n_splines=5,
                        fit_method='gam'):
    """
    Fit GAM to single gene expression over age
    
    Parameters
    ----------
    gene_name : str
        Gene symbol (for labeling)
    expr_values : np.array or pd.Series
        Gene expression values
    age_values : np.array or pd.Series
        Age (continuous, e.g., log10 days)
    donor_ids : np.array, optional
        Donor IDs (for GEE correction of repeated measures)
    n_splines : int
        Number of B-spline basis functions
    fit_method : str
        'gam' (default) or 'gee' (generalized estimating equations for repeated measures)
    
    Returns
    -------
    fit_result : dict
        {
            'model': fitted model object,
            'params': parameter vector,
            'predictions': pd.DataFrame with pred, lower_ci, upper_ci
        }
    """
    
    # Remove NaNs
    mask = ~(np.isnan(expr_values) | np.isnan(age_values))
    expr_values = expr_values[mask]
    age_values = age_values[mask]
    if donor_ids is not None:
        donor_ids = donor_ids[mask]
    
    # Create data frame
    df = pd.DataFrame({
        'expr': expr_values,
        'age': age_values,
        'donor': donor_ids if donor_ids is not None else np.arange(len(expr_values))
    })
    
    try:
        if fit_method == 'gee':
            # Use GEE to account for repeated measures within donors
            bs = BSplines(df['age'].values, df=n_splines, degree=3)
            X = bs.get_matrix()
            
            gee = GEE.from_formula(
                "expr ~ age",
                groups=df['donor'],
                family=Gaussian(),
                cov_struct=Exchangeable(),
                data=df
            )
            result = gee.fit()
        else:
            # Standard GAM
            bs = BSplines(df['age'].values, df=n_splines, degree=3)
            gam = GLMGam.from_formula(
                "expr ~ s(age, n_splines={})".format(n_splines),
                family=Gaussian(),
                data=df
            )
            result = gam.fit()
        
        # Generate predictions on age grid
        age_grid = np.linspace(df['age'].min(), df['age'].max(), 100)
        pred_df = pd.DataFrame({'age': age_grid})
        
        predictions = result.get_prediction(pred_df)
        pred_summary = predictions.summary_frame(alpha=0.05)  # 95% CI
        
        return {
            'gene': gene_name,
            'model': result,
            'data': df,
            'n_samples': len(df),
            'predictions': pred_summary,
            'age_grid': age_grid,
            'success': True
        }
    
    except Exception as e:
        print(f"  Warning: GAM fit failed for {gene_name}: {str(e)}")
        return {
            'gene': gene_name,
            'success': False,
            'error': str(e)
        }

```

### 3.2 Batch GAM Fitting

```python
def fit_gam_all_genes(expr_df, 
                      metadata_df, 
                      genes_list=None,
                      n_splines=5,
                      n_jobs=4,
                      verbose=True):
    """
    Fit GAM models to all genes
    
    Parameters
    ----------
    expr_df : pd.DataFrame
        Expression matrix (genes × samples)
    metadata_df : pd.DataFrame
        Sample metadata (with 'age_log10', 'donor_id', etc.)
    genes_list : list, optional
        Subset of genes to fit (default: all)
    n_splines : int
        Number of splines for GAM
    n_jobs : int
        Number of parallel jobs
    verbose : bool
        Print progress
    
    Returns
    -------
    gam_results : dict
        {gene_name: fit_result}
    """
    
    if genes_list is None:
        genes_list = expr_df.index
    
    # Extract age and donor from metadata
    age_values = metadata_df['age_log10'].values
    donor_ids = metadata_df['donor_id'].values
    
    gam_results = {}
    
    from joblib import Parallel, delayed
    
    def fit_one_gene(gene):
        expr_values = expr_df.loc[gene].values
        result = fit_gam_single_gene(
            gene_name=gene,
            expr_values=expr_values,
            age_values=age_values,
            donor_ids=donor_ids,
            n_splines=n_splines,
            fit_method='gam'
        )
        return gene, result
    
    results_list = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(fit_one_gene)(gene) for gene in genes_list
    )
    
    gam_results = dict(results_list)
    
    n_success = sum(1 for r in gam_results.values() if r.get('success', False))
    print(f"\nSuccessfully fit {n_success}/{len(genes_list)} genes")
    
    return gam_results

```

### 3.3 Generate Predictions on Grid

```python
def predict_gam_on_age_grid(gam_results, 
                            age_range=None,
                            n_points=100):
    """
    Generate predictions for all genes on common age grid
    
    Parameters
    ----------
    gam_results : dict
        Output from fit_gam_all_genes()
    age_range : tuple, optional
        (min_age, max_age) for grid
    n_points : int
        Number of grid points
    
    Returns
    -------
    predictions_dict : dict
        {gene: pd.DataFrame with age, mean, lower_ci, upper_ci}
    """
    
    if age_range is None:
        all_ages = []
        for result in gam_results.values():
            if result.get('success'):
                all_ages.extend(result['data']['age'].values)
        age_range = (np.min(all_ages), np.max(all_ages))
    
    age_grid = np.linspace(age_range[0], age_range[1], n_points)
    pred_df_template = pd.DataFrame({'age': age_grid})
    
    predictions_dict = {}
    
    for gene, result in gam_results.items():
        if not result.get('success'):
            continue
        
        try:
            model = result['model']
            pred = model.get_prediction(pred_df_template)
            pred_summary = pred.summary_frame(alpha=0.05)
            
            predictions_dict[gene] = pd.DataFrame({
                'age': age_grid,
                'age_log10': age_grid,
                'mean_pred': pred_summary['mean'],
                'lower_ci': pred_summary['mean_ci_lower'],
                'upper_ci': pred_summary['mean_ci_upper'],
                'se': pred_summary['mean_se']
            })
        except Exception as e:
            print(f"  Prediction failed for {gene}: {e}")
    
    return predictions_dict, age_grid

```

---

## Part 4: Model Validation & Metrics

### 4.1 Cross-Validation

```python
def cross_validate_gam(expr_df, 
                       metadata_df,
                       genes_list=None,
                       n_folds=5,
                       n_splines=5):
    """
    Perform k-fold cross-validation for GAM
    
    Returns
    -------
    cv_results : pd.DataFrame
        Fold, Gene, RMSE, MAE, R², Correlation
    """
    
    from sklearn.model_selection import KFold
    
    n_samples = expr_df.shape[1]
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    cv_results = []
    
    for fold, (train_idx, test_idx) in enumerate(kf.split(range(n_samples))):
        
        # Split data
        expr_train = expr_df.iloc[:, train_idx]
        expr_test = expr_df.iloc[:, test_idx]
        meta_train = metadata_df.iloc[train_idx]
        meta_test = metadata_df.iloc[test_idx]
        
        # Fit on train
        gam_models = fit_gam_all_genes(expr_train, meta_train, 
                                       genes_list=genes_list,
                                       n_splines=n_splines,
                                       n_jobs=4)
        
        # Predict on test
        for gene in gam_models:
            if not gam_models[gene].get('success'):
                continue
            
            try:
                model = gam_models[gene]['model']
                y_true = expr_test.loc[gene].values
                
                # Create prediction dataframe
                pred_df = pd.DataFrame({
                    'age': meta_test['age_log10'].values
                })
                
                y_pred = model.predict(pred_df)
                
                # Metrics
                rmse = np.sqrt(np.mean((y_true - y_pred)**2))
                mae = np.mean(np.abs(y_true - y_pred))
                r2 = 1 - np.sum((y_true - y_pred)**2) / np.sum((y_true - y_mean)**2)
                corr = np.corrcoef(y_true, y_pred)[0, 1]
                
                cv_results.append({
                    'fold': fold,
                    'gene': gene,
                    'rmse': rmse,
                    'mae': mae,
                    'r2': r2,
                    'correlation': corr
                })
            
            except Exception as e:
                pass
    
    return pd.DataFrame(cv_results)

```

### 4.2 Known Marker Validation

```python
def validate_known_markers(gam_predictions,
                          known_markers_dict,
                          metadata_df):
    """
    Validate GAM predictions on known neuroplasticity markers
    
    Parameters
    ----------
    gam_predictions : dict
        {gene: pd.DataFrame of predictions}
    known_markers_dict : dict
        {category: [gene1, gene2, ...]}
    metadata_df : pd.DataFrame
        Sample metadata
    
    Returns
    -------
    validation_results : pd.DataFrame
        Gene, Category, GAM_Rank, GAM_Score, Success
    """
    
    validation_results = []
    
    for category, markers in known_markers_dict.items():
        for gene in markers:
            if gene not in gam_predictions:
                validation_results.append({
                    'gene': gene,
                    'category': category,
                    'gam_rank': np.nan,
                    'gam_score': np.nan,
                    'success': False,
                    'reason': 'Gene not in predictions'
                })
                continue
            
            try:
                pred_df = gam_predictions[gene]
                # Compute a "stability score" (low CI width = stable)
                ci_width = (pred_df['upper_ci'] - pred_df['lower_ci']).mean()
                expr_level = pred_df['mean_pred'].mean()
                gam_score = expr_level / (ci_width + 1e-6)  # Robust expression / uncertainty
                
                validation_results.append({
                    'gene': gene,
                    'category': category,
                    'gam_score': gam_score,
                    'ci_width': ci_width,
                    'mean_expr': expr_level,
                    'success': True
                })
            
            except Exception as e:
                validation_results.append({
                    'gene': gene,
                    'category': category,
                    'success': False,
                    'reason': str(e)
                })
    
    results_df = pd.DataFrame(validation_results)
    
    # Rank within each category
    results_df['gam_rank'] = results_df.groupby('category')['gam_score'].rank(ascending=False)
    
    return results_df

```

---

## Part 5: Uncertainty Quantification

### 5.1 Prediction Intervals & Calibration

```python
def assess_calibration(gam_predictions, 
                      expr_df,
                      metadata_df,
                      alpha=0.05):
    """
    Assess calibration of GAM confidence intervals
    
    Parameters
    ----------
    gam_predictions : dict
        GAM predictions from predict_gam_on_age_grid()
    expr_df : pd.DataFrame
        True expression data (genes × samples)
    metadata_df : pd.DataFrame
        Metadata with 'age_log10'
    alpha : float
        Significance level (e.g., 0.05 for 95% CI)
    
    Returns
    -------
    calibration_df : pd.DataFrame
        Gene, Coverage (%), Avg_CI_Width
    """
    
    calibration_results = []
    
    for gene in gam_predictions:
        if gene not in expr_df.index:
            continue
        
        try:
            pred_df = gam_predictions[gene]
            y_true = expr_df.loc[gene].values
            age_true = metadata_df['age_log10'].values
            
            # Interpolate predictions to observed ages
            y_pred_lower = np.interp(age_true, pred_df['age'], pred_df['lower_ci'])
            y_pred_upper = np.interp(age_true, pred_df['age'], pred_df['upper_ci'])
            
            # Coverage: % of points within CI
            coverage = np.mean((y_true >= y_pred_lower) & (y_true <= y_pred_upper)) * 100
            
            # Average CI width
            ci_width = np.mean(y_pred_upper - y_pred_lower)
            
            calibration_results.append({
                'gene': gene,
                'coverage_pct': coverage,
                'ci_width': ci_width,
                'n_samples': len(y_true)
            })
        
        except Exception as e:
            pass
    
    return pd.DataFrame(calibration_results)

```

---

## Part 6: Complete Pipeline Script

```python
# script_01_gam_baseline_brainspan.py

import sys
sys.path.append('../AHBA_gradients/code')

from brainspan import *
from processing import *
import pandas as pd
import numpy as np

def main():
    
    print("="*60)
    print("GAM BASELINE: BrainSpan Fitting")
    print("="*60)
    
    # Step 1: Load BrainSpan
    print("\n[1/6] Loading BrainSpan data...")
    expr, cols, rows = load_brainspan_data()
    expr_filt, metadata_filt = filter_brainspan_cortical(expr, cols, min_donors=1)
    metadata_filt = normalize_age(metadata_filt, method='log10')
    
    # Step 2: Select stable genes
    print("\n[2/6] Selecting stable genes (top 50%)...")
    expr_stable, gene_stats = select_stable_genes(expr_filt, metadata_filt, percentile=50)
    
    # Step 3: Fit GAM models
    print("\n[3/6] Fitting GAM models...")
    gam_results = fit_gam_all_genes(
        expr_stable, 
        metadata_filt,
        n_splines=5,
        n_jobs=4,
        verbose=True
    )
    
    # Step 4: Generate predictions
    print("\n[4/6] Generating predictions on age grid...")
    predictions_dict, age_grid = predict_gam_on_age_grid(gam_results, n_points=100)
    
    # Step 5: Cross-validation
    print("\n[5/6] Running cross-validation...")
    cv_results = cross_validate_gam(expr_stable, metadata_filt, n_folds=5)
    cv_summary = cv_results.groupby('gene')[['rmse', 'mae', 'r2', 'correlation']].mean()
    
    # Step 6: Save results
    print("\n[6/6] Saving results...")
    
    # Save predictions
    pred_output = pd.concat([
        df.assign(gene=gene) 
        for gene, df in predictions_dict.items()
    ])
    pred_output.to_csv('gam_brainspan_predictions.csv', index=False)
    print(f"  → Predictions: gam_brainspan_predictions.csv")
    
    # Save CV results
    cv_summary.to_csv('gam_brainspan_cv_results.csv')
    print(f"  → CV Summary: gam_brainspan_cv_results.csv")
    
    # Save calibration
    calib = assess_calibration(predictions_dict, expr_stable, metadata_filt)
    calib.to_csv('gam_brainspan_calibration.csv', index=False)
    print(f"  → Calibration: gam_brainspan_calibration.csv")
    
    print("\n" + "="*60)
    print("GAM baseline complete!")
    print("="*60)

if __name__ == "__main__":
    main()

```

---

## Part 7: Comparative Metrics Setup

### 7.1 Benchmark Comparison Script

```python
# script_03_gam_benchmark_metrics.py
# Compare GAM baseline to Neural ODE predictions

import pandas as pd
import numpy as np
from scipy.stats import spearmanr, pearsonr

def load_gam_results(gam_csv):
    """Load GAM predictions"""
    return pd.read_csv(gam_csv)

def load_ode_results(ode_csv):
    """Load Neural ODE predictions"""
    return pd.read_csv(ode_csv)

def compute_benchmark_metrics(gam_preds, ode_preds, expr_true, metadata):
    """
    Compute standardized benchmark metrics
    
    Returns
    -------
    metrics : dict
    """
    
    metrics = {}
    
    # 1. Prediction Error (RMSE, MAE)
    # (Interpolate predictions to observed sample points)
    
    # 2. Cross-validation R²
    
    # 3. Known marker ranking correlation
    
    # 4. Uncertainty quantification (CI width, coverage)
    
    # 5. Computational efficiency
    
    return metrics

def create_benchmark_table(gam_metrics, ode_metrics):
    """
    Create summary table for paper
    
    Format:
    | Metric | GAM | Neural ODE | Improvement |
    """
    
    benchmark_df = pd.DataFrame({
        'Metric': list(gam_metrics.keys()),
        'GAM_mean': [v['mean'] for v in gam_metrics.values()],
        'GAM_std': [v['std'] for v in gam_metrics.values()],
        'ODE_mean': [v['mean'] for v in ode_metrics.values()],
        'ODE_std': [v['std'] for v in ode_metrics.values()],
    })
    
    benchmark_df['Improvement_pct'] = (
        (benchmark_df['ODE_mean'] - benchmark_df['GAM_mean']) / 
        benchmark_df['GAM_mean'] * 100
    )
    
    return benchmark_df

```

---

## Part 8: Troubleshooting

| Issue | Solution |
|-------|----------|
| GAM fit fails | Check for NaN values in expression/age; reduce n_splines |
| Memory error | Fit genes in smaller batches; reduce n_jobs |
| Age normalization issues | Verify age string parsing (pcw, mons, yrs) |
| Large CI widths | Increase n_splines; ensure data quality |
| Slow convergence | Adjust initial parameters; use GEE instead of GAM |

---

## Part 9: Expected Outputs

After running the GAM baseline pipeline, you should have:

1. **gam_brainspan_predictions.csv**
   - Columns: age, age_log10, mean_pred, lower_ci, upper_ci, se, gene
   - 100 timepoints × N genes

2. **gam_brainspan_cv_results.csv**
   - Cross-validation metrics per gene
   - Mean RMSE, MAE, R², Correlation

3. **gam_brainspan_calibration.csv**
   - Prediction interval coverage (should be ~95%)
   - Average CI width

4. **gam_baseline_metrics.json**
   - Benchmark metrics for comparison to Neural ODE+OT

---

## References

- Dear et al. (2024). Cortical gene expression architecture links healthy neurodevelopment...
- statsmodels GAM documentation: https://www.statsmodels.org/
- BrainSpan dataset: http://www.brainspan.org

---

**File Status**: Implementation Guide v1.0  
**Last Updated**: 2026-04-18  
**Author**: Neural ODE+OT Comparison Framework