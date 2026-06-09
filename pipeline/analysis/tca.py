from __future__ import annotations

import os
import warnings
import pandas as pd
import numpy as np

try:
    import rpy2.robjects as ro
    from rpy2.robjects import pandas2ri
    from rpy2.robjects.packages import importr
    pandas2ri.activate()
except ImportError:
    ro = None
    pandas2ri = None

def run_tca_analysis(
    expression_df: pd.DataFrame, 
    w_prop_df: pd.DataFrame, 
    target_cell_type: str | None = None
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """
    Run TCA analysis via rpy2 to extract cell-type specific profiles.
    
    expression_df: Genes (rows) x Samples (cols)
    w_prop_df: Cell types (rows) x Samples (cols)
    """
    if ro is None:
        warnings.warn("rpy2 not installed. TCA analysis skipped.")
        return expression_df

    try:
        # Load TCA library in R
        importr('TCA')
        
        # Define the wrapper function in R
        ro.r('''
        run_tca_tensor <- function(X, W) {
            # X: Genes x Samples
            # W: CellTypes x Samples
            # TCA expects Samples as rows in W, so we transpose W
            W_t <- t(as.matrix(W))
            X_m <- as.matrix(X)
            
            # Fit TCA
            tca.fit <- TCA::tca(X = X_m, W = W_t, refit_W = FALSE)
            
            # Extract tensor
            Z_tensor <- TCA::tensor(X = X_m, tca.mdl = tca.fit)
            return(Z_tensor)
        }
        ''')
        
        run_tca_r = ro.globalenv['run_tca_tensor']
        
        # Convert to R and run
        # Note: pandas2ri handles the conversion
        z_tensor_r = run_tca_r(expression_df, w_prop_df)
        
        # z_tensor_r is typically a list of matrices in R, one per cell type
        # Or a 3D array. rpy2 conversion depends on the return type.
        
        cell_types = list(w_prop_df.index)
        results = {}
        
        # If it's a list of matrices
        if isinstance(z_tensor_r, ro.vectors.ListVector):
            for i, ct in enumerate(cell_types):
                results[ct] = pandas2ri.rpy2py_dataframe(z_tensor_r[i])
        else:
            # Fallback for 3D array or other types
            warnings.warn(f"Unexpected TCA return type: {type(z_tensor_r)}. Returning original data.")
            return expression_df

        if target_cell_type:
            if target_cell_type in results:
                return results[target_cell_type]
            else:
                warnings.warn(f"Target cell type {target_cell_type} not found in TCA results.")
                return results

        return results

    except Exception as e:
        warnings.warn(f"TCA analysis failed: {e}")
        return expression_df
