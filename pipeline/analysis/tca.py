from __future__ import annotations

import logging
import pandas as pd

from pipeline.utils.status import (
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NORMAL,
    report_status,
)

logger = logging.getLogger(__name__)

try:
    import rpy2.robjects as ro
    from rpy2.robjects import pandas2ri
    from rpy2.robjects.packages import importr

    pandas2ri.activate()
except ImportError:  # NO-SILENT-FALLBACK-EXEMPT: deferred optional import (rpy2); run_tca_analysis raises RuntimeError unless opt-in fallback
    ro = None
    pandas2ri = None


def run_tca_analysis(
    expression_df: pd.DataFrame,
    w_prop_df: pd.DataFrame,
    target_cell_type: str | None = None,
    allow_passthrough_fallback: bool = False,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """
    Run TCA analysis via rpy2 to extract cell-type specific profiles.

    expression_df: Genes (rows) x Samples (cols)
    w_prop_df: Cell types (rows) x Samples (cols)
    """
    if ro is None:
        if not allow_passthrough_fallback:
            report_status(
                "tca.run_tca_analysis",
                STATUS_FAILED,
                "rpy2 is not installed; refusing silent bulk expression passthrough.",
                fallback_used=False,
                fallback_reason="rpy2_unavailable",
                logger_obj=logger,
            )
            raise RuntimeError(
                "rpy2 is not installed; cannot run TCA analysis. "
                "Pass allow_passthrough_fallback=True to explicitly passthrough bulk expression."
            )
        report_status(
            "tca.run_tca_analysis",
            STATUS_DEGRADED,
            "rpy2 not installed; returning input expression_df passthrough (explicit opt-in).",
            fallback_used=True,
            fallback_reason="rpy2_unavailable_passthrough",
            logger_obj=logger,
        )
        res = expression_df.copy()
        res.attrs["tca_status"] = STATUS_DEGRADED
        res.attrs["fallback_reason"] = "rpy2_unavailable_passthrough"
        return res

    try:
        # Load TCA library in R
        importr("TCA")

        # Define the wrapper function in R
        ro.r("""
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
        """)

        run_tca_r = ro.globalenv["run_tca_tensor"]

        # Convert to R and run
        z_tensor_r = run_tca_r(expression_df, w_prop_df)

        cell_types = list(w_prop_df.index)
        results: dict[str, pd.DataFrame] = {}

        if isinstance(z_tensor_r, ro.vectors.ListVector):
            for i, ct in enumerate(cell_types):
                df_ct = pandas2ri.rpy2py_dataframe(z_tensor_r[i])
                df_ct.attrs["tca_status"] = STATUS_NORMAL
                results[ct] = df_ct
        else:
            msg = f"Unexpected TCA return type: {type(z_tensor_r)}"
            if not allow_passthrough_fallback:
                report_status(
                    "tca.run_tca_analysis",
                    STATUS_FAILED,
                    msg,
                    fallback_used=False,
                    fallback_reason="unexpected_tca_return_type",
                    logger_obj=logger,
                )
                raise RuntimeError(msg)
            report_status(
                "tca.run_tca_analysis",
                STATUS_DEGRADED,
                f"{msg}; returning original expression_df passthrough.",
                fallback_used=True,
                fallback_reason="unexpected_tca_return_type",
                logger_obj=logger,
            )
            res = expression_df.copy()
            res.attrs["tca_status"] = STATUS_DEGRADED
            res.attrs["fallback_reason"] = "unexpected_tca_return_type"
            return res

        if target_cell_type:
            if target_cell_type in results:
                out_df = results[target_cell_type]
                out_df.attrs["tca_status"] = STATUS_NORMAL
                report_status(
                    "tca.run_tca_analysis",
                    STATUS_NORMAL,
                    f"Extracted TCA tensor for target_cell_type='{target_cell_type}' shape={out_df.shape}.",
                    logger_obj=logger,
                )
                return out_df
            else:
                msg = f"Target cell type '{target_cell_type}' not found in TCA results ({list(results.keys())})."
                report_status(
                    "tca.run_tca_analysis",
                    STATUS_FAILED,
                    msg,
                    fallback_used=False,
                    fallback_reason="missing_target_cell_type",
                    logger_obj=logger,
                )
                raise KeyError(msg)

        report_status(
            "tca.run_tca_analysis",
            STATUS_NORMAL,
            f"Completed TCA tensor deconvolution across {len(results)} cell types.",
            logger_obj=logger,
        )
        return results

    except Exception as e:
        if not allow_passthrough_fallback:
            report_status(
                "tca.run_tca_analysis",
                STATUS_FAILED,
                f"TCA analysis failed: {e}",
                fallback_used=False,
                fallback_reason="tca_execution_failed",
                logger_obj=logger,
            )
            raise RuntimeError(f"TCA analysis failed: {e}") from e
        report_status(
            "tca.run_tca_analysis",
            STATUS_DEGRADED,
            f"TCA analysis failed ({e}); returning original expression_df passthrough (explicit opt-in).",
            fallback_used=True,
            fallback_reason="tca_execution_failed",
            logger_obj=logger,
        )
        res = expression_df.copy()
        res.attrs["tca_status"] = STATUS_DEGRADED
        res.attrs["fallback_reason"] = "tca_execution_failed"
        return res
