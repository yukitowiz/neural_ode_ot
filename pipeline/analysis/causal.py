from __future__ import annotations

import numpy as np

try:
    from statsmodels.tsa.stattools import grangercausalitytests
except ImportError as exc:  # NO-SILENT-FALLBACK-EXEMPT: optional dependency deferred ImportError raised in granger_causality_matrix
    grangercausalitytests = None
    _GRANGER_IMPORT_ERROR = exc


def granger_causality_matrix(x: np.ndarray, maxlag: int = 2) -> np.ndarray:
    if grangercausalitytests is None:
        raise ImportError(
            "statsmodels is required for granger_causality_matrix"
        ) from _GRANGER_IMPORT_ERROR

    n_genes = x.shape[1]
    result = np.ones((n_genes, n_genes), dtype=float)
    for i in range(n_genes):
        for j in range(n_genes):
            if i == j:
                result[i, j] = 0.0
                continue
            test = grangercausalitytests(x[:, [i, j]], maxlag=maxlag, verbose=False)
            pvals = [test[l][0]["ssr_chi2test"][1] for l in range(1, maxlag + 1)]
            result[i, j] = min(pvals)
    return result
