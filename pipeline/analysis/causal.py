from __future__ import annotations

import numpy as np


def granger_causality_matrix(x: np.ndarray, maxlag: int = 2) -> np.ndarray:
    from statsmodels.tsa.stattools import grangercausalitytests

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
