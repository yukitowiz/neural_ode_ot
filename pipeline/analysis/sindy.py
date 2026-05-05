from __future__ import annotations

import numpy as np


def sindy_grid_search(x: np.ndarray, thresholds: tuple[float, ...] = (1e-2, 1e-3, 1e-4)):
    import pysindy as ps

    best = None
    best_score = -np.inf
    diagnostics = []

    for th in thresholds:
        model = ps.SINDy(optimizer=ps.STLSQ(threshold=th))
        model.fit(x)
        score = float(model.score(x)) if hasattr(model, "score") else float("nan")
        diagnostics.append({"threshold": th, "score": score})
        if np.isfinite(score) and score > best_score:
            best = model
            best_score = score
    return best, {"best_score": best_score, "trials": diagnostics}
