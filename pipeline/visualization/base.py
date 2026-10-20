from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt


def save_plot(fig: plt.Figure, path: str, dpi: int = 300, close: bool = True) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(target, dpi=dpi, bbox_inches="tight")
    finally:
        if close:
            plt.close(fig)

