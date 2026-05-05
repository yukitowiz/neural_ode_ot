from __future__ import annotations

from pathlib import Path
import pickle


def save_pickle(obj, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str):
    with Path(path).open("rb") as f:
        return pickle.load(f)
