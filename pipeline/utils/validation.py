from __future__ import annotations


def require_shape(x, ndim: int, name: str = "array") -> None:
    actual = getattr(x, "ndim", None)
    if actual != ndim:
        raise ValueError(f"{name} must have ndim={ndim}, got {actual}")
