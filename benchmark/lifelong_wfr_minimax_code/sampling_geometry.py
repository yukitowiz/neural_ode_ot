"""Sampling-design quantities used by the lower-bound and gap analyses."""
from __future__ import annotations
import numpy as np


def sampling_geometry(t, domain=(0.0, 1.0), local_bins=20):
    t = np.sort(np.unique(np.asarray(t, dtype=float)))
    a, b = domain
    if len(t) == 0:
        raise ValueError("At least one sampling time is required")
    internal = np.diff(t) if len(t) > 1 else np.array([b - a])
    boundary = np.array([max(t[0] - a, 0.0), max(b - t[-1], 0.0)])
    max_gap = float(max(internal.max(initial=0.0), boundary.max(initial=0.0)))
    # Fill distance on a one-dimensional interval is the largest boundary gap
    # or half the largest internal gap.
    fill_distance = float(max(boundary.max(initial=0.0), 0.5 * internal.max(initial=0.0)))
    separation = float(0.5 * internal.min()) if len(t) > 1 else float('nan')
    mesh_ratio = float(fill_distance / separation) if separation > 0 else float('inf')
    counts, edges = np.histogram(t, bins=local_bins, range=(a, b))
    width = edges[1] - edges[0]
    local_density = counts / max(len(t) * width, 1e-12)
    return {
        'n_unique_times': int(len(t)),
        'max_gap': max_gap,
        'fill_distance': fill_distance,
        'separation_distance': separation,
        'mesh_ratio': mesh_ratio,
        'minimum_local_density': float(local_density.min()),
        'median_local_density': float(np.median(local_density)),
    }


def distance_to_design(grid_t, observed_t):
    grid_t = np.asarray(grid_t, dtype=float)
    observed_t = np.asarray(observed_t, dtype=float)
    return np.min(np.abs(grid_t[:, None] - observed_t[None, :]), axis=1)


def largest_gap_mask(grid_t, observed_t):
    """Mask dense-grid points in the largest empty interval."""
    grid_t = np.asarray(grid_t, dtype=float)
    t = np.sort(np.unique(np.asarray(observed_t, dtype=float)))
    if len(t) < 2:
        return np.ones(len(grid_t), dtype=bool)
    gaps = np.diff(t)
    j = int(np.argmax(gaps))
    return (grid_t > t[j]) & (grid_t < t[j + 1])
