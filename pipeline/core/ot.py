from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.signal import savgol_filter
import ot


def build_ot_trajectory(z: torch.Tensor, t: torch.Tensor, num_bins: int = 5, reg: float = 0.1):
    z_np = z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else np.asarray(z)
    t_np = t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
    age_bins = np.digitize(t_np, bins=np.histogram_bin_edges(t_np, bins=num_bins))
    unique_bins = np.unique(age_bins)
    z_binned = [z_np[age_bins == b] for b in unique_bins]
    t_binned = [t_np[age_bins == b].mean() for b in unique_bins]
    ot_trajs = [z_binned[0]]
    current = z_binned[0]
    for i in range(len(unique_bins) - 1):
        z1, z2 = current, z_binned[i + 1]
        if len(z1) == 0 or len(z2) == 0:
            ot_trajs.append(current)
            continue
        a, b = np.ones(len(z1)) / len(z1), np.ones(len(z2)) / len(z2)
        m = cdist(z1, z2, metric="sqeuclidean")
        if m.max() > 0:
            m = m / m.max()
        p = ot.sinkhorn(a, b, m, reg)
        current = (p / (a[:, None] + 1e-10)) @ z2
        ot_trajs.append(current)
    return torch.tensor(np.asarray(ot_trajs, dtype=np.float32)), torch.tensor(np.asarray(t_binned, dtype=np.float32))


def build_ot_trajectory_highres(
    z: torch.Tensor,
    t: torch.Tensor,
    num_bins: int = 30,
    reg_start: float = 0.1,
    reg_end: float = 0.01,
    normalize_cells: bool = True,
    smooth: bool = True,
):
    z_traj, t_binned = build_ot_trajectory(z, t, num_bins=num_bins, reg=reg_start)
    ot_np = z_traj.numpy()
    if ot_np.ndim != 3:
        raise ValueError(f"Expected OT trajectory with 3 dimensions [T, cells, zdim], got shape={ot_np.shape}")
    if normalize_cells:
        max_cells = 512
        keep_cells = min(max_cells, ot_np.shape[1])
        ot_np = ot_np[:, :keep_cells, :]
    if smooth and ot_np.shape[0] > 5:
        window_length = min(5, ot_np.shape[0] if ot_np.shape[0] % 2 == 1 else ot_np.shape[0] - 1)
        if window_length >= 3:
            for i in range(ot_np.shape[1]):
                for j in range(ot_np.shape[2]):
                    ot_np[:, i, j] = savgol_filter(ot_np[:, i, j], window_length, 2)
    return torch.tensor(ot_np, dtype=torch.float32), t_binned
