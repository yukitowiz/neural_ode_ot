from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import torch

from pipeline.config import DataConfig


def load_data(cfg: DataConfig):
    import anndata as ad

    all_path = Path(cfg.gtex_all_h5ad)
    brain_path = Path(cfg.gtex_brain_h5ad)
    if not all_path.exists() or not brain_path.exists():
        raise FileNotFoundError(f"Required H5AD files not found: {all_path}, {brain_path}")

    adata_all = ad.read_h5ad(str(all_path))
    adata_brain = ad.read_h5ad(str(brain_path))
    adata_brain = adata_brain[adata_brain.obs.sort_values("age_numerical").index].copy()

    test_mask = (adata_brain.obs["age_numerical"] >= cfg.test_age_min) & (adata_brain.obs["age_numerical"] <= cfg.test_age_max)
    adata_train = adata_brain[~test_mask].copy()
    adata_test = adata_brain[test_mask].copy()

    t_train = torch.tensor(adata_train.obs["age_numerical"].values, dtype=torch.float32)
    t_test = torch.tensor(adata_test.obs["age_numerical"].values, dtype=torch.float32)
    x_train = _to_tensor(adata_train.X)
    x_test = _to_tensor(adata_test.X)
    return adata_train, adata_test, x_train, t_train, x_test, t_test


def _to_tensor(x):
    import scipy.sparse

    if scipy.sparse.issparse(x):
        x = x.toarray()
    return torch.tensor(x, dtype=torch.float32)
