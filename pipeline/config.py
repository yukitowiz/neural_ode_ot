from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json


@dataclass
class GeneFilteringConfig:
    filter_low_variance: bool = False
    variance_percentile: float = 30.0


@dataclass
class DataConfig:
    gtex_all_h5ad: str = "./data/gtex.h5ad"
    gtex_brain_h5ad: str = "./data/gtex_brain.h5ad"
    test_age_min: float = 30.0
    test_age_max: float = 40.0
    seed: int = 42
    filtering: GeneFilteringConfig = field(default_factory=GeneFilteringConfig)


@dataclass
class AutoencoderConfig:
    model_type: str = "robust"  # robust, transformer, time_aware, vae
    hidden_dim: int = 64
    epochs: int = 30  # Fine-tuning epochs (matches modules default)
    lr: float = 1e-3
    use_covariance_loss: bool = True
    cov_loss_weight: float = 0.05
    use_distribution_matching: bool = True
    mmd_weight: float = 0.05
    swd_weight: float = 0.05
    ae_pretrain_epochs: int = 30  # Legacy modules support
    ae_finetune_epochs: int = 30  # Legacy modules support


@dataclass
class NodeConfig:
    model_type: str = "node"  # node, sde
    dropout_p: float = 0.1
    epochs: int = 150
    lr: float = 1e-3
    use_diversity_loss: bool = True
    diversity_weight: float = 0.1
    use_covariance_loss: bool = False
    cov_loss_weight: float = 0.1
    use_mmd_loss: bool = False
    mmd_loss_weight: float = 0.1
    use_swd_loss: bool = False
    swd_loss_weight: float = 0.1
    swd_projections: int = 16
    trapping_enabled: bool = False
    trapping_weight: float = 0.1
    trapping_margin: float = 0.0
    sde_diffusion_weight: float = 0.1
    method: str = "rk4"


@dataclass
class OTConfig:
    num_bins: int = 30
    reg_start: float = 0.1
    reg_end: float = 0.01
    sinkhorn_eps: float = 0.1
    unbalanced: bool = False
    reg_m: float = 1.0
    normalize_cells: bool = True
    smooth: bool = True


@dataclass
class SINDyConfig:
    degree: int = 2
    include_interaction: bool = False
    threshold: float = 0.01  # Legacy modules support
    alpha: float = 0.05      # Legacy modules support
    thresholds_grid: tuple[float, ...] = (1e-2, 1e-3, 1e-4)
    differentiation: str = "FiniteDifference"  # FiniteDifference, SmoothedFiniteDifference, Spline
    feature_standardize: bool = True


@dataclass
class ClusteringConfig:
    n_clusters: int = 8
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    umap_metric: str = "euclidean"
    random_state: int = 42
    ablation_min_clusters: int = 4
    ablation_max_clusters: int = 8


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    ae: AutoencoderConfig = field(default_factory=AutoencoderConfig)
    node: NodeConfig = field(default_factory=NodeConfig)
    ot: OTConfig = field(default_factory=OTConfig)
    sindy: SINDyConfig = field(default_factory=SINDyConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    output_dir: str = "./results_merged"
    device: str = "cpu"
    verbose: bool = True
    seed: int = 42
    mc_samples: int = 30

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        payload = _read_structured(path)
        cfg = cls()
        
        # Handle legacy "training" key from modules
        if "training" in payload:
            t = payload["training"]
            if "ae_pretrain_epochs" in t: cfg.ae.ae_pretrain_epochs = t["ae_pretrain_epochs"]
            if "ae_finetune_epochs" in t: cfg.ae.ae_finetune_epochs = t["ae_finetune_epochs"]
            if "ot_num_bins" in t: cfg.ot.num_bins = t["ot_num_bins"]
            if "node_train_epochs" in t: cfg.node.epochs = t["node_train_epochs"]
            if "mc_samples" in t: cfg.mc_samples = t["mc_samples"]

        return _merge_config(cfg, payload)


def _read_structured(path: str) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return data or {}
    except Exception:
        return json.loads(text)


def _merge_config(cfg: Config, payload: dict[str, Any]) -> Config:
    for key, value in payload.items():
        current = getattr(cfg, key, None)
        if hasattr(current, "__dict__") and isinstance(value, dict):
            for k, v in value.items():
                setattr(current, k, v)
        else:
            setattr(cfg, key, value)
    return cfg
