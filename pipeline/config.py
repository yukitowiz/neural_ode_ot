from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json


@dataclass
class DataConfig:
    gtex_all_h5ad: str = "./data/gtex.h5ad"
    gtex_brain_h5ad: str = "./data/gtex_brain.h5ad"
    test_age_min: float = 30.0
    test_age_max: float = 40.0
    seed: int = 42


@dataclass
class AutoencoderConfig:
    hidden_dim: int = 64
    epochs: int = 50
    lr: float = 1e-3
    use_covariance_loss: bool = True
    cov_loss_weight: float = 0.05
    use_distribution_matching: bool = True
    mmd_weight: float = 0.05
    swd_weight: float = 0.05


@dataclass
class NodeConfig:
    dropout_p: float = 0.1
    epochs: int = 150
    lr: float = 1e-3
    use_diversity_loss: bool = True
    diversity_weight: float = 0.1
    method: str = "rk4"


@dataclass
class OTConfig:
    num_bins: int = 30
    reg_start: float = 0.1
    reg_end: float = 0.01
    normalize_cells: bool = True
    smooth: bool = True


@dataclass
class SINDyConfig:
    degree: int = 2
    include_interaction: bool = False
    thresholds_grid: tuple[float, ...] = (1e-2, 1e-3, 1e-4)


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    ae: AutoencoderConfig = field(default_factory=AutoencoderConfig)
    node: NodeConfig = field(default_factory=NodeConfig)
    ot: OTConfig = field(default_factory=OTConfig)
    sindy: SINDyConfig = field(default_factory=SINDyConfig)
    output_dir: str = "./results_merged"
    device: str = "cpu"
    verbose: bool = True

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        payload = _read_structured(path)
        return _merge_config(cls(), payload)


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
