from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import json

try:
    import yaml
except ImportError:  # pragma: no cover - exercised only when PyYAML is not installed.
    yaml = None


@dataclass
class DataConfig:
    interactions_path: str
    users_path: str
    items_path: str
    output_dir: str = "artifacts"


@dataclass
class SchemaConfig:
    user_id_col: str = "user_id"
    item_id_col: str = "restaurant_id"
    timestamp_col: str | None = "timestamp"
    rating_col: str | None = "rating"
    event_col: str | None = "event_type"
    weight_col: str | None = None
    user_numeric_cols: list[str] = field(default_factory=list)
    user_categorical_cols: list[str] = field(default_factory=list)
    item_numeric_cols: list[str] = field(default_factory=list)
    item_categorical_cols: list[str] = field(default_factory=list)


@dataclass
class FeedbackConfig:
    default_weight: float = 1.0
    event_weights: dict[str, float] = field(default_factory=dict)
    rating_weight_scale: float = 0.75
    min_positive_weight: float = 0.1


@dataclass
class TrainingConfig:
    seed: int = 42
    batch_size: int = 512
    epochs: int = 8
    learning_rate: float = 1e-3
    embedding_dim: int = 128
    hidden_dim: int = 256
    num_workers: int = 0
    device: str = "auto"


@dataclass
class I2IConfig:
    svd_dim: int = 96
    content_weight: float = 0.45
    collaborative_weight: float = 0.55
    n_neighbors: int = 200


@dataclass
class GNNConfig:
    layers: int = 3
    epochs: int = 20
    batch_size: int = 2048
    learning_rate: float = 1e-3
    embedding_dim: int = 128
    weight_decay: float = 1e-5


@dataclass
class HybridConfig:
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "two_tower": 0.45,
            "i2i": 0.25,
            "gnn": 0.20,
            "popularity": 0.10,
        }
    )
    group: dict[str, float] = field(
        default_factory=lambda: {
            "mean_weight": 0.55,
            "least_misery_weight": 0.35,
            "disagreement_penalty": 0.10,
        }
    )
    experiment: dict[str, float] = field(
        default_factory=lambda: {
            "novelty_weight": 0.55,
            "quality_weight": 0.30,
            "affinity_weight": 0.15,
        }
    )


@dataclass
class RecsysConfig:
    data: DataConfig
    schema: SchemaConfig
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    i2i: I2IConfig = field(default_factory=I2IConfig)
    gnn: GNNConfig = field(default_factory=GNNConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)

    @property
    def output_dir(self) -> Path:
        return Path(self.data.output_dir)


def _dataclass_from_dict(cls: type, values: dict[str, Any] | None):
    if values is None:
        return cls()
    allowed = {field_name for field_name in cls.__dataclass_fields__}
    return cls(**{k: v for k, v in values.items() if k in allowed})


def load_config(path: str | Path) -> RecsysConfig:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        if path.suffix.lower() == ".json":
            raw = json.load(f)
        else:
            if yaml is None:
                raise RuntimeError(
                    "PyYAML is required for YAML configs. Install requirements.txt or use a JSON config."
                )
            raw = yaml.safe_load(f)

    return RecsysConfig(
        data=_dataclass_from_dict(DataConfig, raw.get("data")),
        schema=_dataclass_from_dict(SchemaConfig, raw.get("schema")),
        feedback=_dataclass_from_dict(FeedbackConfig, raw.get("feedback")),
        training=_dataclass_from_dict(TrainingConfig, raw.get("training")),
        i2i=_dataclass_from_dict(I2IConfig, raw.get("i2i")),
        gnn=_dataclass_from_dict(GNNConfig, raw.get("gnn")),
        hybrid=_dataclass_from_dict(HybridConfig, raw.get("hybrid")),
    )
