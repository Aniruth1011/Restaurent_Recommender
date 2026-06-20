from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from restaurant_recsys.config import RecsysConfig


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".json", ".jsonl"}:
        return pd.read_json(path, lines=suffix == ".jsonl")
    raise ValueError(f"Unsupported table type: {path}")


def ensure_output_dirs(config: RecsysConfig) -> None:
    for subdir in ["", "two_tower", "i2i", "gnn", "hybrid"]:
        (config.output_dir / subdir).mkdir(parents=True, exist_ok=True)


def load_frames(config: RecsysConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    interactions = read_table(config.data.interactions_path)
    users = read_table(config.data.users_path)
    items = read_table(config.data.items_path)
    return interactions, users, items


def add_feedback_weight(interactions: pd.DataFrame, config: RecsysConfig) -> pd.DataFrame:
    schema = config.schema
    feedback = config.feedback
    out = interactions.copy()

    if schema.weight_col and schema.weight_col in out.columns:
        out["feedback_weight"] = out[schema.weight_col].astype(float)
    else:
        out["feedback_weight"] = feedback.default_weight

    if schema.event_col and schema.event_col in out.columns and feedback.event_weights:
        event_weights = out[schema.event_col].astype(str).map(feedback.event_weights)
        out["feedback_weight"] = event_weights.fillna(out["feedback_weight"]).astype(float)

    if schema.rating_col and schema.rating_col in out.columns:
        rating = pd.to_numeric(out[schema.rating_col], errors="coerce")
        rating_boost = rating.fillna(0).clip(lower=0) * feedback.rating_weight_scale
        out["feedback_weight"] = out["feedback_weight"].astype(float) + rating_boost

    out["feedback_weight"] = out["feedback_weight"].clip(lower=feedback.min_positive_weight)
    return out


@dataclass
class IdMaps:
    user_to_idx: dict[str, int]
    item_to_idx: dict[str, int]
    idx_to_user: dict[int, str]
    idx_to_item: dict[int, str]

    def user_idx(self, user_id: str) -> int:
        return self.user_to_idx.get(str(user_id), 0)

    def item_idx(self, item_id: str) -> int:
        return self.item_to_idx.get(str(item_id), 0)

    @property
    def n_users(self) -> int:
        return max(self.idx_to_user.keys(), default=0) + 1

    @property
    def n_items(self) -> int:
        return max(self.idx_to_item.keys(), default=0) + 1


def build_id_maps(
    interactions: pd.DataFrame,
    users: pd.DataFrame,
    items: pd.DataFrame,
    config: RecsysConfig,
) -> IdMaps:
    user_col = config.schema.user_id_col
    item_col = config.schema.item_id_col

    user_ids = pd.concat(
        [
            interactions[user_col].astype(str),
            users[user_col].astype(str),
        ],
        ignore_index=True,
    ).dropna().unique()
    item_ids = pd.concat(
        [
            interactions[item_col].astype(str),
            items[item_col].astype(str),
        ],
        ignore_index=True,
    ).dropna().unique()

    user_to_idx = {user_id: i + 1 for i, user_id in enumerate(sorted(user_ids))}
    item_to_idx = {item_id: i + 1 for i, item_id in enumerate(sorted(item_ids))}
    idx_to_user = {idx: user_id for user_id, idx in user_to_idx.items()}
    idx_to_item = {idx: item_id for item_id, idx in item_to_idx.items()}
    idx_to_user[0] = "__UNKNOWN_USER__"
    idx_to_item[0] = "__UNKNOWN_ITEM__"
    return IdMaps(user_to_idx, item_to_idx, idx_to_user, idx_to_item)


def encode_interactions(interactions: pd.DataFrame, id_maps: IdMaps, config: RecsysConfig) -> pd.DataFrame:
    out = interactions.copy()
    user_col = config.schema.user_id_col
    item_col = config.schema.item_id_col
    out["user_idx"] = out[user_col].astype(str).map(id_maps.user_to_idx).fillna(0).astype(np.int64)
    out["item_idx"] = out[item_col].astype(str).map(id_maps.item_to_idx).fillna(0).astype(np.int64)
    return out[(out["user_idx"] > 0) & (out["item_idx"] > 0)].reset_index(drop=True)


def save_id_maps(id_maps: IdMaps, output_dir: Path) -> None:
    joblib.dump(id_maps, output_dir / "id_maps.joblib")


def load_id_maps(output_dir: str | Path) -> IdMaps:
    return joblib.load(Path(output_dir) / "id_maps.joblib")


def user_history(encoded_interactions: pd.DataFrame) -> dict[int, set[int]]:
    history: dict[int, set[int]] = {}
    for user_idx, group in encoded_interactions.groupby("user_idx"):
        history[int(user_idx)] = set(group["item_idx"].astype(int).tolist())
    return history


def popularity_scores(encoded_interactions: pd.DataFrame, n_items: int) -> np.ndarray:
    scores = np.zeros(n_items, dtype=np.float32)
    grouped = encoded_interactions.groupby("item_idx")["feedback_weight"].sum()
    for item_idx, score in grouped.items():
        if int(item_idx) < n_items:
            scores[int(item_idx)] = float(score)
    if scores.max() > 0:
        scores = np.log1p(scores)
        scores = scores / max(scores.max(), 1e-8)
    return scores
