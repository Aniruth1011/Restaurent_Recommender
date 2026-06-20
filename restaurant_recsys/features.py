from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from restaurant_recsys.config import RecsysConfig
from restaurant_recsys.data import IdMaps


class FeatureStore:
    def __init__(
        self,
        user_transformer: ColumnTransformer,
        item_transformer: ColumnTransformer,
        user_matrix: np.ndarray,
        item_matrix: np.ndarray,
        item_ids_by_idx: list[str],
    ):
        self.user_transformer = user_transformer
        self.item_transformer = item_transformer
        self.user_matrix = user_matrix.astype(np.float32)
        self.item_matrix = item_matrix.astype(np.float32)
        self.item_ids_by_idx = item_ids_by_idx


def _make_transformer(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
                    ]
                ),
                categorical_cols,
            )
        )

    if not transformers:
        return ColumnTransformer([("empty", "drop", [])], remainder="drop")
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3)


def _to_dense(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.astype(np.float32).toarray()
    matrix = np.asarray(matrix)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    return matrix.astype(np.float32)


def _existing_columns(frame: pd.DataFrame, cols: list[str]) -> list[str]:
    return [col for col in cols if col in frame.columns]


def fit_feature_store(
    users: pd.DataFrame,
    items: pd.DataFrame,
    id_maps: IdMaps,
    config: RecsysConfig,
) -> FeatureStore:
    schema = config.schema
    user_num = _existing_columns(users, schema.user_numeric_cols)
    user_cat = _existing_columns(users, schema.user_categorical_cols)
    item_num = _existing_columns(items, schema.item_numeric_cols)
    item_cat = _existing_columns(items, schema.item_categorical_cols)

    user_transformer = _make_transformer(user_num, user_cat)
    item_transformer = _make_transformer(item_num, item_cat)

    users = users.copy()
    items = items.copy()
    users[schema.user_id_col] = users[schema.user_id_col].astype(str)
    items[schema.item_id_col] = items[schema.item_id_col].astype(str)

    user_transformer.fit(users)
    item_transformer.fit(items)

    raw_user_features = _to_dense(user_transformer.transform(users))
    raw_item_features = _to_dense(item_transformer.transform(items))

    user_dim = raw_user_features.shape[1] if raw_user_features.ndim == 2 else 0
    item_dim = raw_item_features.shape[1] if raw_item_features.ndim == 2 else 0
    user_matrix = np.zeros((id_maps.n_users, max(user_dim, 1)), dtype=np.float32)
    item_matrix = np.zeros((id_maps.n_items, max(item_dim, 1)), dtype=np.float32)

    for row_idx, user_id in enumerate(users[schema.user_id_col]):
        idx = id_maps.user_to_idx.get(str(user_id), 0)
        if idx:
            user_matrix[idx] = raw_user_features[row_idx] if user_dim else 0.0

    for row_idx, item_id in enumerate(items[schema.item_id_col]):
        idx = id_maps.item_to_idx.get(str(item_id), 0)
        if idx:
            item_matrix[idx] = raw_item_features[row_idx] if item_dim else 0.0

    item_ids_by_idx = [id_maps.idx_to_item.get(i, "__UNKNOWN_ITEM__") for i in range(id_maps.n_items)]
    return FeatureStore(user_transformer, item_transformer, user_matrix, item_matrix, item_ids_by_idx)


def save_feature_store(store: FeatureStore, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    joblib.dump(store, output_dir / "feature_store.joblib")


def load_feature_store(output_dir: str | Path) -> FeatureStore:
    return joblib.load(Path(output_dir) / "feature_store.joblib")


def build_cold_user_feature(row: dict, store: FeatureStore) -> np.ndarray:
    frame = pd.DataFrame([row])
    features = _to_dense(store.user_transformer.transform(frame))
    if features.shape[1] == store.user_matrix.shape[1]:
        return features[0].astype(np.float32)
    out = np.zeros(store.user_matrix.shape[1], dtype=np.float32)
    width = min(len(out), features.shape[1])
    out[:width] = features[0, :width]
    return out
