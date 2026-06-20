from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from restaurant_recsys.config import RecsysConfig
from restaurant_recsys.data import load_id_maps, popularity_scores, user_history
from restaurant_recsys.features import FeatureStore, build_cold_user_feature, load_feature_store
from restaurant_recsys.metrics import minmax_normalize
from restaurant_recsys.models.two_tower import TwoTower
from restaurant_recsys.train_two_tower import resolve_device


def load_encoded_interactions(output_dir: Path) -> pd.DataFrame:
    path = output_dir / "encoded_interactions.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Train at least one model first.")
    return pd.read_parquet(path)


class RecommenderScorer:
    def __init__(self, config: RecsysConfig):
        self.config = config
        self.output_dir = config.output_dir
        self.id_maps = load_id_maps(self.output_dir)
        self.encoded = load_encoded_interactions(self.output_dir)
        self.history = user_history(self.encoded)
        self.popularity = popularity_scores(self.encoded, self.id_maps.n_items)
        self.feature_store: FeatureStore | None = None

    def _feature_store(self) -> FeatureStore:
        if self.feature_store is None:
            self.feature_store = load_feature_store(self.output_dir)
        return self.feature_store

    def score_popularity(self) -> np.ndarray:
        return self.popularity.copy()

    def score_two_tower(self, user_id: str | None = None, cold_user_features: dict | None = None) -> np.ndarray:
        checkpoint_path = self.output_dir / "two_tower" / "model.pt"
        item_emb_path = self.output_dir / "two_tower" / "item_embeddings.joblib"
        if not checkpoint_path.exists() or not item_emb_path.exists():
            raise FileNotFoundError("Two-tower artifacts missing. Run train_two_tower first.")

        store = self._feature_store()
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        device = resolve_device(self.config.training.device)
        model = TwoTower(
            n_users=ckpt["n_users"],
            n_items=ckpt["n_items"],
            user_feat_dim=ckpt["user_feat_dim"],
            item_feat_dim=ckpt["item_feat_dim"],
            embedding_dim=ckpt["embedding_dim"],
            hidden_dim=ckpt["hidden_dim"],
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        if cold_user_features is not None:
            user_idx = 0
            user_feat = build_cold_user_feature(cold_user_features, store)
        else:
            user_idx = self.id_maps.user_idx(str(user_id))
            user_feat = store.user_matrix[user_idx]

        with torch.no_grad():
            user_vec = model.encode_user(
                torch.tensor([user_idx], dtype=torch.long, device=device),
                torch.tensor(user_feat[None, :], dtype=torch.float32, device=device),
            ).cpu().numpy()[0]

        item_embeddings = joblib.load(item_emb_path)
        return item_embeddings @ user_vec

    def score_i2i(self, user_id: str) -> np.ndarray:
        model_path = self.output_dir / "i2i" / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError("I2I artifacts missing. Run train_i2i first.")
        model = joblib.load(model_path)
        item_embeddings = model["item_embeddings"]
        user_idx = self.id_maps.user_idx(str(user_id))
        seen = list(self.history.get(user_idx, set()))
        scores = np.zeros(self.id_maps.n_items, dtype=np.float32)
        if not seen:
            return scores

        centroid = item_embeddings[seen].mean(axis=0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-8)
        scores = item_embeddings @ centroid
        return scores.astype(np.float32)

    def score_gnn(self, user_id: str) -> np.ndarray:
        emb_path = self.output_dir / "gnn" / "embeddings.joblib"
        if not emb_path.exists():
            raise FileNotFoundError("GNN artifacts missing. Run train_gnn first.")
        emb = joblib.load(emb_path)
        user_idx = self.id_maps.user_idx(str(user_id))
        if user_idx == 0:
            return np.zeros(self.id_maps.n_items, dtype=np.float32)
        user_vec = emb["user_embeddings"][user_idx]
        item_vecs = emb["item_embeddings"]
        return (item_vecs @ user_vec).astype(np.float32)

    def user_preference_centroid(self, user_ids: list[str], prefer: str = "i2i") -> np.ndarray | None:
        model_path = self.output_dir / "i2i" / "model.joblib"
        if model_path.exists():
            item_embeddings = joblib.load(model_path)["item_embeddings"]
        else:
            store = self._feature_store()
            item_embeddings = store.item_matrix
        seen_items: list[int] = []
        for user_id in user_ids:
            user_idx = self.id_maps.user_idx(str(user_id))
            seen_items.extend(list(self.history.get(user_idx, set())))
        if not seen_items:
            return None
        return item_embeddings[seen_items].mean(axis=0)

    def item_embeddings_for_novelty(self) -> np.ndarray:
        model_path = self.output_dir / "i2i" / "model.joblib"
        if model_path.exists():
            return joblib.load(model_path)["item_embeddings"]
        return self._feature_store().item_matrix

    def source_scores(self, user_id: str, methods: list[str], cold_user_features: dict | None = None) -> dict[str, np.ndarray]:
        scores = {}
        for method in methods:
            if method == "two_tower":
                scores[method] = self.score_two_tower(user_id=user_id, cold_user_features=cold_user_features)
            elif method == "i2i":
                scores[method] = self.score_i2i(user_id)
            elif method == "gnn":
                scores[method] = self.score_gnn(user_id)
            elif method == "popularity":
                scores[method] = self.score_popularity()
            else:
                raise ValueError(f"Unknown method: {method}")
        return {name: minmax_normalize(value) for name, value in scores.items()}
