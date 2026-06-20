from __future__ import annotations

import argparse

import joblib
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from restaurant_recsys.config import load_config
from restaurant_recsys.data import (
    add_feedback_weight,
    build_id_maps,
    encode_interactions,
    ensure_output_dirs,
    load_frames,
    save_id_maps,
)
from restaurant_recsys.features import fit_feature_store, save_feature_store


def train(config_path: str) -> None:
    config = load_config(config_path)
    ensure_output_dirs(config)

    interactions, users, items = load_frames(config)
    interactions = add_feedback_weight(interactions, config)
    id_maps = build_id_maps(interactions, users, items, config)
    encoded = encode_interactions(interactions, id_maps, config)
    store = fit_feature_store(users, items, id_maps, config)

    save_id_maps(id_maps, config.output_dir)
    save_feature_store(store, config.output_dir)
    encoded.to_parquet(config.output_dir / "encoded_interactions.parquet", index=False)

    rows = encoded["item_idx"].to_numpy()
    cols = encoded["user_idx"].to_numpy()
    vals = encoded["feedback_weight"].to_numpy(np.float32)
    item_user = sparse.csr_matrix((vals, (rows, cols)), shape=(id_maps.n_items, id_maps.n_users))

    max_components = min(item_user.shape) - 1
    if max_components >= 1:
        n_components = min(config.i2i.svd_dim, max_components)
        svd = TruncatedSVD(n_components=n_components, random_state=config.training.seed)
        collaborative = svd.fit_transform(item_user)
    else:
        svd = None
        collaborative = np.zeros((id_maps.n_items, 1), dtype=np.float32)

    content = store.item_matrix
    content = normalize(content, norm="l2", axis=1)
    collaborative = normalize(collaborative, norm="l2", axis=1)

    item_embeddings = np.hstack(
        [
            config.i2i.content_weight * content,
            config.i2i.collaborative_weight * collaborative,
        ]
    ).astype(np.float32)
    item_embeddings = normalize(item_embeddings, norm="l2", axis=1).astype(np.float32)

    index = NearestNeighbors(
        n_neighbors=min(config.i2i.n_neighbors, max(2, id_maps.n_items - 1)),
        metric="cosine",
        algorithm="brute",
    )
    index.fit(item_embeddings)

    joblib.dump(
        {
            "svd": svd,
            "index": index,
            "item_embeddings": item_embeddings,
        },
        config.output_dir / "i2i" / "model.joblib",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
