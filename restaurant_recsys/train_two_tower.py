from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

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
from restaurant_recsys.models.two_tower import TwoTower, weighted_in_batch_loss


class InteractionDataset(Dataset):
    def __init__(self, encoded_interactions, user_features: np.ndarray, item_features: np.ndarray):
        self.user_idx = encoded_interactions["user_idx"].to_numpy(np.int64)
        self.item_idx = encoded_interactions["item_idx"].to_numpy(np.int64)
        self.weights = encoded_interactions["feedback_weight"].to_numpy(np.float32)
        self.user_features = user_features
        self.item_features = item_features

    def __len__(self) -> int:
        return len(self.user_idx)

    def __getitem__(self, idx: int):
        user_idx = self.user_idx[idx]
        item_idx = self.item_idx[idx]
        return (
            user_idx,
            self.user_features[user_idx],
            item_idx,
            self.item_features[item_idx],
            self.weights[idx],
        )


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(config_path: str) -> None:
    config = load_config(config_path)
    ensure_output_dirs(config)
    set_seed(config.training.seed)

    interactions, users, items = load_frames(config)
    interactions = add_feedback_weight(interactions, config)
    id_maps = build_id_maps(interactions, users, items, config)
    encoded = encode_interactions(interactions, id_maps, config)
    store = fit_feature_store(users, items, id_maps, config)

    save_id_maps(id_maps, config.output_dir)
    save_feature_store(store, config.output_dir)
    encoded.to_parquet(config.output_dir / "encoded_interactions.parquet", index=False)

    dataset = InteractionDataset(encoded, store.user_matrix, store.item_matrix)
    loader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        drop_last=True,
    )

    device = resolve_device(config.training.device)
    model = TwoTower(
        n_users=id_maps.n_users,
        n_items=id_maps.n_items,
        user_feat_dim=store.user_matrix.shape[1],
        item_feat_dim=store.item_matrix.shape[1],
        embedding_dim=config.training.embedding_dim,
        hidden_dim=config.training.hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate)

    for epoch in range(config.training.epochs):
        model.train()
        losses = []
        progress = tqdm(loader, desc=f"two-tower epoch {epoch + 1}/{config.training.epochs}")
        for user_idx, user_feat, item_idx, item_feat, weights in progress:
            user_idx = user_idx.to(device)
            user_feat = user_feat.float().to(device)
            item_idx = item_idx.to(device)
            item_feat = item_feat.float().to(device)
            weights = weights.float().to(device)

            user_vecs = model.encode_user(user_idx, user_feat)
            item_vecs = model.encode_item(item_idx, item_feat)
            loss = weighted_in_batch_loss(user_vecs, item_vecs, weights)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            progress.set_postfix(loss=np.mean(losses[-50:]))

        print(json.dumps({"epoch": epoch + 1, "loss": float(np.mean(losses))}))

    model_path = config.output_dir / "two_tower" / "model.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "n_users": id_maps.n_users,
            "n_items": id_maps.n_items,
            "user_feat_dim": store.user_matrix.shape[1],
            "item_feat_dim": store.item_matrix.shape[1],
            "embedding_dim": config.training.embedding_dim,
            "hidden_dim": config.training.hidden_dim,
        },
        model_path,
    )

    model.eval()
    with torch.no_grad():
        item_idx = torch.arange(id_maps.n_items, device=device)
        item_feat = torch.tensor(store.item_matrix, device=device)
        item_embeddings = []
        for start in range(0, id_maps.n_items, 8192):
            end = min(start + 8192, id_maps.n_items)
            item_embeddings.append(model.encode_item(item_idx[start:end], item_feat[start:end]).cpu().numpy())
        item_embeddings = np.vstack(item_embeddings).astype(np.float32)
    joblib.dump(item_embeddings, config.output_dir / "two_tower" / "item_embeddings.joblib")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
