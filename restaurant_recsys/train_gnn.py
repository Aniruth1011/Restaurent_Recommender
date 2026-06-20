from __future__ import annotations

import argparse
import random

import joblib
import numpy as np
import torch
from tqdm import tqdm

from restaurant_recsys.config import load_config
from restaurant_recsys.data import (
    add_feedback_weight,
    build_id_maps,
    encode_interactions,
    ensure_output_dirs,
    load_frames,
    save_id_maps,
    user_history,
)
from restaurant_recsys.models.gnn import LightGCN
from restaurant_recsys.train_two_tower import resolve_device, set_seed


def build_norm_adj(encoded, n_users: int, n_items: int, device: torch.device) -> torch.Tensor:
    user = encoded["user_idx"].to_numpy(np.int64)
    item = encoded["item_idx"].to_numpy(np.int64) + n_users
    src = np.concatenate([user, item])
    dst = np.concatenate([item, user])
    values = np.ones(len(src), dtype=np.float32)

    degree = np.zeros(n_users + n_items, dtype=np.float32)
    np.add.at(degree, src, values)
    norm_values = values / np.sqrt(np.maximum(degree[src], 1e-8) * np.maximum(degree[dst], 1e-8))

    indices = torch.tensor(np.vstack([src, dst]), dtype=torch.long, device=device)
    vals = torch.tensor(norm_values, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, vals, size=(n_users + n_items, n_users + n_items)).coalesce()


def sample_batch(encoded_pairs: np.ndarray, history: dict[int, set[int]], n_items: int, batch_size: int):
    rows = np.random.randint(0, len(encoded_pairs), size=batch_size)
    users = encoded_pairs[rows, 0]
    pos_items = encoded_pairs[rows, 1]
    neg_items = np.random.randint(1, n_items, size=batch_size)
    for i, user_idx in enumerate(users):
        seen = history.get(int(user_idx), set())
        attempts = 0
        while int(neg_items[i]) in seen and attempts < 20:
            neg_items[i] = random.randint(1, n_items - 1)
            attempts += 1
    return users, pos_items, neg_items


def train(config_path: str) -> None:
    config = load_config(config_path)
    ensure_output_dirs(config)
    set_seed(config.training.seed)

    interactions, users, items = load_frames(config)
    interactions = add_feedback_weight(interactions, config)
    id_maps = build_id_maps(interactions, users, items, config)
    encoded = encode_interactions(interactions, id_maps, config)
    save_id_maps(id_maps, config.output_dir)
    encoded.to_parquet(config.output_dir / "encoded_interactions.parquet", index=False)

    device = resolve_device(config.training.device)
    norm_adj = build_norm_adj(encoded, id_maps.n_users, id_maps.n_items, device)
    model = LightGCN(
        n_users=id_maps.n_users,
        n_items=id_maps.n_items,
        embedding_dim=config.gnn.embedding_dim,
        layers=config.gnn.layers,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.gnn.learning_rate, weight_decay=config.gnn.weight_decay)

    pairs = encoded[["user_idx", "item_idx"]].to_numpy(np.int64)
    history = user_history(encoded)
    steps_per_epoch = max(1, len(pairs) // config.gnn.batch_size)

    for epoch in range(config.gnn.epochs):
        losses = []
        progress = tqdm(range(steps_per_epoch), desc=f"lightgcn epoch {epoch + 1}/{config.gnn.epochs}")
        for _ in progress:
            users_np, pos_np, neg_np = sample_batch(pairs, history, id_maps.n_items, config.gnn.batch_size)
            user_emb, item_emb = model.propagate(norm_adj)
            users_t = torch.tensor(users_np, dtype=torch.long, device=device)
            pos_t = torch.tensor(pos_np, dtype=torch.long, device=device)
            neg_t = torch.tensor(neg_np, dtype=torch.long, device=device)
            loss = model.bpr_loss(users_t, pos_t, neg_t, user_emb, item_emb)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            progress.set_postfix(loss=np.mean(losses[-50:]))

        print({"epoch": epoch + 1, "loss": float(np.mean(losses))})

    model.eval()
    with torch.no_grad():
        user_emb, item_emb = model.propagate(norm_adj)
    torch.save(
        {
            "model_state": model.state_dict(),
            "n_users": id_maps.n_users,
            "n_items": id_maps.n_items,
            "embedding_dim": config.gnn.embedding_dim,
            "layers": config.gnn.layers,
        },
        config.output_dir / "gnn" / "model.pt",
    )
    joblib.dump(
        {
            "user_embeddings": user_emb.cpu().numpy().astype(np.float32),
            "item_embeddings": item_emb.cpu().numpy().astype(np.float32),
        },
        config.output_dir / "gnn" / "embeddings.joblib",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
