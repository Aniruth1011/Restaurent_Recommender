from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoTower(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        user_feat_dim: int,
        item_feat_dim: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.user_id_emb = nn.Embedding(n_users, embedding_dim, padding_idx=0)
        self.item_id_emb = nn.Embedding(n_items, embedding_dim, padding_idx=0)

        self.user_mlp = nn.Sequential(
            nn.Linear(user_feat_dim + embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.item_mlp = nn.Sequential(
            nn.Linear(item_feat_dim + embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def encode_user(self, user_idx: torch.Tensor, user_features: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.user_id_emb(user_idx), user_features], dim=-1)
        return F.normalize(self.user_mlp(x), dim=-1)

    def encode_item(self, item_idx: torch.Tensor, item_features: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.item_id_emb(item_idx), item_features], dim=-1)
        return F.normalize(self.item_mlp(x), dim=-1)

    def forward(
        self,
        user_idx: torch.Tensor,
        user_features: torch.Tensor,
        item_idx: torch.Tensor,
        item_features: torch.Tensor,
    ) -> torch.Tensor:
        users = self.encode_user(user_idx, user_features)
        items = self.encode_item(item_idx, item_features)
        return (users * items).sum(dim=-1)


def weighted_in_batch_loss(
    user_vecs: torch.Tensor,
    item_vecs: torch.Tensor,
    weights: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    logits = user_vecs @ item_vecs.T / temperature
    labels = torch.arange(user_vecs.size(0), device=user_vecs.device)
    per_row = F.cross_entropy(logits, labels, reduction="none")
    weights = weights / torch.clamp(weights.mean(), min=1e-6)
    return (per_row * weights).mean()
