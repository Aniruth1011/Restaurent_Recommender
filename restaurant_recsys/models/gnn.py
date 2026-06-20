from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightGCN(nn.Module):
    def __init__(self, n_users: int, n_items: int, embedding_dim: int = 128, layers: int = 3):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.layers = layers
        self.user_embedding = nn.Embedding(n_users, embedding_dim, padding_idx=0)
        self.item_embedding = nn.Embedding(n_items, embedding_dim, padding_idx=0)
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

    def propagate(self, norm_adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        all_embeddings = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        layer_embeddings = [all_embeddings]
        x = all_embeddings
        for _ in range(self.layers):
            x = torch.sparse.mm(norm_adj, x)
            layer_embeddings.append(x)
        final = torch.stack(layer_embeddings, dim=0).mean(dim=0)
        users, items = torch.split(final, [self.n_users, self.n_items], dim=0)
        return F.normalize(users, dim=-1), F.normalize(items, dim=-1)

    def bpr_loss(
        self,
        user_idx: torch.Tensor,
        pos_item_idx: torch.Tensor,
        neg_item_idx: torch.Tensor,
        user_emb: torch.Tensor,
        item_emb: torch.Tensor,
    ) -> torch.Tensor:
        u = user_emb[user_idx]
        pos = item_emb[pos_item_idx]
        neg = item_emb[neg_item_idx]
        pos_score = (u * pos).sum(dim=-1)
        neg_score = (u * neg).sum(dim=-1)
        return -F.logsigmoid(pos_score - neg_score).mean()
