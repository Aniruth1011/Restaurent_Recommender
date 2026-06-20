from __future__ import annotations

import numpy as np

from restaurant_recsys.config import RecsysConfig
from restaurant_recsys.grouping import experiment_mix, group_scores
from restaurant_recsys.metrics import minmax_normalize, top_k
from restaurant_recsys.scoring import RecommenderScorer


def combine_sources(source_scores: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    if not source_scores:
        raise ValueError("No source scores supplied.")
    n_items = len(next(iter(source_scores.values())))
    combined = np.zeros(n_items, dtype=np.float32)
    total_weight = 0.0
    for name, scores in source_scores.items():
        weight = float(weights.get(name, 0.0))
        if weight <= 0:
            continue
        combined += weight * minmax_normalize(scores)
        total_weight += weight
    if total_weight <= 0:
        return combined
    return combined / total_weight


def recommend_single_user(
    config: RecsysConfig,
    user_id: str,
    methods: list[str],
    experiment_pct: float,
    k: int = 20,
    cold_user_features: dict | None = None,
    exclude_seen: bool = True,
) -> list[dict]:
    scorer = RecommenderScorer(config)
    source_scores = scorer.source_scores(user_id, methods, cold_user_features=cold_user_features)
    affinity = combine_sources(source_scores, config.hybrid.weights)
    centroid = scorer.user_preference_centroid([user_id])
    item_embeddings = scorer.item_embeddings_for_novelty()
    final = experiment_mix(
        affinity=affinity,
        item_embeddings=item_embeddings,
        preference_centroid=centroid,
        quality_score=scorer.popularity,
        experiment_pct=experiment_pct,
        experiment_cfg=config.hybrid.experiment,
    )

    user_idx = scorer.id_maps.user_idx(str(user_id))
    exclude = scorer.history.get(user_idx, set()) if exclude_seen else set()
    ranked = top_k(final, k, exclude=exclude)
    return [
        {
            "rank": rank,
            "restaurant_id": scorer.id_maps.idx_to_item[item_idx],
            "item_idx": item_idx,
            "score": float(final[item_idx]),
        }
        for rank, item_idx in enumerate(ranked, start=1)
    ]


def recommend_group(
    config: RecsysConfig,
    user_ids: list[str],
    methods: list[str],
    experiment_pct: float,
    k: int = 20,
    exclude_seen: bool = True,
) -> list[dict]:
    scorer = RecommenderScorer(config)
    member_scores = []
    member_seen: set[int] = set()
    for user_id in user_ids:
        source_scores = scorer.source_scores(user_id, methods)
        member_scores.append(combine_sources(source_scores, config.hybrid.weights))
        user_idx = scorer.id_maps.user_idx(str(user_id))
        member_seen |= scorer.history.get(user_idx, set())

    affinity = group_scores(np.vstack(member_scores), config.hybrid.group)
    centroid = scorer.user_preference_centroid(user_ids)
    item_embeddings = scorer.item_embeddings_for_novelty()
    final = experiment_mix(
        affinity=affinity,
        item_embeddings=item_embeddings,
        preference_centroid=centroid,
        quality_score=scorer.popularity,
        experiment_pct=experiment_pct,
        experiment_cfg=config.hybrid.experiment,
    )

    ranked = top_k(final, k, exclude=member_seen if exclude_seen else set())
    return [
        {
            "rank": rank,
            "restaurant_id": scorer.id_maps.idx_to_item[item_idx],
            "item_idx": item_idx,
            "score": float(final[item_idx]),
        }
        for rank, item_idx in enumerate(ranked, start=1)
    ]
