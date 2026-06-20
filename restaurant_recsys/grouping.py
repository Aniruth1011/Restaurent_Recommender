from __future__ import annotations

import numpy as np


def group_scores(member_score_matrix: np.ndarray, group_cfg: dict[str, float]) -> np.ndarray:
    scores = np.asarray(member_score_matrix, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError("member_score_matrix must have shape [n_members, n_items]")
    mean_score = scores.mean(axis=0)
    least_misery = scores.min(axis=0)
    disagreement = scores.std(axis=0)
    return (
        group_cfg.get("mean_weight", 0.55) * mean_score
        + group_cfg.get("least_misery_weight", 0.35) * least_misery
        - group_cfg.get("disagreement_penalty", 0.10) * disagreement
    )


def experiment_mix(
    affinity: np.ndarray,
    item_embeddings: np.ndarray,
    preference_centroid: np.ndarray | None,
    quality_score: np.ndarray,
    experiment_pct: float,
    experiment_cfg: dict[str, float],
) -> np.ndarray:
    affinity = np.asarray(affinity, dtype=np.float32)
    e = float(np.clip(experiment_pct, 0, 100)) / 100.0
    if e <= 0:
        return affinity

    if preference_centroid is None or np.linalg.norm(preference_centroid) < 1e-8:
        novelty = np.ones_like(affinity, dtype=np.float32) * 0.5
    else:
        pref = preference_centroid / max(np.linalg.norm(preference_centroid), 1e-8)
        item_norm = item_embeddings / np.maximum(np.linalg.norm(item_embeddings, axis=1, keepdims=True), 1e-8)
        similarity = item_norm @ pref
        novelty = 1.0 - ((similarity + 1.0) / 2.0)

    quality_score = np.asarray(quality_score, dtype=np.float32)
    explore = (
        experiment_cfg.get("novelty_weight", 0.55) * novelty
        + experiment_cfg.get("quality_weight", 0.30) * quality_score
        + experiment_cfg.get("affinity_weight", 0.15) * affinity
    )
    return (1.0 - e) * affinity + e * explore
