from __future__ import annotations

import numpy as np


def recall_at_k(relevant: set[int], ranked: list[int], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def dcg_at_k(relevant: set[int], ranked: list[int], k: int) -> float:
    score = 0.0
    for rank, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            score += 1.0 / np.log2(rank + 1)
    return score


def ndcg_at_k(relevant: set[int], ranked: list[int], k: int) -> float:
    if not relevant:
        return 0.0
    ideal_hits = min(len(relevant), k)
    ideal = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg_at_k(relevant, ranked, k) / max(ideal, 1e-8)


def minmax_normalize(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    finite = np.isfinite(scores)
    out = np.zeros_like(scores, dtype=np.float32)
    if not finite.any():
        return out
    lo = scores[finite].min()
    hi = scores[finite].max()
    if hi - lo < 1e-8:
        out[finite] = 0.0
    else:
        out[finite] = (scores[finite] - lo) / (hi - lo)
    return out


def top_k(scores: np.ndarray, k: int, exclude: set[int] | None = None) -> list[int]:
    scores = np.asarray(scores, dtype=np.float32).copy()
    scores[0] = -np.inf
    if exclude:
        valid_exclude = [idx for idx in exclude if 0 <= idx < len(scores)]
        scores[valid_exclude] = -np.inf
    if k >= len(scores):
        return np.argsort(-scores).tolist()
    idx = np.argpartition(-scores, k)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx.astype(int).tolist()
