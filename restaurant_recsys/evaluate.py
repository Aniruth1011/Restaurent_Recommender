from __future__ import annotations

import argparse
import json


def parse_methods(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def evaluate(config_path: str, test_interactions_path: str, methods: list[str], k: int) -> dict:
    import numpy as np

    from restaurant_recsys.config import load_config
    from restaurant_recsys.data import add_feedback_weight, read_table
    from restaurant_recsys.hybrid import combine_sources
    from restaurant_recsys.metrics import ndcg_at_k, recall_at_k, top_k
    from restaurant_recsys.scoring import RecommenderScorer

    config = load_config(config_path)
    scorer = RecommenderScorer(config)
    test = read_table(test_interactions_path)
    test = add_feedback_weight(test, config)

    user_col = config.schema.user_id_col
    item_col = config.schema.item_id_col
    test["user_idx"] = test[user_col].astype(str).map(scorer.id_maps.user_to_idx).fillna(0).astype(int)
    test["item_idx"] = test[item_col].astype(str).map(scorer.id_maps.item_to_idx).fillna(0).astype(int)
    test = test[(test["user_idx"] > 0) & (test["item_idx"] > 0)]

    recalls = []
    ndcgs = []
    users_evaluated = 0

    for user_idx, group in test.groupby("user_idx"):
        user_id = scorer.id_maps.idx_to_user[int(user_idx)]
        relevant = set(group["item_idx"].astype(int).tolist())
        if not relevant:
            continue

        source_scores = scorer.source_scores(user_id, methods)
        scores = combine_sources(source_scores, config.hybrid.weights)
        exclude = scorer.history.get(int(user_idx), set()) - relevant
        ranked = top_k(scores, k, exclude=exclude)

        recalls.append(recall_at_k(relevant, ranked, k))
        ndcgs.append(ndcg_at_k(relevant, ranked, k))
        users_evaluated += 1

    return {
        "methods": methods,
        "k": k,
        "users_evaluated": users_evaluated,
        "recall_at_k": float(np.mean(recalls)) if recalls else 0.0,
        "ndcg_at_k": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--test-interactions", required=True)
    parser.add_argument("--methods", default="two_tower,i2i,gnn,popularity")
    parser.add_argument("--k", type=int, default=20)
    args = parser.parse_args()

    result = evaluate(args.config, args.test_interactions, parse_methods(args.methods), args.k)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
