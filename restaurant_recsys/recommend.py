from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_methods(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--user-id")
    parser.add_argument("--group-user-ids")
    parser.add_argument("--methods", default="two_tower,i2i,gnn,popularity")
    parser.add_argument("--experiment", type=float, default=0.0)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--include-seen", action="store_true")
    parser.add_argument(
        "--cold-user-json",
        help="JSON object or path to a JSON file with cold-start user feature columns.",
    )
    args = parser.parse_args()

    from restaurant_recsys.config import load_config
    from restaurant_recsys.hybrid import recommend_group, recommend_single_user

    config = load_config(args.config)
    methods = parse_methods(args.methods)
    cold_user_features = None
    if args.cold_user_json:
        candidate_path = Path(args.cold_user_json)
        if candidate_path.exists():
            cold_user_features = json.loads(candidate_path.read_text(encoding="utf-8"))
        else:
            cold_user_features = json.loads(args.cold_user_json)

    if args.group_user_ids:
        user_ids = [x.strip() for x in args.group_user_ids.split(",") if x.strip()]
        recs = recommend_group(
            config=config,
            user_ids=user_ids,
            methods=methods,
            experiment_pct=args.experiment,
            k=args.k,
            exclude_seen=not args.include_seen,
        )
    elif args.user_id:
        recs = recommend_single_user(
            config=config,
            user_id=args.user_id,
            methods=methods,
            experiment_pct=args.experiment,
            k=args.k,
            cold_user_features=cold_user_features,
            exclude_seen=not args.include_seen,
        )
    else:
        raise SystemExit("Pass either --user-id or --group-user-ids.")

    print(json.dumps(recs, indent=2))


if __name__ == "__main__":
    main()
