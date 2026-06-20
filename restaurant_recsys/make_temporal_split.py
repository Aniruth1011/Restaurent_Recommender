from __future__ import annotations

import argparse
from pathlib import Path


def make_split(config_path: str, output_dir: str, test_frac: float) -> None:
    import pandas as pd

    from restaurant_recsys.config import load_config
    from restaurant_recsys.data import read_table

    config = load_config(config_path)
    interactions = read_table(config.data.interactions_path)
    timestamp_col = config.schema.timestamp_col
    user_col = config.schema.user_id_col

    if not timestamp_col or timestamp_col not in interactions.columns:
        raise ValueError("Temporal split requires schema.timestamp_col to exist in interactions.")

    interactions = interactions.sort_values([user_col, timestamp_col]).copy()
    train_parts = []
    test_parts = []

    for _, group in interactions.groupby(user_col, sort=False):
        n_test = min(len(group) - 1, max(1, int(round(len(group) * test_frac)))) if len(group) > 1 else 0
        if n_test == 0:
            train_parts.append(group)
        else:
            train_parts.append(group.iloc[:-n_test])
            test_parts.append(group.iloc[-n_test:])

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train = interactions.iloc[0:0] if not train_parts else pd.concat(train_parts)
    test = interactions.iloc[0:0] if not test_parts else pd.concat(test_parts)
    train.to_parquet(output / "interactions_train.parquet", index=False)
    test.to_parquet(output / "interactions_test.parquet", index=False)
    print(f"wrote {output / 'interactions_train.parquet'} rows={len(train)}")
    print(f"wrote {output / 'interactions_test.parquet'} rows={len(test)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--test-frac", type=float, default=0.2)
    args = parser.parse_args()
    make_split(args.config, args.output_dir, args.test_frac)


if __name__ == "__main__":
    main()
