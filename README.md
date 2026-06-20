# Restaurant Recommendation System

This is a complete, schema-configurable recommendation codebase with four runnable paths:

1. Two-tower retrieval for cold-start and existing users.
2. Item-to-item retrieval for sparse-history users and similar restaurants.
3. LightGCN for collaborative graph recommendations.
4. Hybrid recommendation with group support and an experiment percentage.

The code assumes three saved tables:

- `interactions`: one row per user-restaurant action.
- `users`: one row per user.
- `restaurants/items`: one row per restaurant.

Configure the actual column names in `configs/example.yaml`.

For your notebook at `D:\Recommedation_New\data.ipynb`, use `configs/yelp_google.yaml`.

## Prepare The Notebook Data

The notebook creates Yelp+Google combined dataframes, but the visible cells do not save those combined frames. This script recreates and saves them:

```bash
python -m restaurant_recsys.prepare_yelp_google \
  --yelp-json-dir D:/Recommedation_New/data/yelp_json \
  --output-dir D:/Recommedation_New/processed \
  --google-reviews-csv D:/recommendations_restaurants.csv \
  --google-restaurants-csv D:/restaurants_only.csv
```

If you only want Yelp data, omit the two Google CSV arguments.

```bash
python -m restaurant_recsys.prepare_yelp_google \
  --yelp-json-dir D:/Recommedation_New/data/yelp_json \
  --output-dir D:/Recommedation_New/processed
```

## Install

```bash
cd restaurant_recsys
pip install -r requirements.txt
# Optional, useful if you want to run commands from any folder:
pip install -e .
```

## Train Each Model Separately

```bash
python -m restaurant_recsys.train_i2i --config configs/example.yaml
python -m restaurant_recsys.train_two_tower --config configs/example.yaml
python -m restaurant_recsys.train_gnn --config configs/example.yaml
```

## Recommend With One Method

```bash
python -m restaurant_recsys.recommend --config configs/example.yaml --user-id U123 --methods two_tower --experiment 0
python -m restaurant_recsys.recommend --config configs/example.yaml --user-id U123 --methods i2i --experiment 25
python -m restaurant_recsys.recommend --config configs/example.yaml --user-id U123 --methods gnn --experiment 10
```

Cold-start user with profile features:

```bash
python -m restaurant_recsys.recommend --config configs/yelp_google.yaml --user-id NEW_USER --methods two_tower,popularity --experiment 30 --cold-user-json "{\"review_count\":0,\"average_stars\":4.0,\"source\":\"app\"}"
```

## Hybrid Recommendation

```bash
python -m restaurant_recsys.recommend --config configs/example.yaml --user-id U123 --methods two_tower,i2i,gnn,popularity --experiment 40
```

## Offline Evaluation

Create a temporal holdout, train on the train file, then evaluate each method against the test file.

```bash
python -m restaurant_recsys.make_temporal_split --config configs/example.yaml --output-dir data/split --test-frac 0.2
```

Update `configs/example.yaml` so `data.interactions_path` points to `data/split/interactions_train.parquet`, train the models, then run:

```bash
python -m restaurant_recsys.evaluate --config configs/example.yaml --test-interactions data/split/interactions_test.parquet --methods two_tower --k 20
python -m restaurant_recsys.evaluate --config configs/example.yaml --test-interactions data/split/interactions_test.parquet --methods i2i --k 20
python -m restaurant_recsys.evaluate --config configs/example.yaml --test-interactions data/split/interactions_test.parquet --methods gnn --k 20
python -m restaurant_recsys.evaluate --config configs/example.yaml --test-interactions data/split/interactions_test.parquet --methods two_tower,i2i,gnn,popularity --k 20
```

## Group Recommendation

```bash
python -m restaurant_recsys.recommend --config configs/example.yaml --group-user-ids U123,U456,U789 --methods two_tower,i2i,gnn,popularity --experiment 35
```

## Experiment Percentage

- `0`: recommend exactly what the user or group historically likes.
- `100`: strongly boost novel restaurants while still respecting quality and preference fit.

The experiment slider is applied in the hybrid reranker, so you can test retrieval quality independently from exploration behavior.

## Suggested Evaluation

Use temporal split:

- Train on older interactions.
- Validate/test on later interactions.
- Metrics: Recall@K, NDCG@K, MAP@K, coverage, novelty, and group least-misery.

Start with the two-tower model, then compare item-to-item and LightGCN. Use the hybrid model once the individual methods are trained.
