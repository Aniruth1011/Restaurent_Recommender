from __future__ import annotations

import argparse
from pathlib import Path


def _read_json_lines(path: Path, max_rows: int | None):
    import pandas as pd

    if max_rows is None:
        return pd.read_json(path, lines=True)
    chunks = []
    rows_left = max_rows
    for chunk in pd.read_json(path, lines=True, chunksize=min(100_000, max_rows)):
        if rows_left <= 0:
            break
        chunks.append(chunk.head(rows_left))
        rows_left -= len(chunks[-1])
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def _first_category(value) -> str:
    if not isinstance(value, str) or not value.strip():
        return "unknown"
    return value.split(",")[0].strip().lower()


def _primary_category_series(frame):
    if "categories" not in frame.columns:
        return ["unknown"] * len(frame)
    return frame["categories"].map(_first_category)


def _extract_yelp_price(attrs) -> str | None:
    if not isinstance(attrs, dict):
        return None
    value = attrs.get("RestaurantsPriceRange2")
    return str(value) if value is not None else None


def _ensure_columns(frame, columns: list[str]):
    for col in columns:
        if col not in frame.columns:
            frame[col] = None
    return frame


def prepare(
    yelp_json_dir: str,
    output_dir: str,
    google_reviews_csv: str | None,
    google_restaurants_csv: str | None,
    max_rows: int | None,
) -> None:
    import pandas as pd

    yelp_dir = Path(yelp_json_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    business = _read_json_lines(yelp_dir / "yelp_academic_dataset_business.json", max_rows)
    review = _read_json_lines(yelp_dir / "yelp_academic_dataset_review.json", max_rows)
    user = _read_json_lines(yelp_dir / "yelp_academic_dataset_user.json", max_rows)

    business = business.copy()
    review = review.copy()
    user = user.copy()

    business["source"] = "yelp"
    review["source"] = "yelp"
    user["source"] = "yelp"
    business["primary_category"] = _primary_category_series(business)
    if "price" not in business.columns:
        business["price"] = business["attributes"].map(_extract_yelp_price) if "attributes" in business.columns else None

    business_cols = [
        "business_id",
        "name",
        "address",
        "city",
        "state",
        "postal_code",
        "latitude",
        "longitude",
        "stars",
        "review_count",
        "is_open",
        "categories",
        "primary_category",
        "price",
        "source",
    ]
    review_cols = [
        "review_id",
        "user_id",
        "business_id",
        "stars",
        "useful",
        "funny",
        "cool",
        "text",
        "date",
        "source",
    ]
    user_cols = [
        "user_id",
        "name",
        "review_count",
        "yelping_since",
        "useful",
        "funny",
        "cool",
        "fans",
        "average_stars",
        "source",
    ]

    business = _ensure_columns(business, business_cols)[business_cols]
    review = _ensure_columns(review, review_cols)[review_cols]
    user = _ensure_columns(user, user_cols)[user_cols]

    if google_reviews_csv and google_restaurants_csv:
        google_review = pd.read_csv(google_reviews_csv, engine="python", on_bad_lines="skip")
        google_business = pd.read_csv(google_restaurants_csv, engine="python", on_bad_lines="skip")

        google_business = google_business.rename(
            columns={
                "gmap_id": "business_id",
                "google_name": "name",
                "avg_rating": "stars",
                "num_of_reviews": "review_count",
                "category": "categories",
            }
        )
        google_business["source"] = "google"
        google_business["primary_category"] = _primary_category_series(google_business)
        if "is_open" not in google_business.columns:
            google_business["is_open"] = 1

        google_review = google_review.rename(
            columns={
                "gmap_id": "business_id",
                "rating": "stars",
                "time": "date",
            }
        )
        google_review["source"] = "google"
        google_review["review_id"] = ["google_" + str(i) for i in range(len(google_review))]
        for col in ["useful", "funny", "cool"]:
            google_review[col] = 0

        google_user = (
            google_review.groupby("user_id", as_index=False)
            .agg(review_count=("business_id", "count"), average_stars=("stars", "mean"))
        )
        google_user["source"] = "google"
        google_user["name"] = None
        google_user["yelping_since"] = None
        for col in ["useful", "funny", "cool", "fans"]:
            google_user[col] = 0

        business = pd.concat(
            [business, _ensure_columns(google_business, business_cols)[business_cols]],
            ignore_index=True,
        )
        review = pd.concat(
            [review, _ensure_columns(google_review, review_cols)[review_cols]],
            ignore_index=True,
        )
        user = pd.concat(
            [user, _ensure_columns(google_user, user_cols)[user_cols]],
            ignore_index=True,
        )

    business = business.drop_duplicates("business_id", keep="first")
    user = user.drop_duplicates("user_id", keep="first").reset_index(drop=True)
    review = review.dropna(subset=["user_id", "business_id", "stars"]).reset_index(drop=True)
    review["stars"] = pd.to_numeric(review["stars"], errors="coerce")
    review = review.dropna(subset=["stars"])

    business.to_parquet(output / "business_recsys.parquet", index=False)
    review.to_parquet(output / "review_recsys.parquet", index=False)
    user.to_parquet(output / "user_recsys.parquet", index=False)

    print(f"wrote {output / 'business_recsys.parquet'} rows={len(business)}")
    print(f"wrote {output / 'review_recsys.parquet'} rows={len(review)}")
    print(f"wrote {output / 'user_recsys.parquet'} rows={len(user)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yelp-json-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--google-reviews-csv")
    parser.add_argument("--google-restaurants-csv")
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()
    prepare(
        yelp_json_dir=args.yelp_json_dir,
        output_dir=args.output_dir,
        google_reviews_csv=args.google_reviews_csv,
        google_restaurants_csv=args.google_restaurants_csv,
        max_rows=args.max_rows,
    )


if __name__ == "__main__":
    main()
