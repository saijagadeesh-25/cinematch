"""DVC stage `features` - the offline feature store (what training sees).

    data/processed/training_ratings.parquet + movies.parquet
        -> data/features/user_features.parquet    one row per user
        -> data/features/movie_features.parquet   one row per rated movie

All values are "as of" the end of the training data: the end of retrain.through_week
when the model learns from replayed weeks, otherwise data.cutoff_date. The same moment
is written as event_timestamp, so Feast serves them point-in-time correctly.
The definitions live in cinematch.features.compute; Feast's view of these files is
feature_repo/definitions.py.

Run:  python -m cinematch.features.build --params params.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from cinematch.features.compute import (
    MOVIE_FEATURES,
    USER_FEATURES,
    FeatureConfig,
    movie_features,
    user_features,
)
from cinematch.utils.config import load_params, resolve_path, training_data_path, write_json
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.features")
RATING_COLUMNS = ["userId", "movieId", "rating", "timestamp"]


def features_dir(params: dict[str, Any]) -> Path:
    """Folder of the offline feature store (features.dir in params.yaml)."""
    return resolve_path((params.get("features") or {}).get("dir", "data/features"))


def week_end(week: str) -> datetime:
    """Replay weeks are named by their Monday (UTC); a week ends 7 days later."""
    start = datetime.strptime(week, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return start + timedelta(days=7)


def snapshot_time(params: dict[str, Any]) -> datetime:
    """The moment the offline snapshot is valid for (exclusive end of its data)."""
    through = (params.get("retrain") or {}).get("through_week") or ""
    if through:
        return week_end(through)
    return datetime.strptime(params["data"]["cutoff_date"], "%Y-%m-%d").replace(
        tzinfo=timezone.utc)  # fmt: skip


# compact types: ids fit int32 and ratings are halves (exact in float32) - half the memory
RATING_SCHEMA = pa.schema([("userId", pa.int32()), ("movieId", pa.int32()),
                           ("rating", pa.float32()), ("timestamp", pa.int64())])  # fmt: skip


def load_ratings(paths: list[Path]) -> pd.DataFrame:
    """Ratings from parquet files/folders, cast inside Arrow (no 64-bit pandas copy)."""
    tables = [ds.dataset(str(p), format="parquet").to_table(columns=RATING_COLUMNS)
              .cast(RATING_SCHEMA) for p in paths]  # fmt: skip
    table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    del tables
    frame = table.to_pandas(split_blocks=True, self_destruct=True)
    del table
    # Arrow's allocator keeps freed read buffers (~1.2 GB for 25M ratings); hand them back
    pa.default_memory_pool().release_unused()
    return frame


def load_genres(params: dict[str, Any]) -> pd.Series:
    """Genres of every movie as a Series indexed by movieId."""
    movies = pd.read_parquet(resolve_path(params["paths"]["processed_dir"]) / "movies.parquet",
                             columns=["movieId", "genres"])  # fmt: skip
    genres = movies["genres"].apply(lambda g: [str(x) for x in g] if g is not None else [])
    return pd.Series(genres.values, index=movies["movieId"].astype("int64"))


def _as_of_arg(as_of: datetime) -> datetime:
    # features use ratings with timestamp <= as_of; the snapshot's data ends *before* it
    return as_of - timedelta(seconds=1)


def compute_all(ratings: pd.DataFrame, genres: pd.Series, as_of: datetime,
                cfg: FeatureConfig) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """User and movie features as of `as_of`, stamped with that time for Feast."""
    users = user_features(ratings, genres, _as_of_arg(as_of), cfg)
    movies = movie_features(ratings, _as_of_arg(as_of), cfg)
    stamp = pd.Timestamp(as_of)
    users["event_timestamp"] = stamp
    movies["event_timestamp"] = stamp
    return users, movies


def check(users: pd.DataFrame, movies: pd.DataFrame) -> list[str]:
    """Sanity checks on the offline store; any problem fails the stage."""
    problems = []
    for name, df, key, cols in (("user", users, "userId", USER_FEATURES),
                                ("movie", movies, "movieId", MOVIE_FEATURES)):  # fmt: skip
        if df.empty:
            problems.append(f"no {name} features")
            continue
        if df[key].duplicated().any():
            problems.append(f"duplicate {key}s")
        nulls = [c for c in cols if df[c].isna().any()]
        if nulls:
            problems.append(f"{name} features with nulls: {nulls}")
    if not users.empty and not users["user_mean_rating"].between(0.5, 5.0).all():
        problems.append("user_mean_rating outside 0.5..5")
    if not movies.empty and not movies["movie_bayes_rating"].between(0.5, 5.0).all():
        problems.append("movie_bayes_rating outside 0.5..5")
    return problems


def run(params: dict[str, Any]) -> dict[str, Any]:
    """Build the offline feature snapshot, check it and write the Parquet files and report."""
    started = time.perf_counter()
    cfg = FeatureConfig.from_params(params)
    as_of = snapshot_time(params)
    ratings = load_ratings([training_data_path(params)])
    late = int((ratings["timestamp"] >= int(as_of.timestamp())).sum())
    if late:  # training data must not reach past the snapshot time
        raise ValueError(f"{late} training ratings are at/after the snapshot time {as_of}")
    users, movies = compute_all(ratings, load_genres(params), as_of, cfg)
    problems = check(users, movies)
    if problems:
        raise ValueError("feature checks failed: " + "; ".join(problems))
    out = features_dir(params)
    out.mkdir(parents=True, exist_ok=True)
    users.to_parquet(out / "user_features.parquet", index=False)
    movies.to_parquet(out / "movie_features.parquet", index=False)
    metrics = {
        "as_of": as_of.isoformat(),
        "users": int(len(users)),
        "movies": int(len(movies)),
        "ratings": int(len(ratings)),
        "user_mean_rating_avg": round(float(users["user_mean_rating"].mean()), 4),
        "movie_bayes_rating_avg": round(float(movies["movie_bayes_rating"].mean()), 4),
        "users_with_recent_activity": int((users["user_ratings_recent"] > 0).sum()),
        "seconds": round(time.perf_counter() - started, 1),
    }
    write_json(resolve_path(params["paths"]["reports_dir"]) / "features_metrics.json", metrics)
    log.info("features as of %s: %d users, %d movies from %d ratings in %.1fs", as_of.date(),
             metrics["users"], metrics["movies"], metrics["ratings"], metrics["seconds"])
    return metrics


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (used by DVC and the MLproject); returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except (ValueError, OSError) as exc:
        log.error("features stage failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
