"""Stage 9 - serving_store.

Builds the small, Spark-free files the FastAPI backend loads at startup:

  data/serving/movies.parquet      catalogue for search + display: title, year, genres,
                                   overview, poster path, number of ratings, mean rating
  data/serving/user_history.npz    every training user's rated movies (CSR layout:
                                   user_ids, indptr, movie_ids, ratings), so the backend
                                   can exclude what a known user has already seen

Run:  python -m cinematch.serving_store.build --params params.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cinematch.utils.config import load_params, resolve_path, training_data_path, write_json
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.store")

MOVIE_COLUMNS = ["movieId", "title", "year", "genres", "overview", "poster_path", "imdbId",
                 "tmdbId", "original_language"]  # fmt: skip


def build_history(ratings: pd.DataFrame) -> dict[str, np.ndarray]:
    """CSR layout: the movies of user_ids[i] are movie_ids[indptr[i]:indptr[i+1]]."""
    users = ratings["userId"].to_numpy(np.int64)
    order = np.argsort(users, kind="stable")
    users = users[order]
    movies = ratings["movieId"].to_numpy(np.int32)[order]
    # ratings are multiples of 0.5 -> store rating*2 as uint8 (1..10)
    stars = np.round(ratings["rating"].to_numpy(np.float64)[order] * 2).astype(np.uint8)
    user_ids, starts = np.unique(users, return_index=True)
    indptr = np.append(starts, len(users)).astype(np.int64)
    return {"user_ids": user_ids, "indptr": indptr, "movie_ids": movies, "ratings_x2": stars}


def build_catalogue(movies: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Movie details plus rating count and average, for the backend's catalogue."""
    stats = ratings.groupby("movieId")["rating"].agg(n_ratings="count", avg_rating="mean")
    out = movies[MOVIE_COLUMNS].merge(stats, left_on="movieId", right_index=True, how="left")
    out["n_ratings"] = out["n_ratings"].fillna(0).astype(np.int64)
    out["avg_rating"] = out["avg_rating"].round(3)
    out["genres"] = out["genres"].apply(lambda g: [str(x) for x in g] if g is not None else [])
    return out.sort_values("movieId").reset_index(drop=True)


def run(params: dict[str, Any]) -> dict[str, Any]:
    """The serving_store stage: write the catalogue and the users' histories (CSR) for the
    backend.
    """
    processed = resolve_path(params["paths"]["processed_dir"])
    out_dir = resolve_path(params.get("serving_store", {}).get("dir", "data/serving"))
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    ratings = pq.read_table(
        training_data_path(params), columns=["userId", "movieId", "rating"]
    ).to_pandas()
    movies = pq.read_table(processed / "movies.parquet").to_pandas()
    if ratings.empty or movies.empty:
        raise ValueError("training ratings or movies are empty - run the transform stage first")

    history = build_history(ratings)
    np.savez(out_dir / "user_history.npz", **history)
    catalogue = build_catalogue(movies, ratings)
    catalogue.to_parquet(out_dir / "movies.parquet", index=False)

    seconds = time.perf_counter() - start
    metrics = {
        "users": int(len(history["user_ids"])),
        "ratings": int(len(history["movie_ids"])),
        "movies": int(len(catalogue)),
        "movies_with_overview": int(catalogue["overview"].notna().sum()),
        "history_mb": round((out_dir / "user_history.npz").stat().st_size / 1e6, 1),
        "seconds": round(seconds, 2),
    }
    write_json(resolve_path(params["paths"]["reports_dir"]) / "serving_store_metrics.json", metrics)
    log.info(
        "serving store: %d users / %d ratings / %d movies in %.1fs -> %s",
        metrics["users"],
        metrics["ratings"],
        metrics["movies"],
        seconds,
        out_dir,
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (used by DVC and the MLproject); returns the exit code."""
    parser = argparse.ArgumentParser(description="Build catalogue + user history for the backend")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except Exception:  # noqa: BLE001
        log.exception("serving_store stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
