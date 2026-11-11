"""Stage 3 - transform.

Cleans the interim tables and builds what the rest of the pipeline uses:

  data/processed/movies.parquet         one row per MovieLens movie, enriched with TMDB
                                        metadata (overview, release date, language, ...)
  data/processed/train_ratings.parquet  ratings before the cutoff date (training history)
  data/replay/week_start=YYYY-MM-DD/    ratings after the cutoff, one folder per week,
                                        replayed later to simulate new user activity

All dates are UTC. Weeks start on Monday (Spark's date_trunc('week')).

Run:  python -m cinematch.transform.transform --params params.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from cinematch.utils.config import get_spark, load_params, resolve_path, write_json
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.transform")

YEAR_IN_TITLE = r"\((\d{4})\)\s*$"
NO_GENRES = "(no genres listed)"


def clean_movies(movies: DataFrame) -> DataFrame:
    """Split "Toy Story (1995)" into title + year and "A|B|C" genres into an array."""
    year = F.regexp_extract("title", YEAR_IN_TITLE, 1)
    return movies.select(
        "movieId",
        F.trim(F.regexp_replace("title", YEAR_IN_TITLE, "")).alias("title"),
        F.when(year != "", year.cast("int")).alias("year"),
        F.when(
            F.col("genres").isNull() | (F.col("genres") == NO_GENRES),
            F.array().cast("array<string>"),
        )
        .otherwise(F.split("genres", r"\|"))
        .alias("genres"),
    )


def clean_tmdb(tmdb: DataFrame) -> DataFrame:
    """Keep rows with a numeric id, cast types safely and drop duplicate ids.

    try_cast / try_to_timestamp return NULL instead of throwing (Spark 4 runs in ANSI
    mode, so a plain cast on a broken row would fail the whole job).
    """
    overview = F.trim("overview")
    return (
        tmdb.filter(F.col("id").rlike(r"^[0-9]+$"))
        .select(
            F.col("id").cast("int").alias("tmdbId"),
            F.when(overview != "", overview).alias("overview"),
            F.expr("try_to_timestamp(release_date, 'yyyy-MM-dd')")
            .cast("date")
            .alias("release_date"),
            F.col("original_language"),
            F.expr("try_cast(popularity AS DOUBLE)").alias("popularity"),
            F.expr("try_cast(vote_average AS DOUBLE)").alias("vote_average"),
            F.expr("try_cast(try_cast(vote_count AS DOUBLE) AS INT)").alias("vote_count"),
            F.expr("try_cast(runtime AS DOUBLE)").alias("runtime"),
            F.col("poster_path"),
        )
        .dropDuplicates(["tmdbId"])
    )


def build_movies(movies: DataFrame, links: DataFrame, tmdb: DataFrame) -> DataFrame:
    """MovieLens movies (the full catalogue) left-joined with TMDB metadata."""
    return (
        clean_movies(movies)
        .join(links.select("movieId", "imdbId", "tmdbId"), "movieId", "left")
        .join(clean_tmdb(tmdb), "tmdbId", "left")
        .withColumn("has_overview", F.col("overview").isNotNull())
        .select(
            "movieId",
            "title",
            "year",
            "genres",
            "imdbId",
            "tmdbId",
            "overview",
            "has_overview",
            "release_date",
            "original_language",
            "popularity",
            "vote_average",
            "vote_count",
            "runtime",
            "poster_path",
        )
    )


def add_time_columns(ratings: DataFrame) -> DataFrame:
    """Add event_ts (UTC) and week_start (Monday) to the ratings."""
    event_ts = F.timestamp_seconds("timestamp")
    return ratings.withColumn("event_ts", event_ts).withColumn(
        "week_start", F.date_trunc("week", event_ts).cast("date")
    )


def split_by_cutoff(ratings: DataFrame, cutoff_date: str) -> tuple[DataFrame, DataFrame]:
    """Ratings strictly before the cutoff -> train, the rest -> replay."""
    cutoff = F.to_timestamp(F.lit(cutoff_date), "yyyy-MM-dd")
    rated = add_time_columns(ratings)
    return rated.filter(F.col("event_ts") < cutoff), rated.filter(F.col("event_ts") >= cutoff)


def run(params: dict[str, Any]) -> dict[str, Any]:
    """The transform stage: clean movies, join TMDB, split ratings at the cutoff and write replay
    weeks.
    """
    paths = params["paths"]
    cutoff_date = params["data"]["cutoff_date"]
    spark = get_spark("cinematch-transform", params.get("spark"))
    interim = resolve_path(paths["interim_dir"])
    processed = resolve_path(paths["processed_dir"])
    replay_dir = resolve_path(paths["replay_dir"])
    processed.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    read = lambda name: spark.read.parquet(str(interim / name))  # noqa: E731
    ratings, movies, links, tmdb = read("ratings"), read("movies"), read("links"), read("tmdb")

    movies_out = build_movies(movies, links, tmdb).cache()
    movies_out.coalesce(1).write.mode("overwrite").parquet(str(processed / "movies.parquet"))

    # validation already guarantees no orphan movieIds; the semi join is just a safety net
    ratings = ratings.join(movies_out.select("movieId"), "movieId", "left_semi")
    train, replay = split_by_cutoff(ratings, cutoff_date)

    train.drop("week_start").write.mode("overwrite").parquet(
        str(processed / "train_ratings.parquet")
    )
    replay.repartition("week_start").write.mode("overwrite").partitionBy("week_start").parquet(
        str(replay_dir)
    )

    # read back what we wrote so the numbers describe the actual outputs
    train_w = spark.read.parquet(str(processed / "train_ratings.parquet"))
    replay_w = spark.read.parquet(str(replay_dir))
    train_users = train_w.select("userId").distinct()
    train_movies = train_w.select("movieId").distinct()
    replay_users = replay_w.select("userId").distinct()
    replay_movies = replay_w.select("movieId").distinct()

    seconds = time.perf_counter() - start
    n_train, n_replay = train_w.count(), replay_w.count()
    metrics = {
        "cutoff_date": cutoff_date,
        "movies": movies_out.count(),
        "movies_with_tmdb": movies_out.filter(F.col("tmdbId").isNotNull()).count(),
        "movies_with_overview": movies_out.filter("has_overview").count(),
        "train_ratings": n_train,
        "train_users": train_users.count(),
        "train_movies": train_movies.count(),
        "replay_ratings": n_replay,
        "replay_weeks": replay_w.select("week_start").distinct().count(),
        "replay_users": replay_users.count(),
        "replay_new_users": replay_users.join(train_users, "userId", "left_anti").count(),
        "replay_new_movies": replay_movies.join(train_movies, "movieId", "left_anti").count(),
        "seconds": round(seconds, 2),
        "rows_per_sec": round((n_train + n_replay) / seconds, 1) if seconds else 0.0,
    }
    movies_out.unpersist()
    write_json(resolve_path(paths["reports_dir"]) / "transform_metrics.json", metrics)
    log.info(
        "transform done: %d train / %d replay ratings over %d weeks, %d movies (%d with overview)",
        metrics["train_ratings"],
        metrics["replay_ratings"],
        metrics["replay_weeks"],
        metrics["movies"],
        metrics["movies_with_overview"],
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (used by DVC and the MLproject); returns the exit code."""
    parser = argparse.ArgumentParser(description="Clean, enrich and split the interim data")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except Exception:  # noqa: BLE001
        log.exception("transform stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
