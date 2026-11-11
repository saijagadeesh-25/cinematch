"""Stage 1 - ingest.

Reads the raw CSV files (MovieLens 25M + TMDB metadata from Kaggle) with explicit
schemas and writes them to data/interim as Parquet. Nothing is cleaned here on
purpose: the validate stage should see the data exactly as it arrived.

Run:  python -m cinematch.ingest.ingest --params params.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import types as T

from cinematch.utils.config import get_spark, load_params, resolve_path, write_json
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.ingest")

RATINGS_SCHEMA = T.StructType(
    [
        T.StructField("userId", T.IntegerType(), True),
        T.StructField("movieId", T.IntegerType(), True),
        T.StructField("rating", T.DoubleType(), True),
        T.StructField("timestamp", T.LongType(), True),
    ]
)

MOVIES_SCHEMA = T.StructType(
    [
        T.StructField("movieId", T.IntegerType(), True),
        T.StructField("title", T.StringType(), True),
        T.StructField("genres", T.StringType(), True),
    ]
)

# imdbId is kept as a string so the leading zeros survive (e.g. 0114709).
LINKS_SCHEMA = T.StructType(
    [
        T.StructField("movieId", T.IntegerType(), True),
        T.StructField("imdbId", T.StringType(), True),
        T.StructField("tmdbId", T.IntegerType(), True),
    ]
)

# Only the TMDB columns we actually use downstream. Everything stays a string at
# this point because a few rows in movies_metadata.csv are shifted/broken.
TMDB_COLUMNS = [
    "id",
    "imdb_id",
    "title",
    "overview",
    "genres",
    "release_date",
    "original_language",
    "popularity",
    "vote_average",
    "vote_count",
    "runtime",
    "poster_path",
]


def read_csv(spark: SparkSession, path: str, schema: T.StructType | None = None) -> DataFrame:
    """Read a CSV with a header. Without a schema every column is read as a string.

    MovieLens writes a quote inside a quoted field as "" (RFC 4180), while Spark's
    default escape char is a backslash - so escape='"' is needed or titles like
    "Great Performances" Cats keep their raw quotes.
    """
    reader = spark.read.option("header", True).option("escape", '"').option("mode", "PERMISSIVE")
    if schema is not None:
        reader = reader.schema(schema)
    return reader.csv(path)


def read_tmdb(spark: SparkSession, path: str) -> DataFrame:
    """movies_metadata.csv has overviews with commas, quotes and newlines inside them."""
    df = (
        spark.read.option("header", True)
        .option("multiLine", True)
        .option("escape", '"')
        .option("mode", "PERMISSIVE")
        .csv(path)
    )
    missing = [c for c in TMDB_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"TMDB metadata is missing expected columns: {missing}")
    return df.select(*TMDB_COLUMNS)


def write_table(spark: SparkSession, df: DataFrame, out_path: str, name: str) -> dict[str, Any]:
    """Write one table to Parquet and return row count + timing for the metrics file."""
    start = time.perf_counter()
    df.write.mode("overwrite").parquet(out_path)
    rows = spark.read.parquet(out_path).count()  # cheap: comes from parquet footers
    seconds = time.perf_counter() - start
    rate = rows / seconds if seconds > 0 else 0.0
    log.info("%-14s %12d rows in %7.2fs  (%.0f rows/s) -> %s", name, rows, seconds, rate, out_path)
    return {"rows": rows, "seconds": round(seconds, 3), "rows_per_sec": round(rate, 1)}


def run(params: dict[str, Any]) -> dict[str, Any]:
    """Ingest all raw sources into data/interim. Returns the metrics dict."""
    paths = params["paths"]
    spark = get_spark("cinematch-ingest", params.get("spark"))
    interim = resolve_path(paths["interim_dir"])
    interim.mkdir(parents=True, exist_ok=True)

    sources = {
        "ratings": (paths["raw_ratings"], RATINGS_SCHEMA),
        "movies": (paths["raw_movies"], MOVIES_SCHEMA),
        "links": (paths["raw_links"], LINKS_SCHEMA),
    }

    for name, (raw, _) in list(sources.items()) + [("tmdb", (paths["raw_tmdb"], None))]:
        if not resolve_path(raw).exists():
            raise FileNotFoundError(f"raw input for '{name}' not found: {resolve_path(raw)}")

    total_start = time.perf_counter()
    tables: dict[str, Any] = {}
    for name, (raw, schema) in sources.items():
        df = read_csv(spark, str(resolve_path(raw)), schema)
        tables[name] = write_table(spark, df, str(interim / name), name)

    tmdb = read_tmdb(spark, str(resolve_path(paths["raw_tmdb"])))
    tables["tmdb"] = write_table(spark, tmdb, str(interim / "tmdb"), "tmdb")

    total_seconds = time.perf_counter() - total_start
    total_rows = sum(t["rows"] for t in tables.values())
    metrics = {
        "tables": tables,
        "total_rows": total_rows,
        "total_seconds": round(total_seconds, 3),
        "total_rows_per_sec": round(total_rows / total_seconds, 1) if total_seconds else 0.0,
    }
    write_json(resolve_path(paths["reports_dir"]) / "ingest_metrics.json", metrics)
    log.info("ingest finished: %d rows in %.1fs", total_rows, total_seconds)
    return metrics


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (used by DVC and the MLproject); returns the exit code."""
    parser = argparse.ArgumentParser(description="Ingest raw CSVs into Parquet (data/interim)")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except Exception:  # noqa: BLE001 - we want the full traceback in the log, then a non-zero exit
        log.exception("ingest stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
