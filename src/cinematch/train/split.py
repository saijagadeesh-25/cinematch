"""Train/validation split and deterministic user sampling for experiments."""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

_HASH_BUCKETS = 1_000_000


def sample_users(ratings: DataFrame, fraction: float, seed: int = 42) -> DataFrame:
    """Keep all ratings of a fixed subset of users (~fraction of them).

    Uses a hash of userId instead of random sampling, so the same users are picked
    on every run and on every machine - grid runs stay comparable.
    """
    if fraction >= 1.0:
        return ratings
    if fraction <= 0:
        raise ValueError("user fraction must be > 0")
    bucket = F.pmod(F.xxhash64(F.col("userId"), F.lit(seed)), F.lit(_HASH_BUCKETS))
    return ratings.filter(bucket < int(fraction * _HASH_BUCKETS))


def temporal_split(ratings: DataFrame, val_start: str) -> tuple[DataFrame, DataFrame]:
    """Ratings before val_start -> train, ratings on/after it -> validation.

    Splitting by time (not at random) mirrors production: the model only ever sees
    the past and is judged on what users did next.
    """
    cutoff = F.unix_timestamp(F.lit(val_start), "yyyy-MM-dd")
    return ratings.filter(F.col("timestamp") < cutoff), ratings.filter(F.col("timestamp") >= cutoff)
