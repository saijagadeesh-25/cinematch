"""Great Expectations suites for every table we ingest.

Each expectation carries meta={"severity": ...}:
  - "critical": the pipeline must stop if this fails (bad data would poison training)
  - "warning":  logged and reported, the transform stage cleans these rows up

The same suites are reused later for the weekly replay batches.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import great_expectations.expectations as gxe

CRITICAL = {"severity": "critical"}
WARNING = {"severity": "warning"}

VALID_RATINGS = [x / 2 for x in range(1, 11)]  # 0.5, 1.0, ..., 5.0


def _epoch(date_str: str) -> int:
    return int(datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def ratings_suite(vcfg: dict[str, Any]) -> list:
    """Great Expectations checks for ratings (ids, rating set, timestamps, row count)."""
    now = int(datetime.now(tz=timezone.utc).timestamp())
    return [
        gxe.ExpectTableRowCountToBeBetween(min_value=1, meta=CRITICAL),
        *[
            gxe.ExpectColumnValuesToNotBeNull(column=c, meta=CRITICAL)
            for c in ("userId", "movieId", "rating", "timestamp")
        ],
        gxe.ExpectColumnValuesToBeInSet(column="rating", value_set=VALID_RATINGS, meta=CRITICAL),
        gxe.ExpectColumnValuesToBeBetween(
            column="timestamp",
            min_value=_epoch(vcfg.get("min_timestamp", "1995-01-01")),
            max_value=now,
            meta=CRITICAL,
        ),
        gxe.ExpectCompoundColumnsToBeUnique(column_list=["userId", "movieId"], meta=CRITICAL),
    ]


def movies_suite(vcfg: dict[str, Any]) -> list:
    """Checks for movies (ids unique and not null, titles, genres)."""
    return [
        gxe.ExpectTableRowCountToBeBetween(min_value=1, meta=CRITICAL),
        gxe.ExpectColumnValuesToNotBeNull(column="movieId", meta=CRITICAL),
        gxe.ExpectColumnValuesToBeUnique(column="movieId", meta=CRITICAL),
        gxe.ExpectColumnValuesToNotBeNull(column="title", meta=CRITICAL),
        # most titles end with "(1995)" - we parse the year from there
        gxe.ExpectColumnValuesToMatchRegex(
            column="title", regex=r"\(\d{4}\)\s*$", mostly=0.98, meta=WARNING
        ),
        gxe.ExpectColumnValuesToNotBeNull(column="genres", meta=WARNING),
    ]


def links_suite(vcfg: dict[str, Any]) -> list:
    """Checks for links (movieId unique, tmdbId mostly present)."""
    return [
        gxe.ExpectColumnValuesToNotBeNull(column="movieId", meta=CRITICAL),
        gxe.ExpectColumnValuesToBeUnique(column="movieId", meta=CRITICAL),
        gxe.ExpectColumnValuesToNotBeNull(
            column="tmdbId", mostly=vcfg.get("links_tmdb_mostly", 0.99), meta=WARNING
        ),
    ]


def tmdb_suite(vcfg: dict[str, Any]) -> list:
    """Checks for the TMDB metadata (ids mostly numeric, overviews mostly present)."""
    return [
        gxe.ExpectTableRowCountToBeBetween(min_value=1, meta=CRITICAL),
        gxe.ExpectColumnValuesToNotBeNull(column="id", meta=CRITICAL),
        # known issue: a few rows in movies_metadata.csv have a date in the id column
        gxe.ExpectColumnValuesToMatchRegex(
            column="id",
            regex=r"^[0-9]+$",
            mostly=vcfg.get("tmdb_id_numeric_mostly", 0.999),
            meta=WARNING,
        ),
        gxe.ExpectColumnValuesToBeUnique(column="id", mostly=0.99, meta=WARNING),
        gxe.ExpectColumnValuesToNotBeNull(
            column="overview", mostly=vcfg.get("tmdb_overview_mostly", 0.95), meta=WARNING
        ),
    ]


SUITES = {
    "ratings": ratings_suite,
    "movies": movies_suite,
    "links": links_suite,
    "tmdb": tmdb_suite,
}
