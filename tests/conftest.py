"""Shared pytest fixtures.

The fixtures write a tiny raw dataset that copies the real file formats, including
the problems we know about (a date in the TMDB id column, a duplicate TMDB id, an
empty overview, a title with a comma, an overview with a newline). That way the
tests run in seconds without needing the 25M ratings file.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

import pytest

from cinematch.utils.config import get_spark

CUTOFF = "2019-01-01"


def ts(date_str: str) -> int:
    return int(datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


# (userId, movieId, rating, date) - 2019 rows land in three different weeks
RATINGS = [
    (1, 1, 4.0, "2018-03-01"),
    (1, 2, 3.5, "2018-03-02"),
    (2, 1, 5.0, "2018-06-10"),
    (2, 3, 2.0, "2018-07-01"),
    (3, 2, 4.5, "2018-12-31"),
    (3, 3, 1.0, "2018-11-20"),
    (1, 3, 4.0, "2019-01-02"),  # week of 2018-12-31 (Mon)
    (2, 2, 3.0, "2019-01-08"),  # week of 2019-01-07
    (4, 1, 5.0, "2019-01-15"),  # new user, week of 2019-01-14
    (4, 5, 4.0, "2019-01-16"),  # new movie (never rated before cutoff)
]

MOVIES = [
    (1, "Toy Story (1995)", "Adventure|Animation|Children|Comedy|Fantasy"),
    (2, "Jumanji (1995)", "Adventure|Children|Fantasy"),
    (3, "American President, The (1995)", "Comedy|Drama|Romance"),
    (4, '"Great Performances" Cats (1998)', "(no genres listed)"),
    (5, "Heat (1995)", "Action|Crime|Thriller"),
]

LINKS = [
    (1, "0114709", "862"),
    (2, "0113497", "8844"),
    (3, "0112346", "9087"),
    (4, "0000001", ""),  # no TMDB match
    (5, "0113277", "949"),
]

TMDB_HEADER = [
    "adult", "belongs_to_collection", "budget", "genres", "homepage", "id", "imdb_id",
    "original_language", "original_title", "overview", "popularity", "poster_path",
    "production_companies", "production_countries", "release_date", "revenue", "runtime",
    "spoken_languages", "status", "tagline", "title", "video", "vote_average", "vote_count",
]  # fmt: skip


def tmdb_row(tmdb_id, title, overview, release="1995-10-30", popularity="21.9", votes="5415"):
    row = dict.fromkeys(TMDB_HEADER, "")
    row.update(
        {
            "id": tmdb_id,
            "title": title,
            "overview": overview,
            "release_date": release,
            "popularity": popularity,
            "vote_count": votes,
            "vote_average": "7.7",
            "original_language": "en",
            "genres": "[{'id': 16, 'name': 'Animation'}]",
            "runtime": "81.0",
        }
    )
    return [row[c] for c in TMDB_HEADER]


TMDB = [
    tmdb_row("862", "Toy Story", 'Led by Woody, Andy\'s toys live happily.\nThen "Buzz" arrives.'),
    tmdb_row("8844", "Jumanji", "Siblings find a magical board game."),
    tmdb_row("9087", "The American President", "   "),  # blank overview
    tmdb_row("949", "Heat", "A group of professional bank robbers."),
    tmdb_row("1997-08-20", "Broken Row", "this row is shifted", popularity="abc"),  # bad id
    tmdb_row("8844", "Jumanji", "duplicate entry"),  # duplicate id
]


def write_csv(path: Path, header: list[str], rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def make_raw(root: Path, ratings=None) -> None:
    rows = ratings if ratings is not None else RATINGS
    write_csv(
        root / "raw/ml/ratings.csv",
        ["userId", "movieId", "rating", "timestamp"],
        [(u, m, r, ts(d)) for u, m, r, d in rows],
    )
    write_csv(root / "raw/ml/movies.csv", ["movieId", "title", "genres"], MOVIES)
    write_csv(root / "raw/ml/links.csv", ["movieId", "imdbId", "tmdbId"], LINKS)
    write_csv(root / "raw/tmdb/movies_metadata.csv", TMDB_HEADER, TMDB)


def make_params(root: Path) -> dict:
    return {
        "paths": {
            "raw_ratings": str(root / "raw/ml/ratings.csv"),
            "raw_movies": str(root / "raw/ml/movies.csv"),
            "raw_links": str(root / "raw/ml/links.csv"),
            "raw_tmdb": str(root / "raw/tmdb/movies_metadata.csv"),
            "interim_dir": str(root / "interim"),
            "processed_dir": str(root / "processed"),
            "replay_dir": str(root / "replay"),
            "reports_dir": str(root / "reports"),
        },
        "data": {"cutoff_date": CUTOFF},
        "spark": {"master": "local[2]", "driver_memory": "1g", "shuffle_partitions": 4},
        # the toy data has 1 bad id out of 6, so loosen the "mostly" thresholds
        "validation": {
            "min_timestamp": "1995-01-01",
            "tmdb_id_numeric_mostly": 0.8,
            "tmdb_overview_mostly": 0.5,
            "links_tmdb_mostly": 0.5,
        },
    }


@pytest.fixture(scope="session")
def spark():
    session = get_spark(
        "cinematch-tests",
        {"master": "local[2]", "driver_memory": "1g", "shuffle_partitions": 4, "timezone": "UTC"},
    )
    yield session
    session.stop()


@pytest.fixture()
def workdir(tmp_path):
    make_raw(tmp_path)
    return tmp_path


@pytest.fixture()
def params(workdir):
    return make_params(workdir)
