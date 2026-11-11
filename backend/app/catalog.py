"""Movie catalogue (data/serving/movies.parquet) and users' training history.

Both are produced by the serving_store DVC stage and loaded once at startup.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from app.errors import StoreUnavailableError
from app.schemas import Movie

log = logging.getLogger("cinematch.backend.catalog")
POSTER_BASE = "https://image.tmdb.org/t/p/w342"


class Catalog:
    """The movie catalogue (data/serving/movies.parquet) held in memory for lookups and title
    search.
    """

    def __init__(self, serving_dir: Path):
        path = serving_dir / "movies.parquet"
        if not path.exists():
            raise StoreUnavailableError(
                f"{path} not found - run `dvc repro serving_store` before starting the backend"
            )
        df = pd.read_parquet(path)
        df["title_lower"] = df["title"].str.lower()
        self._df = df.set_index("movieId", drop=False)
        self._popular = df.sort_values(["n_ratings", "avg_rating"], ascending=False)["movieId"]
        log.info("catalogue loaded: %d movies", len(df))

    def __len__(self) -> int:
        return len(self._df)

    def __contains__(self, movie_id: int) -> bool:
        return int(movie_id) in self._df.index

    def get(self, movie_id: int) -> Movie | None:
        """One movie by id, or None if it is not in the catalogue."""
        if movie_id not in self:
            return None
        return _to_movie(self._df.loc[int(movie_id)])

    def many(self, movie_ids: list[int]) -> dict[int, Movie]:
        """Movies by id as {id: Movie}; unknown ids are left out."""
        known = [m for m in movie_ids if m in self]
        return {int(m): _to_movie(row) for m, row in self._df.loc[known].iterrows()}

    def search(self, query: str, limit: int, genre: str | None = None) -> tuple[list[Movie], int]:
        """Movies whose title contains `query` (case-insensitive), optionally in one genre.

        Returns (first `limit` matches, most rated first; total number of matches).
        """
        q = query.strip().lower()
        df = self._df
        if q:
            df = df[df["title_lower"].str.contains(q, regex=False)]
        if genre:
            df = df[df["genres"].apply(lambda g: genre in list(g))]
        total = len(df)
        df = df.sort_values("n_ratings", ascending=False).head(limit)
        return [_to_movie(row) for _, row in df.iterrows()], total

    def popular(self, limit: int, exclude: set[int] | None = None) -> list[Movie]:
        """The `limit` most-rated movies (ties by average rating), skipping the ids in `exclude`."""
        exclude = exclude or set()
        ids = [int(m) for m in self._popular if int(m) not in exclude][:limit]
        return [_to_movie(self._df.loc[m]) for m in ids]

    def genres(self) -> list[str]:
        """All genre names in the catalogue, sorted."""
        return sorted({g for gs in self._df["genres"] for g in gs})


def _to_movie(row: pd.Series) -> Movie:
    def clean(value):
        return None if value is None or (isinstance(value, float) and np.isnan(value)) else value

    year, avg = clean(row.get("year")), clean(row.get("avg_rating"))
    poster = clean(row.get("poster_path"))
    return Movie(
        movie_id=int(row["movieId"]),
        title=str(row["title"]),
        year=int(year) if year is not None else None,
        genres=[str(g) for g in row["genres"]] if row["genres"] is not None else [],
        overview=clean(row.get("overview")),
        poster_url=f"{POSTER_BASE}{poster}" if poster else None,
        n_ratings=int(row.get("n_ratings", 0) or 0),
        avg_rating=float(avg) if avg is not None else None,
    )


class UserHistory:
    """MovieLens users' training ratings in CSR form (user_history.npz)."""

    def __init__(self, serving_dir: Path):
        path = serving_dir / "user_history.npz"
        if not path.exists():
            raise StoreUnavailableError(f"{path} not found - run `dvc repro serving_store`")
        data = np.load(path)
        self.user_ids = data["user_ids"]
        self.indptr = data["indptr"]
        self.movie_ids = data["movie_ids"]
        self.ratings_x2 = data["ratings_x2"]
        log.info("history loaded: %d users, %d ratings", len(self.user_ids), len(self.movie_ids))

    def __len__(self) -> int:
        return len(self.user_ids)

    def __contains__(self, user_id: int) -> bool:
        i = np.searchsorted(self.user_ids, user_id)
        return bool(i < len(self.user_ids) and self.user_ids[i] == user_id)

    def get(self, user_id: int) -> dict[int, float]:
        """A MovieLens user's training ratings as {movie_id: rating}; {} for an unknown user."""
        i = np.searchsorted(self.user_ids, user_id)
        if i >= len(self.user_ids) or self.user_ids[i] != user_id:
            return {}
        lo, hi = self.indptr[i], self.indptr[i + 1]
        return {
            int(m): float(r) / 2.0 for m, r in zip(self.movie_ids[lo:hi], self.ratings_x2[lo:hi])
        }

    def sample_users(self, n: int = 5) -> list[int]:
        """A few real MovieLens ids with a decent history, for the UI's examples."""
        sizes = np.diff(self.indptr)
        ok = np.where((sizes >= 50) & (sizes <= 400))[0]
        return [int(self.user_ids[i]) for i in ok[:n]]
