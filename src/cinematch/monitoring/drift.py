"""Drift statistics between the training data (reference) and a new batch of ratings.

PSI (population stability index) compares two distributions over the same bins:

    PSI = sum_i (actual_i - expected_i) * ln(actual_i / expected_i)

Rule of thumb used in industry: < 0.1 no shift, 0.1-0.2 moderate, > 0.2 significant.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RATING_BINS = [x / 2 for x in range(1, 11)]  # 0.5 .. 5.0
EPS = 1e-4


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """PSI between two count (or probability) vectors of the same length."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    if e.shape != a.shape or e.sum() <= 0 or a.sum() <= 0:
        raise ValueError("psi needs two non-empty vectors of the same length")
    e = np.clip(e / e.sum(), EPS, None)
    a = np.clip(a / a.sum(), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def rating_counts(ratings: pd.Series | np.ndarray) -> np.ndarray:
    """Counts per half-star bin (index 0 = 0.5 stars ... 9 = 5.0 stars)."""
    idx = np.round(np.asarray(ratings, dtype=float) * 2).astype(int) - 1
    idx = idx[(idx >= 0) & (idx < 10)]
    return np.bincount(idx, minlength=10)


def genre_counts(movie_ids: np.ndarray, movie_genres: dict[int, list[str]], genres: list[str]):
    """How many ratings fall on each genre (a movie with 3 genres counts for all 3)."""
    per_movie = pd.Series(movie_ids).value_counts()
    counts = dict.fromkeys(genres, 0)
    for movie_id, n in per_movie.items():
        for g in movie_genres.get(int(movie_id), []):
            if g in counts:
                counts[g] += int(n)
    return np.array([counts[g] for g in genres], dtype=float)


def build_reference(serving_dir: Path) -> dict[str, Any]:
    """Training-data profile, computed from the serving store (no Spark needed)."""
    hist = np.load(serving_dir / "user_history.npz")
    movies = pd.read_parquet(serving_dir / "movies.parquet", columns=["movieId", "genres"])
    movie_genres = {int(m): [str(g) for g in gs] for m, gs in zip(movies.movieId, movies.genres)}
    genres = sorted({g for gs in movie_genres.values() for g in gs})
    ratings_x2 = hist["ratings_x2"]
    rating_hist = np.bincount(ratings_x2.astype(int) - 1, minlength=10)[:10]
    return {
        "source_mtime": (serving_dir / "user_history.npz").stat().st_mtime,
        "n_ratings": int(len(ratings_x2)),
        "mean_rating": float(ratings_x2.mean() / 2),
        "rating_hist": rating_hist.tolist(),
        "genres": genres,
        "genre_hist": genre_counts(hist["movie_ids"], movie_genres, genres).tolist(),
    }


def load_reference(serving_dir: Path, cache: Path) -> dict[str, Any]:
    """Reference profile, recomputed only when the serving store changes."""
    mtime = (serving_dir / "user_history.npz").stat().st_mtime
    if cache.exists():
        ref = json.loads(cache.read_text())
        if ref.get("source_mtime") == mtime:
            return ref
    ref = build_reference(serving_dir)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(ref))
    return ref
