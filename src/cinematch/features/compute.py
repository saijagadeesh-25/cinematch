"""Feature definitions as code - the ONE place user and movie features are computed.

Used by the `features` DVC stage (offline store, training), by the weekly replay
(fresh values for the online store) and - through an identical copy in the backend -
for app profiles, whose ratings live in the app database. A test keeps the copy equal.

Plain numpy: no Spark. Ids are mapped with direct array indexing (no sorting) and the
data is never copied when nothing is filtered, so all 25M ratings fit in about 1.5 GB.

User features (entity `user`, key userId)
  user_n_ratings          ratings given
  user_mean_rating        average rating
  user_rating_std         spread of their ratings (0 for a single rating)
  user_liked_share        share of ratings >= liked_threshold
  user_days_active        days between first and last rating
  user_ratings_recent     ratings in the `recent_days` before as_of
  user_top_genres         their `top_genres` most-rated genres, most-rated first

Movie features (entity `movie`, key movieId)
  movie_n_ratings, movie_mean_rating, movie_liked_share, movie_ratings_recent
  movie_bayes_rating      (n * mean + w * global_mean) / (n + w): a mean that does not
                          trust a movie with three 5-star ratings over one with 10,000
  movie_popularity_rank   1 = most rated

Every row carries `event_timestamp` = as_of (the moment the values are valid for), which
is what Feast uses for point-in-time correct lookups.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

USER_FEATURES = ["user_n_ratings", "user_mean_rating", "user_rating_std", "user_liked_share",
                 "user_days_active", "user_ratings_recent", "user_top_genres"]  # fmt: skip
MOVIE_FEATURES = ["movie_n_ratings", "movie_mean_rating", "movie_bayes_rating",
                  "movie_liked_share", "movie_ratings_recent", "movie_popularity_rank"]  # fmt: skip
DAY = 86_400


@dataclass(frozen=True)
class FeatureConfig:
    """Settings of the feature definitions (the features: section of params.yaml)."""
    recent_days: int = 28
    top_genres: int = 3
    bayes_prior_weight: float = 50.0
    liked_threshold: float = 4.0

    @classmethod
    def from_params(cls, params: dict) -> "FeatureConfig":
        """Build the config from the loaded params.yaml dictionary."""
        f = params.get("features") or {}
        return cls(recent_days=int(f.get("recent_days", 28)),
                   top_genres=int(f.get("top_genres", 3)),
                   bayes_prior_weight=float(f.get("bayes_prior_weight", 50.0)),
                   liked_threshold=float(f.get("liked_threshold", 4.0)))  # fmt: skip


DENSE_LIMIT = 50_000_000  # ids below this are grouped with a lookup array, not a sort


def _group(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct keys (sorted) and each row's index into them."""
    if keys.size and 0 <= keys.min() and keys.max() < DENSE_LIMIT:
        present = np.zeros(int(keys.max()) + 1, dtype=bool)
        present[keys] = True
        uniq = np.flatnonzero(present)
        lookup = np.zeros(present.size, dtype=np.int32)
        lookup[uniq] = np.arange(uniq.size, dtype=np.int32)
        return uniq.astype(np.int64), lookup[keys]
    uniq, inverse = np.unique(keys, return_inverse=True)
    return uniq.astype(np.int64), inverse.astype(np.int32)


def _until(ratings: pd.DataFrame, as_of_unix: int) -> pd.DataFrame:
    """Ratings at or before as_of - without copying when nothing is cut off."""
    keep = ratings["timestamp"].to_numpy() <= as_of_unix
    return ratings if keep.all() else ratings[keep]


def _stats(idx: np.ndarray, n_groups: int, ratings: np.ndarray, ts: np.ndarray,
           as_of_unix: int, cfg: FeatureConfig) -> dict[str, np.ndarray]:  # fmt: skip
    n = np.bincount(idx, minlength=n_groups).astype(np.int64)
    ratings = ratings.astype(np.float64, copy=False)
    total = np.bincount(idx, weights=ratings, minlength=n_groups)
    mean = total / n
    sq = np.bincount(idx, weights=np.square(ratings), minlength=n_groups)
    var = np.maximum(sq / n - mean * mean, 0.0)  # population variance, clipped for rounding
    liked = np.bincount(idx, weights=(ratings >= cfg.liked_threshold), minlength=n_groups)
    recent = np.bincount(idx, weights=(ts > as_of_unix - cfg.recent_days * DAY),
                         minlength=n_groups)  # fmt: skip
    return {"n": n, "mean": mean, "std": np.sqrt(var), "liked": liked / n,
            "recent": recent.astype(np.int64)}  # fmt: skip


def _as_of(ratings: pd.DataFrame, as_of: datetime | None) -> datetime:
    if as_of is not None:
        return as_of.astimezone(timezone.utc)
    if ratings.empty:
        raise ValueError("no ratings and no as_of time")
    return datetime.fromtimestamp(int(ratings["timestamp"].max()), tz=timezone.utc)


def user_features(ratings: pd.DataFrame, movie_genres: pd.Series,
                  as_of: datetime | None = None, cfg: FeatureConfig = FeatureConfig()
                  ) -> pd.DataFrame:  # fmt: skip
    """ratings: userId, movieId, rating, timestamp (unix seconds).
    movie_genres: genre list per movieId (index). Ratings after as_of are ignored."""
    as_of = _as_of(ratings, as_of)
    as_of_unix = int(as_of.timestamp())
    ratings = _until(ratings, as_of_unix)
    cols = ["userId", *USER_FEATURES, "event_timestamp"]
    if ratings.empty:
        return pd.DataFrame(columns=cols)
    users, idx = _group(ratings["userId"].to_numpy())
    r = ratings["rating"].to_numpy()
    ts = ratings["timestamp"].to_numpy()
    s = _stats(idx, len(users), r, ts, as_of_unix, cfg)
    first = np.full(len(users), np.iinfo(np.int64).max)
    last = np.full(len(users), np.iinfo(np.int64).min)
    np.minimum.at(first, idx, ts)
    np.maximum.at(last, idx, ts)
    out = pd.DataFrame({
        "userId": users,
        "user_n_ratings": s["n"],
        "user_mean_rating": s["mean"].round(4),
        "user_rating_std": s["std"].round(4),
        "user_liked_share": s["liked"].round(4),
        "user_days_active": ((last - first) // DAY).astype(np.int64),
        "user_ratings_recent": s["recent"],
        "user_top_genres": _top_genres(idx, len(users), ratings["movieId"].to_numpy(),
                                       movie_genres, cfg.top_genres),  # fmt: skip
    })
    out["event_timestamp"] = pd.Timestamp(as_of)
    return out[cols]


def _top_genres(idx: np.ndarray, n_groups: int, movie_ids: np.ndarray, movie_genres: pd.Series,
                k: int) -> list[list[str]]:  # fmt: skip
    """Each user's k most-rated genres (ties: alphabetical), via one bincount per genre."""
    names = sorted({g for gs in movie_genres for g in (gs if gs is not None else [])})
    if not names or k <= 0:
        return [[] for _ in range(n_groups)]
    col = {g: i for i, g in enumerate(names)}
    # genre bitmask per movie, looked up per rating by movie id (unknown movie = no genres)
    known = np.asarray(movie_genres.index, dtype=np.int64)
    size = int(max(known.max(initial=0), movie_ids.max(initial=0))) + 1
    by_movie = np.zeros(size, dtype=np.int64)
    by_movie[known] = [sum(1 << col[g] for g in set(gs)) if gs is not None else 0
                       for gs in movie_genres]  # fmt: skip
    per_rating = by_movie[movie_ids]
    counts = np.stack([np.bincount(idx, weights=(per_rating >> i) & 1, minlength=n_groups)
                       for i in range(len(names))], axis=1)  # fmt: skip
    # sort by count desc, then name asc (names are already alphabetical -> stable sort)
    order = np.argsort(-counts, axis=1, kind="stable")[:, :k]
    top = []
    for row, cols in enumerate(order):
        top.append([names[c] for c in cols if counts[row, c] > 0])
    return top


def movie_features(ratings: pd.DataFrame, as_of: datetime | None = None,
                   cfg: FeatureConfig = FeatureConfig(), global_mean: float | None = None
                   ) -> pd.DataFrame:  # fmt: skip
    """global_mean: the prior for the Bayesian average. Pass the full-data mean when
    computing for a subset of movies, so the values match a full recompute exactly."""
    as_of = _as_of(ratings, as_of)
    as_of_unix = int(as_of.timestamp())
    ratings = _until(ratings, as_of_unix)
    cols = ["movieId", *MOVIE_FEATURES, "event_timestamp"]
    if ratings.empty:
        return pd.DataFrame(columns=cols)
    movies, idx = _group(ratings["movieId"].to_numpy())
    r = ratings["rating"].to_numpy()
    s = _stats(idx, len(movies), r, ratings["timestamp"].to_numpy(), as_of_unix, cfg)
    prior = float(r.mean(dtype=np.float64)) if global_mean is None else float(global_mean)
    w = cfg.bayes_prior_weight
    out = pd.DataFrame({
        "movieId": movies,
        "movie_n_ratings": s["n"],
        "movie_mean_rating": s["mean"].round(4),
        "movie_bayes_rating": ((s["n"] * s["mean"] + w * prior) / (s["n"] + w)).round(4),
        "movie_liked_share": s["liked"].round(4),
        "movie_ratings_recent": s["recent"],
    })
    # rank among the movies in this frame (1 = most rated; ties share the best rank)
    out["movie_popularity_rank"] = (
        out["movie_n_ratings"].rank(method="min", ascending=False).astype(np.int64))
    out["event_timestamp"] = pd.Timestamp(as_of)
    return out[cols]
