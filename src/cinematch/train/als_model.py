"""Spark MLlib ALS and conversion of its factors to NumPy.

Two modes (als.implicit_prefs in params.yaml):
  explicit - fits the rating values (good RMSE, but tends to rank obscure movies first)
  implicit - fits *which* movies a user rated, weighted by how much they liked them
             (Hu, Koren & Volinsky 2008); built for top-k ranking
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from cinematch.train.scoring import IdIndex


def build_als(als_params: dict[str, Any]) -> ALS:
    """A Spark ALS estimator configured from the als: params."""
    return ALS(
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
        rank=int(als_params.get("rank", 64)),
        regParam=float(als_params.get("reg_param", 0.05)),
        maxIter=int(als_params.get("max_iter", 15)),
        seed=int(als_params.get("seed", 42)),
        implicitPrefs=bool(als_params.get("implicit_prefs", False)),
        alpha=float(als_params.get("alpha", 1.0)),  # confidence weight, implicit mode only
        nonnegative=bool(als_params.get("nonnegative", False)),
        coldStartStrategy="drop",  # unseen users/items get no prediction instead of NaN
        checkpointInterval=5,  # cuts lineage; needs spark.sparkContext.setCheckpointDir
    )


def prepare_ratings(ratings: DataFrame, als_params: dict[str, Any]) -> DataFrame:
    """In implicit mode, centre the ratings (default at 3.0).

    Spark's implicit ALS treats r > 0 as "liked" and r <= 0 as "not liked", with
    confidence 1 + alpha * |r|. Centring makes a 1-star rating a confident dislike
    instead of counting it as a positive interaction.
    """
    df = ratings.select("userId", "movieId", "rating")
    if als_params.get("implicit_prefs", False):
        center = float(als_params.get("implicit_center", 3.0))
        df = df.withColumn("rating", F.col("rating") - F.lit(center))
    return df


def fit_als(ratings: DataFrame, als_params: dict[str, Any]) -> ALSModel:
    """Fit ALS on the ratings (turned into implicit preferences when configured)."""
    return build_als(als_params).fit(prepare_ratings(ratings, als_params))


@dataclass
class FactorModel:
    """User and item latent factors pulled out of Spark."""

    users: IdIndex
    user_factors: np.ndarray  # (n_users, rank) float32
    items: IdIndex
    item_factors: np.ndarray  # (n_items, rank) float32

    def score_fn(self, user_rows: np.ndarray) -> np.ndarray:
        """Predicted ratings for the given user rows against every item."""
        return self.user_factors[user_rows] @ self.item_factors.T  # float32, (batch, n_items)


def _collect_factors(df: DataFrame) -> tuple[np.ndarray, np.ndarray]:
    pdf = df.orderBy("id").toPandas()
    ids = pdf["id"].to_numpy(np.int64)
    mat = np.vstack(pdf["features"].to_numpy()).astype(np.float32) if len(pdf) else np.zeros((0, 0))
    return ids, mat


def to_factor_model(model: ALSModel) -> FactorModel:
    """Collect the user and movie factors from Spark into numpy."""
    user_ids, user_mat = _collect_factors(model.userFactors)
    item_ids, item_mat = _collect_factors(model.itemFactors)
    return FactorModel(IdIndex(user_ids), user_mat, IdIndex(item_ids), item_mat)


def restrict_items(factors: FactorModel, allowed: set[int]) -> FactorModel:
    """Keep only candidate movies in `allowed` (e.g. at least N training ratings).

    Movies with a handful of ratings have noisy factors and otherwise end up at the top
    of many lists. The same restriction is saved with the model and used when serving.
    """
    keep = np.array([int(i) in allowed for i in factors.items.ids], dtype=bool)
    return FactorModel(
        users=factors.users,
        user_factors=factors.user_factors,
        items=IdIndex(factors.items.ids[keep]),
        item_factors=factors.item_factors[keep],
    )


def candidate_items(item_counts: dict[int, int], min_ratings: int) -> set[int]:
    """Movies with at least `min_ratings` ratings - the only ones ALS may recommend."""
    return {item for item, n in item_counts.items() if n >= min_ratings}
