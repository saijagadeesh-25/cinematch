"""Spark MLlib ALS (explicit ratings) and conversion of its factors to NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.sql import DataFrame

from cinematch.train.scoring import IdIndex


def build_als(als_params: dict[str, Any]) -> ALS:
    return ALS(
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
        rank=int(als_params.get("rank", 64)),
        regParam=float(als_params.get("reg_param", 0.05)),
        maxIter=int(als_params.get("max_iter", 15)),
        seed=int(als_params.get("seed", 42)),
        implicitPrefs=False,
        nonnegative=bool(als_params.get("nonnegative", False)),
        coldStartStrategy="drop",  # unseen users/items get no prediction instead of NaN
        checkpointInterval=5,  # cuts lineage; needs spark.sparkContext.setCheckpointDir
    )


def fit_als(ratings: DataFrame, als_params: dict[str, Any]) -> ALSModel:
    return build_als(als_params).fit(ratings.select("userId", "movieId", "rating"))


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
    user_ids, user_mat = _collect_factors(model.userFactors)
    item_ids, item_mat = _collect_factors(model.itemFactors)
    return FactorModel(IdIndex(user_ids), user_mat, IdIndex(item_ids), item_mat)
