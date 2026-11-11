"""Popularity baseline (also the cold-start fallback for users with no history).

Movies are ranked by a Bayesian average:

    score = (v / (v + m)) * R + (m / (v + m)) * C

v = number of ratings of the movie, R = its mean rating, C = mean rating over all
movies, m = prior_votes. A movie with three 5-star ratings no longer beats one with
thousands of 4.3s, because its score is pulled towards C until it has enough votes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


@dataclass
class PopularityModel:
    """Movies ranked by Bayesian average rating - the baseline and the fallback for unknown
    users.
    """
    item_ids: np.ndarray  # movieIds, sorted by score (best first)
    scores: np.ndarray  # Bayesian average rating, same order
    counts: np.ndarray  # number of ratings, same order
    global_mean: float
    prior_votes: int

    def recommend(self, seen: set[int], k: int) -> list[int]:
        """Top k movies the user hasn't rated yet.

        The ranking is the same for everyone, so we just walk down the sorted list -
        no need to build a (users x items) score matrix.
        """
        out: list[int] = []
        for item in self.item_ids:
            if int(item) not in seen:
                out.append(int(item))
                if len(out) == k:
                    break
        return out

    def predict_rating(self, movie_ids: np.ndarray) -> np.ndarray:
        """Rating prediction for RMSE: the movie's Bayesian average, or C if unseen."""
        lookup = dict(zip(self.item_ids.tolist(), self.scores.tolist()))
        return np.array([lookup.get(int(m), self.global_mean) for m in movie_ids])

    def counts_by_item(self) -> dict[int, int]:
        """Number of ratings per movie."""
        return dict(zip(self.item_ids.tolist(), self.counts.tolist()))


def fit_popularity(ratings: DataFrame, prior_votes: int = 50) -> PopularityModel:
    """Bayesian average v/(v+m)*R + m/(v+m)*C per movie, best first (m = prior_votes)."""
    stats = ratings.groupBy("movieId").agg(F.count("*").alias("v"), F.avg("rating").alias("R"))
    pdf: pd.DataFrame = stats.toPandas()
    if pdf.empty:
        raise ValueError("cannot fit popularity model on an empty ratings table")
    global_mean = float((pdf["R"] * pdf["v"]).sum() / pdf["v"].sum())
    m = float(prior_votes)
    pdf["score"] = (pdf["v"] / (pdf["v"] + m)) * pdf["R"] + (m / (pdf["v"] + m)) * global_mean
    pdf = pdf.sort_values(["score", "v"], ascending=False, kind="stable")
    return PopularityModel(
        item_ids=pdf["movieId"].to_numpy(np.int64),
        scores=pdf["score"].to_numpy(np.float64),
        counts=pdf["v"].to_numpy(np.int64),
        global_mean=global_mean,
        prior_votes=prior_votes,
    )
