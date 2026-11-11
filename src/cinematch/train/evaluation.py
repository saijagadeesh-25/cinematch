"""Offline evaluation: ALS vs the popularity baseline on a time-based holdout.

Users in the validation window are split into
  warm - they have ratings before val_start, so ALS has a factor vector for them
  cold - no history before val_start; in production they get the popularity fallback

Reported model groups:
  als_warm, pop_warm  - the fair head-to-head comparison
  pop_cold            - what new users get today
  blended             - ALS for warm users + popularity for cold users (= the served system)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALSModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from cinematch.train.als_model import FactorModel
from cinematch.train.metrics import (
    catalogue_coverage,
    mean_popularity_percentile,
    popularity_percentiles,
    ranking_metrics,
)
from cinematch.train.popularity import PopularityModel, fit_popularity
from cinematch.train.scoring import recommend_batched
from cinematch.train.split import temporal_split
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.evaluation")


@dataclass
class EvalData:
    """Everything that stays fixed across ALS runs (so the grid search builds it once)."""

    train_df: DataFrame
    val_df: DataFrame
    users: list[int]  # evaluation users (have >= 1 liked movie in validation)
    relevant: dict[int, set[int]]  # liked movies in the validation window
    seen: dict[int, set[int]]  # movies rated before val_start (never recommended again)
    favourites: dict[int, list[int]]  # top-rated train movies, only for the sample report
    pop: PopularityModel
    pop_percentiles: dict[int, float]
    stats: dict[str, Any] = field(default_factory=dict)


def prepare_eval_data(ratings: DataFrame, params: dict[str, Any]) -> EvalData:
    """Split ratings in time (before / after train.val_start) and collect each user's liked
    movies in the evaluation weeks.
    """
    tcfg, ecfg = params["train"], params["eval"]
    threshold = float(ecfg.get("relevance_threshold", 4.0))
    spark = ratings.sparkSession

    train_df, val_df = temporal_split(ratings, tcfg["val_start"])
    train_df, val_df = train_df.cache(), val_df.cache()
    n_train, n_val = train_df.count(), val_df.count()
    if n_train == 0 or n_val == 0:
        raise ValueError(f"empty split: train={n_train} val={n_val} - check train.val_start")

    rel_pdf = (
        val_df.filter(F.col("rating") >= threshold)
        .groupBy("userId")
        .agg(F.collect_set("movieId").alias("liked"))
        .toPandas()
    )
    relevant = {
        int(u): {int(i) for i in liked} for u, liked in zip(rel_pdf["userId"], rel_pdf["liked"])
    }
    users = sorted(relevant)
    max_users = int(ecfg.get("max_eval_users", 0) or 0)
    if max_users and len(users) > max_users:
        rng = np.random.default_rng(int(ecfg.get("seed", 42)))
        users = sorted(int(u) for u in rng.choice(users, size=max_users, replace=False))
        relevant = {u: relevant[u] for u in users}

    users_df = spark.createDataFrame(pd.DataFrame({"userId": np.array(users, dtype=np.int32)}))
    hist = (
        train_df.join(F.broadcast(users_df), "userId")
        .select("userId", "movieId", "rating")
        .toPandas()
    )
    seen = {int(u): set(g.movieId.tolist()) for u, g in hist.groupby("userId")}
    top = hist[hist.rating >= 4.5].sort_values(["userId", "rating"], ascending=[True, False])
    favourites = {int(u): g.movieId.head(5).tolist() for u, g in top.groupby("userId")}

    pop = fit_popularity(train_df, int(params.get("popularity", {}).get("prior_votes", 50)))
    stats = {
        "train_ratings": n_train,
        "val_ratings": n_val,
        "eval_users": len(users),
        "eval_users_cold": sum(1 for u in users if u not in seen),
    }
    log.info(
        "eval data ready: %d train / %d val ratings, %d eval users (%d cold)",
        n_train,
        n_val,
        stats["eval_users"],
        stats["eval_users_cold"],
    )
    return EvalData(
        train_df=train_df,
        val_df=val_df,
        users=users,
        relevant=relevant,
        seen=seen,
        favourites=favourites,
        pop=pop,
        pop_percentiles=popularity_percentiles(pop.counts_by_item()),
        stats=stats,
    )


def _rmse(als_model: ALSModel, pop: PopularityModel, val_df: DataFrame) -> dict[str, float]:
    """RMSE of ALS and of the popularity baseline on the same (warm user, known item) pairs."""
    preds = als_model.transform(val_df.select("userId", "movieId", "rating"))
    pdf = preds.select("movieId", "rating", "prediction").toPandas()
    if pdf.empty:
        return {"als_rmse": float("nan"), "pop_rmse": float("nan"), "rmse_pairs": 0}
    als_rmse = RegressionEvaluator(
        metricName="rmse", labelCol="rating", predictionCol="prediction"
    ).evaluate(preds)
    lookup = pd.Series(pop.scores, index=pop.item_ids)
    pop_pred = pdf["movieId"].map(lookup).fillna(pop.global_mean)
    pop_rmse = float(np.sqrt(np.mean((pdf["rating"] - pop_pred) ** 2)))
    return {"als_rmse": float(als_rmse), "pop_rmse": pop_rmse, "rmse_pairs": int(len(pdf))}


def evaluate(
    als_model: ALSModel,
    factors: FactorModel,
    data: EvalData,
    params: dict[str, Any],
    implicit: bool = False,
) -> dict[str, Any]:
    """Score ALS and the baseline on the evaluation users. Returns metrics + curves."""
    ecfg = params["eval"]
    k = int(ecfg.get("k", 10))
    k_values = sorted({int(x) for x in ecfg.get("k_values", [k])} | {k})
    k_max = max(k_values)
    batch = int(ecfg.get("batch_size", 512))

    warm = [u for u in data.users if u in factors.users]
    cold = [u for u in data.users if u not in factors.users]

    rows = factors.users.positions(warm)
    seen_idx = [factors.items.positions(data.seen.get(u, ())) for u in warm]
    als_lists = recommend_batched(
        factors.score_fn, rows, seen_idx, factors.items.ids, k_max, batch_size=batch
    )
    recs = {
        "als_warm": dict(zip(warm, als_lists)),
        "pop_warm": {u: data.pop.recommend(data.seen.get(u, set()), k_max) for u in warm},
        "pop_cold": {u: data.pop.recommend(data.seen.get(u, set()), k_max) for u in cold},
    }
    recs["blended"] = {**recs["als_warm"], **recs["pop_cold"]}

    metrics: dict[str, Any] = {"eval_users_warm": len(warm), "eval_users_cold": len(cold)}
    curves: dict[str, dict[int, float]] = {}
    for group, group_recs in recs.items():
        curves[group] = {}
        for kk in k_values:
            m = ranking_metrics(group_recs, data.relevant, kk)
            curves[group][kk] = m[f"ndcg_at_{kk}"]
            if kk == k:
                for name, value in m.items():
                    if name != "n_users":
                        metrics[f"{group}_{name}"] = value

    catalogue = len(factors.items)
    for group in ("als_warm", "pop_warm"):
        metrics[f"{group}_coverage_at_{k}"] = catalogue_coverage(recs[group], k, catalogue)
        metrics[f"{group}_pop_percentile_at_{k}"] = mean_popularity_percentile(
            recs[group], k, data.pop_percentiles
        )
    if implicit:
        # implicit ALS predicts preference scores, not ratings - RMSE would be meaningless
        metrics.update({"als_rmse": float("nan"), "pop_rmse": float("nan"), "rmse_pairs": 0})
    else:
        metrics.update(_rmse(als_model, data.pop, data.val_df))

    log.info(
        "NDCG@%d  ALS %.4f vs popularity %.4f (warm users) | cold users (popularity) %.4f | "
        "RMSE ALS %.4f vs popularity %.4f",
        k,
        metrics.get(f"als_warm_ndcg_at_{k}", 0.0),
        metrics.get(f"pop_warm_ndcg_at_{k}", 0.0),
        metrics.get(f"pop_cold_ndcg_at_{k}", 0.0),
        metrics["als_rmse"],
        metrics["pop_rmse"],
    )
    return {"metrics": metrics, "curves": curves, "recs": recs}


def sample_report(
    recs: dict[int, list[int]],
    data: EvalData,
    titles: dict[int, str],
    n_users: int = 5,
    k: int = 10,
) -> str:
    """Markdown showing what a few users liked and what ALS recommends to them."""
    candidates = [u for u in sorted(recs) if len(data.favourites.get(u, [])) >= 3][:n_users]
    lines = ["# Sample recommendations (ALS, warm users)", ""]
    for u in candidates:
        liked_next = [m for m in recs[u][:k] if m in data.relevant.get(u, set())]
        lines.append(f"## User {u}")
        lines.append("Loved before the validation window: " + ", ".join(
            titles.get(m, str(m)) for m in data.favourites[u]))  # fmt: skip
        lines.append("")
        for rank, m in enumerate(recs[u][:k], start=1):
            hit = " **(liked it later)**" if m in liked_next else ""
            lines.append(f"{rank}. {titles.get(m, str(m))}{hit}")
        lines.append("")
    return "\n".join(lines)
