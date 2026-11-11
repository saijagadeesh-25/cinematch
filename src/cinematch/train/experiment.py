"""One ALS experiment = fit on the train window, evaluate, log everything to MLflow.

Shared by train_eval (single run, a DVC stage) and grid (many nested runs).
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
from pyspark.sql import DataFrame, SparkSession  # noqa: E402

from cinematch.train.als_model import (  # noqa: E402
    candidate_items,
    fit_als,
    restrict_items,
    to_factor_model,
)
from cinematch.train.evaluation import EvalData, evaluate, sample_report  # noqa: E402
from cinematch.train.split import sample_users  # noqa: E402
from cinematch.utils.config import (  # noqa: E402
    TRAINING_DATA,
    get_spark,
    resolve_path,
    training_data_path,
)
from cinematch.utils.logging_utils import get_logger  # noqa: E402
from cinematch.utils.tracking import standard_tags  # noqa: E402

log = get_logger("cinematch.experiment")

TRAIN_DATA = TRAINING_DATA
MOVIES_DATA = "data/processed/movies.parquet"


def training_spark(params: dict[str, Any], app_name: str) -> SparkSession:
    """A Spark session for training, with a checkpoint folder (keeps ALS lineage short)."""
    spark = get_spark(app_name, params.get("spark"))
    ckpt = resolve_path(params["train"].get("checkpoint_dir", "data/tmp/spark-checkpoints"))
    ckpt.mkdir(parents=True, exist_ok=True)
    spark.sparkContext.setCheckpointDir(str(ckpt))
    return spark


def load_inputs(
    spark: SparkSession, params: dict[str, Any], user_fraction: float
) -> tuple[DataFrame, dict[int, str]]:
    """Training ratings (optionally a user sample) and a movieId -> 'Title (year)' map."""
    paths = params["paths"]
    processed = resolve_path(paths["processed_dir"])
    ratings = spark.read.parquet(str(training_data_path(params))).select(
        "userId", "movieId", "rating", "timestamp"
    )
    ratings = sample_users(ratings, user_fraction, int(params["als"].get("seed", 42)))
    movies = spark.read.parquet(str(processed / "movies.parquet")).select(
        "movieId", "title", "year"
    )
    titles = {
        int(r.movieId): f"{r.title} ({r.year})" if r.year else r.title for r in movies.collect()
    }
    return ratings, titles


def _plot_comparison(metrics: dict[str, Any], k: int, path: Path) -> None:
    names = ["precision", "recall", "ndcg", "hit_rate"]
    als = [metrics.get(f"als_warm_{n}_at_{k}", 0.0) for n in names]
    pop = [metrics.get(f"pop_warm_{n}_at_{k}", 0.0) for n in names]
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - 0.2 for i in x], als, width=0.4, label="ALS")
    ax.bar([i + 0.2 for i in x], pop, width=0.4, label="Popularity")
    ax.set_xticks(list(x), [f"{n}@{k}" for n in names])
    ax.set_title("Warm users: ALS vs popularity baseline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_ndcg_curve(curves: dict[str, dict[int, float]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for group, curve in curves.items():
        ks = sorted(curve)
        ax.plot(ks, [curve[k] for k in ks], marker="o", label=group)
    all_ks = sorted({k for curve in curves.values() for k in curve})
    ax.set_xticks(all_ks)
    ax.set_xlabel("k")
    ax.set_ylabel("NDCG@k")
    ax.set_title("NDCG@k by model group")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_als_experiment(
    data: EvalData,
    params: dict[str, Any],
    als_params: dict[str, Any],
    titles: dict[int, str],
    run_name: str,
    user_fraction: float,
    nested: bool = False,
) -> dict[str, Any]:
    """Fit ALS on data.train_df, evaluate, and log one MLflow run. Returns metrics + run id."""
    k = int(params["eval"].get("k", 10))
    system_metrics = importlib.util.find_spec("psutil") is not None

    with mlflow.start_run(
        run_name=run_name, nested=nested, log_system_metrics=system_metrics
    ) as run:
        mlflow.set_tags({**standard_tags(params, TRAIN_DATA), "model_type": "spark_als"})
        mlflow.log_params({f"als_{k_}": v for k_, v in als_params.items()})
        mlflow.log_params(
            {
                "user_fraction": user_fraction,
                "val_start": params["train"]["val_start"],
                "relevance_threshold": params["eval"].get("relevance_threshold", 4.0),
                "eval_k": k,
                "max_eval_users": params["eval"].get("max_eval_users", 0),
                "popularity_prior_votes": data.pop.prior_votes,
            }
        )
        mlflow.log_metrics({f"data_{n}": float(v) for n, v in data.stats.items()})

        start = time.perf_counter()
        model = fit_als(data.train_df, als_params)
        factors = to_factor_model(model)
        fit_seconds = time.perf_counter() - start
        n_items_total = len(factors.items)
        min_ratings = int(als_params.get("min_item_ratings", 0))
        if min_ratings > 0:
            allowed = candidate_items(data.pop.counts_by_item(), min_ratings)
            factors = restrict_items(factors, allowed)
        log.info(
            "ALS %s rank=%s reg=%s alpha=%s fitted in %.1fs (%d users x %d items)",
            "implicit" if als_params.get("implicit_prefs") else "explicit",
            als_params.get("rank"),
            als_params.get("reg_param"),
            als_params.get("alpha") if als_params.get("implicit_prefs") else "-",
            fit_seconds,
            len(factors.users),
            len(factors.items),
        )

        start = time.perf_counter()
        implicit = bool(als_params.get("implicit_prefs", False))
        result = evaluate(model, factors, data, params, implicit=implicit)
        eval_seconds = time.perf_counter() - start

        metrics = dict(result["metrics"])
        metrics.update(
            {
                "fit_seconds": fit_seconds,
                "eval_seconds": eval_seconds,
                "factor_users": len(factors.users),
                "factor_items": n_items_total,
                "candidate_items": len(factors.items),
                "ndcg_lift_over_popularity": metrics.get(f"als_warm_ndcg_at_{k}", 0.0)
                - metrics.get(f"pop_warm_ndcg_at_{k}", 0.0),
            }
        )
        mlflow.log_metrics({n: float(v) for n, v in metrics.items()})
        # NDCG@k as a stepped metric -> MLflow draws it as a curve over k
        for group, curve in result["curves"].items():
            for kk, value in sorted(curve.items()):
                mlflow.log_metric(f"curve_{group}_ndcg", value, step=kk)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
            (tmp_dir / "sample_recommendations.md").write_text(
                sample_report(result["recs"]["als_warm"], data, titles, k=k)
            )
            _plot_comparison(metrics, k, tmp_dir / "als_vs_popularity.png")
            _plot_ndcg_curve(result["curves"], tmp_dir / "ndcg_at_k.png")
            mlflow.log_artifacts(str(tmp_dir), artifact_path="evaluation")

        return {"run_id": run.info.run_id, "metrics": metrics, "factors": factors}
