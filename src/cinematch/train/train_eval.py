"""Stage 4 - train_eval.

Fits popularity + ALS on ratings before train.val_start, evaluates on the
val_start..cutoff window, and logs the run to MLflow.

Run:  python -m cinematch.train.train_eval --params params.yaml
      (needs the MLflow tracking server, see README)
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Any

from cinematch.train.evaluation import prepare_eval_data
from cinematch.train.experiment import load_inputs, run_als_experiment, training_spark
from cinematch.utils.config import load_params, resolve_path, write_json
from cinematch.utils.logging_utils import get_logger
from cinematch.utils.tracking import TrackingUnavailableError, setup_mlflow

log = get_logger("cinematch.train_eval")

HEADLINE = [
    "als_warm_precision_at_{k}",
    "als_warm_recall_at_{k}",
    "als_warm_ndcg_at_{k}",
    "als_warm_hit_rate_at_{k}",
    "pop_warm_precision_at_{k}",
    "pop_warm_ndcg_at_{k}",
    "pop_cold_ndcg_at_{k}",
    "blended_ndcg_at_{k}",
    "als_warm_coverage_at_{k}",
    "pop_warm_coverage_at_{k}",
    "als_warm_pop_percentile_at_{k}",
    "als_rmse",
    "pop_rmse",
    "ndcg_lift_over_popularity",
    "fit_seconds",
    "eval_users_warm",
    "eval_users_cold",
]


def run(params: dict[str, Any]) -> dict[str, Any]:
    setup_mlflow(params)  # fail early if the server is down, before Spark work
    fraction = float(params["train"].get("user_fraction", 1.0))
    spark = training_spark(params, "cinematch-train-eval")
    ratings, titles = load_inputs(spark, params, fraction)
    data = prepare_eval_data(ratings, params)

    result = run_als_experiment(
        data, params, params["als"], titles, run_name="train_eval", user_fraction=fraction
    )
    k = int(params["eval"].get("k", 10))
    headline = {}
    for name in HEADLINE:
        value = result["metrics"].get(name.format(k=k))
        # JSON has no NaN; RMSE is undefined for implicit models
        is_nan = isinstance(value, float) and math.isnan(value)
        headline[name.format(k=k)] = None if is_nan else value
    headline["mlflow_run_id"] = result["run_id"]
    write_json(resolve_path(params["paths"]["reports_dir"]) / "train_eval_metrics.json", headline)
    log.info("train_eval done, MLflow run %s", result["run_id"])
    return headline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train ALS on the train window and evaluate it")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except TrackingUnavailableError as exc:
        log.error(str(exc))
        return 1
    except Exception:  # noqa: BLE001
        log.exception("train_eval stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
