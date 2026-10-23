"""Hyperparameter grid for ALS (not a DVC stage - run it by hand while experimenting).

All runs share one train/validation split and one user sample (grid.user_fraction),
so they're directly comparable. They're logged as nested MLflow runs under one
parent run; compare them in the MLflow UI, then copy the winner into params.yaml.

Run:  python -m cinematch.train.grid --params params.yaml
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from typing import Any

import mlflow
import pandas as pd

from cinematch.train.evaluation import prepare_eval_data
from cinematch.train.experiment import load_inputs, run_als_experiment, training_spark
from cinematch.utils.config import load_params, resolve_path
from cinematch.utils.logging_utils import get_logger
from cinematch.utils.tracking import TrackingUnavailableError, setup_mlflow, standard_tags

log = get_logger("cinematch.grid")


def run(params: dict[str, Any]) -> pd.DataFrame:
    setup_mlflow(params)
    gcfg = params["grid"]
    fraction = float(gcfg.get("user_fraction", 0.2))
    k = int(params["eval"].get("k", 10))
    ranks, regs = gcfg["rank"], gcfg["reg_param"]

    spark = training_spark(params, "cinematch-grid")
    ratings, titles = load_inputs(spark, params, fraction)
    data = prepare_eval_data(ratings, params)

    rows = []
    stamp = time.strftime("%Y%m%d-%H%M")
    with mlflow.start_run(run_name=f"grid-{stamp}") as parent:
        mlflow.set_tags({**standard_tags(params, "data/processed/train_ratings.parquet"),
                         "run_kind": "grid_parent"})  # fmt: skip
        mlflow.log_params({"grid_rank": str(ranks), "grid_reg_param": str(regs),
                           "user_fraction": fraction})  # fmt: skip
        for rank, reg in itertools.product(ranks, regs):
            als_params = {**params["als"], "rank": rank, "reg_param": reg}
            res = run_als_experiment(
                data, params, als_params, titles, f"rank{rank}-reg{reg}", fraction, nested=True
            )
            m = res["metrics"]
            rows.append(
                {
                    "rank": rank,
                    "reg_param": reg,
                    f"ndcg_at_{k}": m.get(f"als_warm_ndcg_at_{k}"),
                    f"precision_at_{k}": m.get(f"als_warm_precision_at_{k}"),
                    "rmse": m.get("als_rmse"),
                    f"coverage_at_{k}": m.get(f"als_warm_coverage_at_{k}"),
                    "fit_seconds": round(m.get("fit_seconds", 0.0), 1),
                    "run_id": res["run_id"],
                }
            )
        table = pd.DataFrame(rows).sort_values(f"ndcg_at_{k}", ascending=False)
        best = table.iloc[0]
        mlflow.log_metrics({f"best_ndcg_at_{k}": float(best[f"ndcg_at_{k}"]),
                            "best_rank": float(best["rank"]),
                            "best_reg_param": float(best["reg_param"])})  # fmt: skip
        out = resolve_path(params["paths"]["reports_dir"]) / "grid_results.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        mlflow.log_artifact(str(out))
        log.info("grid parent run %s\n%s", parent.info.run_id, table.to_string(index=False))
        log.info(
            "best: rank=%s reg_param=%s -> put these under als: in params.yaml",
            best["rank"],
            best["reg_param"],
        )
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ALS hyperparameter grid with MLflow")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except TrackingUnavailableError as exc:
        log.error(str(exc))
        return 1
    except Exception:  # noqa: BLE001
        log.exception("grid search failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
