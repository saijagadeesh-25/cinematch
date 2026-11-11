"""Hyperparameter grid for ALS (not a DVC stage - run it by hand while experimenting).

Every list under `grid:` in params.yaml (except user_fraction) is a search axis and
overrides the matching `als:` key, e.g. implicit_prefs: [false, true], rank: [64].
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
from cinematch.utils.config import TRAINING_DATA, load_params, resolve_path
from cinematch.utils.logging_utils import get_logger
from cinematch.utils.tracking import TrackingUnavailableError, setup_mlflow, standard_tags

log = get_logger("cinematch.grid")


def grid_combinations(gcfg: dict[str, Any], base: dict[str, Any]) -> list[dict[str, Any]]:
    """Cartesian product of the list-valued grid keys, applied on top of the als: params.

    alpha only matters for implicit ALS, so explicit combos that differ only in alpha
    are collapsed into one run.
    """
    axes = {k: v for k, v in gcfg.items() if k != "user_fraction" and isinstance(v, list)}
    combos, seen = [], set()
    for values in itertools.product(*axes.values()):
        als = {**base, **dict(zip(axes, values))}
        if not als.get("implicit_prefs", False):
            als.pop("alpha", None)
        key = tuple(sorted((k, str(v)) for k, v in als.items()))
        if key not in seen:
            seen.add(key)
            combos.append(als)
    return combos


def _run_name(als: dict[str, Any]) -> str:
    mode = f"implicit-a{als.get('alpha')}" if als.get("implicit_prefs") else "explicit"
    return f"{mode}-rank{als.get('rank')}-reg{als.get('reg_param')}"


def run(params: dict[str, Any]) -> pd.DataFrame:
    """Train and evaluate every combination in the grid: section on a user sample; each is an
    MLflow run.
    """
    setup_mlflow(params)
    gcfg = params["grid"]
    fraction = float(gcfg.get("user_fraction", 0.2))
    k = int(params["eval"].get("k", 10))
    combos = grid_combinations(gcfg, params["als"])
    log.info("grid: %d runs on %.0f%% of users", len(combos), 100 * fraction)

    spark = training_spark(params, "cinematch-grid")
    ratings, titles = load_inputs(spark, params, fraction)
    data = prepare_eval_data(ratings, params)

    rows = []
    stamp = time.strftime("%Y%m%d-%H%M")
    with mlflow.start_run(run_name=f"grid-{stamp}") as parent:
        mlflow.set_tags({**standard_tags(params, TRAINING_DATA),
                         "run_kind": "grid_parent"})  # fmt: skip
        mlflow.log_params({f"grid_{key}": str(val) for key, val in gcfg.items()})
        mlflow.log_param("grid_runs", len(combos))
        for als_params in combos:
            res = run_als_experiment(
                data, params, als_params, titles, _run_name(als_params), fraction, nested=True
            )
            m = res["metrics"]
            rows.append(
                {
                    "mode": "implicit" if als_params.get("implicit_prefs") else "explicit",
                    "rank": als_params.get("rank"),
                    "reg_param": als_params.get("reg_param"),
                    "alpha": als_params.get("alpha", "-"),
                    "min_item_ratings": als_params.get("min_item_ratings", 0),
                    f"ndcg_at_{k}": m.get(f"als_warm_ndcg_at_{k}"),
                    f"precision_at_{k}": m.get(f"als_warm_precision_at_{k}"),
                    "rmse": m.get("als_rmse"),
                    f"coverage_at_{k}": m.get(f"als_warm_coverage_at_{k}"),
                    "pop_percentile": m.get(f"als_warm_pop_percentile_at_{k}"),
                    f"popularity_ndcg_at_{k}": m.get(f"pop_warm_ndcg_at_{k}"),
                    "fit_seconds": round(m.get("fit_seconds", 0.0), 1),
                    "run_id": res["run_id"],
                }
            )
        table = pd.DataFrame(rows).sort_values(f"ndcg_at_{k}", ascending=False)
        best = table.iloc[0]
        mlflow.log_metric(f"best_ndcg_at_{k}", float(best[f"ndcg_at_{k}"]))
        mlflow.set_tag("best_run_id", best["run_id"])
        out = resolve_path(params["paths"]["reports_dir"]) / "grid_results.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        mlflow.log_artifact(str(out))
        log.info("grid parent run %s\n%s", parent.info.run_id, table.to_string(index=False))
        log.info(
            "best by NDCG@%d: %s rank=%s reg=%s alpha=%s -> copy into als: in params.yaml",
            k,
            best["mode"],
            best["rank"],
            best["reg_param"],
            best["alpha"],
        )
    return table


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (used by DVC and the MLproject); returns the exit code."""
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
