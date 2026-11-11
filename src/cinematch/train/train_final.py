"""Stage 5 - train_final.

Refits popularity + ALS (params from params.yaml) on ALL ratings before the replay
cutoff - i.e. including the validation window - because that's the history the
deployed model should know. Saves the factors to models/als_factors.npz.enc -
encrypted with the project keyring (Phase 9) - which Phase 4 wraps into a Spark-free
MLflow model.

Run:  python -m cinematch.train.train_final --params params.yaml
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from typing import Any

import mlflow
import numpy as np

from cinematch.security.crypto import Keyring, KeyringError, save_npz

from cinematch.train.als_model import (
    candidate_items,
    fit_als,
    restrict_items,
    to_factor_model,
)
from cinematch.train.experiment import TRAIN_DATA, load_inputs, training_spark
from cinematch.train.popularity import fit_popularity
from cinematch.utils.config import FACTORS_FILE, load_params, resolve_path, write_json
from cinematch.utils.logging_utils import get_logger
from cinematch.utils.tracking import TrackingUnavailableError, setup_mlflow, standard_tags

log = get_logger("cinematch.train_final")


def _eval_run_id(params: dict[str, Any]) -> str:
    path = resolve_path(params["paths"]["reports_dir"]) / "train_eval_metrics.json"
    if path.exists():
        return json.loads(path.read_text()).get("mlflow_run_id", "unknown")
    return "unknown"


def run(params: dict[str, Any]) -> dict[str, Any]:
    """The train_final stage: refit ALS on all training ratings and save the encrypted factors."""
    keyring = Keyring.load()  # fail now, not after a long Spark fit
    setup_mlflow(params)
    fraction = float(params["train"].get("final_user_fraction", 1.0))
    spark = training_spark(params, "cinematch-train-final")
    ratings, _ = load_inputs(spark, params, fraction)
    ratings = ratings.cache()
    n_ratings = ratings.count()

    model_dir = resolve_path(params["paths"].get("model_dir", "models"))
    model_dir.mkdir(parents=True, exist_ok=True)
    out = model_dir / FACTORS_FILE
    system_metrics = importlib.util.find_spec("psutil") is not None

    with mlflow.start_run(run_name="train_final", log_system_metrics=system_metrics) as run:
        mlflow.set_tags(
            {
                **standard_tags(params, TRAIN_DATA),
                "model_type": "spark_als",
                "run_kind": "final",
                "eval_run_id": _eval_run_id(params),
            }
        )
        mlflow.log_params({f"als_{k}": v for k, v in params["als"].items()})
        mlflow.log_params({"user_fraction": fraction, "train_ratings": n_ratings})

        start = time.perf_counter()
        pop = fit_popularity(ratings, int(params.get("popularity", {}).get("prior_votes", 50)))
        model = fit_als(ratings, params["als"])
        factors = to_factor_model(model)
        fit_seconds = time.perf_counter() - start
        min_ratings = int(params["als"].get("min_item_ratings", 0))
        if min_ratings > 0:
            factors = restrict_items(factors, candidate_items(pop.counts_by_item(), min_ratings))

        save_npz(
            out,
            keyring,
            user_ids=factors.users.ids,
            user_factors=factors.user_factors,
            item_ids=factors.items.ids,
            item_factors=factors.item_factors,
            pop_item_ids=pop.item_ids,
            pop_scores=pop.scores,
            pop_counts=pop.counts,
            global_mean=np.array(pop.global_mean),
            reg_param=np.array(float(params["als"]["reg_param"])),
            implicit_prefs=np.array(bool(params["als"].get("implicit_prefs", False))),
            alpha=np.array(float(params["als"].get("alpha", 1.0))),
            implicit_center=np.array(float(params["als"].get("implicit_center", 3.0))),
            min_item_ratings=np.array(int(params["als"].get("min_item_ratings", 0))),
            trained_until=np.array(str(params["data"]["cutoff_date"])),
        )
        size_mb = out.stat().st_size / 1e6
        metrics = {
            "fit_seconds": round(fit_seconds, 2),
            "train_ratings": n_ratings,
            "factor_users": len(factors.users),
            "factor_items": len(factors.items),
            "rank": int(params["als"]["rank"]),
            "artifact_mb": round(size_mb, 2),
        }
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        mlflow.log_artifact(str(out), artifact_path="factors")  # encrypted copy
        metrics["mlflow_run_id"] = run.info.run_id

    ratings.unpersist()
    write_json(resolve_path(params["paths"]["reports_dir"]) / "train_final_metrics.json", metrics)
    log.info(
        "final ALS: %d users x %d items, rank %d, fitted in %.1fs -> %s (%.1f MB), run %s",
        metrics["factor_users"],
        metrics["factor_items"],
        metrics["rank"],
        fit_seconds,
        out,
        size_mb,
        metrics["mlflow_run_id"],
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (used by DVC and the MLproject); returns the exit code."""
    parser = argparse.ArgumentParser(description="Refit ALS on the full training history")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except (TrackingUnavailableError, KeyringError) as exc:
        log.error(str(exc))
        return 1
    except Exception:  # noqa: BLE001
        log.exception("train_final stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
