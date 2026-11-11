"""Common helpers used by every pipeline stage: project paths, params.yaml and Spark."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml


def find_project_root() -> Path:
    """Locate the repo root.

    Order: $CINEMATCH_ROOT if set (Docker/Airflow), otherwise the nearest folder at or
    above the current directory that contains params.yaml (that's how dvc runs us),
    otherwise the folder this package was installed from.
    """
    env_root = os.environ.get("CINEMATCH_ROOT")
    if env_root:
        return Path(env_root).resolve()
    cwd = Path.cwd().resolve()
    for folder in (cwd, *cwd.parents):
        if (folder / "params.yaml").exists():
            return folder
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = find_project_root()

# what every model stage trains on: history + replayed weeks (DVC stage training_set)
TRAINING_DATA = "data/processed/training_ratings.parquet"  # as recorded in dvc.lock
# the trained ALS factors in models/, encrypted with the project keyring (Phase 9)
FACTORS_FILE = "als_factors.npz.enc"
EVAL_FACTORS_FILE = "eval_factors.npz.enc"  # ALS fitted before train.val_start (train_eval)
RERANKER_FILE = "reranker.npz.enc"  # hybrid re-ranker + its side data (train_reranker)


def training_data_path(params: dict[str, Any]) -> Path:
    """Path of the assembled training ratings (output of training_set)."""
    return resolve_path(params["paths"]["processed_dir"]) / "training_ratings.parquet"


def load_params(path: str | Path = "params.yaml") -> dict[str, Any]:
    """Read params.yaml (relative paths are taken from the repo root)."""
    params_path = resolve_path(path)
    if not params_path.exists():
        raise FileNotFoundError(f"params file not found: {params_path}")
    with open(params_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_path(path: str | Path) -> Path:
    """Absolute paths are kept as they are, relative ones are joined to the repo root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write a dict as pretty JSON, creating parent folders if needed."""
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return out


def get_spark(app_name: str, spark_params: dict[str, Any] | None = None):
    """Create (or reuse) a local SparkSession with our standard settings.

    The session timezone is pinned to UTC so that weekly buckets come out the same
    no matter whose laptop runs the pipeline.
    """
    from pyspark.sql import SparkSession  # imported here so non-Spark code stays light

    sp = spark_params or {}
    builder = (
        SparkSession.builder.appName(app_name)
        .master(os.environ.get("SPARK_MASTER", sp.get("master", "local[*]")))
        .config("spark.driver.memory", sp.get("driver_memory", "4g"))
        .config("spark.sql.shuffle.partitions", str(sp.get("shuffle_partitions", 64)))
        .config("spark.sql.session.timeZone", sp.get("timezone", "UTC"))
        .config("spark.ui.showConsoleProgress", "false")
        # Arrow makes toPandas() (eval sets, ALS factors) many times faster
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark
