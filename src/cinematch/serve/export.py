"""Stage 6 - export_model.

Wraps models/als_factors.npz.enc (encrypted) into a self-contained, Spark-free MLflow pyfunc model
at models/cinematch_pyfunc (MLmodel + factors + config + our code + requirements).

Run:  python -m cinematch.serve.export --params params.yaml
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import mlflow.pyfunc

from cinematch.serve.packaging import (
    build_config,
    check_factors_match_params,
    factors_path,
    model_kwargs,
    pyfunc_dir,
)
from cinematch.utils.config import load_params, resolve_path, write_json
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.export")


def run(params: dict[str, Any]) -> dict[str, Any]:
    """The export_model stage: package the encrypted factors (and re-ranker) as an MLflow pyfunc
    model.
    """
    npz = factors_path(params)
    if not npz.exists():
        raise FileNotFoundError(f"{npz} not found - run the train_final stage first")
    config = build_config(params)
    check_factors_match_params(npz, config)

    out = pyfunc_dir(params)
    if out.exists():
        shutil.rmtree(out)  # save_model refuses to overwrite

    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        config_path = Path(tmp) / "recommender_config.json"
        config.to_json(config_path)
        mlflow.pyfunc.save_model(path=str(out), **model_kwargs(params, config_path))
    seconds = time.perf_counter() - start

    size_mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    metrics = {"export_seconds": round(seconds, 2), "model_dir_mb": round(size_mb, 2)}
    write_json(resolve_path(params["paths"]["reports_dir"]) / "export_metrics.json", metrics)
    log.info("exported pyfunc model to %s (%.1f MB) in %.1fs", out, size_mb, seconds)
    return metrics


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (used by DVC and the MLproject); returns the exit code."""
    parser = argparse.ArgumentParser(description="Package the ALS factors as an MLflow pyfunc")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except Exception:  # noqa: BLE001
        log.exception("export_model stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
