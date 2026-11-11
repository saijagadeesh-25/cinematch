"""Stage 8 - register.

Logs the gated model to MLflow and registers a new version of serve.model_name in the
Model Registry. Aliases:
  challenger - always points at the newest gated version
  champion   - the version production serves; set automatically only for the very
               first version. After that, promotion happens through the canary rollout
               (or by hand: python -m cinematch.serve.register --promote <version>)

Run:  python -m cinematch.serve.register --params params.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from cinematch.serve.packaging import build_config, model_kwargs
from cinematch.utils.config import TRAINING_DATA, load_params, resolve_path, write_json
from cinematch.utils.logging_utils import get_logger
from cinematch.utils.tracking import TrackingUnavailableError, setup_mlflow, standard_tags

log = get_logger("cinematch.register")


def _gate_passed(params: dict[str, Any]) -> bool:
    path = resolve_path(params["paths"]["reports_dir"]) / "gate_report.json"
    return path.exists() and json.loads(path.read_text()).get("passed") is True


def _alias_version(client: MlflowClient, name: str, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def run(params: dict[str, Any]) -> dict[str, Any]:
    """The register stage: register the gated model and give it the challenger alias."""
    if not _gate_passed(params):
        raise RuntimeError("refusing to register: sanity gate did not pass (gate_report.json)")
    setup_mlflow(params)
    name = params.get("serve", {}).get("model_name", "cinematch-recommender")
    reports = resolve_path(params["paths"]["reports_dir"])
    train_final = json.loads((reports / "train_final_metrics.json").read_text())

    with mlflow.start_run(run_name="register") as run, tempfile.TemporaryDirectory() as tmp:
        tags = {
            **standard_tags(params, TRAINING_DATA),
            "run_kind": "register",
            "train_final_run_id": train_final.get("mlflow_run_id", "unknown"),
        }
        mlflow.set_tags(tags)
        mlflow.log_artifact(str(reports / "gate_report.json"), artifact_path="gate")
        config_path = Path(tmp) / "recommender_config.json"
        build_config(params).to_json(config_path)
        info = mlflow.pyfunc.log_model(
            name="model", registered_model_name=name, **model_kwargs(params, config_path)
        )
        version = str(info.registered_model_version)
        run_id = run.info.run_id

    client = MlflowClient()
    for key in ("git_commit", "dvc_train_data_md5", "train_final_run_id"):
        client.set_model_version_tag(name, version, key, tags[key])
    through = (params.get("retrain") or {}).get("through_week") or "cutoff"
    client.set_model_version_tag(name, version, "through_week", through)
    client.set_model_version_tag(name, version, "sanity_gate", "passed")
    client.set_registered_model_alias(name, "challenger", version)
    champion = _alias_version(client, name, "champion")
    if champion is None:
        client.set_registered_model_alias(name, "champion", version)
        champion = version
        log.info("no champion yet - version %s becomes champion", version)

    out = {"model_name": name, "version": version, "champion_version": champion,
           "challenger_version": version, "register_run_id": run_id}  # fmt: skip
    write_json(reports / "register.json", out)
    log.info("registered %s version %s (champion=%s)", name, version, champion)
    return out


def promote(params: dict[str, Any], version: str) -> None:
    """Point the champion alias at `version` (also used for rollback)."""
    setup_mlflow(params)
    name = params.get("serve", {}).get("model_name", "cinematch-recommender")
    client = MlflowClient()
    previous = _alias_version(client, name, "champion")
    client.get_model_version(name, version)  # raises if it doesn't exist
    client.set_registered_model_alias(name, "champion", version)
    if previous and previous != version:
        client.set_registered_model_alias(name, "previous_champion", previous)
    log.info("champion: %s -> %s", previous, version)


def main(argv: list[str] | None = None) -> int:
    """CLI: register the new model, or --promote a version to champion; returns the exit code."""
    parser = argparse.ArgumentParser(description="Register the gated model in MLflow")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--promote", metavar="VERSION", help="make VERSION the champion")
    args = parser.parse_args(argv)
    try:
        params = load_params(args.params)
        if args.promote:
            promote(params, args.promote)
        else:
            run(params)
    except TrackingUnavailableError as exc:
        log.error(str(exc))
        return 1
    except Exception:  # noqa: BLE001
        log.exception("register stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
