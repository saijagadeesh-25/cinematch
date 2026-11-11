"""MLflow helpers: connecting to the tracking server and the reproducibility tags.

Every run is tagged with the Git commit and the DVC hash of the training data, so a
result can always be traced back to exact code + exact data (the guideline asks for
"a specific Git commit hash and a corresponding MLflow run ID").
"""

from __future__ import annotations

import os
import platform
import subprocess
import urllib.request
from typing import Any

import yaml

from cinematch.utils.config import PROJECT_ROOT, resolve_path
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.tracking")


class TrackingUnavailableError(RuntimeError):
    """The MLflow tracking server cannot be reached."""
    pass


def setup_mlflow(params: dict[str, Any]) -> str:
    """Point MLflow at the tracking server and select the experiment. Returns the URI."""
    import mlflow

    cfg = params.get("mlflow", {})
    uri = os.environ.get("MLFLOW_TRACKING_URI") or cfg.get("tracking_uri", "http://127.0.0.1:5000")
    if uri.startswith("http"):
        try:
            urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=3)
        except OSError as exc:
            raise TrackingUnavailableError(
                f"MLflow tracking server not reachable at {uri} ({exc}). Start it with: "
                "mlflow server --backend-store-uri sqlite:///mlflow.db "
                "--artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000"
            ) from exc
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.get("experiment", "cinematch-recsys"))
    return uri


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# what defines a run; DVC rewrites reports/ and dvc.lock while a stage runs, so a
# whole-tree check would flag every DVC-launched run as dirty
RUN_DEFINING_PATHS = ("src", "params.yaml", "dvc.yaml", "pyproject.toml")


def git_info() -> dict[str, str]:
    """Git commit, branch and whether run-defining files have uncommitted changes."""
    status = _git("status", "--porcelain", "--untracked-files=no", "--", *RUN_DEFINING_PATHS)
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": str(bool(status) and status != "unknown"),
    }


def dvc_out_hash(out_path: str, lock_file: str = "dvc.lock") -> str | None:
    """md5 recorded in dvc.lock for a pipeline output (e.g. the train ratings parquet)."""
    lock = resolve_path(lock_file)
    if not lock.exists():
        return None
    with open(lock, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    for stage in (data.get("stages") or {}).values():
        for out in stage.get("outs", []) or []:
            if out.get("path") == out_path:
                return out.get("md5")
    return None


def standard_tags(params: dict[str, Any], train_data_path: str) -> dict[str, str]:
    """Tags put on every MLflow run: git commit, DVC hash of the training data, dates, Python
    version.
    """
    tags = git_info()
    tags.update(
        {
            "dvc_train_data_md5": dvc_out_hash(train_data_path) or "unknown",
            "train_data_path": train_data_path,
            "cutoff_date": str(params["data"]["cutoff_date"]),
            "val_start": str(params["train"]["val_start"]),
            "python": platform.python_version(),
            "host": platform.node(),
        }
    )
    if tags["git_dirty"] == "True":
        log.warning("working tree has uncommitted changes - this run is not fully reproducible")
    return tags
