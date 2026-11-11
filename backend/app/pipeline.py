"""Data for the Pipeline Console page.

Reads what the DVC stages wrote to reports/ (status, throughput, checks) and asks the
MLflow tracking server (REST API, no mlflow package needed) for recent runs and the
registered model versions. Every source is optional: if MLflow is down the console
shows that section as unavailable instead of the whole page failing.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from app.config import Settings

log = logging.getLogger("cinematch.backend.pipeline")

# stage -> (report file, how to decide pass/fail)
STAGE_REPORTS: dict[str, tuple[str, str | None]] = {
    "ingest": ("ingest_metrics.json", None),
    "validate": ("validation_metrics.json", "success"),
    "transform": ("transform_metrics.json", None),
    "training_set": ("training_set_metrics.json", None),
    "train_eval": ("train_eval_metrics.json", None),
    "train_final": ("train_final_metrics.json", None),
    "train_reranker": ("reranker_metrics.json", None),
    "explain": ("feature_importance.json", None),
    "eda": ("eda_metrics.json", None),
    "export_model": ("export_metrics.json", None),
    "sanity_gate": ("gate_metrics.json", "passed"),
    "register": ("register.json", None),
    "features": ("features_metrics.json", None),
    "feature_store": ("feature_store.json", "passed"),
    "serving_store": ("serving_store_metrics.json", None),
    "embed_movies": ("embed_metrics.json", "passed"),
    "search_index": ("search_index.json", None),
}


def replay_history(settings: Settings, limit: int = 60) -> dict[str, Any]:
    """Last `limit` weekly replay records (one JSON object per line)."""
    path = settings.monitoring_dir / "replay_history.jsonl"
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return {"available": False, "weeks": [], "error": "no weekly replay has run yet"}
    weeks = []
    for line in lines[-limit:]:
        try:
            weeks.append(json.loads(line))
        except ValueError:
            log.warning("skipping corrupt line in %s", path)
    return {"available": True, "weeks": weeks}


def _read_jsonl(path: Path, limit: int) -> list[dict[str, Any]]:
    try:
        lines = path.read_text().splitlines()[-limit:]
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            log.warning("skipping corrupt line in %s", path)
    return out


def retraining(settings: Settings, limit: int = 20) -> dict[str, Any]:
    """Retrain decisions and canary rollouts written by the Airflow DAGs (Phase 8b)."""
    mon = settings.monitoring_dir
    decisions = _read_jsonl(mon / "retrain_decisions.jsonl", limit)
    canaries = _read_jsonl(mon / "canary_history.jsonl", limit)
    state = _read_json(mon / "retrain_state.json")
    canary = _read_json(mon / "canary_state.json")
    return {
        "available": bool(decisions or canaries or state),
        "state": state or {},
        "canary": canary or {"active": False},
        "decisions": decisions,
        "canaries": canaries,
    }


def feature_store(settings: Settings) -> dict[str, Any]:
    """Phase 2: what the feature_store stage and the weekly pushes recorded."""
    mon = settings.monitoring_dir
    replayed = sorted((_read_json(mon / "replay_state.json") or {}).get("replayed", []))
    push = _read_json(mon / "feature_online.json")
    offline = _read_json(settings.reports_dir / "features_metrics.json")
    # same rule as cinematch.features.store.online_lag_weeks: weeks starting at or after the
    # snapshot moment that the online store has not received yet
    snapshot = (offline or {}).get("as_of", "")[:10]
    last = (push or {}).get("last_pushed_week", "")
    lag = sum(1 for w in replayed if w >= snapshot and w > last) if snapshot else 0
    return {
        "offline": offline,
        "apply": _read_json(settings.reports_dir / "feature_store.json"),
        "last_push": push,
        "last_replayed_week": replayed[-1] if replayed else None,
        "lag_weeks": lag,
    }


def active_alerts(settings: Settings) -> dict[str, Any]:
    """Alerts currently firing in Alertmanager, for the console ({available, alerts})."""
    try:
        resp = httpx.get(
            f"{settings.alertmanager_url}/api/v2/alerts",
            params={"active": "true", "silenced": "false", "inhibited": "false"},
            timeout=3,
        )
        resp.raise_for_status()
    except (httpx.HTTPError, ValueError) as exc:
        return {"available": False, "error": str(exc), "alerts": []}
    alerts = [
        {
            "name": a["labels"].get("alertname"),
            "severity": a["labels"].get("severity", ""),
            "summary": a.get("annotations", {}).get("summary", ""),
            "since": a.get("startsAt"),
            "labels": {k: v for k, v in a["labels"].items() if k not in ("alertname", "severity")},
        }
        for a in resp.json()
    ]
    return {"available": True, "alerts": alerts}


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _mtime(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    except OSError:
        return None


def stage_order(repo_dir: Path) -> list[str]:
    """Stage names in dvc.yaml order (falls back to the known list)."""
    try:
        stages = yaml.safe_load((repo_dir / "dvc.yaml").read_text()).get("stages", {})
        return list(stages)
    except (OSError, ValueError, AttributeError):
        return list(STAGE_REPORTS)


def stages(settings: Settings) -> list[dict[str, Any]]:
    """Status, last run and metrics of every DVC stage, read from its report file."""
    out = []
    for name in stage_order(settings.repo_dir):
        report_name, flag = STAGE_REPORTS.get(name, (f"{name}_metrics.json", None))
        path = settings.reports_dir / report_name
        data = _read_json(path)
        if data is None:
            status = "not_run"
        elif flag and data.get(flag) is False:
            status = "failed"
        else:
            status = "succeeded"
        out.append({"stage": name, "status": status, "last_run": _mtime(path), "metrics": data})
    return out


def quality_reports(settings: Settings) -> dict[str, Any]:
    """Data validation summary per table and the sanity-gate checks, for the console."""
    validation = _read_json(settings.reports_dir / "validation" / "raw_validation.json") or {}
    tables = {
        t: {k: v[k] for k in ("success", "n_checks", "critical_failed", "warning_failed")}
        for t, v in (validation.get("tables") or {}).items()
    }
    gate = _read_json(settings.reports_dir / "gate_report.json") or {}
    return {"validation_tables": tables, "gate_checks": gate.get("checks", {})}


class MlflowInfo:
    """Reads runs and registered models from the MLflow server's REST API (no mlflow package)."""

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        self.s = settings
        self._http = httpx.Client(base_url=settings.mlflow_url, timeout=3, transport=transport)

    def ping(self) -> bool:
        """True when the MLflow server answers /health."""
        try:
            return self._http.get("/health").status_code == 200
        except httpx.HTTPError:
            return False

    def recent_runs(self, limit: int = 15) -> dict[str, Any]:
        """The latest MLflow runs of the project experiment with status, duration, NDCG and git
        commit.
        """
        try:
            exp = self._http.get(
                "/api/2.0/mlflow/experiments/get-by-name",
                params={"experiment_name": self.s.mlflow_experiment},
            )
            exp.raise_for_status()
            exp_id = exp.json()["experiment"]["experiment_id"]
            resp = self._http.post(
                "/api/2.0/mlflow/runs/search",
                json={"experiment_ids": [exp_id], "max_results": limit,
                      "order_by": ["attributes.start_time DESC"]},  # fmt: skip
            )
            resp.raise_for_status()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            return {"available": False, "error": str(exc), "runs": []}
        runs = []
        for r in resp.json().get("runs", []):
            info, data = r["info"], r.get("data", {})
            metrics = {m["key"]: m["value"] for m in data.get("metrics", [])}
            tags = {t["key"]: t["value"] for t in data.get("tags", [])}
            start, end = info.get("start_time"), info.get("end_time")
            runs.append(
                {
                    "run_id": info["run_id"],
                    "name": info.get("run_name") or tags.get("mlflow.runName"),
                    "status": info.get("status"),
                    "start_time": _ms_to_iso(start),
                    "duration_s": (
                        round((int(end) - int(start)) / 1000, 1) if end and start else None
                    ),
                    "ndcg_at_10": metrics.get("als_warm_ndcg_at_10"),
                    "git_commit": (tags.get("git_commit") or "")[:8],
                    "kind": tags.get(
                        "run_kind", "train" if "als_warm_ndcg_at_10" in metrics else ""
                    ),
                }
            )
        return {"available": True, "runs": runs}

    def model_versions(self) -> dict[str, Any]:
        """All registered versions of the model with their aliases, tags and status."""
        try:
            reg = self._http.get(
                "/api/2.0/mlflow/registered-models/get", params={"name": self.s.model_name}
            )
            reg.raise_for_status()
            versions = self._http.get(
                "/api/2.0/mlflow/model-versions/search",
                params={"filter": f"name='{self.s.model_name}'", "max_results": 50},
            )
            versions.raise_for_status()
        except (httpx.HTTPError, ValueError) as exc:
            return {"available": False, "error": str(exc), "versions": []}
        aliases: dict[str, list[str]] = {}
        for a in reg.json().get("registered_model", {}).get("aliases", []):
            aliases.setdefault(str(a["version"]), []).append(a["alias"])
        out = []
        for v in versions.json().get("model_versions", []):
            tags = {t["key"]: t["value"] for t in v.get("tags", [])}
            out.append(
                {
                    "version": str(v["version"]),
                    "aliases": sorted(aliases.get(str(v["version"]), [])),
                    "status": v.get("status"),
                    "created": _ms_to_iso(v.get("creation_timestamp")),
                    "git_commit": tags.get("git_commit", "")[:8],
                    "sanity_gate": tags.get("sanity_gate"),
                }
            )
        out.sort(key=lambda v: int(v["version"]), reverse=True)
        return {"available": True, "model_name": self.s.model_name, "versions": out}


def _ms_to_iso(ms: Any) -> str | None:
    try:
        return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).isoformat()
    except (TypeError, ValueError):
        return None
