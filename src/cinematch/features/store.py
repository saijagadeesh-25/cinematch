"""Feast feature store: register, load the online store, check it, keep it fresh.

    python -m cinematch.features.store apply       # DVC stage `feature_store`
    python -m cinematch.features.store push-week 2019-03-18
    python -m cinematch.features.store status

apply (after every `features` run)
  1. `feast apply` - registers entities, feature views and services (feature_repo/)
  2. materialize   - loads the offline snapshot into the online store (SQLite)
  3. skew check    - straight after loading, for a sample of users and movies the online
                     values must equal the offline ones exactly; training/serving skew
                     fails the stage before anything else is written
  4. catch up      - the online store keeps whatever was written last, so weeks that were
                     replayed after the snapshot are pushed again (step "push-week")

push-week WEEK (called by the weekly replay)
  Recomputes the features as of the end of WEEK from the training ratings plus the
  replayed weeks after them, and writes to the online store every user who rated since
  the snapshot and every movie (popularity ranks shift for all), then reads a sample back
  and compares it with what it computed. Idempotent: it always recomputes from the source
  data, so running it twice, or out of order, is harmless.

The online store and registry (data/feature_store/) are rebuilt from tracked data, so
they are in neither git nor DVC; `make features` rebuilds them if they are deleted.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cinematch.features.build import (
    compute_all,
    features_dir,
    load_genres,
    load_ratings,
    snapshot_time,
    week_end,
)
from cinematch.features.compute import MOVIE_FEATURES, USER_FEATURES, FeatureConfig
from cinematch.utils.config import load_params, resolve_path, training_data_path, write_json
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.feature_store")
EPOCH = datetime(1990, 1, 1, tzinfo=timezone.utc)
FEAST_CLI = "import sys; from feast.cli.cli import cli; sys.exit(cli())"
VIEWS = {"user_stats": ("userId", USER_FEATURES), "movie_stats": ("movieId", MOVIE_FEATURES)}


class FeatureStoreError(RuntimeError):
    """The feature store could not be built, loaded or verified."""
    pass


def repo_path(params: dict[str, Any]) -> Path:
    """Folder with the Feast definitions (features.repo in params.yaml)."""
    return resolve_path((params.get("features") or {}).get("repo", "feature_repo"))


def online_state_path(params: dict[str, Any]) -> Path:
    """File that records the last week pushed to the online store."""
    return resolve_path(params["monitoring"].get("state_dir", "monitoring_state")) / \
        "feature_online.json"  # fmt: skip


def feast_env() -> dict[str, str]:
    """Environment for Feast commands, with its telemetry switched off."""
    return {**os.environ, "FEAST_USAGE": "False"}  # no telemetry: everything stays local


def get_store(params: dict[str, Any]):
    """An open Feast FeatureStore for the project's repo."""
    os.environ["FEAST_USAGE"] = "False"
    from feast import FeatureStore

    repo = repo_path(params)
    if not (repo / "feature_store.yaml").exists():
        raise FeatureStoreError(f"no Feast repo at {repo}")
    return FeatureStore(repo_path=str(repo))


def feast_apply(params: dict[str, Any]) -> str:
    """Register the feature definitions with `feast apply` (run through this Python)."""
    repo = repo_path(params)
    store_dir = (repo / "../data/feature_store").resolve()
    store_dir.mkdir(parents=True, exist_ok=True)
    # Feast's own CLI, run by this interpreter (never a different `feast` on the PATH)
    cmd = [sys.executable, "-c", FEAST_CLI, "-c", str(repo), "apply"]
    res = subprocess.run(cmd, capture_output=True, text=True, env=feast_env(), timeout=600)
    if res.returncode:
        raise FeatureStoreError(f"feast apply failed:\n{(res.stdout + res.stderr)[-2000:]}")
    return res.stdout


# ------------------------------------------------------------------ weekly push
def replayed_weeks(params: dict[str, Any]) -> list[str]:
    """Weeks the weekly replay has already played, oldest first."""
    path = resolve_path(params["monitoring"].get("state_dir", "monitoring_state")) / \
        "replay_state.json"  # fmt: skip
    return sorted(json.loads(path.read_text()).get("replayed", [])) if path.exists() else []


def _replay_files(params: dict[str, Any], after: str, through: str) -> list[Path]:
    replay = resolve_path(params["paths"]["replay_dir"])
    weeks = sorted(p.name.split("=", 1)[1] for p in replay.glob("week_start=*") if p.is_dir())
    return [replay / f"week_start={w}" for w in weeks if after < w <= through]


def push_week(params: dict[str, Any], week: str, store=None) -> dict[str, Any]:
    """Online values as of the end of `week` (see module docstring)."""
    started = time.perf_counter()
    snap = snapshot_time(params)
    as_of = week_end(week)
    if as_of <= snap:
        return {"week": week, "skipped": "week is already part of the training snapshot"}
    through = (params.get("retrain") or {}).get("through_week") or ""
    extra = _replay_files(params, through, week)
    ratings = load_ratings([training_data_path(params), *extra])
    users, movies = compute_all(ratings, load_genres(params), as_of,
                                FeatureConfig.from_params(params))  # fmt: skip
    since = ratings["timestamp"] >= int(snap.timestamp())
    active = set(ratings.loc[since, "userId"].unique())
    users = users[users["userId"].isin(active)]
    store = store or get_store(params)
    if len(users):
        store.write_to_online_store("user_stats", users)
    store.write_to_online_store("movie_stats", movies)
    sample = int((params.get("features") or {}).get("skew_sample", 500))
    readback = {"user_stats": _compare(store, "user_stats", users, sample),
                "movie_stats": _compare(store, "movie_stats", movies, sample)}
    bad = sum(r["mismatches"] for r in readback.values())
    if bad:  # state is not saved: the lag metric keeps showing the week as missing
        raise FeatureStoreError(f"online store does not hold what week {week} wrote: "
                                f"{readback}")  # fmt: skip
    info = {"week": week, "as_of": as_of.isoformat(), "users": int(len(users)),
            "movies": int(len(movies)), "pushed_at": datetime.now(timezone.utc).isoformat(),
            "verified": {v: r["checked"] for v, r in readback.items()},
            "seconds": round(time.perf_counter() - started, 1)}  # fmt: skip
    path = online_state_path(params)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"last_pushed_week": week, **info}, indent=2))
    tmp.replace(path)
    log.info("online features as of %s: %d active users, %d movies pushed in %.1fs",
             as_of.date(), info["users"], info["movies"], info["seconds"])  # fmt: skip
    return info


def online_lag_weeks(params: dict[str, Any]) -> int:
    """Replayed weeks the online store has not caught up with (0 = in sync)."""
    replayed = replayed_weeks(params)
    through = (params.get("retrain") or {}).get("through_week") or ""
    pending = [w for w in replayed if w > through]
    if not pending:
        return 0
    path = online_state_path(params)
    last = json.loads(path.read_text()).get("last_pushed_week", "") if path.exists() else ""
    return sum(1 for w in pending if w > last)


# ------------------------------------------------------------------ skew check
def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (list, np.ndarray)) or isinstance(b, (list, np.ndarray)):
        return list(a if a is not None else []) == list(b if b is not None else [])
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) or isinstance(b, float):
        return bool(np.isclose(float(a), float(b), rtol=0, atol=1e-9))
    return a == b


def _compare(store, view: str, expected: pd.DataFrame, sample: int,
             newer_than: int | None = None) -> dict[str, Any]:  # fmt: skip
    """Online values for a random sample of `expected` rows == the expected values.
    newer_than: skip entities whose online value is newer than this unix time."""
    key, cols = VIEWS[view]
    out: dict[str, Any] = {"checked": 0, "newer_online": 0, "missing_online": 0,
                           "mismatches": 0, "examples": []}  # fmt: skip
    if expected.empty:
        return out
    rng = np.random.default_rng(0)
    ids = rng.choice(expected[key].to_numpy(), size=min(sample, len(expected)), replace=False)
    online = store.get_online_features(
        features=[f"{view}:{c}" for c in cols],
        entity_rows=[{key: int(i)} for i in ids],
    ).to_dict(include_event_timestamps=True)
    rows = expected.set_index(key).loc[ids]
    for pos, entity in enumerate(ids):
        ts = online[f"{cols[0]}__ts"][pos]
        if ts is None or online[cols[0]][pos] is None:
            out["missing_online"] += 1
            out["mismatches"] += 1
            continue
        if newer_than is not None and int(ts) > newer_than:  # a weekly push made it newer
            out["newer_online"] += 1
            continue
        out["checked"] += 1
        for c in cols:
            if not _same(online[c][pos], rows.at[entity, c]):
                out["mismatches"] += 1
                if len(out["examples"]) < 5:
                    out["examples"].append({"view": view, key: int(entity), "feature": c,
                                            "online": online[c][pos],
                                            "offline": rows.at[entity, c]})  # fmt: skip
    out["examples"] = json.loads(json.dumps(out["examples"], default=str))
    return out


def skew_check(params: dict[str, Any], store, sample: int) -> dict[str, Any]:
    """Online values == offline snapshot values for a random sample of each entity."""
    fdir = features_dir(params)
    snap_ts = int(snapshot_time(params).timestamp())
    out: dict[str, Any] = {"mismatches": 0, "examples": []}
    for view in VIEWS:
        offline = pd.read_parquet(fdir / f"{view.split('_')[0]}_features.parquet")
        res = _compare(store, view, offline, sample, newer_than=snap_ts)
        out["mismatches"] += res.pop("mismatches")
        out["examples"] += res.pop("examples")
        out[view] = res
    out["passed"] = out["mismatches"] == 0
    out["examples"] = out["examples"][:5]
    return out


# ------------------------------------------------------------------ apply (DVC stage)
def apply(params: dict[str, Any]) -> dict[str, Any]:
    """The feature_store stage: register, load the online store, skew-check, then catch up
    replayed weeks.
    """
    started = time.perf_counter()
    feast_apply(params)
    t_apply = time.perf_counter() - started
    store = get_store(params)
    snap = snapshot_time(params)
    t0 = time.perf_counter()
    store.materialize(start_date=EPOCH, end_date=snap + timedelta(seconds=1))
    t_mat = time.perf_counter() - t0
    # check the snapshot as loaded, before any newer week overwrites part of it
    sample = int((params.get("features") or {}).get("skew_sample", 500))
    skew = skew_check(params, store, sample)
    catch_up = None
    through = (params.get("retrain") or {}).get("through_week") or ""
    later = [w for w in replayed_weeks(params) if w > through]
    if skew["passed"] and later:
        catch_up = push_week(params, later[-1], store)
    report = {
        "as_of": snap.isoformat(),
        "feast_apply_seconds": round(t_apply, 1),
        "materialize_seconds": round(t_mat, 1),
        "catch_up": catch_up,
        "skew": skew,
        "passed": skew["passed"],
        "seconds": round(time.perf_counter() - started, 1),
    }
    write_json(resolve_path(params["paths"]["reports_dir"]) / "feature_store.json", report)
    log.info("feature store ready as of %s (materialize %.1fs); skew check %s: %d users, "
             "%d movies compared, %d mismatches", snap.date(), t_mat,
             "PASSED" if skew["passed"] else "FAILED", skew["user_stats"]["checked"],
             skew["movie_stats"]["checked"], skew["mismatches"])  # fmt: skip
    if not skew["passed"]:
        raise FeatureStoreError(f"online/offline skew: {skew['examples']}")
    return report


def status(params: dict[str, Any]) -> dict[str, Any]:
    """Feature store state: last report, last pushed week and how many weeks it lags."""
    path = online_state_path(params)
    report = resolve_path(params["paths"]["reports_dir"]) / "feature_store.json"
    return {
        "snapshot_as_of": snapshot_time(params).isoformat(),
        "online_db": (repo_path(params) / "../data/feature_store/online.db").resolve().exists(),
        "last_push": json.loads(path.read_text()) if path.exists() else None,
        "lag_weeks": online_lag_weeks(params),
        "last_apply": json.loads(report.read_text()) if report.exists() else None,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: `apply`, `push-week <week>` or `status`; returns the exit code."""
    parser = argparse.ArgumentParser(description="CineMatch Feast feature store")
    parser.add_argument("command", choices=["apply", "push-week", "status"])
    parser.add_argument("week", nargs="?", help="push-week: replay week (YYYY-MM-DD)")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    params = load_params(args.params)
    try:
        if args.command == "apply":
            apply(params)
        elif args.command == "push-week":
            if not args.week:
                parser.error("push-week needs a WEEK")
            print(json.dumps(push_week(params, args.week)))
        else:
            print(json.dumps(status(params), indent=2, default=str))
    except (FeatureStoreError, ValueError, OSError) as exc:
        log.error("feature store: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
