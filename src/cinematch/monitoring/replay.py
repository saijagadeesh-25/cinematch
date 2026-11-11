"""Weekly replay - simulates one week of live traffic and measures what production would see.

For the next not-yet-replayed week in data/replay/ (ratings after the training cutoff):

  1. validate   the batch (nulls, rating range, duplicates, unknown movies, dates)
  2. drift      PSI of rating distribution and genre mix vs training data, plus the
                share of ratings from new users / on new movies, mean-rating shift
  3. hit-rate   for a sample of users active this week, ask the *live backend* for
                their top-10 (as it was before the week) and check whether it contains
                a movie they then rated >= 4  ->  online hit-rate@10, per segment/variant
  4. features   push the week's fresh user/movie features to the Feast online store
                (Phase 2); a failure is recorded, not fatal - the FeaturesBehindReplay
                alert fires while the online store lags behind the replay
  5. publish    push all numbers to the Prometheus Pushgateway (-> Grafana, alerts) and
                append them to monitoring_state/replay_history.jsonl (-> pipeline console)

Runs on the host (pandas + REST, no Spark). Exit code 1 if anything fails, so the
scheduler (Airflow, Phase 8b) marks the run failed.

  python -m cinematch.monitoring.replay --next            # one week
  python -m cinematch.monitoring.replay --weeks 6         # six weeks, 20 s apart
  python -m cinematch.monitoring.replay --status          # what has been replayed
  python -m cinematch.monitoring.replay --reset           # start again from week 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from cinematch.monitoring.drift import (
    genre_counts,
    load_reference,
    psi,
    rating_counts,
)
from cinematch.utils.config import load_params, resolve_path
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.replay")
JOB = "cinematch_replay"


class ReplayError(RuntimeError):
    """A replay week could not be played (bad batch, backend down, nothing left to replay)."""
    pass


# ------------------------------------------------------------------ state
def state_dir(params: dict[str, Any]) -> Path:
    """Folder with the replay, retrain and canary state files."""
    return resolve_path(params["monitoring"].get("state_dir", "monitoring_state"))


def available_weeks(params: dict[str, Any]) -> list[str]:
    """All replay weeks found in data/replay, oldest first."""
    replay_dir = resolve_path(params["paths"]["replay_dir"])
    weeks = sorted(p.name.split("=", 1)[1] for p in replay_dir.glob("week_start=*") if p.is_dir())
    if not weeks:
        raise ReplayError(f"no replay weeks in {replay_dir} - run the transform stage first")
    return weeks


def load_state(params: dict[str, Any]) -> dict[str, Any]:
    """Which weeks have been replayed so far."""
    path = state_dir(params) / "replay_state.json"
    return json.loads(path.read_text()) if path.exists() else {"replayed": []}


def save_state(params: dict[str, Any], state: dict[str, Any]) -> None:
    """Save the replay progress (written to a temp file, then renamed, so it is never half-
    written).
    """
    path = state_dir(params) / "replay_state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(path)  # atomic: a crash never leaves a half-written state file


def next_week(params: dict[str, Any]) -> str | None:
    """The oldest week not replayed yet, or None when all 47 are done."""
    done = set(load_state(params)["replayed"])
    return next((w for w in available_weeks(params) if w not in done), None)


# ------------------------------------------------------------------ 1. validate
def validate_batch(batch: pd.DataFrame, catalogue_ids: set[int], week: str) -> dict[str, Any]:
    """Check one week's ratings before using them; critical failures reject the week."""
    start = datetime.fromisoformat(week).replace(tzinfo=timezone.utc)
    lo, hi = start.timestamp(), (start + timedelta(days=7)).timestamp()
    checks = {
        "not_empty": ("critical", len(batch) > 0),
        "no_nulls": ("critical", not batch[["userId", "movieId", "rating"]].isna().any().any()),
        "rating_in_range": (
            "critical",
            bool(batch["rating"].isin([x / 2 for x in range(1, 11)]).all()),
        ),
        "unique_user_movie": ("critical", not batch.duplicated(["userId", "movieId"]).any()),
        "known_movies": ("critical", bool(batch["movieId"].isin(catalogue_ids).all())),
        "timestamps_in_week": (
            "warning",
            bool(((batch["timestamp"] >= lo) & (batch["timestamp"] < hi)).all()),
        ),
    }
    failed = {sev: [n for n, (s, ok) in checks.items() if s == sev and not ok]
              for sev in ("critical", "warning")}  # fmt: skip
    return {
        "passed": not failed["critical"],
        "failed_critical": failed["critical"],
        "failed_warning": failed["warning"],
        "n_checks": len(checks),
    }


# ------------------------------------------------------------------ 2. drift
def drift(batch: pd.DataFrame, reference: dict, catalogue: pd.DataFrame, train_users) -> dict:
    """How the week differs from training: PSI of ratings and genres, new users and movies, mean
    rating shift.
    """
    movie_genres = {int(m): list(g) for m, g in zip(catalogue.movieId, catalogue.genres)}
    seen_movies = set(catalogue.loc[catalogue.n_ratings > 0, "movieId"].astype(int))
    users = batch["userId"].to_numpy()
    new_user = ~np.isin(users, train_users)
    return {
        "rating_psi": psi(reference["rating_hist"], rating_counts(batch["rating"])),
        "genre_psi": psi(
            reference["genre_hist"],
            genre_counts(batch["movieId"].to_numpy(), movie_genres, reference["genres"]),
        ),
        "new_user_share": float(new_user.mean()),
        "new_movie_share": float((~batch["movieId"].isin(seen_movies)).mean()),
        "mean_rating": float(batch["rating"].mean()),
        "mean_rating_shift": float(batch["rating"].mean() - reference["mean_rating"]),
    }


# ------------------------------------------------------------------ 3. online hit-rate
def online_hit_rate(
    batch: pd.DataFrame, train_users: np.ndarray, mcfg: dict[str, Any], week: str
) -> dict[str, Any]:
    """Ask the live backend for each sampled user's top-k and check this week's likes."""
    k = int(mcfg.get("k", 10))
    threshold = float(mcfg.get("relevance_threshold", 4.0))
    url = mcfg["backend_url"].rstrip("/")
    liked = batch[batch["rating"] >= threshold].groupby("userId")["movieId"].apply(set)
    users = liked.index.to_numpy()
    warm_mask = np.isin(users, train_users)
    rng = np.random.default_rng(zlib.crc32(week.encode()))  # same sample on every rerun
    sample = {
        "warm": rng.permutation(users[warm_mask])[: int(mcfg.get("sample_warm_users", 200))],
        "cold": rng.permutation(users[~warm_mask])[: int(mcfg.get("sample_cold_users", 100))],
    }
    http = requests.Session()
    hits: dict[tuple[str, str], list[int]] = {}
    latencies, errors = [], 0
    for segment, ids in sample.items():
        for user in ids:
            t0 = time.perf_counter()
            try:
                if segment == "warm":
                    resp = http.get(f"{url}/users/{int(user)}/recommendations",
                                    params={"k": k}, timeout=10)  # fmt: skip
                else:  # a brand-new user: nothing known yet -> what the app would show
                    resp = http.post(f"{url}/recommendations", json={"k": k}, timeout=10)
            except requests.RequestException as exc:
                raise ReplayError(f"backend not reachable at {url}: {exc}") from exc
            latencies.append(time.perf_counter() - t0)
            if resp.status_code != 200:
                errors += 1
                continue
            body = resp.json()
            recs = {m["movie_id"] for m in body["items"]}
            hit = int(bool(recs & liked[user]))
            hits.setdefault((segment, body["model_variant"]), []).append(hit)
            hits.setdefault((segment, "all"), []).append(hit)
            hits.setdefault(("all", body["model_variant"]), []).append(hit)
            hits.setdefault(("all", "all"), []).append(hit)
    n_requests = sum(len(v) for v in sample.values())
    if n_requests and errors / n_requests > 0.2:
        raise ReplayError(f"{errors}/{n_requests} recommendation requests failed")
    return {
        "k": k,
        "hit_rate": {f"{s}|{v}": float(np.mean(h)) for (s, v), h in hits.items()},
        "users": {f"{s}|{v}": len(h) for (s, v), h in hits.items()},
        "request_errors": errors,
        "latency_p95_s": float(np.percentile(latencies, 95)) if latencies else None,
    }


# ------------------------------------------------------------------ 4. publish
def push_features(params: dict[str, Any], week: str) -> dict[str, Any] | None:
    """Fresh features for the online store; never fails the replay."""
    if not (params.get("features") or {}).get("push_on_replay", True):
        return None
    from cinematch.features import store

    try:
        info = store.push_week(params, week)
    except Exception as exc:  # noqa: BLE001 - recorded + alerted, the replay itself is fine
        log.error("could not push week %s features to the online store: %s", week, exc)
        info = {"week": week, "error": str(exc)[:500]}
    info["lag_weeks"] = store.online_lag_weeks(params)
    return info


def push_metrics(record: dict[str, Any], gateway: str) -> None:
    """Push the week's results to the Pushgateway, where Prometheus and Grafana read them."""
    reg = CollectorRegistry()
    g = lambda name, doc, labels=(): Gauge(name, doc, labels, registry=reg)  # noqa: E731
    week_idx = g("cinematch_replay_week_index", "Index of the last replayed week (1 = first)")
    rows = g("cinematch_replay_batch_ratings", "Ratings in the last replayed week")
    secs = g("cinematch_replay_duration_seconds", "Duration of the last replay run")
    rps = g("cinematch_replay_rows_per_second", "Replay throughput (ratings validated per s)")
    ok_ts = g("cinematch_replay_last_success_timestamp_seconds", "Unix time of last good run")
    failed = g("cinematch_replay_validation_failed_checks", "Failed batch checks", ["severity"])
    psi_g = g("cinematch_drift_psi", "PSI vs training data", ["feature"])
    share = g("cinematch_drift_share", "Share of ratings from new users / on new movies", ["kind"])
    shift = g("cinematch_drift_mean_rating_shift", "Mean rating of the week minus training mean")
    hr = g("cinematch_online_hit_rate_at_10", "Online hit-rate@10", ["segment", "variant"])
    hr_users = g(
        "cinematch_online_hit_rate_users", "Users behind each hit-rate", ["segment", "variant"]
    )
    lag = g("cinematch_features_lag_weeks",
            "Replayed weeks not yet in the Feast online store (0 = in sync)")  # fmt: skip

    week_idx.set(record["week_index"])
    rows.set(record["batch_ratings"])
    secs.set(record["duration_s"])
    rps.set(record["rows_per_second"])
    ok_ts.set(record["finished_at_unix"])
    failed.labels("critical").set(len(record["validation"]["failed_critical"]))
    failed.labels("warning").set(len(record["validation"]["failed_warning"]))
    d = record["drift"]
    psi_g.labels("rating").set(d["rating_psi"])
    psi_g.labels("genre").set(d["genre_psi"])
    share.labels("new_users").set(d["new_user_share"])
    share.labels("new_movies").set(d["new_movie_share"])
    shift.set(d["mean_rating_shift"])
    if record.get("features") is not None:
        lag.set(record["features"].get("lag_weeks", 0))
    for key, value in record["online"]["hit_rate"].items():
        segment, variant = key.split("|")
        hr.labels(segment, variant).set(value)
        hr_users.labels(segment, variant).set(record["online"]["users"][key])
    try:
        push_to_gateway(gateway, job=JOB, registry=reg, timeout=5)
    except OSError as exc:
        raise ReplayError(f"could not push to Pushgateway at {gateway}: {exc}") from exc


def replay_week(params: dict[str, Any], week: str, push: bool = True) -> dict[str, Any]:
    """Play one week as live traffic: validate, measure drift and online hit-rate, push features
    and metrics.
    """
    mcfg = params["monitoring"]
    serving = resolve_path(params.get("serving_store", {}).get("dir", "data/serving"))
    sdir = state_dir(params)
    started = time.perf_counter()
    weeks = available_weeks(params)
    if week not in weeks:
        raise ReplayError(f"unknown week {week}; available {weeks[0]} .. {weeks[-1]}")

    batch = pd.read_parquet(
        resolve_path(params["paths"]["replay_dir"]) / f"week_start={week}",
        columns=["userId", "movieId", "rating", "timestamp"],
    )
    catalogue = pd.read_parquet(serving / "movies.parquet",
                                columns=["movieId", "genres", "n_ratings"])  # fmt: skip
    train_users = np.load(serving / "user_history.npz")["user_ids"]
    reference = load_reference(serving, sdir / "reference.json")

    validation = validate_batch(batch, set(catalogue.movieId.astype(int)), week)
    if not validation["passed"]:
        log.error("week %s failed critical checks: %s", week, validation["failed_critical"])
    drift_stats = drift(batch, reference, catalogue, train_users)
    online = online_hit_rate(batch, train_users, mcfg, week)

    duration = time.perf_counter() - started
    record = {
        "week": week,
        "week_index": weeks.index(week) + 1,
        "weeks_total": len(weeks),
        "batch_ratings": int(len(batch)),
        "batch_users": int(batch["userId"].nunique()),
        "validation": validation,
        "drift": drift_stats,
        "online": online,
        "duration_s": round(duration, 2),
        "rows_per_second": round(len(batch) / duration, 1) if duration else 0.0,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "finished_at_unix": time.time(),
    }
    sdir.mkdir(parents=True, exist_ok=True)
    if validation["passed"]:
        state = load_state(params)
        state["replayed"] = sorted(set(state["replayed"]) | {week})
        state["last_week"] = week
        save_state(params, state)
        record["features"] = push_features(params, week)
    with open(sdir / "replay_history.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    if push:
        push_metrics(record, mcfg["pushgateway_url"])

    def fmt(segment: str) -> str:
        value = online["hit_rate"].get(f"{segment}|all")
        return f"{value:.3f}" if value is not None else "n/a"

    log.info(
        "week %s (%d/%d): %d ratings | rating PSI %.3f genre PSI %.3f new users %.0f%% | "
        "hit-rate@%d warm %s cold %s all %s | %s",
        week, record["week_index"], len(weeks), len(batch), drift_stats["rating_psi"],
        drift_stats["genre_psi"], 100 * drift_stats["new_user_share"], online["k"],
        fmt("warm"), fmt("cold"), fmt("all"),
        "valid" if validation["passed"] else "INVALID",
    )  # fmt: skip
    if not validation["passed"]:
        raise ReplayError(f"week {week} rejected by validation: {validation['failed_critical']}")
    return record


def main(argv: list[str] | None = None) -> int:
    """CLI: replay the next week(s), one given week, show status or reset; returns the exit code."""
    parser = argparse.ArgumentParser(description="Replay held-back weeks as live traffic")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--next", action="store_true", help="replay the next week")
    group.add_argument("--weeks", type=int, help="replay the next N weeks")
    group.add_argument("--week", help="replay one specific week (YYYY-MM-DD)")
    group.add_argument("--status", action="store_true", help="show progress and exit")
    group.add_argument("--reset", action="store_true", help="forget replay progress")
    parser.add_argument(
        "--pause", type=float, default=20.0, help="seconds between weeks (lets Prometheus scrape)"
    )
    parser.add_argument("--no-push", action="store_true", help="don't push to Pushgateway")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        params = load_params(args.params)
        if args.status:
            weeks, done = available_weeks(params), load_state(params)["replayed"]
            print(f"{len(done)}/{len(weeks)} weeks replayed; next: {next_week(params)}")
            return 0
        if args.reset:
            save_state(params, {"replayed": []})
            log.info("replay progress reset")
            return 0
        if args.week:
            replay_week(params, args.week, push=not args.no_push)
            return 0
        for i in range(args.weeks or 1):
            week = next_week(params)
            if week is None:
                log.info("all weeks replayed - use --reset to start again")
                return 0
            if i:
                time.sleep(args.pause)
            replay_week(params, week, push=not args.no_push)
    except ReplayError as exc:
        log.error(str(exc))
        return 1
    except Exception:  # noqa: BLE001
        log.exception("weekly replay crashed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
