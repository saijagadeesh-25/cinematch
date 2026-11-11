"""Stage 7 - sanity_gate.

Loads the exported pyfunc model exactly the way serving will (mlflow.pyfunc.load_model,
no Spark) and checks that the pipeline produced something usable. This is a pipeline
check, not a quality target: it fails on broken artifacts, wrong wiring or regressions
that mean something went wrong upstream.

Checks (all must pass, otherwise exit 1 and the register stage never runs):
  loads_without_spark      model loads, no Spark session started, no pyspark requirement
  known_user_recs          known users get k unique candidate movies, finite scores
  excludes_seen            movies passed in exclude_json never come back
  fold_in_recs             a ratings-only request is served by fold-in
  popularity_fallback      unknown user, no ratings -> popularity, k movies
  rejects_bad_input        malformed requests raise a clear error instead of answering
  fold_in_matches_training fold-in of a user's real history ~ their trained vector
  latency                  p95 single-request latency under gate.latency_p95_ms
  beats_popularity         offline NDCG@k of ALS > popularity (from train_eval)

Run:  python -m cinematch.serve.gate --params params.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from cinematch.serve.packaging import pyfunc_dir
from cinematch.train.scoring import topk_excluding_seen
from cinematch.utils.config import load_params, resolve_path, training_data_path, write_json
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.gate")


class GateFailedError(RuntimeError):
    """At least one sanity-gate check failed; the model must not be registered."""
    pass


def _request(**fields) -> pd.DataFrame:
    row = {"user_id": -1, "ratings_json": "", "exclude_json": "[]", "k": 10}
    row.update(fields)
    return pd.DataFrame([row])


def _user_histories(params: dict[str, Any], users: list[int]) -> dict[int, dict[int, float]]:
    """Training ratings of a few users, read with pyarrow (no Spark)."""
    import pyarrow.dataset as ds

    path = training_data_path(params)
    table = (
        ds.dataset(str(path), format="parquet")
        .to_table(columns=["userId", "movieId", "rating"], filter=ds.field("userId").isin(users))
        .to_pandas()
    )
    return {
        int(u): dict(zip(g.movieId.astype(int), g.rating.astype(float)))
        for u, g in table.groupby("userId")
    }


def run(params: dict[str, Any]) -> dict[str, Any]:
    """Run the 11 sanity checks on the packaged model, loaded the way serving loads it."""
    import mlflow.pyfunc

    gcfg = params.get("gate", {})
    k = int(params.get("serve", {}).get("default_k", 10))
    results: dict[str, dict[str, Any]] = {}

    def check(name: str, fn: Callable[[], tuple[bool, str]]) -> None:
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001 - a crashing check is a failed check
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results[name] = {"passed": bool(ok), "detail": detail}
        log.info("%-26s %s  %s", name, "PASS" if ok else "FAIL", detail)

    model_path = pyfunc_dir(params)
    state: dict[str, Any] = {}

    def loads_without_spark():
        # MLflow imports a few pyspark modules by itself when pyspark is installed, so
        # "pyspark in sys.modules" proves nothing. What matters: the model's own
        # requirements don't need Spark, and no Spark session/JVM is ever started.
        reqs = (model_path / "requirements.txt").read_text().lower()
        state["model"] = mlflow.pyfunc.load_model(str(model_path))
        state["rec"] = state["model"].unwrap_python_model().recommender
        state["model"].predict(_request(k=1))
        spark_started = False
        if "pyspark" in sys.modules:
            from pyspark import SparkContext

            spark_started = SparkContext._active_spark_context is not None
        needs_spark = "pyspark" in reqs
        return (
            not spark_started and not needs_spark,
            f"spark session started: {spark_started}; pyspark in requirements: {needs_spark}",
        )

    check("loads_without_spark", loads_without_spark)

    def artifacts_encrypted():
        # the packaged factors must be ciphertext, and a modified copy must be refused
        from cinematch.security.crypto import (
            PURPOSE_FACTORS,
            DecryptionError,
            decrypt,
            is_encrypted,
        )

        found = sorted(model_path.rglob("als_factors*"))
        if not found:
            return False, "no factor file inside the packaged model"
        others = sorted(model_path.rglob("reranker*"))  # the hybrid re-ranker, if packaged
        plain = [f.name for f in found + others if not is_encrypted(f.read_bytes())]
        if plain:
            return False, f"unencrypted factor files in the model: {plain}"
        blob = bytearray(found[0].read_bytes())
        blob[len(blob) // 2] ^= 0x01
        try:
            decrypt(bytes(blob), PURPOSE_FACTORS)
            return False, "a modified factor file was accepted"
        except DecryptionError:
            pass
        return True, (f"{len(found) + len(others)} model file(s) AES-256-GCM encrypted; "
                      "tampered copy refused")

    check("artifacts_encrypted", artifacts_encrypted)

    def reranker_consistent():
        # the hybrid model may only re-order ALS's own candidates, never invent movies
        rr = state["rec"].reranker if "rec" in state else None
        if rr is None:
            return True, "no re-ranker in this model (plain ALS)"
        rec_ = state["rec"]
        changed = checked = 0
        for u in rec_.users.ids[:: max(1, len(rec_.users) // 20)][:20]:
            served = rec_.recommend(user_id=int(u), k=10).movie_ids
            vec = rec_.user_factors[rec_.users.position(int(u))]
            idx, sc = topk_excluding_seen((rec_.item_factors @ vec)[None, :], [np.zeros(0, int)],
                                          rr.n_candidates)  # fmt: skip
            pool = {int(rec_.items.ids[i]) for i in idx[0]}
            if not set(served) <= pool:
                return False, f"user {u}: re-ranked movies outside ALS's top {rr.n_candidates}"
            checked += 1
            changed += served != [int(rec_.items.ids[i]) for i in idx[0][:10]]
        return True, (f"{rr.trees.n_trees} trees; {checked} users re-ranked within ALS's top "
                      f"{rr.n_candidates}, order changed for {changed}")  # fmt: skip

    check("reranker_consistent", reranker_consistent)
    if "model" not in state:
        return _finish(params, results)
    model, rec = state["model"], state["rec"]
    candidates = set(rec.items.ids.tolist())
    rng = np.random.default_rng(int(gcfg.get("seed", 42)))
    n_sample = min(int(gcfg.get("sample_users", 50)), len(rec.users))
    sample = [int(u) for u in rng.choice(rec.users.ids, size=n_sample, replace=False)]

    def known_user_recs():
        bad = 0
        for u in sample:
            out = model.predict(_request(user_id=u, k=k)).iloc[0]
            ids = out["movie_ids"]
            ok = (
                out["strategy"] == "als"
                and len(ids) == k
                and len(set(ids)) == k
                and set(ids) <= candidates
                and np.isfinite(out["scores"]).all()
            )
            bad += not ok
        return bad == 0, f"{len(sample) - bad}/{len(sample)} users got {k} valid movies"

    def excludes_seen():
        u = sample[0]
        first = model.predict(_request(user_id=u, k=k)).iloc[0]["movie_ids"]
        again = model.predict(_request(user_id=u, k=k, exclude_json=json.dumps(first))).iloc[0]
        overlap = set(first) & set(again["movie_ids"])
        return not overlap and len(again["movie_ids"]) == k, f"overlap after excluding: {overlap}"

    def fold_in_recs():
        liked = [int(m) for m in rec.pop_ids[:5]]
        ratings = {str(m): 5.0 for m in liked}
        out = model.predict(_request(ratings_json=json.dumps(ratings), k=k)).iloc[0]
        ok = out["strategy"] == "fold_in" and len(out["movie_ids"]) == k
        ok = ok and not set(out["movie_ids"]) & set(liked)
        return ok, f"strategy={out['strategy']}, {len(out['movie_ids'])} movies, rated excluded"

    def popularity_fallback():
        out = model.predict(_request(user_id=-12345, k=k)).iloc[0]
        ok = out["strategy"] == "popularity" and len(out["movie_ids"]) == k
        return ok, f"strategy={out['strategy']}, {len(out['movie_ids'])} movies"

    def rejects_bad_input():
        bad_requests = [
            _request(ratings_json="{not json"),
            _request(ratings_json=json.dumps({"1": 9.0})),  # rating out of range
            _request(k=0),
        ]
        rejected = 0
        for req in bad_requests:
            try:
                model.predict(req)
            except ValueError:
                rejected += 1
        return (
            rejected == len(bad_requests),
            f"{rejected}/{len(bad_requests)} bad requests rejected",
        )

    def fold_in_matches_training():
        users = sample[: int(gcfg.get("fold_in_users", 20))]
        hist = _user_histories(params, users)
        cos = []
        for u, ratings in hist.items():
            known = {m: r for m, r in ratings.items() if m in rec.items}
            vec = rec.fold_in(known) if known else None
            if vec is None:
                continue
            ref = rec.user_factors[rec.users.position(u)]
            denom = float(np.linalg.norm(vec) * np.linalg.norm(ref))
            if denom > 0:
                cos.append(float(vec @ ref) / denom)
        if not cos:
            return False, "no users to compare"
        median = float(np.median(cos))
        threshold = float(gcfg.get("min_fold_in_cosine", 0.8))
        state["fold_in_cosine"] = median
        return (
            median >= threshold,
            f"median cosine {median:.3f} over {len(cos)} users (min {threshold})",
        )

    def latency():
        n = int(gcfg.get("latency_requests", 200))
        times = []
        for i in range(n):
            req = _request(user_id=sample[i % len(sample)], k=k)
            t0 = time.perf_counter()
            model.predict(req)
            times.append((time.perf_counter() - t0) * 1000)
        p95 = float(np.percentile(times, 95))
        limit = float(gcfg.get("latency_p95_ms", 200))
        state["latency_p95_ms"] = p95
        state["latency_p50_ms"] = float(np.percentile(times, 50))
        return (
            p95 <= limit,
            f"p50 {state['latency_p50_ms']:.2f} ms, p95 {p95:.2f} ms (limit {limit})",
        )

    def beats_popularity():
        if not gcfg.get("require_beats_popularity", True):
            return True, "disabled in params"
        path = resolve_path(params["paths"]["reports_dir"]) / "train_eval_metrics.json"
        m = json.loads(path.read_text())
        als, pop = m.get(f"als_warm_ndcg_at_{k}"), m.get(f"pop_warm_ndcg_at_{k}")
        if als is None or pop is None:
            return False, f"NDCG@{k} missing from {path.name}"
        return als > pop, f"ALS NDCG@{k} {als:.4f} vs popularity {pop:.4f}"

    for name, fn in [
        ("known_user_recs", known_user_recs),
        ("excludes_seen", excludes_seen),
        ("fold_in_recs", fold_in_recs),
        ("popularity_fallback", popularity_fallback),
        ("rejects_bad_input", rejects_bad_input),
        ("fold_in_matches_training", fold_in_matches_training),
        ("latency", latency),
        ("beats_popularity", beats_popularity),
    ]:
        check(name, fn)
    return _finish(params, results, state)


def _finish(params, results, state=None) -> dict[str, Any]:
    state = state or {}
    passed = all(r["passed"] for r in results.values())
    report = {"passed": passed, "checks": results}
    reports = resolve_path(params["paths"]["reports_dir"])
    write_json(reports / "gate_report.json", report)
    write_json(
        reports / "gate_metrics.json",
        {
            "passed": passed,
            "checks_passed": sum(r["passed"] for r in results.values()),
            "checks_total": len(results),
            "latency_p50_ms": round(state.get("latency_p50_ms", -1.0), 3),
            "latency_p95_ms": round(state.get("latency_p95_ms", -1.0), 3),
            "fold_in_cosine": round(state.get("fold_in_cosine", -1.0), 4),
        },
    )
    if not passed:
        failed = [n for n, r in results.items() if not r["passed"]]
        raise GateFailedError(f"sanity gate failed: {failed} - see reports/gate_report.json")
    log.info("sanity gate passed (%d checks)", len(results))
    return report


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (used by DVC and the MLproject); returns the exit code."""
    parser = argparse.ArgumentParser(description="Pipeline sanity gate for the exported model")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except GateFailedError as exc:
        log.error(str(exc))
        return 1
    except Exception:  # noqa: BLE001
        log.exception("sanity_gate stage crashed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
