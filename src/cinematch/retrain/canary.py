"""Canary rollout of a retrained model.

    champion   model-server :5001      serves (1 - weight) of live traffic
    challenger model-canary :5002      serves weight (10%) of live traffic

The backend splits traffic itself (CANARY_MODEL_URL / CANARY_WEIGHT) and labels every
metric with variant="stable" | "canary". Two kinds of evidence decide the rollout:

  live     error rate and p95 latency per variant, read straight from the backend's
           /metrics (the backend is restarted when the canary starts, so its counters
           cover exactly the canary period)
  paired   both models answer for the same returning users of the canary week, and we
           check who recommended a movie the user then rated >= 4 (hit-rate@10). Paired
           -> the comparison isn't drowned in the noise of a 10% traffic sample.
           Decision = non-inferiority test: a bootstrap 95% confidence interval of
           (challenger - champion) must have its lower end >= -max_hit_rate_drop, so we are
           95% sure the challenger is at most 2 points worse; exact McNemar p-value reported.

Promotion moves traffic before restarting anything, so users never hit a down server:
canary weight 1.0 -> champion alias -> restart model-server -> canary off.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
import zlib
from typing import Any

import numpy as np
import pandas as pd
import requests
from prometheus_client.parser import text_string_to_metric_families

from cinematch.utils.config import PROJECT_ROOT, resolve_path
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.canary")

LATENCY = "cinematch_model_request_seconds"
ERRORS = "cinematch_model_errors_total"


class CanaryError(RuntimeError):
    """A canary step failed (server not healthy, no traffic, bad metrics)."""
    pass


# ------------------------------------------------------------------ live metrics
def histogram_quantile(q: float, buckets: list[tuple[float, float]]) -> float | None:
    """Prometheus-style quantile from cumulative (upper_bound, count) buckets."""
    buckets = sorted(buckets)
    if not buckets or buckets[-1][1] <= 0:
        return None
    rank = q * buckets[-1][1]
    prev_bound, prev_count = 0.0, 0.0
    for bound, count in buckets:
        if count >= rank:
            if math.isinf(bound):
                return prev_bound  # beyond the last finite bucket, like Prometheus
            if count == prev_count:
                return bound
            return prev_bound + (bound - prev_bound) * (rank - prev_count) / (count - prev_count)
        prev_bound, prev_count = bound, count
    return prev_bound


def parse_backend_metrics(text: str) -> dict[str, dict[str, Any]]:
    """{variant: {"requests", "errors", "error_rate", "p95_s"}} from /metrics text."""
    buckets: dict[str, list[tuple[float, float]]] = {}
    counts: dict[str, float] = {}
    errors: dict[str, float] = {}
    for family in text_string_to_metric_families(text):
        for s in family.samples:
            variant = s.labels.get("variant")
            if variant is None:
                continue
            if s.name == f"{LATENCY}_bucket":
                buckets.setdefault(variant, []).append((float(s.labels["le"]), s.value))
            elif s.name == f"{LATENCY}_count":
                counts[variant] = s.value
            elif s.name == ERRORS:
                errors[variant] = errors.get(variant, 0.0) + s.value
    out = {}
    for variant in set(counts) | set(errors):
        n = counts.get(variant, 0.0)
        e = errors.get(variant, 0.0)
        out[variant] = {
            "requests": int(n),
            "errors": int(e),
            "error_rate": e / n if n else 0.0,
            "p95_s": histogram_quantile(0.95, buckets.get(variant, [])),
        }
    return out


def live_metrics(backend_url: str) -> dict[str, dict[str, Any]]:
    """Parse the backend's /metrics into per-variant request, error and latency numbers."""
    try:
        resp = requests.get(f"{backend_url.rstrip('/')}/metrics", timeout=10)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise CanaryError(f"backend /metrics not reachable at {backend_url}: {exc}") from exc
    return parse_backend_metrics(resp.text)


def ensure_canary_traffic(
    backend_url: str, users: list[int], min_requests: int, max_probes: int = 500
) -> int:
    """Send extra recommendation requests until the canary has served min_requests."""
    if not users:
        return 0
    sent = 0
    http = requests.Session()
    while (
        sent < max_probes
        and live_metrics(backend_url).get("canary", {}).get("requests", 0) < min_requests
    ):
        for _ in range(25):
            user = users[sent % len(users)]
            try:
                http.get(f"{backend_url.rstrip('/')}/users/{int(user)}/recommendations",
                         params={"k": 10}, timeout=10)  # fmt: skip
            except requests.RequestException as exc:
                raise CanaryError(f"backend not reachable at {backend_url}: {exc}") from exc
            sent += 1
    return sent


def warm_up(model_url: str, history: dict[int, np.ndarray], n: int = 50, seed: int = 0) -> int:
    """Realistic requests sent straight to a freshly started model server, so one-time costs
    (decrypting artifacts, first numpy/pandas calls, page faults) are paid before it serves
    users - and never show up in the latency the canary is judged on: these requests do not
    pass through the backend, whose metrics the latency check reads."""
    if not history or n <= 0:
        return 0
    rng = np.random.default_rng(seed)
    users = rng.choice(np.fromiter(history, dtype=np.int64), size=min(n, len(history)),
                       replace=False)  # fmt: skip
    http = requests.Session()
    for user in users:
        ask_model(http, model_url, int(user), history[int(user)], 10)
    return len(users)


def probe_budget(min_requests: int, weight: float) -> int:
    """Backend requests that will, with high probability, give the canary min_requests
    (each request reaches the canary with probability `weight`): 3x the expectation."""
    return max(500, int(3 * min_requests / max(weight, 0.01)))


# ------------------------------------------------------------------ paired evaluation
def load_history(serving_dir) -> dict[int, np.ndarray]:
    """user -> movies already rated, from the serving store's CSR arrays."""
    data = np.load(resolve_path(serving_dir) / "user_history.npz")
    ids, indptr, movies = data["user_ids"], data["indptr"], data["movie_ids"]
    return {int(u): movies[indptr[i]:indptr[i + 1]] for i, u in enumerate(ids)}


def ask_model(http: requests.Session, url: str, user: int, exclude, k: int) -> list[int]:
    """Ask one model server directly for a user's top-k (used by the paired test and warm-up)."""
    record = {"user_id": int(user), "ratings_json": "{}",
              "exclude_json": json.dumps([int(m) for m in exclude]), "k": int(k)}  # fmt: skip
    resp = http.post(f"{url.rstrip('/')}/invocations",
                     json={"dataframe_records": [record]}, timeout=15)  # fmt: skip
    if resp.status_code != 200:
        raise CanaryError(f"{url} answered HTTP {resp.status_code}: {resp.text[:200]}")
    return [int(m) for m in resp.json()["predictions"][0]["movie_ids"]]


def paired_hit_rate(params: dict[str, Any], week: str, k: int = 10) -> dict[str, Any]:
    """Champion vs challenger on the same returning users of `week` (not in training)."""
    cfg = params["canary"]
    threshold = float(params["monitoring"].get("relevance_threshold", 4.0))
    batch = pd.read_parquet(resolve_path(params["paths"]["replay_dir"]) / f"week_start={week}",
                            columns=["userId", "movieId", "rating"])  # fmt: skip
    liked = batch[batch["rating"] >= threshold].groupby("userId")["movieId"].apply(set)
    history = load_history(params["serving_store"]["dir"])
    users = np.array([u for u in liked.index if int(u) in history])
    rng = np.random.default_rng(zlib.crc32(f"canary-{week}".encode()))
    users = rng.permutation(users)[: int(cfg.get("eval_users", 300))]
    http = requests.Session()
    hits = {"champion": [], "challenger": []}
    for user in users:
        exclude = history[int(user)]
        for name in hits:
            recs = ask_model(http, cfg[f"{name}_url"], int(user), exclude, k)
            hits[name].append(int(bool(set(recs) & liked[user])))
    return {
        "week": week,
        "users": len(users),
        "champion_hit_rate": float(np.mean(hits["champion"])) if len(users) else None,
        "challenger_hit_rate": float(np.mean(hits["challenger"])) if len(users) else None,
        **paired_stats(hits["champion"], hits["challenger"],
                       confidence=float(cfg.get("confidence", 0.95)),
                       n_boot=int(cfg.get("bootstrap_samples", 5000)),
                       seed=zlib.crc32(f"bootstrap-{week}".encode())),  # fmt: skip
        "sample_users": [int(u) for u in users[:50]],
    }


def paired_stats(champion: list[int], challenger: list[int], confidence: float = 0.95,
                 n_boot: int = 5000, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """How much better or worse the challenger is, with its uncertainty.

    Both models answered for the same users, so only users where they disagree carry
    information: b = only the challenger hit, c = only the champion hit.
    difference   (b - c) / n  = challenger hit-rate - champion hit-rate
    CI           bootstrap over users (resampling the four hit/miss combinations)
    mcnemar_p    exact two-sided McNemar test: could b vs c be a coin flip?
    """
    ch, cc = np.asarray(champion, dtype=int), np.asarray(challenger, dtype=int)
    n = len(ch)
    if n == 0:
        return {"pairs": None, "difference": None, "ci_low": None, "ci_high": None,
                "confidence": confidence, "mcnemar_p": None}  # fmt: skip
    pairs = {"both": int(np.sum(ch & cc)), "champion_only": int(np.sum(ch & (1 - cc))),
             "challenger_only": int(np.sum((1 - ch) & cc)),
             "neither": int(np.sum((1 - ch) & (1 - cc)))}  # fmt: skip
    b, c = pairs["challenger_only"], pairs["champion_only"]
    probs = np.array([pairs["both"], c, b, pairs["neither"]], dtype=float) / n
    draws = np.random.default_rng(seed).multinomial(n, probs, size=n_boot)
    diffs = (draws[:, 2] - draws[:, 1]) / n
    alpha = (1 - confidence) / 2
    low, high = np.quantile(diffs, [alpha, 1 - alpha])
    return {"pairs": pairs, "difference": round((b - c) / n, 4),
            "ci_low": round(float(low), 4), "ci_high": round(float(high), 4),
            "confidence": confidence, "mcnemar_p": round(mcnemar_exact(b, c), 4)}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: P(a split at least this uneven | 50/50)."""
    m, k = b + c, min(b, c)
    if m == 0:
        return 1.0
    log_half = m * math.log(0.5)
    tail = sum(math.exp(math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1)
                        + log_half) for i in range(k + 1))  # fmt: skip
    return min(1.0, 2 * tail)


# ------------------------------------------------------------------ decision
def decide(
    live: dict[str, dict[str, Any]],
    paired: dict[str, Any] | None,
    cfg: dict[str, Any],
    force_rollback: bool = False,
) -> dict[str, Any]:
    """Promote only if every check that has data passes."""
    stable, canary = live.get("stable", {}), live.get("canary", {})
    checks = []

    def check(name: str, passed: bool | None, detail: str) -> None:
        checks.append({"check": name, "passed": passed, "detail": detail})

    n = canary.get("requests", 0)
    min_n = int(cfg.get("min_requests", 10))
    check("canary_traffic", n >= min_n, f"{n} canary requests (need {min_n})")

    s_err, c_err = stable.get("error_rate", 0.0), canary.get("error_rate", 0.0)
    allowed = s_err + float(cfg.get("max_error_rate_increase", 0.02))
    check("error_rate", c_err <= allowed,
          f"canary {c_err:.1%} vs stable {s_err:.1%} (max {allowed:.1%})")  # fmt: skip

    s_p95, c_p95 = stable.get("p95_s"), canary.get("p95_s")
    if s_p95 is None or c_p95 is None:
        check("latency_p95", None, "no latency data - skipped")
    else:
        limit = max(s_p95 * float(cfg.get("max_latency_ratio", 1.5)), s_p95 + 0.05)
        check("latency_p95", c_p95 <= limit,
              f"canary {c_p95 * 1000:.0f} ms vs stable {s_p95 * 1000:.0f} ms "
              f"(max {limit * 1000:.0f} ms)")  # fmt: skip

    margin = float(cfg.get("max_hit_rate_drop", 0.02))
    if not paired or paired.get("users", 0) == 0:
        check("hit_rate", None, "no returning users to compare - skipped")
    elif paired.get("ci_low") is not None:
        # non-inferiority: we must be `confidence` sure the challenger is at most `margin`
        # worse - a small or noisy sample gives a wide interval and keeps the champion
        ch, cc = paired["champion_hit_rate"], paired["challenger_hit_rate"]
        conf = f"{paired.get('confidence', 0.95):.0%}"
        check("hit_rate", paired["ci_low"] >= -margin,
              f"challenger {cc:.3f} vs champion {ch:.3f} on {paired['users']} users of week "
              f"{paired['week']}: difference {paired['difference']:+.3f}, {conf} CI "
              f"{paired['ci_low']:+.3f}..{paired['ci_high']:+.3f}, McNemar p="
              f"{paired['mcnemar_p']:.3f} (needs CI low >= {-margin:+.3f})")  # fmt: skip
    else:  # evaluations recorded before the statistical check existed
        ch, cc = paired["champion_hit_rate"], paired["challenger_hit_rate"]
        floor = max(ch - margin, 0.0)
        check("hit_rate", cc >= floor,
              f"challenger {cc:.3f} vs champion {ch:.3f} on {paired['users']} users "
              f"of week {paired['week']} (min {floor:.3f})")  # fmt: skip

    if force_rollback:
        check("operator", False, "rollback forced by operator (force_rollback=true)")

    failed = [c["check"] for c in checks if c["passed"] is False]
    return {"decision": "rollback" if failed else "promote", "failed": failed, "checks": checks}


# ------------------------------------------------------------------ docker compose
def compose(*args: str, env: dict[str, str] | None = None, timeout: int = 600) -> None:
    """Run a `docker compose` command from the repo; raise if it fails."""
    cmd = ["docker", "compose", *args]
    log.info("$ %s", " ".join(cmd))
    result = subprocess.run(
        cmd, cwd=PROJECT_ROOT, env={**os.environ, **(env or {})},
        capture_output=True, text=True, timeout=timeout,
    )  # fmt: skip
    if result.returncode != 0:
        raise CanaryError(f"{' '.join(cmd)} failed:\n{result.stderr[-2000:]}")


WAIT = ("--wait", "--wait-timeout", "300")


def set_backend_canary(url: str, weight: float) -> None:
    """Recreate the backend with a new traffic split (env vars read by docker-compose.yml)."""
    env = {"CANARY_MODEL_URL": url if weight > 0 else "", "CANARY_WEIGHT": str(weight)}
    compose("up", "-d", "--no-deps", "--force-recreate", *WAIT, "backend", env=env)


def start_canary_server() -> None:
    """Start (or recreate) the model-canary container serving the challenger alias."""
    compose("--profile", "canary", "up", "-d", "--no-deps", "--force-recreate", *WAIT,
            "model-canary")  # fmt: skip


def stop_canary_server() -> None:
    """Stop and remove the model-canary container."""
    compose("--profile", "canary", "rm", "--stop", "--force", "model-canary")


def restart_champion_server() -> None:
    """Recreate model-server so it loads the current champion alias."""
    compose("up", "-d", "--no-deps", "--force-recreate", *WAIT, "model-server")


def wait_for(url: str, path: str = "/ping", timeout_s: float = 120) -> None:
    """Wait until `url` + `path` answers, or raise after `timeout_s` seconds."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if requests.get(f"{url.rstrip('/')}{path}", timeout=3).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(2)
    raise CanaryError(f"{url}{path} did not become ready within {timeout_s:.0f}s")
