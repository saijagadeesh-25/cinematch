"""When to retrain - pure decision logic plus the small state file it needs.

A retrain is triggered by any of
  drift      rating or genre PSI of the latest replayed week > retrain.max_psi
  quality    returning users' online hit-rate@10 < retrain.min_warm_hit_rate
  age        the champion has not seen retrain.max_model_age_weeks replayed weeks
  alert      Alertmanager has a firing alert labelled action=retrain
  forced     an operator asked for it (Airflow param / CLI flag)
and suppressed (unless forced) while
  cooldown   fewer than retrain.min_weeks_between weeks were replayed since the last retrain
  running    another retrain is still in progress

Time is measured in *replayed weeks*, not wall-clock time: the replay simulates a year
of traffic in a few hours, and that is the clock the model actually experiences.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

STALE_RUN_HOURS = 6  # a "running" flag older than this is a crashed run, not a live one


def weeks_after(replayed: list[str], week: str | None) -> int:
    """Replayed weeks strictly after `week` ('' / None = after the cutoff = all)."""
    return sum(1 for w in replayed if w > (week or ""))


def is_running(state: dict[str, Any], now: datetime | None = None) -> bool:
    """True if a retrain is marked running and started less than STALE_RUN_HOURS ago (an older
    one is treated as crashed).
    """
    if not state.get("running"):
        return False
    started = state.get("started_at")
    if not started:
        return False
    now = now or datetime.now(timezone.utc)
    return now - datetime.fromisoformat(started) < timedelta(hours=STALE_RUN_HOURS)


def decide(
    record: dict[str, Any] | None,
    replayed: list[str],
    state: dict[str, Any],
    cfg: dict[str, Any],
    alerts: list[dict[str, Any]] | None = None,
    force: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Return {"retrain": bool, "reasons": [...], "suppressed_by": str|None, ...}.

    record   - the latest replay record (replay_history.jsonl line) or None
    replayed - weeks replayed so far
    state    - retrain_state.json (champion_through_week, last_retrain_week, running...)
    """
    reasons: list[str] = []
    if force:
        reasons.append("forced by operator")
    if record:
        d = record.get("drift", {})
        for feature in ("rating", "genre"):
            value = d.get(f"{feature}_psi")
            if value is not None and value > float(cfg.get("max_psi", 0.2)):
                reasons.append(f"{feature} drift: PSI {value:.3f} > {cfg.get('max_psi', 0.2)}")
        warm = record.get("online", {}).get("hit_rate", {}).get("warm|all")
        if warm is not None and warm < float(cfg.get("min_warm_hit_rate", 0.06)):
            reasons.append(
                f"quality: warm hit-rate@10 {warm:.3f} < {cfg.get('min_warm_hit_rate', 0.06)}"
            )
    age = weeks_after(replayed, state.get("champion_through_week"))
    max_age = int(cfg.get("max_model_age_weeks", 8))
    if age >= max_age:
        reasons.append(f"age: champion has not seen {age} replayed weeks (max {max_age})")
    for alert in alerts or []:
        reasons.append(f"alert: {alert.get('alertname', '?')} firing")

    since_last = (
        weeks_after(replayed, state["last_retrain_week"])
        if state.get("last_retrain_week") is not None
        else None
    )
    suppressed = None
    if reasons and not force:
        if is_running(state, now):
            suppressed = "a retrain is already running"
        elif since_last is not None and since_last < int(cfg.get("min_weeks_between", 4)):
            suppressed = (f"cooldown: last retrain {since_last} replayed week(s) ago "
                          f"(min {cfg.get('min_weeks_between', 4)})")  # fmt: skip
    return {
        "retrain": bool(reasons) and suppressed is None,
        "reasons": reasons,
        "suppressed_by": suppressed,
        "week": record.get("week") if record else None,
        "model_age_weeks": age,
        "weeks_since_last_retrain": since_last,
        "decided_at": (now or datetime.now(timezone.utc)).isoformat(),
    }


def new_alerts(alerts: list[dict[str, Any]], state: dict[str, Any]) -> list[dict[str, Any]]:
    """Firing retrain alerts that started after the last retrain began.

    An alert keeps firing until the next replay pushes better numbers, so without this
    one alert would start a retrain over and over.
    """
    last = state.get("started_at")
    if not last:
        return alerts
    last_dt = datetime.fromisoformat(last)
    fresh = []
    for alert in alerts:
        starts = alert.get("startsAt")
        try:
            started = datetime.fromisoformat(starts.replace("Z", "+00:00")) if starts else None
        except ValueError:
            started = None
        if started is None or started > last_dt:
            fresh.append(alert)
    return fresh


# ------------------------------------------------------------------ state file
def load_json(path: Path, default: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read a JSON file, or return `default` if it is missing or broken."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return dict(default or {})


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON safely: to a temp file first, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one record as a line to a JSON-lines history file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
