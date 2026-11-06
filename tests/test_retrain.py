"""Phase 8b: training-set assembly, retrain triggers, canary decision and CLI helpers."""

import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pyarrow.dataset as ds
import pytest

from cinematch.retrain import canary, cycle, training_set, triggers

NOW = datetime(2026, 10, 24, 12, tzinfo=timezone.utc)
CFG = {"max_psi": 0.2, "min_warm_hit_rate": 0.06, "max_model_age_weeks": 8,
       "min_weeks_between": 4}  # fmt: skip
WEEKS = [f"2019-{m:02d}-{d:02d}" for m, d in [(1, 7), (1, 14), (1, 21), (1, 28), (2, 4)]]


# ------------------------------------------------------------------ training_set
def _write_parquet(path, rows, extra=None):
    df = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    for col, val in (extra or {}).items():
        df[col] = val
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def test_training_set_adds_replay_weeks_up_to_through_week(tmp_path):
    hist = tmp_path / "train_ratings.parquet"
    _write_parquet(hist / "part-0.parquet", [(1, 10, 4.0, 100), (2, 11, 3.0, 200)],
                   extra={"event_ts": pd.Timestamp("2018-01-01")})  # fmt: skip
    replay = tmp_path / "replay"
    for i, week in enumerate(WEEKS[:3]):
        part = replay / f"week_start={week}" / "part-0.parquet"
        _write_parquet(part, [(3, 12 + i, 5.0, 300 + i)])
    out = tmp_path / "training_ratings.parquet"

    m = training_set.build(hist, replay, "", out)
    assert m["training_ratings"] == 2 and m["replay_weeks_added"] == 0

    m = training_set.build(hist, replay, WEEKS[1], out)  # rebuild overwrites
    table = ds.dataset(str(out)).to_table().to_pandas()
    assert m == {"through_week": WEEKS[1], "replay_weeks_added": 2, "history_ratings": 2,
                 "replay_ratings_added": 2, "training_ratings": 4}  # fmt: skip
    assert list(table.columns) == ["userId", "movieId", "rating", "timestamp"]
    assert sorted(table.movieId) == [10, 11, 12, 13]  # week 3 (movie 14) not included

    with pytest.raises(ValueError, match="not a replay week"):
        training_set.build(hist, replay, "2030-01-01", out)


# ------------------------------------------------------------------ triggers
def _record(week="2019-02-04", rating_psi=0.05, genre_psi=0.03, warm=0.12):
    return {"week": week, "drift": {"rating_psi": rating_psi, "genre_psi": genre_psi},
            "online": {"hit_rate": {"warm|all": warm}}}  # fmt: skip


def test_no_retrain_when_all_within_limits():
    d = triggers.decide(_record(), WEEKS, {"champion_through_week": ""}, CFG, now=NOW)
    assert d["retrain"] is False and d["reasons"] == [] and d["model_age_weeks"] == 5


@pytest.mark.parametrize(
    "record, state, expect",
    [
        (_record(rating_psi=0.31), {}, "rating drift"),
        (_record(genre_psi=0.25), {}, "genre drift"),
        (_record(warm=0.02), {}, "quality"),
        (_record(), {"champion_through_week": ""}, None),  # age 5 < 8
    ],
)
def test_each_trigger(record, state, expect):
    d = triggers.decide(record, WEEKS, state, CFG, now=NOW)
    if expect is None:
        assert not d["retrain"]
    else:
        assert d["retrain"] and any(r.startswith(expect) for r in d["reasons"])


def test_age_cooldown_running_and_force():
    many = [f"2019-{m:02d}-01" for m in range(1, 11)]  # 10 replayed weeks
    aged = triggers.decide(None, many, {"champion_through_week": ""}, CFG, now=NOW)
    assert aged["retrain"] and aged["reasons"][0].startswith("age")

    recent = {"champion_through_week": "", "last_retrain_week": many[-2]}  # 1 week ago
    cooled = triggers.decide(None, many, recent, CFG, now=NOW)
    assert not cooled["retrain"] and cooled["suppressed_by"].startswith("cooldown")
    forced = triggers.decide(None, many, recent, CFG, force=True, now=NOW)
    assert forced["retrain"] and "forced by operator" in forced["reasons"]

    running = {"champion_through_week": "", "running": True,
               "started_at": (NOW - timedelta(hours=1)).isoformat()}  # fmt: skip
    busy = triggers.decide(None, many, running, CFG, now=NOW)
    assert busy["suppressed_by"].startswith("a retrain")
    stale = {**running, "started_at": (NOW - timedelta(hours=10)).isoformat()}
    assert triggers.decide(None, many, stale, CFG, now=NOW)["retrain"]  # crashed run ignored


def test_alerts_trigger_once():
    alert = {"alertname": "DataDriftDetected", "startsAt": "2026-10-24T10:00:00Z"}
    d = triggers.decide(None, WEEKS, {}, CFG, alerts=[alert], now=NOW)
    assert d["retrain"] and d["reasons"] == ["alert: DataDriftDetected firing"]
    # a retrain started after the alert began -> the same alert must not trigger again
    state = {"started_at": "2026-10-24T11:00:00+00:00"}
    assert triggers.new_alerts([alert], state) == []
    newer = {**alert, "startsAt": "2026-10-24T11:30:00Z"}
    assert triggers.new_alerts([newer], state) == [newer]


# ------------------------------------------------------------------ canary
METRICS = """
# TYPE cinematch_model_request_seconds histogram
cinematch_model_request_seconds_bucket{le="0.01",variant="stable"} 80.0
cinematch_model_request_seconds_bucket{le="0.025",variant="stable"} 100.0
cinematch_model_request_seconds_bucket{le="+Inf",variant="stable"} 100.0
cinematch_model_request_seconds_count{variant="stable"} 100.0
cinematch_model_request_seconds_sum{variant="stable"} 0.9
cinematch_model_request_seconds_bucket{le="0.01",variant="canary"} 5.0
cinematch_model_request_seconds_bucket{le="0.025",variant="canary"} 20.0
cinematch_model_request_seconds_bucket{le="+Inf",variant="canary"} 20.0
cinematch_model_request_seconds_count{variant="canary"} 20.0
cinematch_model_request_seconds_sum{variant="canary"} 0.3
# TYPE cinematch_model_errors_total counter
cinematch_model_errors_total{kind="unreachable",variant="canary"} 1.0
cinematch_model_errors_total{kind="http_500",variant="canary"} 1.0
"""


def test_parse_backend_metrics_and_quantile():
    live = canary.parse_backend_metrics(METRICS)
    assert live["stable"]["requests"] == 100 and live["stable"]["errors"] == 0
    assert live["canary"]["errors"] == 2 and live["canary"]["error_rate"] == pytest.approx(0.1)
    # stable: 95th of 100 -> between 80 (0.01) and 100 (0.025): 0.01 + 0.015 * 15/20
    assert live["stable"]["p95_s"] == pytest.approx(0.02125)
    assert canary.histogram_quantile(0.5, []) is None


def _live(c_req=20, c_err=0.0, s_p95=0.02, c_p95=0.025):
    return {"stable": {"requests": 200, "error_rate": 0.0, "p95_s": s_p95},
            "canary": {"requests": c_req, "error_rate": c_err, "p95_s": c_p95}}  # fmt: skip


PAIRED = {"week": "2019-02-11", "users": 300, "champion_hit_rate": 0.12,
          "challenger_hit_rate": 0.13}  # fmt: skip
CCFG = {"min_requests": 10, "max_error_rate_increase": 0.02, "max_latency_ratio": 1.5,
        "max_hit_rate_drop": 0.02}  # fmt: skip


def test_canary_promotes_when_everything_passes():
    d = canary.decide(_live(), PAIRED, CCFG)
    assert d["decision"] == "promote" and d["failed"] == []


@pytest.mark.parametrize(
    "live, paired, force, failed",
    [
        (_live(c_req=3), PAIRED, False, ["canary_traffic"]),
        (_live(c_err=0.1), PAIRED, False, ["error_rate"]),
        (_live(c_p95=0.5), PAIRED, False, ["latency_p95"]),
        (_live(), {**PAIRED, "challenger_hit_rate": 0.05}, False, ["hit_rate"]),
        (_live(), PAIRED, True, ["operator"]),
    ],
)
def test_canary_rolls_back_on_any_failed_check(live, paired, force, failed):
    d = canary.decide(live, paired, CCFG, force_rollback=force)
    assert d["decision"] == "rollback" and d["failed"] == failed


def _hits(both, champion_only, challenger_only, neither):
    champ = [1] * both + [1] * champion_only + [0] * challenger_only + [0] * neither
    chall = [1] * both + [0] * champion_only + [1] * challenger_only + [0] * neither
    return champ, chall


def test_mcnemar_exact_matches_hand_computed_values():
    assert canary.mcnemar_exact(0, 0) == 1.0
    assert canary.mcnemar_exact(5, 5) == 1.0
    # 9 vs 1 discordant pairs: 2 * (C(10,0) + C(10,1)) / 2^10 = 22 / 1024
    assert canary.mcnemar_exact(9, 1) == pytest.approx(22 / 1024)
    assert canary.mcnemar_exact(1, 9) == canary.mcnemar_exact(9, 1)  # symmetric
    assert canary.mcnemar_exact(150, 100) < 0.01


def test_paired_stats_interval_and_counts():
    same = canary.paired_stats(*_hits(40, 0, 0, 260))
    assert same["difference"] == 0 and same["ci_low"] == same["ci_high"] == 0
    assert same["mcnemar_p"] == 1.0
    s = canary.paired_stats(*_hits(150, 30, 60, 1260))  # +30 users out of 1500
    assert s["pairs"] == {"both": 150, "champion_only": 30, "challenger_only": 60,
                          "neither": 1260}  # fmt: skip
    assert s["difference"] == 0.02 and s["ci_low"] < 0.02 < s["ci_high"] and s["ci_low"] > 0
    assert s["mcnemar_p"] < 0.01
    again = canary.paired_stats(*_hits(150, 30, 60, 1260))
    assert again == s  # seeded: the same data always gives the same decision
    assert canary.paired_stats([], [])["difference"] is None


def _paired(both, champion_only, challenger_only, neither, week="2019-02-11"):
    champ, chall = _hits(both, champion_only, challenger_only, neither)
    n = len(champ)
    return {"week": week, "users": n, "champion_hit_rate": sum(champ) / n,
            "challenger_hit_rate": sum(chall) / n, **canary.paired_stats(champ, chall)}


@pytest.mark.parametrize("pairs, decision", [
    ((180, 20, 40, 1260), "promote"),   # clearly better
    ((200, 30, 30, 1240), "promote"),   # equally good, enough users: CI is narrow
    ((180, 60, 20, 1240), "rollback"),  # clearly worse
    ((10, 2, 2, 86), "rollback"),       # equal but only 100 users: CI too wide to be sure
])  # fmt: skip
def test_hit_rate_check_is_a_non_inferiority_test(pairs, decision):
    d = canary.decide(_live(), _paired(*pairs), CCFG)
    assert d["decision"] == decision
    detail = next(c["detail"] for c in d["checks"] if c["check"] == "hit_rate")
    assert "95% CI" in detail and "McNemar p=" in detail


def test_checks_without_data_are_skipped_not_failed():
    live = _live(s_p95=None)
    d = canary.decide(live, None, CCFG)
    skipped = {c["check"] for c in d["checks"] if c["passed"] is None}
    assert skipped == {"latency_p95", "hit_rate"} and d["decision"] == "promote"


# ------------------------------------------------------------------ cycle helpers
def test_set_through_week_keeps_comments(tmp_path):
    p = tmp_path / "params.yaml"
    p.write_text('als:\n  rank: 64   # keep me\nretrain:\n  through_week: ""   # set by DAG\n')
    cycle.set_through_week(p, "2019-02-04")
    assert p.read_text() == (
        'als:\n  rank: 64   # keep me\nretrain:\n  through_week: "2019-02-04"   # set by DAG\n'
    )
    p.write_text("retrain:\n  max_psi: 0.2\n")
    with pytest.raises(ValueError):
        cycle.set_through_week(p, "2019-02-04")


def test_decide_command_reads_state_and_logs_decision(tmp_path, capsys):
    state = tmp_path / "state"
    state.mkdir()
    (state / "replay_state.json").write_text(json.dumps({"replayed": WEEKS}))
    (state / "replay_history.jsonl").write_text(json.dumps(_record(warm=0.01)) + "\n")
    params = tmp_path / "params.yaml"
    params.write_text(
        f"monitoring:\n  state_dir: {state}\nretrain:\n  through_week: \"\"\n"
        "  max_psi: 0.2\n  min_warm_hit_rate: 0.06\n  max_model_age_weeks: 8\n"
        "  min_weeks_between: 4\ncanary: {}\n"
    )
    assert cycle.main(["decide", "--params", str(params)]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["retrain"] is True and out["week"] == "2019-02-04"
    logged = (state / "retrain_decisions.jsonl").read_text().splitlines()
    assert json.loads(logged[-1])["source"] == "weekly"

    # status works, and a failing command still prints JSON (for Airflow's XCom)
    assert cycle.main(["status", "--params", str(params)]) == 0
    assert cycle.main(["promote", "--params", str(params)]) == 1
    last_line = capsys.readouterr().out.strip().splitlines()[-1]
    assert "no active canary" in json.loads(last_line)["error"]
