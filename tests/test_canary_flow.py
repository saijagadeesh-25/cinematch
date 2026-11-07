"""Phase 8b: the retrain/canary commands end to end, as Airflow runs them.

Real: the `cycle` CLI, the state files, an MLflow model registry (SQLite) with real
aliases and tags, the canary decision. Simulated: docker compose (recorded instead of
run), the model servers and the backend's /metrics (canned answers). Every path that
decides which model users get is covered: start, promote, rollback, cleanup after a
crash, a failed promotion that must restore the old champion, prepare / finish.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
import yaml

from cinematch.retrain import canary, cycle

MODEL = "cinematch-recommender"
LIVE_OK = {"stable": {"requests": 200, "errors": 0, "error_rate": 0.0, "p95_s": 0.02},
           "canary": {"requests": 25, "errors": 0, "error_rate": 0.0, "p95_s": 0.021}}  # fmt: skip
LIVE_BAD = {"stable": LIVE_OK["stable"],
            "canary": {"requests": 25, "errors": 5, "error_rate": 0.2, "p95_s": 0.02}}  # fmt: skip
PAIRED = {"week": "2019-01-14", "users": 50, "champion_hit_rate": 0.12,
          "challenger_hit_rate": 0.14, "sample_users": [1, 2]}  # fmt: skip


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Params file, state dir, an MLflow registry with champion v1 + challenger v2,
    and recorders for docker compose calls."""
    import mlflow
    from mlflow import MlflowClient

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)  # MLflow keeps this globally: reset it for every test
    mlflow.set_registry_uri(uri)
    monkeypatch.chdir(tmp_path)  # artifacts land in tmp_path/mlruns
    state = tmp_path / "state"
    state.mkdir()
    (tmp_path / "reports").mkdir()
    params = {
        "paths": {"reports_dir": str(tmp_path / "reports"), "replay_dir": str(tmp_path / "replay")},
        "data": {"cutoff_date": "2019-01-01"}, "train": {"val_start": "2018-07-01"},
        "serve": {"model_name": MODEL}, "serving_store": {"dir": str(tmp_path / "serving")},
        "mlflow": {"experiment": "canary-tests"},
        "monitoring": {"state_dir": str(state), "backend_url": "http://backend.test",
                       "relevance_threshold": 4.0},
        "retrain": {"through_week": "", "max_psi": 0.2, "min_warm_hit_rate": 0.06,
                    "max_model_age_weeks": 8, "min_weeks_between": 4,
                    "git_commit": False, "dvc_push": False},
        "canary": {"weight": 0.1, "backend_url": "http://model-canary:5001",
                   "champion_url": "http://127.0.0.1:5001",
                   "challenger_url": "http://127.0.0.1:5002", "min_requests": 10,
                   "max_error_rate_increase": 0.02, "max_latency_ratio": 1.5,
                   "max_hit_rate_drop": 0.02, "eval_users": 300},
    }  # fmt: skip
    pfile = tmp_path / "params.yaml"
    # params.yaml quotes through_week with "" (the prepare command edits that line)
    pfile.write_text(yaml.safe_dump(params).replace("through_week: ''", 'through_week: ""'))

    mlflow.set_experiment("canary-tests")
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    client.create_registered_model(MODEL)
    for _ in range(2):
        with mlflow.start_run() as run:
            mlflow.log_text("model", "model/README.txt")
        client.create_model_version(MODEL, f"runs:/{run.info.run_id}/model", run.info.run_id)
    client.set_registered_model_alias(MODEL, "champion", "1")
    client.set_registered_model_alias(MODEL, "challenger", "2")

    calls: list[tuple[str, dict]] = []

    def record(*args, env=None, timeout=600):
        calls.append((" ".join(args), env or {}))

    monkeypatch.setattr(canary, "compose", record)
    monkeypatch.setattr(canary, "wait_for", lambda *a, **k: None)
    monkeypatch.setattr(canary, "ensure_canary_traffic", lambda *a, **k: 0)
    monkeypatch.setattr(canary, "live_metrics", lambda url: LIVE_OK)
    monkeypatch.setattr(canary, "paired_hit_rate", lambda params, week, k=10: dict(PAIRED))
    monkeypatch.setattr(canary, "load_history", lambda d: {1: np.array([10]), 2: np.array([11])})

    warmed: list[tuple[int, str]] = []  # (number of compose calls before it, url)

    def warm(url, history, n=50, seed=0):
        warmed.append((len(calls), url))
        return min(n, len(history))

    monkeypatch.setattr(canary, "warm_up", warm)
    return {"params": str(pfile), "state": state, "client": client, "calls": calls,
            "warmed": warmed, "tmp": tmp_path}  # fmt: skip


def cli(env, capsys, *args) -> tuple[int, dict]:
    code = cycle.main([*args, "--params", env["params"]])
    last = capsys.readouterr().out.strip().splitlines()[-1]
    return code, json.loads(last)


def aliases(env) -> dict[str, str]:
    model = env["client"].get_registered_model(MODEL)
    return {k: str(v) for k, v in model.aliases.items()}


def add_replay_week(env, week="2019-01-14"):
    later = (datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat()
    with open(env["state"] / "replay_history.jsonl", "a") as fh:
        fh.write(json.dumps({"week": week, "finished_at": later}) + "\n")


def backend_splits(env) -> list[str]:
    return [c[1]["CANARY_WEIGHT"] for c in env["calls"] if c[0].endswith("backend")]


# ------------------------------------------------------------------ start
def test_canary_start_needs_a_new_challenger(env, capsys):
    env["client"].delete_registered_model_alias(MODEL, "challenger")
    code, out = cli(env, capsys, "canary-start")
    assert code == 1 and "nothing to roll out" in out["error"]
    assert env["calls"] == []  # no container touched


def test_canary_start_launches_server_and_splits_traffic(env, capsys):
    code, out = cli(env, capsys, "canary-start")
    assert code == 0 and out["phase"] == "serving"
    assert out["champion_version"] == "1" and out["challenger_version"] == "2"
    first = env["calls"][0][0]
    assert first.startswith("--profile canary up") and first.endswith("model-canary")
    backend = env["calls"][1]
    assert backend[1] == {"CANARY_MODEL_URL": "http://model-canary:5001", "CANARY_WEIGHT": "0.1"}


# ------------------------------------------------------------------ evaluate + promote
def test_good_canary_is_promoted_without_downtime(env, capsys):
    cli(env, capsys, "canary-start")
    add_replay_week(env)
    code, out = cli(env, capsys, "canary-evaluate")
    assert code == 0 and out == {"decision": "promote", "failed": [], "challenger_version": "2"}
    runs = env["client"].search_runs([env["client"].get_experiment_by_name("canary-tests")
                                      .experiment_id], "tags.run_kind = 'canary'")  # fmt: skip
    assert runs and runs[0].data.tags["decision"] == "promote"
    assert runs[0].data.metrics["paired_challenger_hit_rate"] == pytest.approx(0.14)

    env["calls"].clear()
    code, out = cli(env, capsys, "promote")
    assert code == 0 and out["outcome"] == "promoted" and out["champion_version_after"] == "2"
    # order matters: traffic to the canary first, then restart the champion server,
    # then traffic back, then remove the canary
    steps = [c[0].split()[-1] for c in env["calls"]]
    assert steps == ["backend", "model-server", "backend", "model-canary"]
    assert backend_splits(env) == ["1.0", "0.0"]
    assert aliases(env) == {"champion": "2", "previous_champion": "1"}
    assert env["client"].get_model_version(MODEL, "2").tags["canary"] == "promoted"
    state = json.loads((env["state"] / "retrain_state.json").read_text())
    assert state["running"] is False
    history = (env["state"] / "canary_history.jsonl").read_text().splitlines()
    assert json.loads(history[-1])["outcome"] == "promoted"
    assert json.loads((env["state"] / "canary_state.json").read_text())["active"] is False


@pytest.mark.parametrize("live, paired, flag, failed", [
    (LIVE_BAD, PAIRED, [], ["error_rate"]),
    (LIVE_OK, {**PAIRED, "challenger_hit_rate": 0.05}, [], ["hit_rate"]),
    (LIVE_OK, PAIRED, ["--force-rollback"], ["operator"]),
])  # fmt: skip
def test_bad_canary_is_rolled_back_and_champion_kept(env, capsys, monkeypatch, live, paired,
                                                     flag, failed):  # fmt: skip
    monkeypatch.setattr(canary, "live_metrics", lambda url: live)
    monkeypatch.setattr(canary, "paired_hit_rate", lambda params, week, k=10: dict(paired))
    cli(env, capsys, "canary-start")
    add_replay_week(env)
    code, out = cli(env, capsys, "canary-evaluate", *flag)
    assert out["decision"] == "rollback" and out["failed"] == failed
    env["calls"].clear()
    code, out = cli(env, capsys, "rollback")
    assert code == 0 and out["outcome"] == "rolled_back" and failed[0] in out["reason"]
    assert [c[0].split()[-1] for c in env["calls"]] == ["backend", "model-canary"]
    assert backend_splits(env) == ["0.0"]
    assert aliases(env) == {"champion": "1"}  # challenger alias removed, champion untouched
    assert env["client"].get_model_version(MODEL, "2").tags["canary"] == "rolled_back"


# ------------------------------------------------------------------ failures
def test_cleanup_rolls_back_a_canary_left_by_a_crash(env, capsys):
    cli(env, capsys, "canary-start")  # ... and then the DAG crashed
    code, out = cli(env, capsys, "cleanup")
    assert code == 0 and out["rolled_back"] is True
    assert out["reason"] == "pipeline failed before a decision"
    assert aliases(env)["champion"] == "1"
    code, out = cli(env, capsys, "cleanup")  # nothing left to do: a no-op
    assert code == 0 and out == {"rolled_back": False}


def test_failed_promotion_restores_the_old_champion(env, capsys, monkeypatch):
    cli(env, capsys, "canary-start")
    add_replay_week(env)
    cli(env, capsys, "canary-evaluate")

    def server_never_comes_back(url, *a, **k):
        if url.endswith(":5001"):
            raise canary.CanaryError("model-server did not become ready")

    monkeypatch.setattr(canary, "wait_for", server_never_comes_back)
    code, out = cli(env, capsys, "promote")
    assert code == 1 and "did not become ready" in out["error"]
    assert aliases(env)["champion"] == "1"  # registry put back
    code, out = cli(env, capsys, "cleanup")  # the DAG's teardown
    assert out["rolled_back"] is True and aliases(env)["champion"] == "1"


def test_evaluate_and_promote_need_an_active_canary(env, capsys):
    for command in ("canary-evaluate", "promote", "rollback"):
        code, out = cli(env, capsys, command)
        assert code == 1 and "no active canary" in out["error"]


# ------------------------------------------------------------------ revert champion
def _promote_v2(env, capsys):
    cli(env, capsys, "canary-start")
    add_replay_week(env)
    cli(env, capsys, "canary-evaluate")
    cli(env, capsys, "promote")
    env["calls"].clear()


def test_revert_champion_goes_back_without_downtime(env, capsys):
    _promote_v2(env, capsys)
    code, out = cli(env, capsys, "revert-champion", "--reason", "v2 recommends odd films")
    assert code == 0 and out["outcome"] == "reverted"
    assert out["champion_version_before"] == "2" and out["champion_version_after"] == "1"
    # target up on the canary server first, then traffic, registry, champion restart, back
    steps = [c[0].split()[-1] for c in env["calls"]]
    assert steps == ["model-canary", "backend", "model-server", "backend", "model-canary"]
    assert env["calls"][0][0].startswith("--profile canary up")
    assert backend_splits(env) == ["1.0", "0.0"]
    assert aliases(env) == {"champion": "1", "previous_champion": "2"}  # challenger dropped
    history = [json.loads(x) for x in
               (env["state"] / "canary_history.jsonl").read_text().splitlines()]  # fmt: skip
    assert history[-1]["reason"] == "v2 recommends odd films"
    assert json.loads((env["state"] / "canary_state.json").read_text())["last_outcome"] == \
        "reverted"  # fmt: skip
    # and forward again to an explicit version
    code, out = cli(env, capsys, "revert-champion", "--to", "2")
    assert code == 0 and aliases(env)["champion"] == "2"


def test_revert_champion_refuses_unsafe_requests(env, capsys):
    code, out = cli(env, capsys, "revert-champion")
    assert code == 1 and "no previous_champion" in out["error"]
    code, out = cli(env, capsys, "revert-champion", "--to", "1")
    assert code == 1 and "already the champion" in out["error"]
    code, out = cli(env, capsys, "revert-champion", "--to", "9")
    assert code == 1  # no such version
    cli(env, capsys, "canary-start")
    code, out = cli(env, capsys, "revert-champion", "--to", "2")
    assert code == 1 and "canary is running" in out["error"]
    cli(env, capsys, "rollback")  # v2 is now tagged canary=rolled_back
    code, out = cli(env, capsys, "revert-champion", "--to", "2")
    assert code == 1 and "failed its canary" in out["error"]
    assert aliases(env) == {"champion": "1"}
    env["calls"].clear()
    code, out = cli(env, capsys, "revert-champion", "--to", "2", "--force")
    assert code == 0 and aliases(env)["champion"] == "2"


def test_failed_revert_keeps_the_current_champion(env, capsys, monkeypatch):
    _promote_v2(env, capsys)

    def champion_server_never_comes_back(url, *a, **k):
        if url.endswith(":5001"):
            raise canary.CanaryError("model-server did not become ready")

    monkeypatch.setattr(canary, "wait_for", champion_server_never_comes_back)
    code, out = cli(env, capsys, "revert-champion")
    assert code == 1 and "did not become ready" in out["error"]
    assert aliases(env)["champion"] == "2"  # registry restored
    assert backend_splits(env)[-1] == "0.0"  # traffic back on model-server
    assert env["calls"][-1][0].startswith("--profile canary rm")  # canary removed
    assert "challenger" not in aliases(env)


# ------------------------------------------------------------------ prepare / finish
def test_prepare_sets_training_week_and_blocks_a_second_run(env, capsys):
    (env["state"] / "replay_state.json").write_text(json.dumps(
        {"replayed": ["2019-01-07", "2018-12-31"]}))  # fmt: skip
    code, out = cli(env, capsys, "prepare", "--reason", "test")
    assert code == 0 and out["through_week"] == "2019-01-07"
    assert 'through_week: "2019-01-07"' in (env["tmp"] / "params.yaml").read_text()
    code, out = cli(env, capsys, "prepare")
    assert code == 1 and "still running" in out["error"]


def test_finish_retrain_reads_the_registered_version(env, capsys):
    code, out = cli(env, capsys, "finish-retrain")
    assert code == 1 and "no version" in out["error"]
    (env["tmp"] / "reports" / "register.json").write_text(json.dumps(
        {"model_name": MODEL, "version": "2", "champion_version": "1"}))  # fmt: skip
    code, out = cli(env, capsys, "finish-retrain")
    assert code == 0 and out["challenger_version"] == "2" and out["commit"] is None


def test_watch_alerts_triggers_once_per_alert(env, capsys, monkeypatch):
    alert = {"alertname": "DataDriftDetected", "startsAt": "2026-01-01T00:00:00Z"}
    monkeypatch.setattr(cycle, "fetch_retrain_alerts", lambda url: [alert])
    code, out = cli(env, capsys, "watch-alerts")
    assert out["retrain"] is True and out["reasons"] == ["alert: DataDriftDetected firing"]
    state = env["state"] / "retrain_state.json"
    state.write_text(json.dumps({"started_at": datetime.now(timezone.utc).isoformat()}))
    code, out = cli(env, capsys, "watch-alerts")  # a retrain already started after it
    assert out["retrain"] is False and out["fresh"] == 0


def test_canary_is_warmed_up_before_users_reach_it(env, capsys):
    code, out = cli(env, capsys, "canary-start")
    assert code == 0 and out["warm_up_requests"] == 2
    steps = [c[0] for c in env["calls"]]
    assert steps[0].startswith("--profile canary up") and steps[1].endswith("backend")
    # warmed after the canary container started (1 compose call) and before the backend
    # was told to route traffic to it (the 2nd compose call); directly, not via the backend
    assert env["warmed"] == [(1, "http://127.0.0.1:5002")]


def test_probe_budget_scales_with_the_canary_weight():
    assert canary.probe_budget(100, 0.1) == 3000  # ~10 expected per 100 requests, x3
    assert canary.probe_budget(10, 0.1) == 500  # never below the old fixed budget
    assert canary.probe_budget(100, 0.0) == 30000  # weight 0 does not divide by zero


def test_warm_up_asks_the_model_directly(monkeypatch):
    seen = []

    class Resp:
        status_code = 200

        def json(self):
            return {"predictions": [{"movie_ids": [1]}]}

    class Session:
        def post(self, url, json=None, timeout=None):
            seen.append((url, json["dataframe_records"][0]))
            return Resp()

    monkeypatch.setattr(canary.requests, "Session", Session)
    history = {u: np.array([u * 10, u * 10 + 1]) for u in range(1, 81)}
    assert canary.warm_up("http://127.0.0.1:5002", history, n=50) == 50
    assert len(seen) == 50 and all(u == "http://127.0.0.1:5002/invocations" for u, _ in seen)
    users = [r["user_id"] for _, r in seen]
    assert len(set(users)) == 50  # distinct real users, with their real history excluded
    assert all(json.loads(r["exclude_json"]) == [u * 10, u * 10 + 1] for u, r in
               ((r["user_id"], r) for _, r in seen))  # fmt: skip
    assert canary.warm_up("http://x", {}, n=50) == 0


def _fake_replay(env, monkeypatch, ok=True):
    from cinematch.monitoring import replay

    def run(argv):
        assert argv[:3] == ["--next", "--pause", "0"]
        if ok:
            add_replay_week(env)
        return 0 if ok else 1

    monkeypatch.setattr(replay, "main", run)


def test_retry_canary_promotes_an_existing_version_without_retraining(env, capsys, monkeypatch):
    cli(env, capsys, "canary-start")
    cli(env, capsys, "rollback")  # v2 was rejected once
    assert aliases(env) == {"champion": "1"}
    env["calls"].clear()
    _fake_replay(env, monkeypatch)
    code, out = cli(env, capsys, "retry-canary", "--to", "2", "--reason", "fixed canary warm-up")
    assert code == 0 and out["outcome"] == "promoted"
    assert aliases(env) == {"champion": "2", "previous_champion": "1"}
    assert env["calls"][0][0].startswith("--profile canary up")
    assert env["warmed"][-1] == (1, "http://127.0.0.1:5002")  # warmed before any traffic


def test_retry_canary_rolls_back_on_failed_checks_and_errors(env, capsys, monkeypatch):
    _fake_replay(env, monkeypatch)
    monkeypatch.setattr(canary, "live_metrics", lambda url: {
        **LIVE_OK, "canary": {**LIVE_OK["canary"], "p95_s": 5.0}})  # far too slow
    code, out = cli(env, capsys, "retry-canary", "--to", "2")
    assert code == 0 and out["outcome"] == "rolled_back"
    assert out["reason"] == "failed checks: latency_p95"  # not the operator's reason
    assert aliases(env) == {"champion": "1"}
    _fake_replay(env, monkeypatch, ok=False)
    code, out = cli(env, capsys, "retry-canary", "--to", "2")
    assert code == 1 and "replay --next" in out["error"]
    assert not json.loads((env["state"] / "canary_state.json").read_text())["active"]
    assert "challenger" not in aliases(env)


def test_retry_canary_refuses_bad_requests(env, capsys):
    assert cli(env, capsys, "retry-canary")[1]["error"].startswith("pass --to")
    assert "already the champion" in cli(env, capsys, "retry-canary", "--to", "1")[1]["error"]
    assert cli(env, capsys, "retry-canary", "--to", "9")[0] == 1
    cli(env, capsys, "canary-start")
    assert "already running" in cli(env, capsys, "retry-canary", "--to", "2")[1]["error"]


# ------------------------------------------------------------------ canary helpers
def test_paired_hit_rate_compares_both_models_on_the_same_users(tmp_path, monkeypatch):
    week = tmp_path / "replay" / "week_start=2019-01-14"
    week.mkdir(parents=True)
    pd.DataFrame({"userId": [1, 1, 2, 3], "movieId": [10, 11, 12, 13],
                  "rating": [5.0, 2.0, 4.5, 5.0]}).to_parquet(week / "p.parquet")  # fmt: skip
    serving = tmp_path / "serving"
    serving.mkdir()
    np.savez(serving / "user_history.npz", user_ids=np.array([1, 2]), indptr=np.array([0, 1, 2]),
             movie_ids=np.array([1, 2]), ratings_x2=np.array([8, 8]))  # fmt: skip
    answers = {"5001": {1: [10], 2: [99]}, "5002": {1: [10], 2: [12]}}

    class Resp:
        status_code = 200

        def __init__(self, ids):
            self._ids = ids

        def json(self):
            return {"predictions": [{"movie_ids": self._ids}]}

    class Session:
        def post(self, url, json=None, timeout=None):
            rec = json["dataframe_records"][0]
            assert rec["exclude_json"] in ("[1]", "[2]")  # history is excluded
            return Resp(answers[url.split(":")[2][:4]][rec["user_id"]])

    monkeypatch.setattr(canary.requests, "Session", Session)
    params = {"paths": {"replay_dir": str(tmp_path / "replay")},
              "serving_store": {"dir": str(serving)}, "monitoring": {},
              "canary": {"champion_url": "http://h:5001", "challenger_url": "http://h:5002",
                         "eval_users": 10}}  # fmt: skip
    res = canary.paired_hit_rate(params, "2019-01-14")
    # user 3 is not in the history (new user) -> not part of the paired comparison
    assert res["users"] == 2
    assert res["champion_hit_rate"] == 0.5 and res["challenger_hit_rate"] == 1.0
    assert res["pairs"] == {"both": 1, "champion_only": 0, "challenger_only": 1, "neither": 0}
    assert res["difference"] == 0.5 and res["mcnemar_p"] == 1.0  # 1 discordant user: no evidence


def test_compose_helper_reports_failures(monkeypatch):
    import subprocess

    class Done:
        def __init__(self, code):
            self.returncode, self.stderr = code, "no such service"

    seen = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: seen.append((cmd, kw)) or Done(0))
    canary.compose("up", "-d", "backend", env={"CANARY_WEIGHT": "0.1"})
    cmd, kw = seen[0]
    assert cmd[:3] == ["docker", "compose", "up"] and kw["env"]["CANARY_WEIGHT"] == "0.1"
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: Done(1))
    with pytest.raises(canary.CanaryError, match="no such service"):
        canary.compose("up", "-d", "nope")


def test_ensure_canary_traffic_sends_probes_until_enough(monkeypatch):
    served = {"n": 0}
    monkeypatch.setattr(canary, "live_metrics",
                        lambda url: {"canary": {"requests": served["n"] // 10}})  # fmt: skip

    class Session:
        def get(self, url, params=None, timeout=None):
            served["n"] += 1

    monkeypatch.setattr(canary.requests, "Session", Session)
    sent = canary.ensure_canary_traffic("http://b", [1, 2, 3], min_requests=3)
    assert sent == 50 and served["n"] == 50  # 2 rounds of 25 -> 5 canary requests >= 3
    assert canary.ensure_canary_traffic("http://b", [], 3) == 0
