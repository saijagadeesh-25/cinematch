"""Weekly replay: drift maths, batch validation, online hit-rate, state, Pushgateway."""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from cinematch.monitoring import drift, replay

WEEK = "2019-01-07"
T0 = int(datetime(2019, 1, 8, tzinfo=timezone.utc).timestamp())


def test_psi_zero_for_identical_and_grows_with_shift():
    a = np.array([10, 20, 30, 40])
    assert drift.psi(a, a * 3) == pytest.approx(0.0, abs=1e-12)  # scale doesn't matter
    small = drift.psi(a, [12, 20, 28, 40])
    big = drift.psi(a, [40, 30, 20, 10])
    assert 0 < small < 0.1 < big
    with pytest.raises(ValueError):
        drift.psi([1, 2], [1, 2, 3])


def test_rating_and_genre_counts():
    assert drift.rating_counts([0.5, 5.0, 5.0, 3.5]).tolist() == [1, 0, 0, 0, 0, 0, 1, 0, 0, 2]
    genres = {1: ["Drama"], 2: ["Comedy", "Drama"]}
    counts = drift.genre_counts(np.array([1, 2, 2, 9]), genres, ["Comedy", "Drama"])
    assert counts.tolist() == [2, 3]  # unknown movie 9 ignored


def _batch(rows):
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


def test_validate_batch_flags_each_problem():
    ok = _batch([(1, 10, 4.0, T0), (2, 11, 3.5, T0)])
    assert replay.validate_batch(ok, {10, 11}, WEEK)["passed"]

    bad = _batch([(1, 10, 4.0, T0), (1, 10, 4.0, T0), (2, 99, 7.0, T0 - 30 * 86400)])
    result = replay.validate_batch(bad, {10, 11}, WEEK)
    assert not result["passed"]
    assert set(result["failed_critical"]) == {
        "rating_in_range",
        "unique_user_movie",
        "known_movies",
    }
    assert result["failed_warning"] == ["timestamps_in_week"]


@pytest.fixture()
def replay_env(tmp_path, monkeypatch):
    """Serving store + 2 replay weeks on disk, and a fake backend."""
    serving = tmp_path / "data" / "serving"
    serving.mkdir(parents=True)
    movies = pd.DataFrame(
        {
            "movieId": [10, 11, 12, 13],
            "title": list("abcd"),
            "genres": [["Drama"], ["Comedy"], ["Drama", "Comedy"], ["Horror"]],
            "n_ratings": [100, 80, 50, 0],  # 13 was never rated in training -> "new movie"
        }
    )
    movies.to_parquet(serving / "movies.parquet", index=False)
    np.savez(serving / "user_history.npz", user_ids=np.array([1, 2]), indptr=np.array([0, 2, 3]),
             movie_ids=np.array([10, 11, 10], dtype=np.int32),
             ratings_x2=np.array([8, 6, 10], dtype=np.uint8))  # fmt: skip
    for week, rows in {
        "2018-12-31": [(1, 12, 5.0, T0 - 7 * 86400)],
        WEEK: [(1, 12, 5.0, T0), (2, 13, 4.5, T0), (7, 11, 4.0, T0), (7, 10, 2.0, T0)],
    }.items():
        d = tmp_path / "data" / "replay" / f"week_start={week}"
        d.mkdir(parents=True)
        _batch(rows).to_parquet(d / "part-0.parquet", index=False)

    calls = []

    class FakeResponse:
        status_code = 200

        def __init__(self, items, variant="stable"):
            self._body = {"items": [{"movie_id": m} for m in items], "model_variant": variant}

        def json(self):
            return self._body

    class FakeSession:
        def get(self, url, params=None, timeout=None):  # warm users: user 1 gets a hit
            calls.append(url)
            return FakeResponse([12, 11] if url.endswith("/users/1/recommendations") else [11])

        def post(self, url, json=None, timeout=None):  # cold users: popularity
            calls.append(url)
            return FakeResponse([11, 10])

    monkeypatch.setattr(replay.requests, "Session", FakeSession)
    pushed = {}

    def fake_push(gw, job, registry, timeout):
        pushed.update(gw=gw, job=job, reg=registry)

    monkeypatch.setattr(replay, "push_to_gateway", fake_push)
    params = {
        "paths": {"replay_dir": str(tmp_path / "data" / "replay")},
        "serving_store": {"dir": str(serving)},
        "monitoring": {"backend_url": "http://backend:8000", "pushgateway_url": "pg:9091",
                       "state_dir": str(tmp_path / "state"), "k": 10, "relevance_threshold": 4.0,
                       "sample_warm_users": 10, "sample_cold_users": 10},  # fmt: skip
    }
    return params, calls, pushed


def test_replay_week_end_to_end(replay_env):
    params, calls, pushed = replay_env
    assert replay.next_week(params) == "2018-12-31"
    rec = replay.replay_week(params, WEEK)

    assert rec["week_index"] == 2 and rec["batch_ratings"] == 4 and rec["validation"]["passed"]
    # users 1, 2 are in training; 7 is new -> 2 of 4 ratings from a new user
    assert rec["drift"]["new_user_share"] == pytest.approx(0.5)
    assert rec["drift"]["new_movie_share"] == pytest.approx(0.25)  # movie 13
    hr = rec["online"]["hit_rate"]
    assert hr["warm|all"] == pytest.approx(0.5)  # user 1 hit (12), user 2 missed (13)
    assert hr["cold|all"] == pytest.approx(1.0)  # user 7 liked 11, popularity showed 11
    assert sorted(calls) == sorted(["http://backend:8000/users/1/recommendations",
                                    "http://backend:8000/users/2/recommendations",
                                    "http://backend:8000/recommendations"])  # fmt: skip

    assert pushed["gw"] == "pg:9091" and pushed["job"] == "cinematch_replay"
    names = {m.name for m in pushed["reg"].collect()}
    assert {"cinematch_drift_psi", "cinematch_online_hit_rate_at_10",
            "cinematch_replay_validation_failed_checks"} <= names  # fmt: skip

    state_dir = replay.state_dir(params)
    history = [
        json.loads(line) for line in (state_dir / "replay_history.jsonl").read_text().splitlines()
    ]
    assert history[-1]["week"] == WEEK
    assert replay.load_state(params)["replayed"] == [WEEK]
    assert replay.next_week(params) == "2018-12-31"  # the earlier week is still pending


def test_cli_status_next_and_reset(replay_env, capsys):
    params, _, _ = replay_env
    import yaml

    from pathlib import Path

    pfile = Path(params["monitoring"]["state_dir"]).parent / "params.yaml"
    pfile.write_text(yaml.safe_dump(params))
    assert replay.main(["--weeks", "5", "--pause", "0", "--params", str(pfile)]) == 0
    assert len(replay.load_state(params)["replayed"]) == 2
    assert replay.main(["--status", "--params", str(pfile)]) == 0
    assert "2/2 weeks replayed; next: None" in capsys.readouterr().out
    assert replay.main(["--reset", "--params", str(pfile)]) == 0
    assert replay.load_state(params)["replayed"] == []


def test_backend_down_fails_the_run(replay_env, monkeypatch):
    params, _, _ = replay_env

    class DeadSession:
        def get(self, *a, **k):
            raise replay.requests.ConnectionError("refused")

        post = get

    monkeypatch.setattr(replay.requests, "Session", DeadSession)
    with pytest.raises(replay.ReplayError, match="backend not reachable"):
        replay.replay_week(params, WEEK)
    assert replay.load_state(params)["replayed"] == []  # a failed week is not marked done


def test_unknown_week_rejected(replay_env):
    params, _, _ = replay_env
    with pytest.raises(replay.ReplayError, match="unknown week"):
        replay.replay_week(params, "2030-01-01")
