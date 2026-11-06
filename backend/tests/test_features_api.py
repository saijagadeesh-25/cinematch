"""Phase 2: online features in the API - real Feast store, missing store, failures, privacy."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import feature_logic
from app.features import FeatureClient, live_user_features
from app.main import create_app
from app.model_client import ModelClient

ROOT = Path(__file__).resolve().parents[2]
AS_OF = datetime(2019, 3, 18, tzinfo=timezone.utc)


def _ts(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


# MovieLens history of the test users (conftest HISTORY) with dates
RATINGS = pd.DataFrame([(7, 1, 4.0, _ts("2019-03-10")), (7, 2, 3.5, _ts("2018-01-01")),
                        (42, 318, 5.0, _ts("2018-06-01")), (42, 1, 2.0, _ts("2019-03-15"))],
                       columns=["userId", "movieId", "rating", "timestamp"])  # fmt: skip
GENRES = pd.Series({1: ["Adventure", "Animation"], 2: ["Adventure", "Fantasy"],
                    318: ["Crime", "Drama"]})  # fmt: skip


@pytest.fixture()
def feature_repo(settings):
    """The real feature_repo/, with an offline snapshot loaded into its online store."""
    repo = settings.repo_dir
    shutil.copytree(ROOT / "feature_repo", repo / "feature_repo",
                    ignore=shutil.ignore_patterns("__pycache__"))  # fmt: skip
    out = repo / "data" / "features"
    out.mkdir(parents=True)
    users = feature_logic.user_features(RATINGS, GENRES, AS_OF)
    movies = feature_logic.movie_features(RATINGS, AS_OF)
    users.to_parquet(out / "user_features.parquet", index=False)
    movies.to_parquet(out / "movie_features.parquet", index=False)
    pytest.importorskip("feast")
    from feast import FeatureStore

    path = repo / "feature_repo"
    cli = "import sys; from feast.cli.cli import cli; sys.exit(cli())"
    subprocess.run([sys.executable, "-c", cli, "-c", str(path), "apply"], check=True,
                   capture_output=True, env={**os.environ, "FEAST_USAGE": "False"})  # fmt: skip
    FeatureStore(repo_path=str(path)).materialize(
        start_date=datetime(2000, 1, 1, tzinfo=timezone.utc), end_date=AS_OF.replace(day=19))
    return path


@pytest.fixture()
def feast_client(settings, fake_model, search_engine, feature_repo):
    model = ModelClient(settings, transport=httpx.MockTransport(fake_model))
    with TestClient(create_app(settings, model_client=model, search=search_engine,
                               features=FeatureClient(feature_repo))) as c:  # fmt: skip
        yield c


def signup(client, name="Sai", pin="2468"):
    body = client.post("/users", json={"name": name, "pin": pin}).json()
    return body["user"]["user_id"], {"Authorization": f"Bearer {body['token']}"}


# ------------------------------------------------------------------ with Feast
def test_movies_carry_online_features(feast_client):
    toy = feast_client.get("/movies/1").json()
    assert toy["ratings_recent"] == 2 and toy["popularity_rank"] == 1
    assert 0.5 <= toy["bayes_rating"] <= 5
    shawshank = feast_client.get("/movies/318").json()
    assert shawshank["ratings_recent"] == 0  # rated, but not in the last 4 weeks
    rec = feast_client.get("/users/7/recommendations").json()
    by_id = {m["movie_id"]: m for m in rec["items"]}
    assert by_id[318]["popularity_rank"] == 2 and by_id[260]["bayes_rating"] is None  # unrated
    hits = feast_client.get("/movies/semantic-search", params={"q": "toys"}).json()["items"]
    assert any(h["ratings_recent"] is not None for h in hits)
    assert feast_client.get("/movies/popular").json()["items"][0]["popularity_rank"] is not None


def test_movielens_user_features_come_from_the_store(feast_client):
    f = feast_client.get("/users/7/features").json()
    assert f["source"] == "feature_store" and f["n_ratings"] == 2 and f["mean_rating"] == 3.75
    assert f["top_genres"] == ["Adventure", "Animation", "Fantasy"]
    assert f["ratings_recent"] == 1  # 2019-03-10 is within 4 weeks of the snapshot


def test_health_metrics_and_console(feast_client):
    assert feast_client.get("/health").json()["feature_store"] is True
    feast_client.get("/movies/1")
    text = feast_client.get("/metrics").text
    assert "cinematch_feature_store_up 1.0" in text
    assert 'cinematch_feature_lookups_total{outcome="hit",view="movie_stats"}' in text
    console = feast_client.get("/pipeline/features").json()
    assert console["online_available"] is True and console["error"] is None


def test_console_lag_counts_weeks_after_the_snapshot(settings, feast_client):
    import json

    mon = settings.repo_dir / "monitoring_state"
    mon.mkdir(parents=True, exist_ok=True)
    reports = settings.reports_dir
    (reports / "features_metrics.json").write_text(json.dumps({"as_of": "2019-03-18T00:00:00"}))
    # the week starting exactly at the snapshot moment counts (it is not in the snapshot)
    (mon / "replay_state.json").write_text(json.dumps(
        {"replayed": ["2019-03-04", "2019-03-11", "2019-03-18", "2019-03-25"]}))
    assert feast_client.get("/pipeline/features").json()["lag_weeks"] == 2
    (mon / "feature_online.json").write_text(json.dumps({"last_pushed_week": "2019-03-18"}))
    assert feast_client.get("/pipeline/features").json()["lag_weeks"] == 1
    (mon / "feature_online.json").write_text(json.dumps({"last_pushed_week": "2019-03-25"}))
    assert feast_client.get("/pipeline/features").json()["lag_weeks"] == 0


def test_a_failing_lookup_degrades_to_no_features(feast_client):
    service = feast_client.app.state.service
    store = service.features._get()

    def boom(**_):
        raise RuntimeError("database is locked")

    store.get_online_features = boom
    toy = feast_client.get("/movies/1").json()
    assert toy["title"] == "Toy Story" and toy["bayes_rating"] is None
    assert feast_client.get("/users/7/features").json()["source"] == "unavailable"
    assert 'outcome="error"' in feast_client.get("/metrics").text
    assert "database is locked" in feast_client.get("/pipeline/features").json()["error"]


# ------------------------------------------------------------------ without Feast
def test_without_a_feature_store_everything_still_works(client):
    assert client.get("/health").json()["feature_store"] is False
    toy = client.get("/movies/1").json()
    assert toy["title"] == "Toy Story" and toy["bayes_rating"] is None
    assert client.get("/users/7/recommendations").status_code == 200
    assert client.get("/users/42/features").json() == {
        "user_id": 42, "source": "unavailable", "n_ratings": None, "mean_rating": None,
        "rating_std": None, "liked_share": None, "days_active": None, "ratings_recent": None,
        "top_genres": []}  # fmt: skip
    assert "cinematch_feature_store_up 0.0" in client.get("/metrics").text
    assert client.get("/pipeline/features").json()["online_available"] is False


def test_app_profile_features_are_computed_and_private(client):
    uid, auth = signup(client)
    assert client.get(f"/users/{uid}/features", headers=auth).json()["source"] == "unavailable"
    for movie, rating in ((1, 5.0), (318, 3.0)):
        client.put(f"/users/{uid}/ratings", json={"movie_id": movie, "rating": rating},
                   headers=auth)  # fmt: skip
    f = client.get(f"/users/{uid}/features", headers=auth).json()
    assert f["source"] == "computed" and f["n_ratings"] == 2 and f["mean_rating"] == 4.0
    assert f["liked_share"] == 0.5 and f["ratings_recent"] == 2
    assert f["top_genres"] == ["Adventure", "Animation", "Crime"]
    assert client.get(f"/users/{uid}/features").status_code == 401  # no token
    _, other = signup(client, "Ravi", "1111")
    assert client.get(f"/users/{uid}/features", headers=other).status_code == 403
    assert client.get("/users/999/features").status_code == 404


def test_live_features_match_the_offline_definition():
    ratings = [{"movie_id": 1, "rating": 4.0, "rated_at": "2019-03-10T00:00:00"},
               {"movie_id": 2, "rating": 3.5, "rated_at": "2018-01-01T00:00:00+00:00"}]
    live = live_user_features(ratings, GENRES.to_dict(), now=AS_OF)
    offline = feature_logic.user_features(RATINGS[RATINGS.userId == 7], GENRES, AS_OF).iloc[0]
    for col in feature_logic.USER_FEATURES:
        assert live[col] == (list(offline[col]) if col == "user_top_genres" else offline[col])
    assert live_user_features([], {}) is None


def test_client_retries_after_a_failed_start(tmp_path, monkeypatch):
    client = FeatureClient(tmp_path / "nowhere")
    assert client.movies([1]) == {} and "no Feast repo" in client.error
    assert client.ping() is False  # within the retry window: no new attempt
    import app.features as features

    monkeypatch.setattr(features, "RETRY_AFTER_S", 0.0)
    client._next_try = 0.0
    assert client.ping() is False and client.user(1) is None
