import json

import httpx

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.model_client import ModelClient


def test_health_reports_model_and_store(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_server"] is True
    assert body["mlflow"] is False  # nothing listening in tests -> reported, not a crash
    assert body["catalogue_movies"] == 5 and body["history_users"] == 2


def test_request_id_is_returned_and_metrics_exposed(client):
    resp = client.get("/movies/popular?limit=2", headers={"X-Request-ID": "abc123"})
    assert resp.headers["X-Request-ID"] == "abc123"
    text = client.get("/metrics").text
    assert (
        'cinematch_http_requests_total{method="GET",route="/movies/popular",status="200"}' in text
    )


def test_search_and_movie_details(client):
    hits = client.get("/movies/search", params={"q": "star wars"}).json()
    assert hits["total"] == 2
    assert [m["movie_id"] for m in hits["items"]] == [260, 1196]  # most rated first
    toy = client.get("/movies/1").json()
    assert toy["poster_url"].endswith("/toy.jpg") and toy["genres"] == ["Adventure", "Animation"]
    assert client.get("/movies/search", params={"genre": "Drama"}).json()["total"] == 1


def test_unknown_movie_is_404_with_error_body(client):
    resp = client.get("/movies/123456")
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found" and resp.json()["error"]["request_id"]


def signup(client, name="Sai", pin="2468"):
    body = client.post("/users", json={"name": name, "pin": pin}).json()
    return body["user"]["user_id"], {"Authorization": f"Bearer {body['token']}"}


def test_new_profile_flow_popularity_then_fold_in(client, fake_model):
    body = client.post("/users", json={"name": "Sai", "pin": "2468"}).json()
    user, uid = body["user"], body["user"]["user_id"]
    assert uid >= 10_000_000 and user["kind"] == "app" and len(body["token"]) > 30
    client.headers["Authorization"] = f"Bearer {body['token']}"

    recs = client.get(f"/users/{uid}/recommendations?k=3").json()
    assert recs["strategy"] == "popularity" and len(recs["items"]) == 3

    assert (
        client.put(f"/users/{uid}/ratings", json={"movie_id": 260, "rating": 5}).status_code == 200
    )
    client.put(f"/users/{uid}/ratings", json={"movie_id": 1196, "rating": 4.5})
    recs = client.get(f"/users/{uid}/recommendations?k=3").json()
    assert recs["strategy"] == "fold_in" and recs["ratings_used"] == 2
    assert recs["explanation"] == "Personalised from the 2 movies you rated."
    assert not {260, 1196} & {m["movie_id"] for m in recs["items"]}
    assert (
        recs["items"][0]["title"] == "Shawshank Redemption, The" and recs["items"][0]["rank"] == 1
    )

    ratings = client.get(f"/users/{uid}/ratings").json()["items"]
    assert {r["movie_id"] for r in ratings} == {260, 1196} and ratings[0]["title"]
    assert client.delete(f"/users/{uid}/ratings/260").status_code == 204
    assert client.delete(f"/users/{uid}/ratings/260").status_code == 404


def test_movielens_user_uses_als_and_excludes_history(client, fake_model):
    recs = client.get("/users/42/recommendations?k=2").json()
    assert recs["strategy"] == "als"
    sent = fake_model.requests[-1]
    assert sent["user_id"] == 42 and json.loads(sent["exclude_json"]) == [318]
    assert 318 not in [m["movie_id"] for m in recs["items"]]

    # after rating something new in the app: history + new rating go through fold-in
    client.put("/users/42/ratings", json={"movie_id": 260, "rating": 4.0})
    recs = client.get("/users/42/recommendations").json()
    assert recs["strategy"] == "fold_in"
    assert json.loads(fake_model.requests[-1]["ratings_json"]) == {"318": 5.0, "260": 4.0}

    user = client.get("/users/42").json()
    assert user["kind"] == "movielens" and user["n_history"] == 1 and user["n_ratings"] == 1


def test_unknown_movies_from_model_are_skipped(client):
    recs = client.get("/users/7/recommendations?k=6").json()
    assert 99999 not in [m["movie_id"] for m in recs["items"]]  # not in catalogue


@pytest.mark.parametrize(
    "method, url, body, status",
    [
        ("get", "/users/555/recommendations", None, 404),  # unknown MovieLens user
        ("get", "/users/10000099", None, 401),  # app profiles need a session
        ("put", "/users/7/ratings", {"movie_id": 1, "rating": 6}, 422),
        ("put", "/users/7/ratings", {"movie_id": 1, "rating": 3.3}, 422),
        ("put", "/users/7/ratings", {"movie_id": 424242, "rating": 3}, 400),
        ("post", "/users", {"name": "   ", "pin": "1234"}, 422),
        ("post", "/users", {"name": "Sai", "pin": "12"}, 422),  # PIN too short
        ("post", "/users", {"name": "Sai"}, 422),  # PIN required
        ("get", "/users/7/recommendations?k=0", None, 422),
        ("post", "/recommendations", {"ratings": {"424242": 4}}, 400),
    ],
)
def test_bad_requests_get_clear_errors(client, method, url, body, status):
    resp = (
        getattr(client, method)(url, json=body)
        if body is not None
        else getattr(client, method)(url)
    )
    assert resp.status_code == status
    err = resp.json()["error"]
    assert err["code"] and err["message"]


def test_stateless_recommendations(client):
    recs = client.post("/recommendations", json={"ratings": {"318": 5}, "k": 2}).json()
    assert recs["strategy"] == "fold_in" and recs["user_id"] is None
    assert 318 not in [m["movie_id"] for m in recs["items"]]


def test_model_down_gives_503_not_500(client, fake_model):
    fake_model.down = True
    resp = client.get("/users/42/recommendations")
    assert resp.status_code == 503 and resp.json()["error"]["code"] == "model_unavailable"
    assert client.get("/health").json()["status"] == "degraded"
    # everything that doesn't need the model keeps working
    assert client.get("/movies/search?q=toy").status_code == 200


def test_real_unreachable_model_server(settings):
    dead = Settings(**{**settings.__dict__, "model_url": "http://127.0.0.1:9"})
    with TestClient(create_app(dead, model_client=ModelClient(dead))) as c:
        resp = c.get("/users/42/recommendations")
    assert resp.status_code == 503


def test_pipeline_console_survives_missing_reports_and_mlflow(client, settings):
    (settings.reports_dir / "gate_metrics.json").write_text(json.dumps({"passed": False}))
    (settings.reports_dir / "ingest_metrics.json").write_text(json.dumps({"total_rows": 10}))
    stages = {s["stage"]: s for s in client.get("/pipeline/stages").json()["stages"]}
    assert (
        stages["ingest"]["status"] == "succeeded"
        and stages["ingest"]["metrics"]["total_rows"] == 10
    )
    assert stages["sanity_gate"]["status"] == "failed"
    assert stages["train_final"]["status"] == "not_run"
    # the analysis stages: explain writes feature_importance.json, eda eda_metrics.json
    (settings.reports_dir / "feature_importance.json").write_text(json.dumps({"available": True}))
    stages = {s["stage"]: s for s in client.get("/pipeline/stages").json()["stages"]}
    assert stages["explain"]["status"] == "succeeded" and stages["eda"]["status"] == "not_run"
    assert client.get("/pipeline/runs").json()["available"] is False
    assert client.get("/pipeline/models").json()["available"] is False


def test_canary_requires_url(settings):
    bad = Settings(**{**settings.__dict__, "canary_weight": 0.5, "canary_model_url": ""})
    with pytest.raises(ValueError, match="CANARY_MODEL_URL"):
        bad.validate()


def test_profiles_are_private(client):
    a_id, a_auth = signup(client, "Asha", "1111")
    b_id, b_auth = signup(client, "Ben", "2222")
    client.put(f"/users/{a_id}/ratings", json={"movie_id": 1, "rating": 4}, headers=a_auth)

    # no token, or someone else's token -> refused; no way to list profiles
    assert client.get(f"/users/{a_id}/ratings").status_code == 401
    assert client.get(f"/users/{a_id}/ratings", headers=b_auth).status_code == 403
    assert client.put(f"/users/{a_id}/ratings", json={"movie_id": 2, "rating": 1},
                      headers=b_auth).status_code == 403  # fmt: skip
    assert client.get(f"/users/{a_id}/recommendations", headers=b_auth).status_code == 403
    assert client.get("/users").status_code in (404, 405)
    assert client.get(f"/users/{a_id}", headers=a_auth).json()["n_ratings"] == 1
    # MovieLens users are public demo personas
    assert client.get("/users/42/recommendations").status_code == 200


def test_login_me_logout(client):
    uid, _ = signup(client, "Asha", "1357")
    assert client.post("/auth/login", json={"user_id": uid, "pin": "0000"}).status_code == 401
    unknown = client.post("/auth/login", json={"user_id": 10_000_999, "pin": "1357"})
    assert unknown.status_code == 401
    session = client.post("/auth/login", json={"user_id": uid, "pin": "1357"}).json()
    auth = {"Authorization": f"Bearer {session['token']}"}
    assert session["user"]["name"] == "Asha" and session["pin_was_set"] is False
    assert client.get("/auth/me", headers=auth).json()["user_id"] == uid
    assert client.post("/auth/logout", headers=auth).status_code == 204
    assert client.get("/auth/me", headers=auth).status_code == 401  # token revoked
    assert client.get("/auth/me").status_code == 401


def test_five_wrong_pins_lock_the_profile(client):
    uid, _ = signup(client, "Asha", "1357")
    codes = [client.post("/auth/login", json={"user_id": uid, "pin": "9999"}).status_code
             for _ in range(5)]  # fmt: skip
    assert codes == [401, 401, 401, 401, 429]
    # even the right PIN is refused while locked
    resp = client.post("/auth/login", json={"user_id": uid, "pin": "1357"})
    assert resp.status_code == 429 and resp.json()["error"]["code"] == "too_many_attempts"


def test_pins_and_tokens_are_never_stored_in_clear(client, settings):
    import sqlite3

    uid, auth = signup(client, "Asha", "1357")
    conn = sqlite3.connect(settings.app_db)
    pin_hash = conn.execute("SELECT pin_hash FROM users WHERE user_id=?", (uid,)).fetchone()[0]
    tokens = [r[0] for r in conn.execute("SELECT token_hash FROM sessions")]
    assert pin_hash.startswith("pbkdf2_sha256$") and "1357" not in pin_hash
    assert auth["Authorization"].split()[1] not in tokens


def test_old_profile_without_pin_sets_it_at_first_sign_in(client, settings):
    import sqlite3

    conn = sqlite3.connect(settings.app_db)
    uid = conn.execute("INSERT INTO users(name, created_at) VALUES (?, ?)",
                       ("Old", "2026-10-20T10:00:00+00:00")).lastrowid
    conn.commit()
    first = client.post("/auth/login", json={"user_id": uid, "pin": "4242"}).json()
    assert first["pin_was_set"] is True
    assert client.post("/auth/login", json={"user_id": uid, "pin": "1111"}).status_code == 401


def test_metrics_report_model_server_liveness(client, fake_model):
    assert 'cinematch_model_server_up{variant="stable"} 1.0' in client.get("/metrics").text
    fake_model.down = True
    assert 'cinematch_model_server_up{variant="stable"} 0.0' in client.get("/metrics").text


def test_alertmanager_webhook_is_counted(client):
    payload = {
        "status": "firing",
        "receiver": "backend-webhook",
        "alerts": [
            {"status": "firing", "labels": {"alertname": "DataDriftDetected", "feature": "genre"},
             "annotations": {"summary": "drift"}},
            {"status": "resolved", "labels": {"alertname": "ModelServerDown"}, "annotations": {}},
        ],
        "groupLabels": {}, "version": "4",
    }  # fmt: skip
    assert client.post("/alerts/webhook", json=payload).status_code == 204
    text = client.get("/metrics").text
    assert (
        'cinematch_alerts_received_total{alertname="DataDriftDetected",status="firing"} 1.0' in text
    )
    assert 'alertname="ModelServerDown",status="resolved"' in text


def test_monitoring_and_alerts_endpoints_degrade_gracefully(client, settings):
    assert client.get("/pipeline/monitoring").json()["available"] is False
    assert client.get("/pipeline/alerts").json()["available"] is False  # no alertmanager in tests
    mon = settings.monitoring_dir
    mon.mkdir(parents=True)
    (mon / "replay_history.jsonl").write_text(
        '{"week": "2019-01-07"}\nnot json\n{"week": "2019-01-14"}\n'
    )
    weeks = client.get("/pipeline/monitoring").json()["weeks"]
    assert [w["week"] for w in weeks] == ["2019-01-07", "2019-01-14"]  # corrupt line skipped


def test_retraining_endpoint_reads_dag_state(client, settings):
    assert client.get("/pipeline/retraining").json()["available"] is False
    mon = settings.monitoring_dir
    mon.mkdir(parents=True, exist_ok=True)
    (mon / "retrain_state.json").write_text(json.dumps({"champion_through_week": "2019-02-11"}))
    (mon / "retrain_decisions.jsonl").write_text(
        json.dumps({"retrain": True, "reasons": ["age"], "decided_at": "x"}) + "\nbroken\n"
    )
    (mon / "canary_history.jsonl").write_text(json.dumps({"outcome": "promoted"}) + "\n")
    body = client.get("/pipeline/retraining").json()
    assert body["available"] and body["state"]["champion_through_week"] == "2019-02-11"
    assert len(body["decisions"]) == 1 and body["canaries"][0]["outcome"] == "promoted"
    assert body["canary"] == {"active": False}


def test_semantic_search_finds_by_description(client):
    body = client.get("/movies/semantic-search", params={"q": "star wars farm boy"}).json()
    assert body["model"] == "hash:64" and body["took_ms"] >= 0
    ids = [m["movie_id"] for m in body["items"]]
    assert ids[0] == 260 and len(ids) == 5  # whole test catalogue, best match first
    top = body["items"][0]
    assert top["title"].startswith("Star Wars") and -1 <= top["score"] <= 1

    drama = client.get("/movies/semantic-search", params={"q": "prison", "genre": "Drama"}).json()
    assert [m["movie_id"] for m in drama["items"]] == [318]
    old = client.get("/movies/semantic-search",
                     params={"q": "space", "year_from": 1970, "year_to": 1980}).json()  # fmt: skip
    assert {m["movie_id"] for m in old["items"]} == {260, 1196}


def test_similar_movies_excludes_itself(client):
    body = client.get("/movies/260/similar", params={"limit": 2}).json()
    ids = [m["movie_id"] for m in body["items"]]
    assert 260 not in ids and len(ids) == 2  # (hash test embedder: order is not semantic)
    assert body["query"].startswith("Star Wars")
    assert client.get("/movies/424242/similar").status_code == 404


@pytest.mark.parametrize(
    "params, status",
    [({"q": "x"}, 422), ({}, 422), ({"q": "space", "year_from": 2000, "year_to": 1990}, 400),
     ({"q": "space", "limit": 99}, 422)],
)  # fmt: skip
def test_semantic_search_validates_input(client, params, status):
    resp = client.get("/movies/semantic-search", params=params)
    assert resp.status_code == status and resp.json()["error"]["message"]


def test_search_down_gives_503_and_rest_keeps_working(settings, fake_model):
    from app.embedding import HashEmbedder
    from app.search import SemanticSearch

    # no alias in an empty in-memory Qdrant = index never built
    engine = SemanticSearch(settings, embedder=HashEmbedder(64))
    model = ModelClient(settings, transport=httpx.MockTransport(fake_model))
    with TestClient(create_app(settings, model_client=model, search=engine)) as c:
        resp = c.get("/movies/semantic-search", params={"q": "space robots"})
        assert resp.status_code == 503 and resp.json()["error"]["code"] == "search_unavailable"
        health = c.get("/health").json()
        assert health["search"] is False and health["status"] == "ok"
        assert "cinematch_search_up 0.0" in c.get("/metrics").text
        assert c.get("/movies/search", params={"q": "toy"}).status_code == 200


def test_index_built_with_another_model_is_refused(settings, search_engine):
    from app.search import SemanticSearch

    (settings.reports_dir / "search_index.json").write_text(json.dumps({"model": "other-model"}))
    engine = SemanticSearch(settings, client=search_engine.client, embedder=search_engine._embedder)
    assert engine.ping() is False and "other-model" in engine.problem
