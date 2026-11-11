"""UI smoke tests: run the real Streamlit app (frontend/app.py) headlessly with AppTest.

The backend is replaced by FakeBackend, which answers the same REST routes with the same
JSON shapes as the FastAPI backend (and refuses unknown routes, so a frontend call to an
endpoint that doesn't exist fails the test). Every page is rendered signed out and
signed in; the sign-up / sign-in / expired-session / backend-down paths are exercised.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

FRONTEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRONTEND))
import api_client  # noqa: E402
from api_client import ApiError  # noqa: E402

APP = str(FRONTEND / "app.py")
PAGES = ["🎯 Recommendations", "🔎 Discover", "⭐ Rate movies", "📋 My ratings",
         "🛠️ Pipeline console", "❓ Help"]  # fmt: skip
MOVIES = [
    {"movie_id": m, "title": t, "year": y, "genres": g, "overview": o,
     "poster_url": "https://image.tmdb.org/t/p/w342/x.jpg" if m == 1 else None,
     "n_ratings": 100 - m, "avg_rating": 4.0,
     "ratings_recent": 12 if m == 2 else None}  # Feast online store (Phase 2)
    for m, t, y, g, o in [
        (1, "Toy Story", 1995, ["Animation"], "Toys come alive."),
        (2, "Heat", 1995, ["Crime"], "A heist goes wrong."),
        (3, "Amelie", 2001, ["Romance"], None),
    ]
]  # fmt: skip
STAGES = [{"stage": s, "status": "succeeded", "last_run": "2026-10-24T10:00:00+00:00",
           "metrics": {"total_rows": 10, "total_rows_per_sec": 5.0,
                       "tables": {"ratings": {"rows_per_sec": 5.0}}}}
          for s in ("ingest", "validate", "train_eval", "embed_movies")]  # fmt: skip


class FakeBackend:
    """Stands in for Api._call; records (method, path, token) of every request."""

    def __init__(self):
        self.calls: list[tuple[str, str, str | None]] = []
        self.users = {10000001: {"name": "Asha", "pin": "1357"}}
        self.tokens: dict[str, int] = {}
        self.ratings: dict[int, dict[int, float]] = {10000001: {}}
        self.down = False
        self.expire_tokens = False
        self.canaries: list[dict] = []

    def user(self, uid: int) -> dict:
        n = len(self.ratings.get(uid, {}))
        return {"user_id": uid, "name": self.users[uid]["name"], "kind": "app",
                "n_ratings": n, "n_history": 0,
                "created_at": "2026-10-24T10:00:00+00:00"}  # fmt: skip

    def session(self, uid: int) -> dict:
        token = f"tok-{uid}-{len(self.tokens)}"
        self.tokens[token] = uid
        return {"user": self.user(uid), "token": token,
                "expires_at": "2026-11-24T10:00:00+00:00", "pin_was_set": False}  # fmt: skip

    def __call__(self, api, method: str, path: str, **kw):  # noqa: C901 - a router
        token = api.token
        self.calls.append((method, path, token))
        if self.down:
            raise ApiError("The CineMatch service is not reachable. Is the backend running?")
        body, params = kw.get("json") or {}, kw.get("params") or {}
        owner = None if self.expire_tokens else self.tokens.get(token)
        if path == "/health":
            return {"status": "ok", "model_server": True, "canary_model_server": None,
                    "mlflow": True, "search": True, "catalogue_movies": 3, "history_users": 2}
        if path == "/movies/genres":
            return ["Animation", "Crime", "Romance"]
        if path in ("/movies/popular", "/movies/search"):
            return {"items": MOVIES, "total": len(MOVIES)}
        if path == "/movies/semantic-search" or re.fullmatch(r"/movies/\d+/similar", path):
            return {"query": params.get("q", "x"), "model": "BAAI/bge-small-en-v1.5",
                    "took_ms": 3.0, "items": [{**m, "score": 0.8} for m in MOVIES]}
        if path == "/users" and method == "POST":
            uid = max(self.users) + 1
            self.users[uid] = {"name": body["name"], "pin": body["pin"]}
            self.ratings[uid] = {}
            return self.session(uid)
        if path == "/auth/login":
            u = self.users.get(body["user_id"])
            if not u or u["pin"] != body["pin"]:
                raise ApiError("wrong profile number or PIN", 401, "auth_required")
            return self.session(body["user_id"])
        if path == "/auth/logout":
            self.tokens.pop(token, None)
            return None
        if path == "/auth/me":
            if owner is None:
                raise ApiError("session expired", 401, "auth_required")
            return self.user(owner)
        if path == "/users/examples":
            return [42]
        m = re.fullmatch(r"/users/(\d+)(/ratings|/recommendations|/features)?(?:/(\d+))?", path)
        if m:
            uid, sub = int(m.group(1)), m.group(2)
            if owner != uid:  # app profiles are private, exactly like the backend
                raise ApiError("please sign in", 401, "auth_required")
            if sub is None:
                return self.user(uid)
            if sub == "/features":
                n = len(self.ratings[uid])
                return {"user_id": uid, "source": "computed" if n else "unavailable",
                        "n_ratings": n or None, "mean_rating": 4.0 if n else None,
                        "liked_share": 0.5 if n else None, "top_genres": ["Animation"] if n else []}
            if sub == "/ratings" and method == "GET":
                return {"user_id": uid, "items": [
                    {"movie_id": k, "rating": v, "title": "Toy Story", "rated_at": None}
                    for k, v in self.ratings[uid].items()]}  # fmt: skip
            if sub == "/ratings" and method == "PUT":
                self.ratings[uid][body["movie_id"]] = body["rating"]
                return {"movie_id": body["movie_id"], "rating": body["rating"]}
            if sub == "/ratings" and method == "DELETE":
                self.ratings[uid].pop(int(m.group(3)), None)
                return None
            return {"user_id": uid, "strategy": "popularity", "ratings_used": 0,
                    "explanation": "Popular, highly rated movies.", "model_variant": "stable",
                    "items": [{**mv, "rank": i + 1, "score": 1.0} for i, mv in enumerate(MOVIES)]}
        if path == "/pipeline/stages":
            return {"stages": STAGES, "validation_tables": {"ratings": {"rows": 10}},
                    "gate_checks": {"loads": {"passed": True, "detail": "ok"}}}
        if path in ("/pipeline/runs", "/pipeline/models"):
            return {"available": False, "error": "mlflow down (test)"}
        if path == "/pipeline/monitoring":
            return {"available": False, "weeks": []}
        if path == "/pipeline/features":
            return {"online_available": True, "error": None,
                    "offline": {"as_of": "2019-03-18T00:00:00+00:00", "users": 2, "movies": 3},
                    "last_push": {"last_pushed_week": "2019-03-18"},
                    "last_replayed_week": "2019-03-18",
                    "lag_weeks": 0,
                    "apply": {"passed": True, "skew": {"mismatches": 0,
                              "user_stats": {"checked": 2}, "movie_stats": {"checked": 3}}}}
        if path == "/pipeline/alerts":
            return {"available": True, "alerts": []}
        if path == "/pipeline/retraining":
            return {"available": bool(self.canaries), "state": {},
                    "canary": {"active": False}, "decisions": [], "canaries": self.canaries}
        raise AssertionError(f"frontend called an unknown route: {method} {path}")


@pytest.fixture()
def backend(monkeypatch):
    fake = FakeBackend()

    def call(self, method, path, **kw):
        return fake(self, method, path, **kw)

    monkeypatch.setattr(api_client.Api, "_call", call)
    return fake


def app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    return at


def go(at: AppTest, page: str) -> AppTest:
    at.sidebar.radio(key="nav").set_value(page).run()
    return at


def texts(at: AppTest) -> str:
    parts = [e.value for e in (*at.markdown, *at.caption, *at.info, *at.warning, *at.success,
                               *at.error, *at.subheader, *at.header)]  # fmt: skip
    return "\n".join(str(p) for p in parts)


def no_crash(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


def sidebar_input(at: AppTest, label: str):
    return next(w for w in at.sidebar.text_input if w.label == label)


# ------------------------------------------------------------------ signed out
@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_signed_out(backend, page):
    at = go(app(), page)
    no_crash(at)
    assert not at.error, [e.value for e in at.error]


def test_welcome_page_never_lists_other_profiles(backend):
    at = app()
    no_crash(at)
    assert "Welcome to CineMatch" in texts(at)
    assert "Asha" not in texts(at)  # an existing profile must not be visible
    assert all("Asha" not in b.label for b in at.button)
    # only public routes: no profile listing, no profile data (examples = MovieLens demo ids)
    assert not [c for c in backend.calls if c[1].startswith("/users") and c[1] != "/users/examples"]


# ------------------------------------------------------------------ sign up / sign in
def test_sign_up_creates_profile_and_shows_profile_number(backend):
    at = app()
    sidebar_input(at, "Your name").set_value("Ravi")
    sidebar_input(at, "Choose a PIN (4-12 digits)").set_value("2468")
    sidebar_input(at, "Repeat PIN").set_value("2468")
    next(b for b in at.sidebar.button if b.label == "Create profile").click().run()
    no_crash(at)
    assert at.session_state["user"]["name"] == "Ravi" and at.session_state["token"]
    assert "Your profile number is **10000002**" in texts(at)
    assert "Rate 5 more movies" in texts(at)  # onboarding for a new profile


@pytest.mark.parametrize("pin, pin2, message", [
    ("12", "12", "4 to 12 digits"), ("12ab", "12ab", "4 to 12 digits"),
    ("2468", "2469", "don't match"),
])  # fmt: skip
def test_sign_up_validates_pin(backend, pin, pin2, message):
    at = app()
    sidebar_input(at, "Your name").set_value("Ravi")
    sidebar_input(at, "Choose a PIN (4-12 digits)").set_value(pin)
    sidebar_input(at, "Repeat PIN").set_value(pin2)
    next(b for b in at.sidebar.button if b.label == "Create profile").click().run()
    assert "user" not in at.session_state and message in texts(at)
    assert len(backend.users) == 1  # nothing created


def sign_in(at: AppTest, uid: int, pin: str) -> AppTest:
    at.sidebar.number_input[0].set_value(uid)
    sidebar_input(at, "PIN").set_value(pin)
    next(b for b in at.sidebar.button if b.label == "Sign in").click().run()
    return at


def test_wrong_pin_is_refused_right_pin_signs_in(backend):
    at = sign_in(app(), 10000001, "0000")
    assert "user" not in at.session_state and "wrong profile number or PIN" in texts(at)
    at = sign_in(at, 10000001, "1357")
    no_crash(at)
    assert at.session_state["user"]["name"] == "Asha"


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_signed_in_and_sends_the_token(backend, page):
    at = go(sign_in(app(), 10000001, "1357"), page)
    no_crash(at)
    assert not at.error, [e.value for e in at.error]
    private = [c for c in backend.calls if c[1].startswith("/users/10000001")]
    assert all(token for _, _, token in private), "private call without a session token"


def test_rating_a_movie_updates_my_ratings(backend):
    at = go(sign_in(app(), 10000001, "1357"), "⭐ Rate movies")
    next(b for b in at.button if b.label == "Save rating").click().run()
    no_crash(at)
    assert backend.ratings[10000001] == {1: 4.0}
    assert "you: 4★" in texts(at)


def test_taste_line_from_the_feature_store_after_rating(backend):
    at = sign_in(app(), 10000001, "1357")
    captions = "\n".join(c.value for c in at.sidebar.caption)
    assert "top genres" not in captions  # no ratings yet -> no taste line, no error
    at = go(at, "⭐ Rate movies")
    next(b for b in at.button if b.label == "Save rating").click().run()
    no_crash(at)
    captions = "\n".join(c.value for c in at.sidebar.caption)
    assert "Avg rating 4.0★ · 50% liked · top genres: Animation" in captions
    assert ("GET", "/users/10000001/features") in [(m, p) for m, p, _ in backend.calls]


def test_cards_show_recent_activity_and_console_shows_feature_store(backend):
    at = go(app(), "🔎 Discover")
    at.text_input(key="discover_q").set_value("a heist that goes wrong").run()
    no_crash(at)
    assert "🔥 12 in the last 4 weeks" in texts(at)
    at = go(app(), "🛠️ Pipeline console")
    no_crash(at)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Training snapshot"] == "2019-03-18" and metrics["Skew check"] == "passed"
    assert metrics["In sync with replay"] == "yes"


def test_canary_history_shows_the_confidence_interval(backend):
    paired = {"week": "2019-03-11", "users": 2400, "champion_hit_rate": 0.141,
              "challenger_hit_rate": 0.152, "difference": 0.011, "ci_low": -0.004,
              "ci_high": 0.026, "confidence": 0.95, "mcnemar_p": 0.17}  # fmt: skip
    record = {"finished_at": "2026-11-07T10:00:00+00:00", "outcome": "promoted",
              "challenger_version": "6", "champion_version_after": "6",
              "through_week": "2019-03-11", "reason": "all canary checks passed",
              "evaluation": {"paired": paired, "checks": [
                  {"check": "hit_rate", "passed": True, "detail": "CI -0.004..+0.026"}]}}
    old = {**record, "challenger_version": "2", "evaluation": {"paired": {
        "week": "2019-02-04", "users": 300, "champion_hit_rate": 0.12,
        "challenger_hit_rate": 0.143}}}  # recorded before the statistical check
    revert = {**record, "outcome": "reverted", "challenger_version": "2", "evaluation": None,
              "champion_version_after": "2", "reason": "manual revert"}
    backend.canaries = [old, record, revert]
    at = go(app(), "🛠️ Pipeline console")
    no_crash(at)
    table = next(df.value for df in at.dataframe if "difference (95% CI)" in df.value.columns)
    assert table["difference (95% CI)"].tolist() == ["–", "+0.011 (-0.004..+0.026)", "–"]
    assert table["outcome"].tolist() == ["⏪ reverted by operator", "✅ promoted", "✅ promoted"]


def test_discover_search_and_more_like_this(backend):
    at = go(app(), "🔎 Discover")
    at.text_input(key="discover_q").set_value("a heist that goes wrong").run()
    no_crash(at)
    assert "80% match" in texts(at)
    next(b for b in at.button if b.label == "More like this").click().run()
    no_crash(at)
    assert "Movies like Toy Story" in texts(at)
    assert any(re.fullmatch(r"/movies/1/similar", c[1]) for c in backend.calls)


def test_sign_out_forgets_the_profile(backend):
    at = sign_in(app(), 10000001, "1357")
    next(b for b in at.sidebar.button if b.label == "Sign out").click().run()
    no_crash(at)
    assert "user" not in at.session_state and "token" not in at.session_state
    assert not backend.tokens  # session revoked on the backend too


# ------------------------------------------------------------------ failures
def test_expired_session_signs_out_with_a_message(backend):
    at = sign_in(app(), 10000001, "1357")
    backend.expire_tokens = True
    at.run()
    no_crash(at)
    assert "user" not in at.session_state
    assert "session has expired" in texts(at)


def test_backend_down_gives_friendly_messages_not_crashes(backend):
    backend.down = True
    for page in PAGES:
        at = go(app(), page)
        no_crash(at)
    assert "Backend offline" in "\n".join(str(e.value) for e in at.sidebar.error)


def test_console_shows_pipeline_speed_and_feature_importance(backend, monkeypatch):
    import test_app_ui as me

    extra = [
        {"stage": "eda", "status": "succeeded", "last_run": "2026-11-11T10:00:00+00:00",
         "metrics": {"ratings": 25000095, "users": 162541, "density": 0.0026, "seconds": 61.0,
                     "top_1pct_movies_share_of_ratings": 0.31}},
        {"stage": "explain", "status": "succeeded", "last_run": "2026-11-11T10:05:00+00:00",
         "metrics": {"available": True, "k": 10, "users": 5000, "seconds": 120.0,
                     "ranking": ["als_gap", "content_sim", "als_score"],
                     "importance": {"als_gap": 0.03, "content_sim": 0.01, "als_score": 0.005}}},
    ]
    monkeypatch.setattr(me, "STAGES", me.STAGES + extra)
    at = go(app(), "🛠️ Pipeline console")
    no_crash(at)
    table = next(df.value for df in at.dataframe if "summary" in df.value.columns)
    summary = dict(zip(table["stage"], table["summary"]))
    assert summary["explain"] == ("top features: als_gap, content_sim, als_score "
                                  "(5,000 held-out users)")
    assert summary["eda"].startswith("25,000,095 ratings · 162,541 users")
    shown = texts(at)
    assert "Pipeline speed (seconds per stage, last run)" in shown
    assert "What drives the hybrid model (feature importance)" in shown
