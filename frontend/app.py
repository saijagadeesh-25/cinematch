"""CineMatch web app (Streamlit).

Talks to the backend REST API only (BACKEND_URL); it has no access to models, data
files or MLflow. Run locally:  streamlit run frontend/app.py
"""

from __future__ import annotations

import os
from datetime import datetime

import pandas as pd
import streamlit as st

from api_client import Api, ApiError
from ui import card_html, inject_css

MLFLOW_UI = os.environ.get("PUBLIC_MLFLOW_URL", "http://localhost:5000")
API_DOCS = os.environ.get("PUBLIC_API_URL", "http://localhost:8000") + "/docs"
GRAFANA_UI = os.environ.get("PUBLIC_GRAFANA_URL", "http://localhost:3000")
PROMETHEUS_UI = os.environ.get("PUBLIC_PROMETHEUS_URL", "http://localhost:9090")
ALERTMANAGER_UI = os.environ.get("PUBLIC_ALERTMANAGER_URL", "http://localhost:9093")
AIRFLOW_UI = os.environ.get("PUBLIC_AIRFLOW_URL", "http://localhost:8080")
STARS = [x / 2 for x in range(1, 11)]  # 0.5 .. 5.0

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")
inject_css()
api = Api()
COOKIE = "cm_session"  # remembers the signed-in profile on this browser (30 days)
NAV_DISCOVER, NAV_RATE = "🔎 Discover", "⭐ Rate movies"


# ------------------------------------------------------------------ helpers
def safe(fn, *args, **kwargs):
    """Call the API; show a friendly error instead of a stack trace."""
    try:
        return fn(*args, **kwargs)
    except ApiError as exc:
        if exc.status == 401 and st.session_state.get("token"):
            sign_out(call_backend=False)
            st.warning("Your session has expired - please sign in again.")
            return None
        st.error(exc.message)
        return None


def star_label(r: float) -> str:
    """A rating as text, e.g. "4.5 ★"."""
    return f"{r:.1f} ★"


def when(iso: str | None) -> str:
    """An ISO timestamp as local date and time, or "—" when missing."""
    if not iso:
        return "—"
    return datetime.fromisoformat(iso).astimezone().strftime("%d %b %Y, %H:%M")


def current_user() -> dict | None:
    """The signed-in (or loaded MovieLens) user, or None."""
    return st.session_state.get("user")


def refresh_user() -> None:
    """Reload the current user from the backend, e.g. after a rating changed their count."""
    user = current_user()
    if user:
        fresh = safe(api.user, user["user_id"])
        if fresh:
            st.session_state["user"] = fresh


def my_ratings() -> dict[int, float]:
    """The signed-in user's ratings in this app, fetched once and reused across reruns."""
    user = current_user()
    if not user:
        return {}
    cached = st.session_state.get("_ratings")
    if cached is None or cached[0] != user["user_id"]:
        data = safe(api.ratings, user["user_id"]) or {"items": []}
        cached = (user["user_id"], {r["movie_id"]: r["rating"] for r in data["items"]})
        st.session_state["_ratings"] = cached
    return cached[1]


def ratings_changed() -> None:
    """Forget cached ratings and taste after a rating was saved or removed."""
    st.session_state.pop("_ratings", None)
    st.session_state.pop("_taste", None)
    refresh_user()


def my_taste() -> dict | None:
    """The signed-in user's stats from the feature store; fetched once per rating change."""
    user = current_user()
    if not user:
        return None
    cached = st.session_state.get("_taste")
    if cached is None or cached[0] != user["user_id"]:
        try:  # optional extra: never show an error for it
            data = api.user_features(user["user_id"])
        except ApiError:
            data = None
        cached = (user["user_id"], data)
        st.session_state["_taste"] = cached
    return cached[1]


def taste_line(f: dict | None) -> str:
    """One-line taste summary for the sidebar (average, share liked, top genres); "" if unknown."""
    if not f or f.get("source") == "unavailable" or not f.get("n_ratings"):
        return ""
    genres = ", ".join(f.get("top_genres") or []) or "–"
    return (f"Avg rating {f['mean_rating']:.1f}★ · {f['liked_share']:.0%} liked · "
            f"top genres: {genres}")  # fmt: skip


def _cookie_script(value: str, max_age: int) -> None:
    # Streamlit can read cookies (st.context.cookies) but not set them: a tiny invisible
    # same-origin iframe does it. `value` is only ever our own session token (or "").
    st.iframe(f"<script>parent.document.cookie = '{COOKIE}={value}; path=/; "
              f"max-age={max_age}; SameSite=Strict';</script>", height=1)  # fmt: skip


def start_session(session: dict, remember: bool) -> None:
    """After sign-up / sign-in: keep the token for this tab (and the browser if asked)."""
    st.session_state.update(user=session["user"], token=session["token"])
    st.session_state.pop("_ratings", None)
    st.session_state.pop("_signed_out", None)
    if remember:
        st.session_state["_cookie"] = (session["token"], 30 * 86400)


def sign_out(call_backend: bool = True) -> None:
    """Sign out: end the backend session (unless it already expired) and clear the browser state."""
    if call_backend and st.session_state.get("token"):
        try:
            api.logout()
        except ApiError:
            pass
    for key in ("user", "token", "_ratings"):
        st.session_state.pop(key, None)
    api.token = None
    st.session_state["_signed_out"] = True  # don't restore from the old cookie in this tab
    st.session_state["_cookie"] = ("", 0)  # delete it in the browser


def restore_session() -> None:
    """Every run: use this tab's token, or the one remembered in the browser cookie."""
    pending = st.session_state.pop("_cookie", None)
    if pending is not None:
        _cookie_script(*pending)
    if st.session_state.get("token"):
        api.token = st.session_state["token"]
        return
    if st.session_state.get("user") or st.session_state.get("_signed_out"):
        return  # a public MovieLens persona, or signed out on purpose
    token = st.context.cookies.get(COOKIE)
    if not token:
        return
    api.token = token
    try:
        user = api.me()
    except ApiError:  # expired or revoked
        api.token = None
        st.session_state["_signed_out"] = True
        _cookie_script("", 0)
        return
    st.session_state.update(user=user, token=token)


def go_to(page: str, **state) -> None:
    """Button callback: switch page (runs before the sidebar radio is drawn)."""
    st.session_state.update(state)
    st.session_state["nav"] = page


def rate_popover(movie: dict, key: str, current: float | None) -> None:
    """The "☆ Rate" button and its popover with a star slider; saves through the API."""
    user = current_user()
    if not user:
        return
    with st.popover(f"★ {current:g} · change" if current else "☆ Rate"):
        rating = st.select_slider("Your rating", STARS, value=current or 4.0,
                                  format_func=star_label, key=f"{key}-stars")  # fmt: skip
        if st.button("Save rating", type="primary", key=f"{key}-save"):
            if safe(api.rate, user["user_id"], movie["movie_id"], rating):
                st.toast(f"Saved {star_label(rating)} for {movie['title']}")
                ratings_changed()
                st.rerun()


def movie_card(movie: dict, key_prefix: str, rank: int | None = None,
               score: float | None = None, similar: bool = True) -> None:  # fmt: skip
    """One movie card: poster, details, rating button and "More like this"."""
    key = f"{key_prefix}-{movie['movie_id']}"
    mine = my_ratings().get(movie["movie_id"])
    with st.container(border=True):
        st.markdown(card_html(movie, rank, score, mine), unsafe_allow_html=True)
        left, right, _ = st.columns([1, 1, 1])
        with left:
            rate_popover(movie, key, mine)
        if similar:
            right.button("More like this", key=f"{key}-sim", on_click=go_to,
                         args=(NAV_DISCOVER,), kwargs={"similar_to": movie})  # fmt: skip


def movie_grid(movies: list[dict], key_prefix: str, ranked: bool = False,
               scored: bool = False, similar: bool = True) -> None:  # fmt: skip
    """Movie cards in two columns."""
    cols = st.columns(2)
    for i, movie in enumerate(movies):
        with cols[i % 2]:
            movie_card(movie, key_prefix, movie.get("rank") if ranked else None,
                       movie.get("score") if scored else None, similar)  # fmt: skip


# ------------------------------------------------------------------ sidebar: profile
def sidebar() -> None:
    """Sidebar: service status, sign up / sign in / MovieLens demo user, taste summary, sign out."""
    st.sidebar.title("🎬 CineMatch")
    health = None
    try:
        health = api.health()
    except ApiError:
        pass
    if health is None:
        st.sidebar.error("Backend offline")
    elif health["status"] == "ok":
        st.sidebar.success("All services running", icon="✅")
    else:
        st.sidebar.warning("Recommendations degraded – model service unreachable", icon="⚠️")

    user = current_user()
    if user:
        st.sidebar.markdown(f"**Signed in as:** {user['name']}")
        rated = user["n_ratings"] + user.get("n_history", 0)
        st.sidebar.caption(f"Profile #{user['user_id']} · {rated} rated movies")
        taste = taste_line(my_taste())
        if taste:
            st.sidebar.caption(taste)
        if st.sidebar.button("Sign out" if st.session_state.get("token") else "Switch profile"):
            sign_out()
            st.rerun()
        return

    st.sidebar.markdown("### Start here")
    new_tab, signin_tab, ml_tab = st.sidebar.tabs(["New", "Sign in", "MovieLens"])
    with signin_tab:
        with st.form("sign-in"):
            uid = st.number_input("Profile number", min_value=10_000_000, step=1,
                                  value=None, placeholder="e.g. 10000001")  # fmt: skip
            pin = st.text_input("PIN", type="password", max_chars=12)
            remember = st.checkbox("Remember me on this device", value=True)
            if st.form_submit_button("Sign in", type="primary"):
                if not uid or not pin:
                    st.warning("Enter your profile number and PIN.")
                else:
                    session = safe(api.login, int(uid), pin.strip())
                    if session:
                        start_session(session, remember)
                        if session["pin_was_set"]:
                            st.session_state["_notice"] = "PIN saved for your profile."
                        st.rerun()
        st.caption("Forgot your profile number? It was shown when you created the profile.")
    with new_tab:
        with st.form("new-profile"):
            name = st.text_input("Your name", max_chars=60, placeholder="e.g. Sai")
            pin = st.text_input("Choose a PIN (4-12 digits)", type="password", max_chars=12)
            pin2 = st.text_input("Repeat PIN", type="password", max_chars=12)
            remember = st.checkbox("Remember me on this device", value=True, key="remember-new")
            if st.form_submit_button("Create profile", type="primary"):
                pin, pin2 = pin.strip(), pin2.strip()
                if not name.strip():
                    st.warning("Please type a name first.")
                elif not (pin.isdigit() and 4 <= len(pin) <= 12):
                    st.warning("The PIN must be 4 to 12 digits.")
                elif pin != pin2:
                    st.warning("The two PINs don't match.")
                else:
                    session = safe(api.create_user, name.strip(), pin)
                    if session:
                        start_session(session, remember)
                        st.session_state["_notice"] = (
                            f"Profile created. Your profile number is "
                            f"**{session['user']['user_id']}** - you need it with your PIN "
                            "to sign in on another device."
                        )
                        st.rerun()
    with ml_tab:
        examples = (safe(api.example_users) or []) if health else []
        with st.form("ml-profile"):
            uid = st.number_input("MovieLens user id", min_value=1, step=1,
                                  value=examples[0] if examples else 1)  # fmt: skip
            if examples:
                st.caption("Try: " + ", ".join(str(e) for e in examples))
            if st.form_submit_button("Load user"):
                if int(uid) >= 10_000_000:
                    st.warning("That's an app profile - use the *Sign in* tab.")
                else:
                    found = safe(api.user, int(uid))
                    if found:
                        st.session_state["user"] = found
                        st.session_state.pop("_ratings", None)
                        st.rerun()


# ------------------------------------------------------------------ pages
def page_recommendations() -> None:
    """Recommendations page (welcome page when nobody is signed in)."""
    user = current_user()
    if not user:
        st.header("Welcome to CineMatch 🎬")
        st.markdown(
            '<div class="cm-hero"><b>Movie picks that learn your taste.</b><br>'
            "Create a profile in the sidebar, rate a few movies you know, and the "
            "recommendations update straight away.</div>",
            unsafe_allow_html=True,
        )
        c = st.columns(3)
        c[0].markdown("**1 · Profile**  \nNew here? Create a profile with a PIN in the sidebar "
                      "(*New*). Been here before? Use *Sign in* with your profile number and "
                      "PIN.")  # fmt: skip
        c[1].markdown("**2 · Rate**  \nRate 5 movies you have seen on *Rate movies* - search "
                      "by title or genre.")  # fmt: skip
        c[2].markdown("**3 · Enjoy**  \nCome back here for your picks, or describe a movie "
                      "in your own words on *Discover*.")  # fmt: skip
        st.button("Try Discover without a profile →", on_click=go_to, args=(NAV_DISCOVER,))
        return

    st.header("Recommended for you")
    rated = len(my_ratings())
    if user.get("kind") == "app" and rated < 5:
        with st.container(border=True):
            st.markdown(f"**Rate {5 - rated} more movie{'s' if 5 - rated != 1 else ''} to "
                        "unlock personalised picks**")  # fmt: skip
            st.progress(rated / 5, text=f"{rated} of 5 rated")
            st.button("Rate movies →", type="primary", on_click=go_to, args=(NAV_RATE,))

    c1, c2, _ = st.columns([1, 1, 4])
    k = c1.selectbox("Show", [10, 20, 30], key="rec_k", label_visibility="collapsed",
                     format_func=lambda n: f"{n} movies")  # fmt: skip
    if c2.button("↻ Refresh"):
        st.rerun()
    with st.spinner("Finding movies for you…"):
        recs = safe(api.recommendations, user["user_id"], k)
    if not recs:
        return
    icon = {"als": "🎯", "fold_in": "✨", "popularity": "🔥"}[recs["strategy"]]
    st.info(f"{icon} {recs['explanation']}")
    movie_grid(recs["items"], "rec", ranked=True)


def page_rate() -> None:
    """Rate movies page: popular movies, title search and genre filter."""
    st.header("Rate movies")
    if not current_user():
        st.info("👈 Create or load a profile in the sidebar first, then rate movies you have "
                "seen.")  # fmt: skip
    c1, c2 = st.columns([3, 1])
    query = c1.text_input("Search by title", placeholder="e.g. matrix, toy story, godfather")
    genres = safe(api.genres) or []
    genre = c2.selectbox("Genre", ["Any"] + genres)
    if query.strip() or genre != "Any":
        result = safe(api.search, query, None if genre == "Any" else genre, 20)
        if result is None:
            return
        st.caption(f"{result['total']:,} matches · showing the {len(result['items'])} most rated")
        items = result["items"]
        if not items:
            st.warning("No movies found. Check the spelling or try a shorter word.")
    else:
        st.subheader("Popular movies to start with")
        items = (safe(api.popular, 12) or {"items": []})["items"]
    movie_grid(items, "rate")


EXAMPLE_QUERIES = [
    "a space adventure with robots",
    "a heist that goes wrong",
    "romantic comedy in paris",
    "a dog trying to get home",
    "detective hunting a serial killer",
]


def page_discover() -> None:
    """Discover page: semantic search by description, filters and "More like this"."""
    st.header("Discover movies")
    st.caption("Describe the kind of movie you want in your own words - we match it against "
               "the plot, genres and title of every movie (semantic search).")  # fmt: skip
    if "discover_q" not in st.session_state:
        st.session_state["discover_q"] = ""
    chips = st.columns(len(EXAMPLE_QUERIES))
    for col, example in zip(chips, EXAMPLE_QUERIES):
        if col.button(example, key=f"ex-{example}", width="stretch"):
            st.session_state["discover_q"] = example
            st.session_state.pop("similar_to", None)
    query = st.text_input(
        "What are you in the mood for?", key="discover_q",
        placeholder="e.g. a feel-good movie about friendship and cooking",
    )  # fmt: skip
    c1, c2, c3 = st.columns([2, 3, 1])
    genres = safe(api.genres) or []
    genre = c1.selectbox("Genre", ["Any"] + genres, key="discover_genre")
    years = c2.slider("Released between", 1900, 2025, (1900, 2025), key="discover_years")
    limit = c3.selectbox("Results", [10, 20, 30], key="discover_limit")

    similar_to = st.session_state.get("similar_to")
    if similar_to:
        st.subheader(f"Movies like {similar_to['title']}")
        if st.button("← Back to search"):
            st.session_state.pop("similar_to")
            st.rerun()
        with st.spinner("Looking for similar plots…"):
            result = safe(api.similar, similar_to["movie_id"], limit)
    elif len(query.strip()) >= 2:
        year_from, year_to = (None, None) if years == (1900, 2025) else years
        with st.spinner("Searching…"):
            result = safe(api.semantic_search, query.strip(),
                          None if genre == "Any" else genre, year_from, year_to, limit)  # fmt: skip
    else:
        st.info("Type a description above or pick one of the examples.")
        return
    if not result:
        return
    if not result["items"]:
        st.warning("Nothing matched - try fewer filters or a different description.")
        return
    st.caption(f"{len(result['items'])} results in {result['took_ms']:.0f} ms · "
               f"model {result['model']}")  # fmt: skip
    movie_grid(result["items"], "disc", scored=True)


def page_my_ratings() -> None:
    """My ratings page: every rating with a Remove button."""
    st.header("My ratings")
    user = current_user()
    if not user:
        st.info("👈 Create or load a profile first.")
        return
    if user["kind"] == "movielens":
        st.caption(f"This MovieLens user also has {user['n_history']} ratings in the training "
                   "data; below are only the ratings added in this app.")  # fmt: skip
    data = safe(api.ratings, user["user_id"])
    if not data:
        return
    if not data["items"]:
        st.info("No ratings yet. Use **Rate movies** to add some.")
        return
    for r in data["items"]:
        c1, c2, c3 = st.columns([5, 1, 1])
        c1.write(r.get("title") or f"Movie {r['movie_id']}")
        c2.write(star_label(r["rating"]))
        if c3.button("Remove", key=f"del-{r['movie_id']}"):
            safe(api.unrate, user["user_id"], r["movie_id"])
            ratings_changed()
            st.rerun()


STATUS_ICON = {"succeeded": "✅", "failed": "❌", "not_run": "⏳"}
SECONDS_KEYS = ("seconds", "total_seconds", "fit_seconds", "duration_s", "elapsed_s")


def stage_seconds(m: dict | None) -> float | None:
    """How long a stage took, from whichever key its report uses (None = not reported)."""
    for key in SECONDS_KEYS:
        value = (m or {}).get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def stage_summary(stage: str, m: dict | None) -> str:
    """One-line summary of a stage's report for the console table ("" if not applicable)."""
    if not m:
        return ""
    try:
        if stage == "ingest":
            return f"{m['total_rows']:,} rows · {m['total_rows_per_sec']:,.0f} rows/s"
        if stage == "validate":
            return f"{m['critical_failed']} critical / {m['warning_failed']} warning checks failed"
        if stage == "transform":
            return (f"{m['train_ratings']:,} train / {m['replay_ratings']:,} replay ratings · "
                    f"{m['replay_weeks']} weeks")  # fmt: skip
        if stage == "train_eval":
            return (f"NDCG@10 ALS {m['als_warm_ndcg_at_10']:.3f} vs popularity "
                    f"{m['pop_warm_ndcg_at_10']:.3f}")  # fmt: skip
        if stage == "train_final":
            users, items = f"{m['factor_users']:,}", f"{m['factor_items']:,}"
            return f"{users} users × {items} movies · {m['fit_seconds']:.0f}s"
        if stage == "train_reranker":
            k = m.get("k", 10)
            state = "hybrid ON" if m["enabled"] else "plain ALS"
            if f"als_all_ndcg_at_{k}" not in m:
                return f"{state} · {m['reason']}"
            return (f"{state} · NDCG@{k} ALS {m[f'als_all_ndcg_at_{k}']:.3f} → hybrid "
                    f"{m[f'hybrid_all_ndcg_at_{k}']:.3f} ({m['test_users']:,} held-out users)")
        if stage == "explain":
            if not m.get("available"):
                return m.get("reason", "")
            top = ", ".join(m["ranking"][:3])
            return f"top features: {top} ({m['users']:,} held-out users)"
        if stage == "eda":
            return (f"{m['ratings']:,} ratings · {m['users']:,} users · density "
                    f"{m['density']:.2%} · top 1% movies get "
                    f"{m['top_1pct_movies_share_of_ratings']:.0%} of ratings")  # fmt: skip
        if stage == "export_model":
            return f"{m['model_dir_mb']} MB model"
        if stage == "sanity_gate":
            checks = f"{m['checks_passed']}/{m['checks_total']} checks"
            return f"{checks} · p95 {m['latency_p95_ms']:.1f} ms"
        if stage == "register":
            return f"version {m['version']} · champion v{m['champion_version']}"
        if stage == "serving_store":
            return f"{m['users']:,} users · {m['ratings']:,} ratings"
        if stage == "training_set":
            return (f"{m['training_ratings']:,} ratings · {m['replay_weeks_added']} replay weeks "
                    "added")  # fmt: skip
        if stage == "embed_movies":
            return (f"{m['movies']:,} movies · {m['movies_per_second']:,.0f}/s · "
                    f"self-retrieval {m['self_retrieval_at_1']:.0%}")  # fmt: skip
        if stage == "search_index":
            return f"{m['points']:,} vectors in {m['collection']} (alias {m['alias']})"
        if stage == "features":
            return (f"{m['users']:,} users · {m['movies']:,} movies · as of "
                    f"{m['as_of'][:10]}")  # fmt: skip
        if stage == "feature_store":
            skew = m["skew"]
            compared = skew["user_stats"]["checked"] + skew["movie_stats"]["checked"]
            return f"online store loaded · skew check {compared} compared, " \
                f"{skew['mismatches']} mismatches"  # fmt: skip
    except (KeyError, TypeError, ValueError):
        pass
    return ""


def page_pipeline() -> None:
    """Pipeline console: pipeline, models, monitoring, feature store and retraining tabs."""
    st.header("Pipeline console")
    st.caption(
        f"[MLflow]({MLFLOW_UI}) · [Grafana]({GRAFANA_UI}) · [Prometheus]({PROMETHEUS_UI}) · "
        f"[Alertmanager]({ALERTMANAGER_UI}) · [API docs]({API_DOCS})"
    )
    if st.button("Refresh"):
        st.rerun()

    tab_pipe, tab_mon, tab_retrain, tab_models = st.tabs(
        ["Pipeline", "Live monitoring", "Retraining & canary", "Models & runs"])  # fmt: skip
    with tab_pipe:
        pipeline_tab()
    with tab_mon:
        monitoring_section()
    with tab_retrain:
        retraining_section()
    with tab_models:
        models_tab()


def pipeline_tab() -> None:
    """Console tab with service health, stage table, throughput, speed, feature importance and
    checks.
    """
    health = safe(api.health)
    if health:
        c = st.columns(5)
        c[0].metric("Model server", "up" if health["model_server"] else "DOWN")
        c[1].metric("MLflow", "up" if health["mlflow"] else "DOWN")
        c[2].metric("Movies in catalogue", f"{health['catalogue_movies']:,}")
        c[3].metric("Users with history", f"{health['history_users']:,}")
        c[4].metric("Semantic search", "up" if health.get("search") else "DOWN")

    data = safe(api.pipeline_stages)
    if data:
        st.subheader("DVC pipeline stages")
        rows = [
            {
                "": STATUS_ICON.get(s["status"], "?"),
                "stage": s["stage"],
                "status": s["status"],
                "last run": when(s["last_run"]),
                "summary": stage_summary(s["stage"], s["metrics"]),
            }
            for s in data["stages"]
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     height=36 * (len(rows) + 1) + 4)  # all stages, no inner scrolling
        failed = [r["stage"] for r in rows if r["status"] == "failed"]
        if failed:
            st.error(
                f"Failed stages: {', '.join(failed)} – see the details below and the pipeline log."
            )

        ingest = next((s["metrics"] for s in data["stages"] if s["stage"] == "ingest"), None)
        if ingest and ingest.get("tables"):
            st.subheader("Ingestion throughput (rows/second)")
            speeds = pd.Series({t: v["rows_per_sec"] for t, v in ingest["tables"].items()})
            st.bar_chart(speeds.rename("rows/s"), horizontal=True, height=220)

        timing = {s["stage"]: stage_seconds(s["metrics"]) for s in data["stages"]}
        timing = {k: v for k, v in timing.items() if v is not None}
        if timing:
            st.subheader("Pipeline speed (seconds per stage, last run)")
            st.caption(f"{sum(timing.values()):,.0f} s in total for the stages that report it")
            st.bar_chart(pd.Series(timing).rename("seconds"), horizontal=True,
                         height=28 * len(timing) + 40)  # fmt: skip

        explain = next((s["metrics"] for s in data["stages"] if s["stage"] == "explain"), None)
        if explain and explain.get("available"):
            st.subheader("What drives the hybrid model (feature importance)")
            st.caption(f"Drop in NDCG@{explain['k']} when one feature is shuffled, on "
                       f"{explain['users']:,} held-out users. Bigger = the ranking relies on it "
                       "more.")  # fmt: skip
            imp = pd.Series(explain["importance"]).sort_values(ascending=False)
            st.bar_chart(imp.rename("NDCG drop"), horizontal=True, height=320)

        with st.expander("Data validation (Great Expectations)"):
            st.dataframe(pd.DataFrame(data["validation_tables"]).T, width="stretch")
        with st.expander("Model sanity gate checks"):
            gate = [{"check": n, "passed": "✅" if c["passed"] else "❌", "detail": c["detail"]}
                    for n, c in data["gate_checks"].items()]  # fmt: skip
            st.dataframe(pd.DataFrame(gate), hide_index=True, width="stretch")


def models_tab() -> None:
    """Console tab with the model registry and recent MLflow runs."""
    st.subheader("Model registry")
    models = safe(api.pipeline_models)
    if models and models["available"]:
        df = pd.DataFrame(models["versions"])
        if not df.empty:
            df["aliases"] = df["aliases"].apply(lambda a: ", ".join(a))
            df["created"] = df["created"].apply(when)
        st.dataframe(df, hide_index=True, width="stretch")
    elif models:
        st.warning(f"MLflow registry not reachable: {models.get('error')}")

    st.subheader("Recent MLflow runs")
    runs = safe(api.pipeline_runs, 15)
    if runs and runs["available"]:
        df = pd.DataFrame(runs["runs"])
        if not df.empty:
            n_failed = int((df["status"] == "FAILED").sum())
            st.caption(f"{len(df)} most recent runs · {n_failed} failed")
            df["start_time"] = df["start_time"].apply(when)
            st.dataframe(df.drop(columns=["run_id"]), hide_index=True, width="stretch")
    elif runs:
        st.warning(f"MLflow not reachable: {runs.get('error')}")


def monitoring_section() -> None:
    """Firing alerts and the weekly replay charts (drift, hit-rate, batch size)."""
    alerts = safe(api.pipeline_alerts)
    if alerts and alerts["available"]:
        if alerts["alerts"]:
            for a in alerts["alerts"]:
                icon = "🔴" if a["severity"] == "critical" else "🟠"
                extra = ", ".join(f"{k}={v}" for k, v in a["labels"].items()
                                  if k in ("feature", "segment", "variant"))  # fmt: skip
                detail = f" ({extra})" if extra else ""
                st.error(
                    f"{icon} **{a['name']}** – {a['summary']}{detail} · since {when(a['since'])}"
                )
        else:
            st.success("No active alerts", icon="✅")
    elif alerts:
        st.warning(f"Alertmanager not reachable: {alerts.get('error')}")

    mon = safe(api.pipeline_monitoring, 60)
    if not mon:
        return
    if not mon["available"]:
        st.info("No weekly replay yet. Run `python -m cinematch.monitoring.replay --next` "
                "to simulate a week of live traffic.")  # fmt: skip
        feature_store_section()
        return
    weeks = mon["weeks"]
    last = weeks[-1]
    hit = last["online"]["hit_rate"]
    c = st.columns(5)
    c[0].metric("Replayed week", f"{last['week_index']}/{last['weeks_total']}", last["week"])
    c[1].metric("Ratings in batch", f"{last['batch_ratings']:,}")
    c[2].metric("Rating PSI", f"{last['drift']['rating_psi']:.3f}")
    c[3].metric("Genre PSI", f"{last['drift']['genre_psi']:.3f}")
    c[4].metric("Hit-rate@10 (returning users)",
                f"{hit.get('warm|all', 0):.1%}" if "warm|all" in hit else "–")  # fmt: skip
    df = (
        pd.DataFrame(
            [
                {
                    "week": w["week"],
                    "rating PSI": w["drift"]["rating_psi"],
                    "genre PSI": w["drift"]["genre_psi"],
                    "new-user share": w["drift"]["new_user_share"],
                    "hit-rate returning": w["online"]["hit_rate"].get("warm|all"),
                    "hit-rate new users": w["online"]["hit_rate"].get("cold|all"),
                }
                for w in weeks
            ]
        )
        .drop_duplicates("week", keep="last")
        .set_index("week")
    )
    left, right = st.columns(2)
    left.caption("Drift vs training data (PSI; > 0.2 = significant)")
    left.line_chart(df[["rating PSI", "genre PSI"]])
    right.caption("Online hit-rate@10")
    right.line_chart(df[["hit-rate returning", "hit-rate new users"]])
    bad = [w["week"] for w in weeks if not w["validation"]["passed"]]
    if bad:
        st.error(f"Rejected batches (failed critical checks): {', '.join(bad)}")
    feature_store_section()
    st.caption(f"Live dashboards: [Grafana]({GRAFANA_UI})")


def feature_store_section() -> None:
    """Phase 2: is the Feast online store in sync with the replayed weeks?"""
    fs = safe(api.pipeline_features)
    if not fs:
        return
    st.markdown("##### Feature store (Feast)")
    if not fs["online_available"]:
        st.warning(f"Online feature store unavailable - run `dvc repro feature_store`. "
                   f"{fs.get('error') or ''}")  # fmt: skip
        return
    offline, push, apply = fs.get("offline") or {}, fs.get("last_push") or {}, fs.get("apply")
    c = st.columns(4)
    c[0].metric("Training snapshot", (offline.get("as_of") or "–")[:10])
    c[1].metric("Online store updated to", push.get("last_pushed_week") or "snapshot")
    lag = fs.get("lag_weeks") or 0
    c[2].metric("In sync with replay", "yes" if not lag else f"{lag} week(s) behind")
    if apply:
        c[3].metric("Skew check", "passed" if apply["passed"] else "FAILED",
                    f"{apply['skew']['mismatches']} mismatches", delta_color="off")  # fmt: skip


OUTCOMES = {"promoted": "✅ promoted", "rolled_back": "↩️ rolled back",
            "reverted": "⏪ reverted by operator"}


def retraining_section() -> None:
    """Retrain state, the active canary and the history of canary decisions."""
    data = safe(api.pipeline_retraining, 20)
    if not data:
        return
    if not data["available"]:
        st.info("No retraining decision yet. Trigger the `cinematch_weekly` DAG in "
                f"[Airflow]({AIRFLOW_UI}) - it replays a week and decides whether "
                "to retrain.")  # fmt: skip
        return
    state, canary = data["state"], data["canary"]
    c = st.columns(4)
    c[0].metric("Champion trained through", state.get("champion_through_week") or "cutoff")
    c[1].metric("Last retrain (data through)", state.get("last_retrain_week") or "–")
    c[2].metric("Retrain running", "yes" if state.get("running") else "no")
    if canary.get("active"):
        c[3].metric("Canary", f"v{canary['challenger_version']} @ {canary['weight']:.0%}",
                    canary.get("phase", ""))  # fmt: skip
    else:
        c[3].metric("Canary", "none", canary.get("last_outcome", ""))

    if data["canaries"]:
        rows = []
        for r in reversed(data["canaries"]):
            ev = r.get("evaluation") or {}
            paired = ev.get("paired") or {}
            rows.append({
                "finished": when(r["finished_at"]),
                "outcome": OUTCOMES.get(r["outcome"], r["outcome"]),
                "challenger": f"v{r['challenger_version']}",
                "champion after": f"v{r['champion_version_after']}",
                "data through": r.get("through_week"),
                "hit-rate champion / challenger": (
                    f"{paired['champion_hit_rate']:.3f} / {paired['challenger_hit_rate']:.3f}"
                    if paired.get("champion_hit_rate") is not None else "–"),
                "difference (95% CI)": (
                    f"{paired['difference']:+.3f} "
                    f"({paired['ci_low']:+.3f}..{paired['ci_high']:+.3f})"
                    if paired.get("ci_low") is not None else "–"),
                "reason": r["reason"],
            })  # fmt: skip
        st.caption("Canary rollouts (newest first)")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        newest = data["canaries"][-1]
        last = newest.get("evaluation") or {}
        if last.get("checks"):
            with st.expander(f"Checks of the last canary (v{newest['challenger_version']})"):
                mark = {True: "✅", False: "❌", None: "➖ skipped"}
                st.dataframe(pd.DataFrame([{"check": ch["check"], "result": mark[ch["passed"]],
                                            "detail": ch["detail"]} for ch in last["checks"]]),
                             hide_index=True, width="stretch")  # fmt: skip
    if data["decisions"]:
        st.caption("Retrain decisions (newest first)")
        st.dataframe(pd.DataFrame([{
            "decided": when(d["decided_at"]),
            "source": d.get("source", ""),
            "week": d.get("week") or "–",
            "retrain": "yes" if d["retrain"] else "no",
            "why": "; ".join(d["reasons"]) or "all checks within limits",
            "suppressed by": d.get("suppressed_by") or "",
        } for d in reversed(data["decisions"])]), hide_index=True, width="stretch")  # fmt: skip
    st.caption(f"Orchestration: [Airflow]({AIRFLOW_UI}) · runs and canary reports in "
               f"[MLflow]({MLFLOW_UI})")  # fmt: skip


def page_help() -> None:
    """Help page: a short version of the user manual."""
    st.header("How to use CineMatch")
    st.markdown("""
**1 · Pick a profile (sidebar).**
*New* - type your name and choose a 4-12 digit PIN. Note the **profile number** you get.
*Sign in* - profile number + PIN; tick "Remember me" and this browser keeps you signed in
for 30 days. Your profile and ratings are private: nobody else can see or change them.
*MovieLens* - load a public demo user from the dataset to see recommendations for
someone with a long rating history.

**2 · Rate a few movies** (*Rate movies*). Search by title or pick a genre, press
**☆ Rate** on a movie, choose ½ to 5 stars and **Save rating**. Five ratings are enough
to start; every new rating updates your recommendations immediately.

**3 · Get recommendations** (*Recommendations*). The note at the top says why you got
these movies:
- 🔥 *Popular* - we don't know your taste yet
- ✨ *Personalised from the movies you rated* - based on your ratings in this app
- 🎯 *Personalised from your full rating history* - MovieLens users

Movies you have already rated are never recommended again.

**4 · Discover** (*Discover*). Describe what you're in the mood for in your own words
("a heist that goes wrong") and filter by genre or years. **More like this** on any
movie shows films with a similar plot. No profile needed.

**5 · Fix mistakes** (*My ratings*). Remove any rating you didn't mean. Use **Sign out**
in the sidebar on a shared computer.

**Something wrong?** A red message means a service is not reachable; the sidebar shows
whether everything is running. The *Pipeline console* is for operators: pipeline
stages, live monitoring, retraining and the model registry.
        """)


PAGES = {
    "🎯 Recommendations": page_recommendations,
    "🔎 Discover": page_discover,
    "⭐ Rate movies": page_rate,
    "📋 My ratings": page_my_ratings,
    "🛠️ Pipeline console": page_pipeline,
    "❓ Help": page_help,
}

restore_session()
sidebar()
if notice := st.session_state.pop("_notice", None):
    st.success(notice, icon="✅")
choice = st.sidebar.radio("Go to", list(PAGES), key="nav", label_visibility="collapsed")
PAGES[choice]()
