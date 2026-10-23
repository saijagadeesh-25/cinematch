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

MLFLOW_UI = os.environ.get("PUBLIC_MLFLOW_URL", "http://localhost:5000")
API_DOCS = os.environ.get("PUBLIC_API_URL", "http://localhost:8000") + "/docs"
STARS = [x / 2 for x in range(1, 11)]  # 0.5 .. 5.0

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")
api = Api()


# ------------------------------------------------------------------ helpers
def safe(fn, *args, **kwargs):
    """Call the API; show a friendly error instead of a stack trace."""
    try:
        return fn(*args, **kwargs)
    except ApiError as exc:
        st.error(exc.message)
        return None


def star_label(r: float) -> str:
    return f"{r:.1f} ★"


def when(iso: str | None) -> str:
    if not iso:
        return "—"
    return datetime.fromisoformat(iso).astimezone().strftime("%d %b %Y, %H:%M")


def current_user() -> dict | None:
    return st.session_state.get("user")


def refresh_user() -> None:
    user = current_user()
    if user:
        fresh = safe(api.user, user["user_id"])
        if fresh:
            st.session_state["user"] = fresh


def rate_widget(movie: dict, key_prefix: str) -> None:
    user = current_user()
    if not user:
        return
    cols = st.columns([3, 1])
    rating = cols[0].select_slider("Your rating", STARS, value=4.0, format_func=star_label,
                                   key=f"{key_prefix}-slider-{movie['movie_id']}",
                                   label_visibility="collapsed")  # fmt: skip
    if cols[1].button("Save", key=f"{key_prefix}-save-{movie['movie_id']}"):
        if safe(api.rate, user["user_id"], movie["movie_id"], rating):
            st.toast(f"Saved {star_label(rating)} for {movie['title']}")
            refresh_user()


def movie_card(movie: dict, key_prefix: str, show_rank: bool = False) -> None:
    with st.container(border=True):
        left, right = st.columns([1, 3])
        if movie.get("poster_url"):
            left.image(movie["poster_url"], width="stretch")
        else:
            left.markdown("### 🎞️")
        title = f"{movie['title']} ({movie['year']})" if movie.get("year") else movie["title"]
        prefix = f"#{movie['rank']} · " if show_rank else ""
        right.markdown(f"**{prefix}{title}**")
        meta = " · ".join(movie.get("genres", [])[:4])
        if movie.get("avg_rating"):
            meta += f"  ·  avg {movie['avg_rating']:.1f}★ from {movie['n_ratings']:,} ratings"
        right.caption(meta)
        if movie.get("overview"):
            text = movie["overview"]
            right.write(text if len(text) < 240 else text[:240].rsplit(" ", 1)[0] + "…")
        with right:
            rate_widget(movie, key_prefix)


# ------------------------------------------------------------------ sidebar: profile
def sidebar() -> None:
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
        if st.sidebar.button("Switch profile"):
            st.session_state.pop("user")
            st.rerun()
        return

    st.sidebar.markdown("### Start here")
    new_tab, ml_tab = st.sidebar.tabs(["New profile", "MovieLens user"])
    with new_tab:
        with st.form("new-profile"):
            name = st.text_input("Your name", max_chars=60, placeholder="e.g. Sai")
            if st.form_submit_button("Create profile", type="primary"):
                if not name.strip():
                    st.warning("Please type a name first.")
                else:
                    created = safe(api.create_user, name.strip())
                    if created:
                        st.session_state["user"] = created
                        st.rerun()
    with ml_tab:
        examples = (safe(api.example_users) or []) if health else []
        with st.form("ml-profile"):
            uid = st.number_input("MovieLens user id", min_value=1, step=1,
                                  value=examples[0] if examples else 1)  # fmt: skip
            if examples:
                st.caption("Try: " + ", ".join(str(e) for e in examples))
            if st.form_submit_button("Load user"):
                found = safe(api.user, int(uid))
                if found:
                    st.session_state["user"] = found
                    st.rerun()


# ------------------------------------------------------------------ pages
def page_recommendations() -> None:
    st.header("Recommended for you")
    user = current_user()
    if not user:
        st.info("👈 Create a profile (or load a MovieLens user) in the sidebar to get started.")
        return
    k = st.slider("How many movies?", 5, 20, 10)
    recs = safe(api.recommendations, user["user_id"], k)
    if not recs:
        return
    icon = {"als": "🎯", "fold_in": "✨", "popularity": "🔥"}[recs["strategy"]]
    st.info(f"{icon} {recs['explanation']}")
    if recs["strategy"] == "popularity":
        st.caption("Tip: open **Rate movies** and rate 3–5 films you know.")
    cols = st.columns(2)
    for i, movie in enumerate(recs["items"]):
        with cols[i % 2]:
            movie_card(movie, "rec", show_rank=True)


def page_rate() -> None:
    st.header("Rate movies")
    if not current_user():
        st.info("👈 Create or load a profile first, then rate movies you have seen.")
    c1, c2 = st.columns([3, 1])
    query = c1.text_input("Search by title", placeholder="e.g. matrix, toy story, godfather")
    genres = safe(api.genres) or []
    genre = c2.selectbox("Genre", ["Any"] + genres)
    if query.strip() or genre != "Any":
        result = safe(api.search, query, None if genre == "Any" else genre, 20)
        if result is None:
            return
        st.caption(f"{result['total']:,} matches – showing the {len(result['items'])} most rated")
        items = result["items"]
        if not items:
            st.warning("No movies found. Check the spelling or try a shorter word.")
    else:
        st.subheader("Popular movies to start with")
        items = (safe(api.popular, 12) or {"items": []})["items"]
    cols = st.columns(2)
    for i, movie in enumerate(items):
        with cols[i % 2]:
            movie_card(movie, "rate")


def page_my_ratings() -> None:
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
            refresh_user()
            st.rerun()


STATUS_ICON = {"succeeded": "✅", "failed": "❌", "not_run": "⏳"}


def stage_summary(stage: str, m: dict | None) -> str:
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
        if stage == "export_model":
            return f"{m['model_dir_mb']} MB model"
        if stage == "sanity_gate":
            checks = f"{m['checks_passed']}/{m['checks_total']} checks"
            return f"{checks} · p95 {m['latency_p95_ms']:.1f} ms"
        if stage == "register":
            return f"version {m['version']} · champion v{m['champion_version']}"
        if stage == "serving_store":
            return f"{m['users']:,} users · {m['ratings']:,} ratings"
    except (KeyError, TypeError, ValueError):
        pass
    return ""


def page_pipeline() -> None:
    st.header("Pipeline console")
    st.caption(
        f"Training runs and models: [MLflow UI]({MLFLOW_UI}) · API: [OpenAPI docs]({API_DOCS})"
    )
    if st.button("Refresh"):
        st.rerun()

    health = safe(api.health)
    if health:
        c = st.columns(4)
        c[0].metric("Model server", "up" if health["model_server"] else "DOWN")
        c[1].metric("MLflow", "up" if health["mlflow"] else "DOWN")
        c[2].metric("Movies in catalogue", f"{health['catalogue_movies']:,}")
        c[3].metric("Users with history", f"{health['history_users']:,}")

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
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        failed = [r["stage"] for r in rows if r["status"] == "failed"]
        if failed:
            st.error(
                f"Failed stages: {', '.join(failed)} – see the details below and the pipeline log."
            )

        ingest = next((s["metrics"] for s in data["stages"] if s["stage"] == "ingest"), None)
        if ingest and ingest.get("tables"):
            st.subheader("Ingestion throughput (rows/second)")
            st.bar_chart(pd.Series({t: v["rows_per_sec"] for t, v in ingest["tables"].items()}))

        with st.expander("Data validation (Great Expectations)"):
            st.dataframe(pd.DataFrame(data["validation_tables"]).T, width="stretch")
        with st.expander("Model sanity gate checks"):
            gate = [{"check": n, "passed": "✅" if c["passed"] else "❌", "detail": c["detail"]}
                    for n, c in data["gate_checks"].items()]  # fmt: skip
            st.dataframe(pd.DataFrame(gate), hide_index=True, width="stretch")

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


def page_help() -> None:
    st.header("How to use CineMatch")
    st.markdown("""
**1. Pick a profile (sidebar).**
*New profile* – type your name. *MovieLens user* – load one of the example users
from the dataset to see recommendations for someone with a long history.

**2. Rate a few movies** (*Rate movies* page). Search by title or pick a genre,
move the slider to your rating (½ to 5 stars) and press **Save**. Five ratings are
plenty to start; every new rating updates your recommendations immediately.

**3. Get recommendations** (*Recommendations* page). The note at the top tells you
why you got these movies:
- 🔥 *Popular* – we don't know your taste yet
- ✨ *Personalised from the movies you rated* – based on your ratings in this app
- 🎯 *Personalised from your full rating history* – MovieLens users

Movies you've already rated are never recommended again.

**4. Fix mistakes** (*My ratings*). Remove any rating you didn't mean.

**Something wrong?** A red message means a service is not reachable; the sidebar shows
whether everything is running. The *Pipeline console* shows the state of the data and
training pipeline for operators.
        """)


PAGES = {
    "🎯 Recommendations": page_recommendations,
    "⭐ Rate movies": page_rate,
    "📋 My ratings": page_my_ratings,
    "🛠️ Pipeline console": page_pipeline,
    "❓ Help": page_help,
}

sidebar()
choice = st.sidebar.radio("Go to", list(PAGES), label_visibility="collapsed")
PAGES[choice]()
