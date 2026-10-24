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
GRAFANA_UI = os.environ.get("PUBLIC_GRAFANA_URL", "http://localhost:3000")
PROMETHEUS_UI = os.environ.get("PUBLIC_PROMETHEUS_URL", "http://localhost:9090")
ALERTMANAGER_UI = os.environ.get("PUBLIC_ALERTMANAGER_URL", "http://localhost:9093")
AIRFLOW_UI = os.environ.get("PUBLIC_AIRFLOW_URL", "http://localhost:8080")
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


def movie_card(movie: dict, key_prefix: str, show_rank: bool = False,
               similar_button: bool = False) -> None:  # fmt: skip
    with st.container(border=True):
        left, right = st.columns([1, 3])
        if movie.get("poster_url"):
            left.image(movie["poster_url"], width="stretch")
        else:
            left.markdown("### 🎞️")
        title = f"{movie['title']} ({movie['year']})" if movie.get("year") else movie["title"]
        prefix = f"#{movie['rank']} · " if show_rank else ""
        match = f"  ·  {movie['score']:.0%} match" if "score" in movie and not show_rank else ""
        right.markdown(f"**{prefix}{title}**{match}")
        meta = list(movie.get("genres", [])[:4])
        if movie.get("avg_rating"):
            meta.append(f"avg {movie['avg_rating']:.1f}★ from {movie['n_ratings']:,} ratings")
        right.caption(" · ".join(meta))
        if movie.get("overview"):
            text = movie["overview"]
            right.write(text if len(text) < 240 else text[:240].rsplit(" ", 1)[0] + "…")
        with right:
            rate_widget(movie, key_prefix)
            if similar_button and st.button("More like this", key=f"{key_prefix}-sim-"
                                            f"{movie['movie_id']}"):  # fmt: skip
                st.session_state["similar_to"] = movie
                st.rerun()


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
    new_tab, existing_tab, ml_tab = st.sidebar.tabs(["New", "Existing", "MovieLens"])
    with existing_tab:
        profiles = (safe(api.list_users) or []) if health else []
        if not profiles:
            st.caption("No saved profiles yet - create one in the *New* tab.")
        else:
            with st.form("existing-profile"):
                labels = {f"{p['name']} · #{p['user_id']} · {p['n_ratings']} ratings": p
                          for p in profiles}  # fmt: skip
                choice = st.selectbox("Your profile", list(labels))
                if st.form_submit_button("Continue", type="primary"):
                    st.session_state["user"] = labels[choice]
                    st.rerun()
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


EXAMPLE_QUERIES = [
    "a space adventure with robots",
    "a heist that goes wrong",
    "romantic comedy in paris",
    "a dog trying to get home",
    "detective hunting a serial killer",
]


def page_discover() -> None:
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
        if st.button("← Back to search results"):
            st.session_state.pop("similar_to")
            st.rerun()
        result = safe(api.similar, similar_to["movie_id"], limit)
    elif len(query.strip()) >= 2:
        year_from, year_to = (None, None) if years == (1900, 2025) else years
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
    cols = st.columns(2)
    for i, movie in enumerate(result["items"]):
        with cols[i % 2]:
            movie_card(movie, "disc", similar_button=True)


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
        if stage == "training_set":
            return (f"{m['training_ratings']:,} ratings · {m['replay_weeks_added']} replay weeks "
                    "added")  # fmt: skip
        if stage == "embed_movies":
            return (f"{m['movies']:,} movies · {m['movies_per_second']:,.0f}/s · "
                    f"self-retrieval {m['self_retrieval_at_1']:.0%}")  # fmt: skip
        if stage == "search_index":
            return f"{m['points']:,} vectors in {m['collection']} (alias {m['alias']})"
    except (KeyError, TypeError, ValueError):
        pass
    return ""


def page_pipeline() -> None:
    st.header("Pipeline console")
    st.caption(
        f"[MLflow]({MLFLOW_UI}) · [Grafana]({GRAFANA_UI}) · [Prometheus]({PROMETHEUS_UI}) · "
        f"[Alertmanager]({ALERTMANAGER_UI}) · [API docs]({API_DOCS})"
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

    monitoring_section()
    retraining_section()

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
    st.subheader("Live monitoring")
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
    st.caption(f"Live dashboards: [Grafana]({GRAFANA_UI})")


def retraining_section() -> None:
    st.subheader("Automated retraining & canary rollouts")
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
                "outcome": "✅ promoted" if r["outcome"] == "promoted" else "↩️ rolled back",
                "challenger": f"v{r['challenger_version']}",
                "champion after": f"v{r['champion_version_after']}",
                "data through": r.get("through_week"),
                "hit-rate champion / challenger": (
                    f"{paired['champion_hit_rate']:.3f} / {paired['challenger_hit_rate']:.3f}"
                    if paired.get("champion_hit_rate") is not None else "–"),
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
    st.header("How to use CineMatch")
    st.markdown("""
**1. Pick a profile (sidebar).**
*New* – type your name. *Existing* – pick a profile you created before.
*MovieLens* – load one of the example users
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
    "🔎 Discover": page_discover,
    "⭐ Rate movies": page_rate,
    "📋 My ratings": page_my_ratings,
    "🛠️ Pipeline console": page_pipeline,
    "❓ Help": page_help,
}

sidebar()
choice = st.sidebar.radio("Go to", list(PAGES), label_visibility="collapsed")
PAGES[choice]()
