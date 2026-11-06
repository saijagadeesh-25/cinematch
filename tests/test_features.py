"""Phase 2: feature definitions, the `features` stage and the Feast feature store."""

from __future__ import annotations

import ast
import json
import math
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cinematch.features import build, compute, store
from cinematch.features.compute import FeatureConfig

ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2018, 1, 1, tzinfo=timezone.utc)
DAY = 86_400


def _ts(days: float) -> int:
    return int((T0 + timedelta(days=days)).timestamp())


RATINGS = pd.DataFrame(
    [(1, 1, 4.0, _ts(0)), (1, 2, 3.0, _ts(10)), (1, 3, 5.0, _ts(40)), (2, 1, 2.0, _ts(5))],
    columns=["userId", "movieId", "rating", "timestamp"],
)
GENRES = pd.Series([["Comedy", "Drama"], ["Action"], ["Drama"]], index=[1, 2, 3])
CFG = FeatureConfig(recent_days=28, top_genres=3, bayes_prior_weight=2, liked_threshold=4.0)
AS_OF = T0 + timedelta(days=41)


# ------------------------------------------------------------------ definitions
def test_user_features_by_hand():
    u = compute.user_features(RATINGS, GENRES, AS_OF, CFG).set_index("userId")
    one = u.loc[1]
    assert one.user_n_ratings == 3 and one.user_mean_rating == 4.0
    assert one.user_rating_std == round(math.sqrt(2 / 3), 4)
    assert one.user_liked_share == round(2 / 3, 4)
    assert one.user_days_active == 40 and one.user_ratings_recent == 1  # only day 40 is recent
    assert one.user_top_genres == ["Drama", "Action", "Comedy"]  # Drama 2, then ties A-Z
    two = u.loc[2]
    assert (two.user_n_ratings, two.user_mean_rating, two.user_rating_std) == (1, 2.0, 0.0)
    assert two.user_liked_share == 0 and two.user_days_active == 0
    assert two.user_top_genres == ["Comedy", "Drama"]
    assert (u["event_timestamp"] == pd.Timestamp(AS_OF)).all()
    assert list(u.reset_index().columns) == ["userId", *compute.USER_FEATURES, "event_timestamp"]


def test_movie_features_by_hand():
    m = compute.movie_features(RATINGS, AS_OF, CFG).set_index("movieId")
    # global mean 3.5, prior weight 2
    assert m.loc[1, "movie_bayes_rating"] == 3.25            # (2*3 + 2*3.5) / 4
    assert m.loc[2, "movie_bayes_rating"] == round(10 / 3, 4)  # (3 + 7) / 3
    assert m.loc[3, "movie_bayes_rating"] == 4.0               # (5 + 7) / 3
    assert m["movie_popularity_rank"].tolist() == [1, 2, 2]    # ties share the rank
    assert m["movie_liked_share"].tolist() == [0.5, 0.0, 1.0]
    assert m["movie_ratings_recent"].tolist() == [0, 0, 1]


def test_as_of_excludes_later_ratings_and_unknown_genres():
    early = T0 + timedelta(days=7)
    u = compute.user_features(RATINGS, GENRES, early, CFG).set_index("userId")
    assert u.loc[1, "user_n_ratings"] == 1 and u.loc[2, "user_n_ratings"] == 1
    no_genres = compute.user_features(RATINGS, pd.Series([None], index=[99]), AS_OF, CFG)
    assert all(g == [] for g in no_genres["user_top_genres"])
    empty = compute.user_features(RATINGS.iloc[0:0], GENRES, AS_OF, CFG)
    assert empty.empty and "user_top_genres" in empty.columns
    with pytest.raises(ValueError, match="no ratings"):
        compute.movie_features(RATINGS.iloc[0:0])


def test_feast_definitions_match_compute():
    """feature_repo/definitions.py and compute.py must name the same features."""
    tree = ast.parse((ROOT / "feature_repo" / "definitions.py").read_text())
    fields: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "FeatureView":
            kw = {k.arg: k.value for k in node.keywords}
            names = [e.keywords[0].value.value for e in kw["schema"].elts]
            fields[kw["name"].value] = names[1:]  # first field is the join key
    assert fields == {"user_stats": compute.USER_FEATURES, "movie_stats": compute.MOVIE_FEATURES}


def test_backend_copy_is_identical():
    assert (ROOT / "backend/app/feature_logic.py").read_text() == \
        (ROOT / "src/cinematch/features/compute.py").read_text()  # fmt: skip


# ------------------------------------------------------------------ a small project
CUTOFF = "2018-03-01"
WEEKS = ["2018-03-05", "2018-03-12"]  # Mondays after the cutoff


@pytest.fixture()
def project(tmp_path):
    """processed data + replay weeks + a copy of feature_repo, laid out like the repo."""
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    RATINGS.to_parquet(processed / "training_ratings.parquet", index=False)
    pd.DataFrame({"movieId": [1, 2, 3, 4], "genres": [*GENRES.tolist(), None]}).to_parquet(
        processed / "movies.parquet", index=False)  # fmt: skip
    replay = tmp_path / "data" / "replay"
    weeks = {WEEKS[0]: [(1, 2, 5.0, "2018-03-06"), (3, 4, 4.5, "2018-03-07")],
             WEEKS[1]: [(2, 3, 4.0, "2018-03-13")]}  # fmt: skip
    for week, rows in weeks.items():
        d = replay / f"week_start={week}"
        d.mkdir(parents=True)
        pd.DataFrame([(u, m, r, int(datetime.fromisoformat(t).replace(tzinfo=timezone.utc)
                                    .timestamp())) for u, m, r, t in rows],
                     columns=["userId", "movieId", "rating", "timestamp"]).to_parquet(
            d / "part-0.parquet", index=False)  # fmt: skip
    shutil.copytree(ROOT / "feature_repo", tmp_path / "feature_repo",
                    ignore=shutil.ignore_patterns("__pycache__"))  # fmt: skip
    params = {
        "paths": {"processed_dir": str(processed), "replay_dir": str(replay),
                  "reports_dir": str(tmp_path / "reports")},
        "data": {"cutoff_date": CUTOFF},
        "retrain": {"through_week": ""},
        "monitoring": {"state_dir": str(tmp_path / "state")},
        "features": {"dir": str(tmp_path / "data" / "features"),
                     "repo": str(tmp_path / "feature_repo"), "bayes_prior_weight": 2,
                     "skew_sample": 50},
    }  # fmt: skip
    return tmp_path, params


def _replayed(params, weeks):
    state = Path(params["monitoring"]["state_dir"])
    state.mkdir(parents=True, exist_ok=True)
    (state / "replay_state.json").write_text(json.dumps({"replayed": weeks}))


def test_features_stage_writes_snapshot(project):
    root, params = project
    m = build.run(params)
    assert m["users"] == 2 and m["movies"] == 3 and m["as_of"].startswith(CUTOFF)
    users = pd.read_parquet(root / "data/features/user_features.parquet")
    assert (users["event_timestamp"] == pd.Timestamp(CUTOFF, tz="UTC")).all()
    assert json.loads((root / "reports/features_metrics.json").read_text())["users"] == 2


def test_snapshot_time_and_late_data_guard(project):
    _, params = project
    assert build.snapshot_time(params) == datetime(2018, 3, 1, tzinfo=timezone.utc)
    params["retrain"]["through_week"] = WEEKS[0]
    assert build.snapshot_time(params) == datetime(2018, 3, 12, tzinfo=timezone.utc)
    params["retrain"]["through_week"] = ""
    params["data"]["cutoff_date"] = "2018-01-15"  # training data reaches past the snapshot
    with pytest.raises(ValueError, match="after the snapshot"):
        build.run(params)


def _online(params, view, key, ids, cols):
    fs = store.get_store(params)
    return fs.get_online_features(features=[f"{view}:{c}" for c in cols],
                                  entity_rows=[{key: i} for i in ids]).to_dict()  # fmt: skip


def test_feature_store_end_to_end(project):
    root, params = project
    build.run(params)
    report = store.apply(params)
    assert report["passed"] and report["catch_up"] is None
    assert report["skew"]["user_stats"]["checked"] == 2
    assert report["skew"]["movie_stats"]["checked"] == 3
    on = _online(params, "user_stats", "userId", [1, 2, 99],
                 ["user_n_ratings", "user_top_genres"])  # fmt: skip
    assert on["user_n_ratings"] == [3, 1, None]
    assert on["user_top_genres"][0] == ["Drama", "Action", "Comedy"]

    # week 1 replayed -> its active users (1 and the new user 3) and all movies updated
    _replayed(params, [WEEKS[0]])
    info = store.push_week(params, WEEKS[0])
    assert info["users"] == 2 and info["movies"] == 4
    on = _online(params, "user_stats", "userId", [1, 2, 3], ["user_n_ratings"])
    assert on["user_n_ratings"] == [4, 1, 1]  # user 2 untouched, user 3 is new
    assert store.online_lag_weeks(params) == 0
    _replayed(params, WEEKS)
    assert store.online_lag_weeks(params) == 1  # week 2 replayed but not pushed

    # equal to a full recompute as of the end of the week (one definition everywhere)
    allr = build.load_ratings([root / "data/processed/training_ratings.parquet",
                               root / f"data/replay/week_start={WEEKS[0]}"])  # fmt: skip
    users, movies = build.compute_all(allr, build.load_genres(params),
                                      build.week_end(WEEKS[0]), FeatureConfig.from_params(params))
    on = _online(params, "movie_stats", "movieId", movies["movieId"].tolist(),
                 compute.MOVIE_FEATURES)  # fmt: skip
    for col in compute.MOVIE_FEATURES:
        assert np.allclose(on[col], movies[col].tolist()), col

    # a retrain reloads the old snapshot; the catch-up re-applies the replayed weeks
    report = store.apply(params)
    assert report["passed"] and report["catch_up"]["week"] == WEEKS[1]
    # the skew check runs on the freshly loaded snapshot, before the catch-up: every sampled
    # user and movie is compared (none skipped as "newer")
    assert report["skew"]["user_stats"] == {"checked": 2, "newer_online": 0, "missing_online": 0}
    assert report["skew"]["movie_stats"] == {"checked": 3, "newer_online": 0,
                                             "missing_online": 0}
    assert report["catch_up"]["verified"] == {"user_stats": 3, "movie_stats": 4}
    on = _online(params, "user_stats", "userId", [1, 2], ["user_n_ratings"])
    assert on["user_n_ratings"] == [4, 2]
    assert store.online_lag_weeks(params) == 0
    st = store.status(params)
    assert st["online_db"] and st["last_push"]["last_pushed_week"] == WEEKS[1]


def test_skew_check_catches_a_wrong_online_value(project):
    _, params = project
    build.run(params)
    store.apply(params)
    fs = store.get_store(params)
    users = pd.read_parquet(Path(params["features"]["dir"]) / "user_features.parquet")
    bad = users[users["userId"] == 1].copy()
    bad["user_mean_rating"] = 1.0  # same timestamp, different value = skew
    fs.write_to_online_store("user_stats", bad)
    skew = store.skew_check(params, fs, sample=10)
    assert not skew["passed"] and skew["mismatches"] == 1
    assert skew["examples"][0]["feature"] == "user_mean_rating"


def test_push_of_a_week_inside_the_snapshot_is_skipped(project):
    _, params = project
    params["retrain"]["through_week"] = WEEKS[0]
    assert "skipped" in store.push_week(params, WEEKS[0])


def test_replay_records_feature_push_failure_without_failing(project, monkeypatch):
    from cinematch.monitoring import replay

    _, params = project
    _replayed(params, [WEEKS[0]])
    monkeypatch.setattr(store, "push_week", lambda p, w: (_ for _ in ()).throw(OSError("disk")))
    info = replay.push_features(params, WEEKS[0])
    assert info["error"] == "disk" and info["lag_weeks"] == 1
    params["features"]["push_on_replay"] = False
    assert replay.push_features(params, WEEKS[0]) is None


def test_store_cli(project, monkeypatch, capsys):
    import yaml

    root, params = project
    build.run(params)
    path = root / "params.yaml"
    path.write_text(yaml.safe_dump(params))
    assert store.main(["apply", "--params", str(path)]) == 0
    assert store.main(["status", "--params", str(path)]) == 0
    assert '"lag_weeks": 0' in capsys.readouterr().out
    params["features"]["repo"] = str(root / "nowhere")
    path.write_text(yaml.safe_dump(params))
    assert store.main(["status", "--params", str(path)]) == 0
    assert store.main(["push-week", WEEKS[0], "--params", str(path)]) == 1


def test_a_push_that_does_not_land_is_an_error_and_keeps_the_lag(project, monkeypatch):
    _, params = project
    build.run(params)
    store.apply(params)
    _replayed(params, [WEEKS[0]])
    fs = store.get_store(params)
    real = fs.write_to_online_store

    def lose_movies(view, df, **kw):  # the movie write silently goes nowhere
        if view != "movie_stats":
            real(view, df, **kw)

    fs.write_to_online_store = lose_movies
    with pytest.raises(store.FeatureStoreError, match="does not hold what week"):
        store.push_week(params, WEEKS[0], fs)
    assert store.online_lag_weeks(params) == 1  # not recorded as pushed
    assert store.push_week(params, WEEKS[0])["verified"]["movie_stats"] == 4  # retry works
    assert store.online_lag_weeks(params) == 0
