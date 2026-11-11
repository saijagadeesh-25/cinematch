"""EDA and feature-importance stages (cinematch.analysis)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cinematch.analysis import eda, explain
from cinematch.serve.rerank import FEATURES

DAY = 86_400
T2018 = 1_514_764_800  # 2018-01-01
T2019 = 1_546_300_800  # 2019-01-01


def _ratings(rows):
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


@pytest.fixture
def data():
    train = _ratings([(1, 10, 5.0, T2018), (1, 11, 4.0, T2018 + DAY), (1, 12, 1.0, T2018),
                      (2, 10, 3.5, T2018), (2, 11, 4.5, T2018), (3, 10, 2.0, T2018)])
    replay = _ratings([(1, 13, 4.0, T2019 + DAY), (4, 10, 5.0, T2019 + DAY),
                       (4, 13, 3.0, T2019 + 2 * DAY)])
    movies = pd.DataFrame({
        "movieId": [10, 11, 12, 13, 14],
        "year": [1999, 2001, None, 2019, 2000],
        "genres": [["Action"], ["Comedy"], ["(no genres listed)"], ["Comedy", "Drama"], []],
        "tmdbId": [1.0, 2.0, None, 4.0, 5.0],
        "has_overview": [True, True, False, True, False],
    })
    tmdb = pd.DataFrame({"id": ["1", "2", "1997-08-20", "4"]})
    return train, replay, movies, tmdb


def test_gini_and_top_share_by_hand():
    assert eda.gini(np.array([5, 5, 5, 5])) == pytest.approx(0.0)
    assert eda.gini(np.array([0, 0, 0, 12])) == pytest.approx(0.75)  # (n-1)/n for one movie
    assert eda.top_share(np.array([90, 5, 3, 2]), 0.25) == pytest.approx(0.9)
    assert eda.duplicate_pairs(_ratings([(1, 2, 3.0, 0), (1, 2, 4.0, 1), (2, 1, 3.0, 0)])) == 1


def test_analyse_counts_everything_by_hand(data):
    train, replay, movies, tmdb = data
    m = eda.analyse(train, replay, movies, tmdb, min_item_ratings=2)
    assert (m["ratings"], m["users"], m["movies_rated"], m["movies_in_catalogue"]) == (9, 4, 4, 5)
    assert m["density"] == pytest.approx(9 / 16)
    assert m["rating_distribution"]["4.0"] == 2 and m["rating_distribution"]["0.5"] == 0
    assert m["share_liked"] == pytest.approx(5 / 9, abs=1e-4)
    assert m["ratings_per_user"]["min"] == 1 and m["ratings_per_user"]["max"] == 4
    # movie 10: 4 ratings, 11: 2, 12: 1, 13: 2 -> one movie below 2 ratings
    assert m["movies_below_min_ratings"] == 1 and m["ratings_per_movie"]["max"] == 4
    assert m["ratings_per_year"] == {"2018": 6, "2019": 3}
    assert m["first_rating"] == "2018-01-01" and m["last_rating"] == "2019-01-03"
    assert m["replay_new_users_share"] == pytest.approx(0.5) and m["replay_new_movies"] == 1
    assert m["missing"] == {"movies_without_year": 1, "movies_without_genres": 2,
                            "movies_without_tmdb_match": 1, "movies_without_overview": 2,
                            "ratings_with_missing_values": 0, "duplicate_user_movie_pairs": 0,
                            "tmdb_rows": 4, "tmdb_rows_with_bad_id": 1}
    # replay: Comedy 2 of 4 genre-ratings (13 is Comedy+Drama x2), Action 1 -> shift vs training
    assert m["genre_share_replay"]["Comedy"] == pytest.approx(0.4)
    assert set(m["genre_shift_replay_minus_train"]) >= {"Action", "Comedy", "Drama"}


def test_report_shows_the_numbers_and_plots(data, tmp_path):
    train, replay, movies, tmdb = data
    m = eda.analyse(train, replay, movies, tmdb, min_item_ratings=2)
    m["plots"] = eda.plots(m, np.array([4, 2, 1, 2]), np.array([4, 2, 1, 2]), tmp_path / "img")
    assert sorted(p.name for p in (tmp_path / "img").iterdir()) == [
        "genre_shift.png", "movie_long_tail.png", "rating_distribution.png",
        "ratings_per_year.png", "user_activity.png"]
    md = eda.report_md(m, "images/eda", "2026-11-11")
    assert "| Ratings | 9 |" in md and "![Long tail](images/eda/movie_long_tail.png)" in md
    assert "fewer than the 2 ratings" in md and "TMDB rows with a malformed id | 1" in md


class _OnlyFirstFeature:
    """Stands in for the trees: the score is feature 0, nothing else matters."""

    def predict(self, x):
        return x[:, 0].astype(np.float64)


def test_permutation_importance_finds_the_feature_the_model_uses():
    rng = np.random.default_rng(0)
    users = np.repeat(np.arange(1, 41), 20)
    movie = np.tile(np.arange(100, 120), 40)
    x = rng.normal(size=(len(users), len(FEATURES))).astype(np.float32)
    liked = {}
    for u in range(1, 41):  # each user likes the 3 movies with the highest feature-0 value
        rows = np.flatnonzero(users == u)
        liked[u] = set(movie[rows[np.argsort(-x[rows, 0])[:3]]].tolist())
    # rows are in "ALS order": shuffle so ALS (input order) is not already perfect
    ex = {"x": x, "y": np.zeros(len(users), np.int8), "user": users, "movie": movie}
    base, als, drops = explain.permutation_importance(_OnlyFirstFeature(), ex, liked,
                                                      {u: 20 for u in liked}, 10, 2, 0)
    assert base == pytest.approx(1.0) and als < base
    assert drops[FEATURES[0]] > 0.3
    assert all(drops[f] == 0 for f in FEATURES[1:])  # unused features: shuffling changes nothing


def test_subsample_keeps_whole_users():
    ex = {"user": np.array([1, 1, 2, 2, 3, 3]), "x": np.arange(6)}
    out = explain.subsample_users(ex, 2, 0)
    assert len(np.unique(out["user"])) == 2 and len(out["x"]) == 4
    assert explain.subsample_users(ex, 5, 0) is ex
    assert set(explain.DESCRIPTIONS) == set(FEATURES)


def test_eda_stage_writes_metrics_report_and_plots(data, tmp_path):
    import json

    train, replay, movies, tmdb = data
    proc, interim = tmp_path / "processed", tmp_path / "interim"
    for d in (proc, interim / "tmdb", tmp_path / "replay" / "week_start=2019-01-01"):
        d.mkdir(parents=True)
    train.to_parquet(proc / "train_ratings.parquet")
    replay.to_parquet(tmp_path / "replay" / "week_start=2019-01-01" / "part.parquet")
    movies.to_parquet(proc / "movies.parquet")
    tmdb.to_parquet(interim / "tmdb" / "part.parquet")
    params = {"paths": {"processed_dir": str(proc), "replay_dir": str(tmp_path / "replay"),
                        "interim_dir": str(interim), "reports_dir": str(tmp_path / "reports")},
              "als": {"min_item_ratings": 2},
              "eda": {"report": str(tmp_path / "docs" / "eda.md"),
                      "images": str(tmp_path / "docs" / "images" / "eda")}}
    m = eda.run(params)
    assert m["ratings"] == 9 and len(m["plots"]) == 5 and m["rows_per_sec"] > 0
    saved = json.loads((tmp_path / "reports" / "eda_metrics.json").read_text())
    assert saved["missing"]["tmdb_rows_with_bad_id"] == 1
    md = (tmp_path / "docs" / "eda.md").read_text()
    assert "](images/eda/rating_distribution.png)" in md
    assert eda.main(["--params", str(tmp_path / "missing.yaml")]) == 1  # a failure -> exit 1


def test_explain_chart_and_failure_exit_code(tmp_path):
    report = {"k": 10, "importance": {"als_gap": 0.03, "genre_match": -0.001}}
    path = explain.chart(report, tmp_path / "fi.png")
    assert path.exists() and path.stat().st_size > 1000
    assert explain.main(["--params", str(tmp_path / "missing.yaml")]) == 1
    assert explain.settings({"explain": {"users": 10}}) == {"users": 10, "repeats": 2, "seed": 7}
