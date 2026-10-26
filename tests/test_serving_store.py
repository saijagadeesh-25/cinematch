"""serving_store stage + training_set stage wrappers (the files the backend loads)."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from cinematch.retrain import training_set
from cinematch.serving_store import build

MOVIES = pd.DataFrame({
    "movieId": [3, 1, 2], "title": ["C", "A", "B"], "year": [2001, 1995, None],
    "genres": [["Drama"], ["Animation", "Comedy"], None], "overview": ["c", None, "b"],
    "poster_path": [None, "/a.jpg", None], "imdbId": [3, 1, 2], "tmdbId": [30, 10, 20],
    "original_language": ["en"] * 3,
})  # fmt: skip
RATINGS = pd.DataFrame({"userId": [7, 5, 7, 5], "movieId": [1, 1, 3, 2],
                        "rating": [4.5, 3.0, 0.5, 5.0], "timestamp": [1, 2, 3, 4]})  # fmt: skip


@pytest.fixture()
def params(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    MOVIES.to_parquet(processed / "movies.parquet", index=False)
    RATINGS.to_parquet(processed / "training_ratings.parquet", index=False)
    return {"paths": {"processed_dir": str(processed), "reports_dir": str(tmp_path / "reports"),
                      "replay_dir": str(tmp_path / "replay")},
            "serving_store": {"dir": str(tmp_path / "serving")}}  # fmt: skip


def test_history_is_csr_by_user_with_half_star_ratings():
    h = build.build_history(RATINGS)
    assert h["user_ids"].tolist() == [5, 7]
    assert h["indptr"].tolist() == [0, 2, 4]
    # user 5 rated movies 1 (3.0) and 2 (5.0); stable order within a user
    assert h["movie_ids"][0:2].tolist() == [1, 2] and h["ratings_x2"][0:2].tolist() == [6, 10]
    assert h["movie_ids"][2:4].tolist() == [1, 3] and h["ratings_x2"][2:4].tolist() == [9, 1]


def test_catalogue_counts_ratings_and_cleans_genres():
    cat = build.build_catalogue(MOVIES, RATINGS)
    assert cat["movieId"].tolist() == [1, 2, 3]
    assert cat["n_ratings"].tolist() == [2, 1, 1] and cat["avg_rating"].tolist() == [3.75, 5.0, 0.5]
    assert cat.loc[1, "genres"] == []  # None -> empty list, never NaN


def test_run_writes_the_backend_files_and_metrics(params, tmp_path):
    m = build.run(params)
    assert (m["users"], m["ratings"], m["movies"], m["movies_with_overview"]) == (2, 4, 3, 2)
    data = np.load(tmp_path / "serving" / "user_history.npz")
    assert set(data.files) == {"user_ids", "indptr", "movie_ids", "ratings_x2"}
    assert len(pd.read_parquet(tmp_path / "serving" / "movies.parquet")) == 3
    saved = json.loads((tmp_path / "reports" / "serving_store_metrics.json").read_text())
    assert saved["users"] == 2


def test_empty_input_fails_the_stage(params, tmp_path):
    RATINGS.iloc[:0].to_parquet(tmp_path / "processed" / "training_ratings.parquet", index=False)
    pfile = tmp_path / "p.yaml"
    pfile.write_text(yaml.safe_dump(params))
    assert build.main(["--params", str(pfile)]) == 1


def test_training_set_stage_wrapper(params, tmp_path):
    hist = tmp_path / "processed" / "train_ratings.parquet"
    RATINGS.to_parquet(hist, index=False)
    week = tmp_path / "replay" / "week_start=2019-01-07"
    week.mkdir(parents=True)
    RATINGS.head(1).to_parquet(week / "part-0.parquet", index=False)
    pfile = tmp_path / "p.yaml"
    pfile.write_text(yaml.safe_dump({**params, "retrain": {"through_week": "2019-01-07"}}))
    assert training_set.main(["--params", str(pfile)]) == 0
    m = json.loads((tmp_path / "reports" / "training_set_metrics.json").read_text())
    assert m["training_ratings"] == 5 and m["replay_weeks_added"] == 1
    pfile.write_text(yaml.safe_dump({**params, "retrain": {"through_week": "2030-01-01"}}))
    assert training_set.main(["--params", str(pfile)]) == 1  # unknown week -> stage fails
