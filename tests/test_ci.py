"""Phase 6: the CI helpers - tiny dataset generator and the param overrides."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ci"))
import pipeline_check  # noqa: E402
import tiny_dataset  # noqa: E402


def test_tiny_dataset_has_real_formats_and_replay_weeks(tmp_path):
    stats = tiny_dataset.make(tmp_path, n_users=50, n_movies=30)
    raw = tmp_path / "data" / "raw"
    ratings = pd.read_csv(raw / "ml-25m" / "ratings.csv")
    movies = pd.read_csv(raw / "ml-25m" / "movies.csv")
    tmdb = pd.read_csv(raw / "tmdb" / "movies_metadata.csv")
    assert list(ratings.columns) == ["userId", "movieId", "rating", "timestamp"]
    assert len(ratings) == stats["ratings"] and not ratings.duplicated(["userId", "movieId"]).any()
    assert ratings["rating"].isin([x / 2 for x in range(1, 11)]).all()
    assert movies["title"].str.contains(r"\(\d{4}\)$").all()
    assert tmdb["overview"].str.len().min() > 20 and len(tmdb) == 30
    after_cutoff = pd.to_datetime(ratings["timestamp"], unit="s") >= "2019-01-01"
    assert 0 < after_cutoff.mean() < 0.2  # some weeks to replay, most data for training
    # deterministic: same seed -> same file
    again = tmp_path / "again"
    tiny_dataset.make(again, n_users=50, n_movies=30)
    assert (raw / "ml-25m" / "ratings.csv").read_bytes() == \
        (again / "data/raw/ml-25m/ratings.csv").read_bytes()


def test_overrides_merge_into_real_params():
    base = {"als": {"rank": 64, "alpha": 10.0}, "search": {"model": "BAAI/x", "alias": "movies"}}
    merged = pipeline_check.merge(base, {"als": {"rank": 8}, "search": {"model": "hash:64"}})
    assert merged["als"] == {"rank": 8, "alpha": 10.0}
    assert merged["search"] == {"model": "hash:64", "alias": "movies"}
