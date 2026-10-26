"""Training-stage tests on a small synthetic dataset with an obvious taste structure.

Two groups of users: group A loves movies 0-29 and dislikes 30-59, group B the
opposite. Popularity can't tell the groups apart, ALS should - so this also checks
that the whole fit -> factors -> top-k -> metrics chain is wired the right way round.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from pyspark.sql import functions as F

from cinematch.security.crypto import is_encrypted, load_npz
from cinematch.train import train_eval, train_final
from cinematch.train.popularity import fit_popularity
from cinematch.train.split import sample_users, temporal_split

VAL_START = "2018-07-01"


def _ts(s):
    return int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def _synthetic_ratings(n_users=120, n_movies=60, seed=7):
    rng = np.random.default_rng(seed)
    early, late = _ts("2018-01-01"), _ts("2018-09-01")
    rows = []
    for u in range(1, n_users + 1):
        group_a = u % 2 == 0
        movies = rng.permutation(n_movies)
        cold = u > n_users - 10  # last 10 users only appear after val_start
        for j, m in enumerate(movies[:36]):
            likes = (m < n_movies // 2) == group_a
            rating = float(rng.choice([4.5, 5.0]) if likes else rng.choice([1.0, 1.5, 2.0]))
            after = j >= 26 or cold
            t = late + j * 60 if after else early + j * 60
            rows.append((u, int(m) + 1, rating, t))
    return rows


@pytest.fixture()
def train_params(tmp_path, spark, monkeypatch):
    processed = tmp_path / "processed"
    ratings = spark.createDataFrame(
        _synthetic_ratings(), "userId int, movieId int, rating double, timestamp long"
    )
    ratings.write.parquet(str(processed / "training_ratings.parquet"))
    spark.createDataFrame(
        [(m, f"Movie {m}", 2000) for m in range(1, 61)], "movieId int, title string, year int"
    ).write.parquet(str(processed / "movies.parquet"))

    monkeypatch.chdir(tmp_path)  # MLflow puts ./mlruns artifacts here
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    return {
        "paths": {
            "processed_dir": str(processed),
            "reports_dir": str(tmp_path / "reports"),
            "model_dir": str(tmp_path / "models"),
        },
        "data": {"cutoff_date": "2019-01-01"},
        "spark": {"master": "local[2]", "shuffle_partitions": 4},
        "train": {
            "val_start": VAL_START,
            "user_fraction": 1.0,
            "final_user_fraction": 1.0,
            "checkpoint_dir": str(tmp_path / "ckpt"),
        },
        "als": {"rank": 8, "reg_param": 0.1, "max_iter": 10, "seed": 42},
        "popularity": {"prior_votes": 5},
        "eval": {"k": 5, "k_values": [1, 5], "relevance_threshold": 4.0, "batch_size": 16},
        "mlflow": {"experiment": "cinematch-tests"},
    }


def test_popularity_bayesian_average(spark):
    df = spark.createDataFrame(
        [(1, 1, 5.0), (2, 1, 5.0), (1, 2, 4.0), (2, 2, 4.0), (3, 2, 4.0), (4, 2, 4.0)],
        "userId int, movieId int, rating double",
    )
    pop = fit_popularity(df, prior_votes=2)
    c = (5 * 2 + 4 * 4) / 6  # global mean over all ratings
    expected = {1: (2 / 4) * 5 + (2 / 4) * c, 2: (4 / 6) * 4 + (2 / 6) * c}
    got = dict(zip(pop.item_ids.tolist(), pop.scores.tolist()))
    assert got == pytest.approx(expected)
    assert pop.recommend(seen={int(pop.item_ids[0])}, k=5) == [int(pop.item_ids[1])]


def test_sample_users_is_deterministic(spark):
    df = spark.range(1, 2001).select(F.col("id").cast("int").alias("userId"))
    a = {r.userId for r in sample_users(df, 0.2, seed=1).collect()}
    b = {r.userId for r in sample_users(df, 0.2, seed=1).collect()}
    assert a == b and 300 < len(a) < 500
    assert sample_users(df, 1.0).count() == 2000


def test_temporal_split(spark):
    df = spark.createDataFrame(
        [(1, 1, 4.0, _ts("2018-06-30")), (1, 2, 4.0, _ts(VAL_START))],
        "userId int, movieId int, rating double, timestamp long",
    )
    tr, va = temporal_split(df, VAL_START)
    assert [r.movieId for r in tr.collect()] == [1]
    assert [r.movieId for r in va.collect()] == [2]


def test_train_eval_logs_run_and_beats_popularity(spark, train_params):
    import mlflow

    out = train_eval.run(train_params)

    assert out["eval_users_cold"] == 10
    assert 0.0 <= out["pop_warm_ndcg_at_5"] <= 1.0
    # taste groups are invisible to popularity but obvious to ALS. ALS's ceiling is ~0.3
    # here: each user has ~17 unseen liked movies but only ~5 of them appear in validation
    assert out["als_warm_ndcg_at_5"] > 1.5 * out["pop_warm_ndcg_at_5"]
    assert out["als_rmse"] < out["pop_rmse"]

    run = mlflow.get_run(out["mlflow_run_id"])
    assert run.data.params["als_rank"] == "8"
    assert "git_commit" in run.data.tags and "dvc_train_data_md5" in run.data.tags
    artifacts = {
        a.path for a in mlflow.MlflowClient().list_artifacts(run.info.run_id, "evaluation")
    }
    assert {"evaluation/als_vs_popularity.png", "evaluation/sample_recommendations.md"} <= artifacts

    report = Path(train_params["paths"]["reports_dir"]) / "train_eval_metrics.json"
    assert json.loads(report.read_text())["mlflow_run_id"] == out["mlflow_run_id"]


def test_train_final_saves_factors(spark, train_params):
    metrics = train_final.run(train_params)
    path = Path(train_params["paths"]["model_dir"]) / "als_factors.npz.enc"
    assert is_encrypted(path.read_bytes())  # never written in plaintext
    data = load_npz(path, allow_plaintext=False)

    assert data["item_factors"].shape == (60, 8)
    assert data["user_factors"].shape[0] == metrics["factor_users"] == 120
    assert len(data["pop_item_ids"]) == 60
    assert str(data["trained_until"]) == "2019-01-01"


def test_train_eval_fails_fast_without_server(train_params, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:59999")
    assert train_eval.main(["--params", "/nonexistent.yaml"]) == 1  # bad params -> 1
    from cinematch.utils.tracking import TrackingUnavailableError, setup_mlflow

    with pytest.raises(TrackingUnavailableError, match="mlflow server"):
        setup_mlflow(train_params)


def test_implicit_als_ranks_well_and_skips_rmse(spark, train_params):
    train_params["als"].update(
        {"implicit_prefs": True, "alpha": 10.0, "implicit_center": 3.0, "min_item_ratings": 5}
    )
    out = train_eval.run(train_params)

    assert out["als_warm_ndcg_at_5"] > 1.5 * out["pop_warm_ndcg_at_5"]
    assert out["als_rmse"] is None  # undefined for implicit models -> null in the JSON


def test_restrict_items_keeps_only_candidates():
    from cinematch.train.als_model import FactorModel, candidate_items, restrict_items
    from cinematch.train.scoring import IdIndex

    fm = FactorModel(
        users=IdIndex([1]),
        user_factors=np.ones((1, 2), dtype=np.float32),
        items=IdIndex([10, 20, 30]),
        item_factors=np.arange(6, dtype=np.float32).reshape(3, 2),
    )
    allowed = candidate_items({10: 50, 20: 3, 30: 20}, min_ratings=20)
    small = restrict_items(fm, allowed)
    assert small.items.ids.tolist() == [10, 30]
    assert small.item_factors.tolist() == [[0, 1], [4, 5]]


def test_grid_combinations_dedupes_alpha_for_explicit():
    from cinematch.train.grid import grid_combinations

    gcfg = {
        "user_fraction": 0.2,
        "implicit_prefs": [False, True],
        "rank": [64],
        "reg_param": [0.01, 0.05, 0.1],
        "alpha": [1.0, 10.0, 40.0],
    }
    combos = grid_combinations(gcfg, {"rank": 32, "alpha": 10.0, "max_iter": 15})
    explicit = [c for c in combos if not c["implicit_prefs"]]
    implicit = [c for c in combos if c["implicit_prefs"]]
    assert len(explicit) == 3 and all("alpha" not in c for c in explicit)
    assert len(implicit) == 9 and all(c["rank"] == 64 and c["max_iter"] == 15 for c in combos)
