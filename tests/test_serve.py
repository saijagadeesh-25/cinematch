"""Phase 4: Spark-free recommender, pyfunc model, export -> gate -> register."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from cinematch.serve.recommender import (
    BadRequestError,
    ModelArtifactError,
    Recommender,
    RecommenderConfig,
)
from test_train import _synthetic_ratings, train_params  # noqa: F401  (pytest fixture)

RANK = 4


def _write_npz(path, n_users=5, n_items=8, **overrides):
    rng = np.random.default_rng(0)
    arrays = {
        "user_ids": np.arange(1, n_users + 1),
        "user_factors": rng.normal(size=(n_users, RANK)).astype(np.float32),
        "item_ids": np.arange(101, 101 + n_items),
        "item_factors": rng.normal(size=(n_items, RANK)).astype(np.float32),
        "pop_item_ids": np.arange(101 + n_items - 1, 100, -1),  # 108 is most popular
        "pop_scores": np.linspace(4.5, 3.0, n_items),
        "pop_counts": np.full(n_items, 100),
        "implicit_prefs": np.array(True),
        "reg_param": np.array(0.1),
        "min_item_ratings": np.array(20),
    }
    arrays.update(overrides)
    np.savez(path, **arrays)
    return path


@pytest.fixture()
def rec(tmp_path):
    return Recommender(_write_npz(tmp_path / "f.npz"), RecommenderConfig(max_k=6))


def test_known_user_gets_als_recs_sorted_and_unique(rec):
    out = rec.recommend(user_id=2, k=4)
    assert out.strategy == "als" and len(out.movie_ids) == 4 == len(set(out.movie_ids))
    assert out.scores == sorted(out.scores, reverse=True)
    expected = np.argsort(-(rec.item_factors @ rec.user_factors[1]))[:4]
    assert out.movie_ids == [int(rec.items.ids[i]) for i in expected]


def test_exclude_and_k_cap(rec):
    first = rec.recommend(user_id=1, k=3).movie_ids
    again = rec.recommend(user_id=1, k=3, exclude=first).movie_ids
    assert not set(first) & set(again)
    assert len(rec.recommend(user_id=1, k=50).movie_ids) == 6  # capped at max_k


def test_fold_in_for_ratings_and_rated_movies_excluded(rec):
    out = rec.recommend(ratings={101: 5.0, 102: 4.5}, k=5)
    assert out.strategy == "fold_in" and out.ratings_used == 2
    assert not {101, 102} & set(out.movie_ids)


def test_popularity_fallbacks(rec):
    assert rec.recommend(user_id=999, k=3).movie_ids == [108, 107, 106]
    only_dislikes = rec.recommend(ratings={101: 1.0}, k=3)  # no positive signal
    assert only_dislikes.strategy == "popularity" and 101 not in only_dislikes.movie_ids
    unknown_movies = rec.recommend(ratings={5555: 5.0}, k=2)
    assert unknown_movies.strategy == "popularity"


@pytest.mark.parametrize(
    "kwargs", [{"k": 0}, {"k": -3}, {"ratings": {101: 7.0}}, {"ratings": {"abc": 4.0}}]
)
def test_bad_requests_raise(rec, kwargs):
    with pytest.raises(BadRequestError):
        rec.recommend(**kwargs)


@pytest.mark.parametrize(
    "override, message",
    [
        ({"item_factors": np.full((8, RANK), np.nan, dtype=np.float32)}, "NaN"),
        ({"user_ids": np.arange(1, 4)}, "different lengths"),
        ({"item_ids": np.array([], dtype=int), "item_factors": np.zeros((0, RANK))}, "empty"),
    ],
)
def test_broken_artifacts_are_rejected(tmp_path, override, message):
    with pytest.raises(ModelArtifactError, match=message):
        Recommender(_write_npz(tmp_path / "bad.npz", **override), RecommenderConfig())


def test_missing_factor_file(tmp_path):
    with pytest.raises(ModelArtifactError, match="cannot read"):
        Recommender(tmp_path / "nope.npz", RecommenderConfig())


def test_fold_in_reproduces_spark_user_vectors(spark, tmp_path):
    """Fold-in must solve the same equations as Spark's ALS user step."""
    from cinematch.train.als_model import fit_als, to_factor_model

    spark.sparkContext.setCheckpointDir(str(tmp_path / "ckpt"))
    rows = _synthetic_ratings(n_users=120, n_movies=60)
    df = spark.createDataFrame(rows, "userId int, movieId int, rating double, timestamp long")
    p = {"rank": 6, "reg_param": 0.1, "max_iter": 15, "seed": 1, "implicit_prefs": True,
         "alpha": 10.0, "implicit_center": 3.0}  # fmt: skip
    fm = to_factor_model(fit_als(df, p))
    npz = _write_npz(tmp_path / "s.npz", user_ids=fm.users.ids, user_factors=fm.user_factors,
                     item_ids=fm.items.ids, item_factors=fm.item_factors,
                     pop_item_ids=fm.items.ids, pop_scores=np.ones(len(fm.items)),
                     pop_counts=np.ones(len(fm.items)))  # fmt: skip
    rec = Recommender(npz, RecommenderConfig(implicit_prefs=True, alpha=10.0, reg_param=0.1))
    history: dict[int, dict[int, float]] = {}
    for u, m, r, _ in rows:
        history.setdefault(u, {})[m] = r
    for u in list(history)[:10]:
        v, ref = rec.fold_in(history[u]), fm.user_factors[fm.users.position(u)]
        assert float(v @ ref / (np.linalg.norm(v) * np.linalg.norm(ref))) > 0.98


def _params_file(params, tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(params))
    return str(path)


def _run_module(module, params_file):
    return subprocess.run(
        [sys.executable, "-m", module, "--params", params_file],
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_export_gate_register_end_to_end(spark, train_params, tmp_path):  # noqa: F811
    import mlflow

    from cinematch.serve import export, register
    from cinematch.train import train_eval, train_final

    train_params["als"].update(
        {"implicit_prefs": True, "alpha": 10.0, "implicit_center": 3.0, "min_item_ratings": 5}
    )
    train_params["serve"] = {"model_name": "cinematch-test", "default_k": 5, "max_k": 20}
    train_params["gate"] = {"sample_users": 20, "fold_in_users": 10, "latency_requests": 50,
                            "latency_p95_ms": 500, "min_fold_in_cosine": 0.8}  # fmt: skip
    train_eval.run(train_params)
    train_final.run(train_params)
    export.run(train_params)

    # gate runs in a fresh process, like `dvc repro` does, so "no Spark" is a real check
    params_file = _params_file(train_params, tmp_path)
    proc = _run_module("cinematch.serve.gate", params_file)
    report = json.loads((tmp_path / "reports" / "gate_report.json").read_text())
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert report["passed"] and all(c["passed"] for c in report["checks"].values())
    assert report["checks"]["artifacts_encrypted"]["passed"]

    out = register.run(train_params)
    assert out["version"] == "1" and out["champion_version"] == "1"
    model = mlflow.pyfunc.load_model("models:/cinematch-test@champion")
    pred = model.predict(pd.DataFrame([{"user_id": 1, "k": 3}]))
    assert pred.iloc[0]["strategy"] == "als" and len(pred.iloc[0]["movie_ids"]) == 3

    # second registration becomes challenger only; promote moves champion
    out2 = register.run(train_params)
    assert out2["version"] == "2" and out2["champion_version"] == "1"
    register.promote(train_params, "2")
    client = mlflow.MlflowClient()
    assert str(client.get_model_version_by_alias("cinematch-test", "champion").version) == "2"
    assert (
        str(client.get_model_version_by_alias("cinematch-test", "previous_champion").version) == "1"
    )


def test_gate_failure_blocks_register(spark, train_params, tmp_path):  # noqa: F811
    from cinematch.serve import export, register
    from cinematch.train import train_eval, train_final

    train_params["als"].update({"implicit_prefs": True, "alpha": 10.0, "min_item_ratings": 5})
    train_params["gate"] = {"sample_users": 10, "latency_requests": 10, "latency_p95_ms": 0.0}
    train_eval.run(train_params)
    train_final.run(train_params)
    export.run(train_params)

    proc = _run_module("cinematch.serve.gate", _params_file(train_params, tmp_path))
    report = json.loads((tmp_path / "reports" / "gate_report.json").read_text())
    assert proc.returncode == 1
    assert report["passed"] is False and report["checks"]["latency"]["passed"] is False
    with pytest.raises(RuntimeError, match="sanity gate did not pass"):
        register.run(train_params)


def test_export_refuses_mismatched_params(spark, train_params):  # noqa: F811
    from cinematch.serve import export
    from cinematch.train import train_final

    train_final.run(train_params)
    train_params["als"]["reg_param"] = 0.5  # params edited after training
    with pytest.raises(ValueError, match="does not match params.yaml"):
        export.run(train_params)
