"""Improvement step 3: the hybrid re-ranker (features, tree export, training stage, serving)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from cinematch.features.compute import movie_features
from cinematch.security.crypto import DecryptionError, save_npz
from cinematch.serve import rerank
from cinematch.serve.recommender import ModelArtifactError, Recommender, RecommenderConfig
from cinematch.serve.rerank import FEATURES, Reranker, RerankerError, SideData, TreeEnsemble
from cinematch.train import train_reranker

GENRES = ["A", "B", "C", "D"]


# ------------------------------------------------------------------ trees
def _sk_model(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 5)).astype(np.float32)
    x[rng.random(x.shape) < 0.15] = np.nan  # missing values take the learned default branch
    y = ((np.nan_to_num(x[:, 0]) + 0.6 * np.nan_to_num(x[:, 2])) > 0.3).astype(int)
    return HistGradientBoostingClassifier(max_iter=40, random_state=0).fit(x, y), x


def test_exported_trees_equal_scikit_learn():
    model, x = _sk_model()
    trees = TreeEnsemble.from_sklearn(model)
    assert trees.n_trees == model.n_iter_
    assert np.allclose(trees.predict(x), model.decision_function(x), atol=1e-9)
    again = TreeEnsemble.from_arrays(trees.arrays())
    assert np.array_equal(again.predict(x), trees.predict(x))
    big = np.repeat(x, 3, axis=0)  # more rows than one prediction chunk
    assert len(big) > TreeEnsemble.CHUNK
    assert np.allclose(trees.predict(big), model.decision_function(big), atol=1e-9)
    empty = TreeEnsemble(0.5, *(np.zeros(0) for _ in range(7)), roots=np.zeros(0))
    assert empty.predict(x[:3]).tolist() == [0.5, 0.5, 0.5]


# ------------------------------------------------------------------ features
def _side():
    vecs = np.array([[1, 0], [0, 2], [1, 1], [3, 0]], dtype=np.float32)  # movie 13 not embedded
    return SideData.build(
        item_ids=np.array([10, 11, 12, 13]), vector_ids=np.array([10, 11, 12]),
        vectors=vecs[:3], movie_genres={10: ["A"], 11: ["B"], 12: ["A", "B"]},
        genre_names=["A", "B"],
        movie_features={10: {"movie_bayes_rating": 4.0, "movie_n_ratings": 99,
                             "movie_ratings_recent": 0, "movie_popularity_rank": 1,
                             "movie_liked_share": 0.5}})  # fmt: skip


def test_side_data_and_features_by_hand():
    side = _side()
    assert np.allclose(np.linalg.norm(side.embeddings[:3], axis=1), 1)
    assert not side.embeddings[3].any()  # no embedding -> zero vector
    x = features(np.array([1, 2, 3]), np.array([3.0, 2.0, 1.5]), np.array([0]), 7, side)
    col = {f: i for i, f in enumerate(FEATURES)}
    assert x[:, col["als_rank"]].tolist() == [0, 1, 2]
    assert x[:, col["als_gap"]].tolist() == [0.0, -1.0, -1.5]
    # profile = movie 10 = (1, 0): cosine with 11 (0,1)=0, 12 (1,1)/sqrt2, 13 none -> 0
    assert np.allclose(x[:, col["content_sim"]], [0.0, 1 / np.sqrt(2), 0.0], atol=1e-6)
    assert x[:, col["genre_match"]].tolist() == [0.0, 1.0, 0.0]  # history is 100% genre A
    assert np.isnan(x[:, col["movie_bayes_rating"]]).all()  # only movie 10 has features
    assert np.allclose(x[:, col["user_log_n"]], np.log1p(7))
    cold = features(np.array([0]), np.array([1.0]), np.array([], dtype=int), 0, side)
    assert cold[0, col["content_sim"]] == 0 and cold[0, col["movie_log_n"]] == np.float32(
        np.log1p(99))  # fmt: skip


features = rerank.features


# ------------------------------------------------------------------ save / load
def test_reranker_round_trip_is_encrypted(tmp_path):
    model, _ = _sk_model()
    side = _side()
    r = Reranker(True, 50, TreeEnsemble.from_sklearn(model), side, {"reason": "beats ALS"})
    path = r.save(tmp_path / "r.npz.enc")
    assert path.read_bytes()[:6] == b"CMENC1"
    back = Reranker.load(path)
    assert back.enabled and back.n_candidates == 50 and back.info["reason"] == "beats ALS"
    assert np.array_equal(back.side.items.ids, side.items.ids)
    x = np.random.default_rng(1).normal(size=(20, 5))
    assert np.allclose(back.trees.predict(x), r.trees.predict(x))
    bad = bytearray(path.read_bytes())
    bad[-3] ^= 1
    (tmp_path / "bad").write_bytes(bytes(bad))
    with pytest.raises(DecryptionError):
        Reranker.load(tmp_path / "bad")


def test_reranker_refuses_other_features(tmp_path, monkeypatch):
    r = Reranker(True, 5, TreeEnsemble(0.0, *(np.zeros(0) for _ in range(7)),
                                       roots=np.zeros(0)), _side(), {})  # fmt: skip
    monkeypatch.setattr(rerank, "FEATURES", ["something_else"])
    r.save(tmp_path / "r.enc")
    monkeypatch.undo()
    with pytest.raises(RerankerError, match="other features"):
        Reranker.load(tmp_path / "r.enc")


# ------------------------------------------------------------------ a synthetic world
N_MOVIES, N_USERS, DIM = 160, 500, 8
VAL = "2018-07-01"


def _ts(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """Users love one genre; descriptions (embeddings) carry the genre; ALS is useless noise.
    A good re-ranker must learn to use content_sim / genre_match."""
    rng = np.random.default_rng(7)
    genre_of = np.arange(N_MOVIES) % len(GENRES)
    centres = rng.normal(size=(len(GENRES), DIM)) * 3
    vectors = (centres[genre_of] + rng.normal(size=(N_MOVIES, DIM))).astype(np.float32)
    movie_ids = np.arange(1, N_MOVIES + 1)
    rows = []
    for u in range(1, N_USERS + 1):
        fav = u % len(GENRES)
        mine, other = movie_ids[genre_of == fav], movie_ids[genre_of != fav]
        hist = np.r_[rng.choice(mine, 12, replace=False), rng.choice(other, 4, replace=False)]
        for j, m in enumerate(hist):
            rows.append((u, int(m), 4.5 if genre_of[m - 1] == fav else 2.0,
                         _ts("2018-01-01") + j * 3600))  # fmt: skip
        fresh = [m for m in mine if m not in hist]
        for j, m in enumerate(rng.choice(fresh, 5, replace=False)):  # liked after val_start
            rows.append((u, int(m), 5.0, _ts("2018-08-01") + j * 3600))
    root = tmp_path
    processed = root / "processed"
    processed.mkdir()
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    ratings.to_parquet(processed / "training_ratings.parquet", index=False)
    pd.DataFrame({"movieId": movie_ids, "genres": [[GENRES[g]] for g in genre_of]}).to_parquet(
        processed / "movies.parquet", index=False)  # fmt: skip
    (root / "search").mkdir()
    np.savez(root / "search" / "vectors.npz", movie_ids=movie_ids, vectors=vectors)
    (root / "features").mkdir()
    movie_features(ratings, datetime(2019, 1, 1, tzinfo=timezone.utc)).to_parquet(
        root / "features" / "movie_features.parquet", index=False)  # fmt: skip
    models = root / "models"
    models.mkdir()
    users = np.arange(1, N_USERS + 1)
    noise = {"user_ids": users, "user_factors": rng.normal(size=(N_USERS, 4)),
             "item_ids": movie_ids, "item_factors": rng.normal(size=(N_MOVIES, 4))}  # fmt: skip
    save_npz(models / "eval_factors.npz.enc", None, **noise, val_start=np.array(VAL))
    pop = {"pop_item_ids": movie_ids, "pop_scores": np.linspace(5, 1, N_MOVIES),
           "pop_counts": np.full(N_MOVIES, 10)}  # fmt: skip
    save_npz(models / "als_factors.npz.enc", None, **noise, **pop)
    monkeypatch.chdir(root)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{root / 'mlflow.db'}")
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    params = {"paths": {"processed_dir": str(processed), "reports_dir": str(root / "reports"),
                        "model_dir": str(models)},
              "data": {"cutoff_date": "2019-01-01"},
              "train": {"val_start": VAL}, "eval": {"k": 10, "relevance_threshold": 4.0},
              "search": {"vectors": str(root / "search" / "vectors.npz")},
              "features": {"dir": str(root / "features")},
              "mlflow": {"experiment": "reranker-tests"},
              "reranker": {"candidates": 40, "users": 1000, "min_positives": 20,
                           "max_iter": 60, "min_samples_leaf": 20}}  # fmt: skip
    return params, models


def test_train_reranker_learns_what_als_misses(world):
    params, models = world
    report = train_reranker.run(params)
    assert report["enabled"] and report["reason"] == "beats ALS"
    assert report["hybrid_all_ndcg_at_10"] > 2 * report["als_all_ndcg_at_10"]
    assert report["test_users"] > 150 and report["trees"] > 0
    used = report["feature_splits"]
    assert used["content_sim"] + used["genre_match"] > 0
    saved = json.loads((models.parent / "reports" / "reranker_metrics.json").read_text())
    assert saved["enabled"] is True
    rr = Reranker.load(models / "reranker.npz.enc")
    assert rr.enabled and rr.n_candidates == 40 and rr.trees.n_trees == report["trees"]

    # serving: the Recommender re-orders ALS's candidates with it, never beyond them
    rec = Recommender(models / "als_factors.npz.enc", RecommenderConfig(implicit_prefs=True),
                      models / "reranker.npz.enc")  # fmt: skip
    plain = Recommender(models / "als_factors.npz.enc", RecommenderConfig(implicit_prefs=True))
    assert rec.reranker is not None and plain.reranker is None
    hist = [1, 5, 9, 13, 17]  # five genre-A movies (A = movies 1, 5, 9, ...)
    out = rec.recommend(user_id=4, k=10, exclude=hist)
    base = plain.recommend(user_id=4, k=40, exclude=hist)
    assert set(out.movie_ids) <= set(base.movie_ids) and out.movie_ids != base.movie_ids[:10]
    assert not set(out.movie_ids) & set(hist)
    # all of genre A -> the re-ranked list leans to genre A (index 0 = movies 1, 5, 9, ...)
    assert sum((m - 1) % 4 == 0 for m in out.movie_ids) >= 7
    fold = rec.recommend(ratings={1: 5.0, 5: 5.0, 9: 4.5}, k=5)
    assert fold.strategy == "fold_in" and len(fold.movie_ids) == 5


def test_reranker_is_off_unless_it_wins(world):
    params, models = world
    params["reranker"]["min_relative_gain"] = 100.0  # impossible to reach
    report = train_reranker.run(params)
    assert not report["enabled"] and "gain below" in report["reason"]
    rec = Recommender(models / "als_factors.npz.enc", RecommenderConfig(implicit_prefs=True),
                      models / "reranker.npz.enc")  # fmt: skip
    assert rec.reranker is None  # ships as plain ALS
    params["reranker"].update(min_relative_gain=0.02, enabled="off")
    assert train_reranker.run(params)["reason"] == "disabled in params"
    params["reranker"].update(enabled="auto", min_positives=10**9)
    assert "not enough data" in train_reranker.run(params)["reason"]


def test_stale_eval_factors_and_mismatched_reranker_are_refused(world, tmp_path):
    params, models = world
    params["train"]["val_start"] = "2018-06-01"
    with pytest.raises(ValueError, match="another train.val_start"):
        train_reranker.run(params)
    params["train"]["val_start"] = VAL
    train_reranker.run(params)
    other = {"user_ids": np.array([1]), "user_factors": np.ones((1, 4)),
             "item_ids": np.array([1, 2]), "item_factors": np.ones((2, 4)),
             "pop_item_ids": np.array([1, 2]), "pop_scores": np.ones(2),
             "pop_counts": np.ones(2)}  # fmt: skip
    save_npz(tmp_path / "other.npz.enc", None, **other)
    with pytest.raises(ModelArtifactError, match="other movies"):
        Recommender(tmp_path / "other.npz.enc", RecommenderConfig(implicit_prefs=True),
                    models / "reranker.npz.enc")  # fmt: skip
