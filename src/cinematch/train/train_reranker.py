"""DVC stage train_reranker - learn the hybrid re-ranker, and decide whether to use it.

Learns from the same time-based holdout as train_eval, so it never sees the future:

  ratings before train.val_start   history: what each user had rated
  ALS fitted on that history       models/eval_factors.npz.enc (written by train_eval)
  ratings from val_start on        labels: the candidates a user then rated >= 4

For a sample of validation users ALS proposes `candidates` unseen movies each; every
(user, candidate) pair gets the features of cinematch.serve.rerank, with movie
features computed AS OF val_start (no leakage). The users are split in two halves:
the trees learn on one half, and ALS-only vs hybrid are compared on the other half.

The re-ranker is switched on only if it beats ALS on the held-out half by
`min_relative_gain` in NDCG@k (reranker.enabled: auto) - otherwise the model ships as
plain ALS, exactly as before. Either way the result is written to
models/reranker.npz.enc (encrypted) with the serving side data for the FINAL model's
movies (movie features of the Phase 2 snapshot), and to reports/reranker_metrics.json.

Run:  python -m cinematch.train.train_reranker --params params.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
import zlib
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from cinematch.features.build import features_dir, load_genres, load_ratings
from cinematch.features.compute import FeatureConfig, movie_features
from cinematch.security.crypto import Keyring, KeyringError, load_npz
from cinematch.serve.rerank import FEATURES, Reranker, SideData, TreeEnsemble, features
from cinematch.train.metrics import ranking_metrics
from cinematch.train.scoring import IdIndex, topk_excluding_seen
from cinematch.utils.config import (
    EVAL_FACTORS_FILE,
    FACTORS_FILE,
    RERANKER_FILE,
    load_params,
    resolve_path,
    training_data_path,
    write_json,
)
from cinematch.utils.logging_utils import get_logger
from cinematch.utils.tracking import TrackingUnavailableError, setup_mlflow, standard_tags

log = get_logger("cinematch.reranker")
DEFAULTS = {"enabled": "auto", "candidates": 100, "users": 30000, "test_share": 0.5,
            "min_relative_gain": 0.02, "min_positives": 50, "sparse_max_ratings": 30,
            "learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31,
            "min_samples_leaf": 100, "l2_regularization": 1.0, "seed": 42}  # fmt: skip


def settings(params: dict[str, Any]) -> dict[str, Any]:
    """The reranker: section of params.yaml with defaults."""
    return {**DEFAULTS, **(params.get("reranker") or {})}


def _utc(day: str) -> datetime:
    return datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def _vectors(params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    search = params.get("search") or {}
    path = resolve_path(search.get("vectors", "data/search/movie_vectors.npz"))
    data = np.load(path, allow_pickle=False)
    return data["movie_ids"].astype(np.int64), data["vectors"]


def _feature_dict(frame: pd.DataFrame) -> dict[int, dict[str, float]]:
    cols = ["movie_bayes_rating", "movie_n_ratings", "movie_ratings_recent",
            "movie_popularity_rank", "movie_liked_share"]  # fmt: skip
    return {int(m): dict(zip(cols, map(float, row)))
            for m, row in zip(frame["movieId"], frame[cols].to_numpy())}  # fmt: skip


def _histories(ratings: pd.DataFrame, users: np.ndarray) -> dict[int, np.ndarray]:
    sub = ratings[np.isin(ratings["userId"].to_numpy(), users)]
    order = np.argsort(sub["userId"].to_numpy(), kind="stable")
    u = sub["userId"].to_numpy()[order]
    m = sub["movieId"].to_numpy()[order].astype(np.int64)
    ids, starts = np.unique(u, return_index=True)
    ends = np.append(starts[1:], len(u))
    return {int(i): m[s:e] for i, s, e in zip(ids, starts, ends)}


def build_examples(eval_f, side: SideData, users: np.ndarray,
                   history: dict[int, np.ndarray], liked: dict[int, set[int]], n_cand: int,
                   batch: int = 1024) -> dict:  # fmt: skip
    """Candidates + features + labels for every user (rows grouped per user)."""
    e_users = IdIndex(eval_f["user_ids"])
    uf = eval_f["user_factors"].astype(np.float32)
    itf = eval_f["item_factors"].astype(np.float32)
    if list(eval_f["item_ids"]) != list(side.items.ids):
        raise ValueError("side data and eval factors list different movies")
    xs, ys, owners, cands = [], [], [], []
    for start in range(0, len(users), batch):
        part = users[start:start + batch]
        rows = np.array([e_users.position(u) for u in part])
        seen = [side.items.positions(history.get(int(u), [])) for u in part]
        idx, sc = topk_excluding_seen(uf[rows] @ itf.T, seen, n_cand)
        for user, i_row, s_row, seen_rows in zip(part, idx, sc, seen):
            keep = np.isfinite(s_row)
            c_rows, c_scores = i_row[keep], s_row[keep]
            if not len(c_rows):
                continue
            n_rated = len(history.get(int(user), []))
            xs.append(features(c_rows, c_scores, seen_rows, n_rated, side))
            ids = side.items.ids[c_rows]
            ys.append(np.isin(ids, list(liked[int(user)])).astype(np.int8))
            owners.append(np.full(len(c_rows), int(user), dtype=np.int64))
            cands.append(ids)
    if not xs:
        return {"x": np.zeros((0, len(FEATURES)), np.float32), "y": np.zeros(0, np.int8),
                "user": np.zeros(0, np.int64), "movie": np.zeros(0, np.int64)}  # fmt: skip
    return {"x": np.vstack(xs), "y": np.concatenate(ys), "user": np.concatenate(owners),
            "movie": np.concatenate(cands)}  # fmt: skip


def _recs(user: np.ndarray, movie: np.ndarray, score: np.ndarray | None, k: int):
    """Top-k per user; score None = keep the ALS order the rows came in."""
    out: dict[int, list[int]] = {}
    starts = np.flatnonzero(np.r_[True, user[1:] != user[:-1]])
    ends = np.r_[starts[1:], len(user)]
    for s, e in zip(starts, ends):
        if score is None:
            top = movie[s:e][:k]
        else:
            top = movie[s:e][np.argsort(-score[s:e], kind="stable")[:k]]
        out[int(user[s])] = [int(m) for m in top]
    return out


def evaluate(ex: dict, score: np.ndarray, liked: dict[int, set[int]], n_rated: dict[int, int],
             k: int, sparse_max: int) -> dict[str, Any]:  # fmt: skip
    """Ranking metrics of ALS order vs re-ranked order, for all, sparse and rich users."""
    als = _recs(ex["user"], ex["movie"], None, k)
    hyb = _recs(ex["user"], ex["movie"], score, k)
    out: dict[str, Any] = {}
    segments = {"all": list(als),
                "sparse": [u for u in als if n_rated.get(u, 0) <= sparse_max],
                "rich": [u for u in als if n_rated.get(u, 0) > sparse_max]}  # fmt: skip
    for seg, users in segments.items():
        rel = {u: liked[u] for u in users}
        for name, recs in (("als", als), ("hybrid", hyb)):
            m = ranking_metrics({u: recs[u] for u in users}, rel, k)
            for metric, value in m.items():
                out[f"{name}_{seg}_{metric}"] = value
    return out


def run(params: dict[str, Any]) -> dict[str, Any]:
    """The train_reranker stage: learn the trees, compare with ALS on held-out users, save the
    re-ranker.
    """
    started = time.perf_counter()
    cfg = settings(params)
    keyring = Keyring.load()
    setup_mlflow(params)
    k = int(params["eval"].get("k", 10))
    threshold = float(params["eval"].get("relevance_threshold", 4.0))
    model_dir = resolve_path(params["paths"].get("model_dir", "models"))
    eval_f = load_npz(model_dir / EVAL_FACTORS_FILE, keyring, allow_plaintext=False)
    final_f = load_npz(model_dir / FACTORS_FILE, keyring, allow_plaintext=False)
    val_start = _utc(str(params["train"]["val_start"]))
    if str(eval_f["val_start"]) != str(params["train"]["val_start"]):
        raise ValueError("eval factors were trained for another train.val_start - rerun train_eval")

    ratings = load_ratings([training_data_path(params)])
    genres = load_genres(params)
    genre_names = sorted({g for gs in genres for g in gs})
    genre_map = {int(m): list(g) for m, g in genres.items()}
    vec_ids, vectors = _vectors(params)
    fcfg = FeatureConfig.from_params(params)

    in_hist = ratings["timestamp"].to_numpy() < int(val_start.timestamp())
    hist, val = ratings[in_hist], ratings[~in_hist]
    del ratings, in_hist  # the 25M-row frame is no longer needed (memory on a laptop)
    side_val = SideData.build(eval_f["item_ids"], vec_ids, vectors, genre_map, genre_names,
                              _feature_dict(movie_features(hist, val_start - timedelta(seconds=1),
                                                           fcfg)))  # fmt: skip
    good = val[val["rating"].to_numpy() >= threshold]
    liked = {int(u): set(g.tolist()) for u, g in good.groupby("userId")["movieId"]}
    e_users = set(int(u) for u in eval_f["user_ids"])
    users = np.array(sorted(u for u in liked if u in e_users), dtype=np.int64)
    rng = np.random.default_rng(int(cfg["seed"]))
    if len(users) > int(cfg["users"]):
        users = np.sort(rng.choice(users, size=int(cfg["users"]), replace=False))
    history = _histories(hist, users)
    n_rated = {u: len(m) for u, m in history.items()}
    del hist, val, good
    ex = build_examples(eval_f, side_val, users, history, liked, int(cfg["candidates"]))
    test = np.array([zlib.crc32(f"rr-{u}".encode()) % 1000 < 1000 * float(cfg["test_share"])
                     for u in ex["user"]], dtype=bool)  # fmt: skip
    log.info("re-ranker data: %d users, %d candidate rows (%d liked), %d test users",
             len(users), len(ex["y"]), int(ex["y"].sum()), len(set(ex["user"][test])))  # fmt: skip

    report: dict[str, Any] = {"users": int(len(users)), "rows": int(len(ex["y"])),
                              "train_positives": int(ex["y"][~test].sum()),
                              "test_users": int(len(set(ex["user"][test]))),
                              "candidates": int(cfg["candidates"]), "k": k,
                              "mode": str(cfg["enabled"])}  # fmt: skip
    trees = TreeEnsemble(0.0, *(np.zeros(0) for _ in range(7)), roots=np.zeros(0))
    reason = ""
    if report["train_positives"] < int(cfg["min_positives"]) or not report["test_users"]:
        reason = f"not enough data ({report['train_positives']} liked candidates to learn from)"
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            learning_rate=float(cfg["learning_rate"]), max_iter=int(cfg["max_iter"]),
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            l2_regularization=float(cfg["l2_regularization"]), early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=20, random_state=int(cfg["seed"]),
        )  # fmt: skip
        model.fit(ex["x"][~test], ex["y"][~test])
        trees = TreeEnsemble.from_sklearn(model)
        check = ex["x"][test][:5000]
        drift = float(np.max(np.abs(trees.predict(check) - model.decision_function(check)),
                             initial=0.0))  # fmt: skip
        if drift > 1e-6:
            raise ValueError(f"exported trees differ from scikit-learn by {drift}")
        score = trees.predict(ex["x"][test])
        sel = {k_: v[test] for k_, v in ex.items()}
        report.update(evaluate(sel, score, liked, n_rated, k, int(cfg["sparse_max_ratings"])))
        report["trees"] = trees.n_trees
        used = trees.feature[~trees.is_leaf]
        report["feature_splits"] = {f: int((used == i).sum()) for i, f in enumerate(FEATURES)}
        als_ndcg = report[f"als_all_ndcg_at_{k}"]
        hyb_ndcg = report[f"hybrid_all_ndcg_at_{k}"]
        report["relative_gain"] = round(hyb_ndcg / als_ndcg - 1, 4) if als_ndcg else None
        if report["relative_gain"] is None or report["relative_gain"] < float(
                cfg["min_relative_gain"]):  # fmt: skip
            reason = (f"hybrid NDCG@{k} {hyb_ndcg:.4f} vs ALS {als_ndcg:.4f}: gain below "
                      f"{float(cfg['min_relative_gain']):.0%}")  # fmt: skip
    mode = str(cfg["enabled"]).lower()
    enabled = trees.n_trees > 0 and (mode == "on" or (mode == "auto" and not reason))
    report["enabled"] = enabled
    report["reason"] = ("forced on" if enabled and reason else
                        reason if not enabled and mode != "off" else
                        "disabled in params" if mode == "off" else "beats ALS")  # fmt: skip

    # serving side data: the FINAL model's movies, Phase 2 snapshot features
    snapshot = pd.read_parquet(features_dir(params) / "movie_features.parquet")
    side = SideData.build(final_f["item_ids"], vec_ids, vectors, genre_map, genre_names,
                          _feature_dict(snapshot))  # fmt: skip
    Reranker(enabled, int(cfg["candidates"]), trees, side,
             {"reason": report["reason"], "val_start": str(params["train"]["val_start"])}
             ).save(model_dir / RERANKER_FILE, keyring)  # fmt: skip
    report["seconds"] = round(time.perf_counter() - started, 1)
    write_json(resolve_path(params["paths"]["reports_dir"]) / "reranker_metrics.json", report)
    _log_mlflow(params, cfg, report)
    log.info("re-ranker %s (%s)%s", "ENABLED" if enabled else "not used", report["reason"],
             "" if "relative_gain" not in report else
             f": NDCG@{k} ALS {report[f'als_all_ndcg_at_{k}']:.4f} -> hybrid "
             f"{report[f'hybrid_all_ndcg_at_{k}']:.4f} on {report['test_users']} held-out users")
    return report


def _log_mlflow(params: dict[str, Any], cfg: dict[str, Any], report: dict[str, Any]) -> None:
    import mlflow

    from cinematch.utils.config import TRAINING_DATA

    with mlflow.start_run(run_name="train_reranker"):
        mlflow.set_tags({**standard_tags(params, TRAINING_DATA), "model_type": "hybrid_reranker",
                         "enabled": str(report["enabled"])})  # fmt: skip
        mlflow.log_params({f"reranker_{k}": v for k, v in cfg.items()})
        mlflow.log_metrics({k: float(v) for k, v in report.items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)})
        mlflow.log_dict(report, "reranker_metrics.json")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (used by DVC and the MLproject); returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except (TrackingUnavailableError, KeyringError) as exc:
        log.error(str(exc))
        return 1
    except Exception:  # noqa: BLE001
        log.exception("train_reranker stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
