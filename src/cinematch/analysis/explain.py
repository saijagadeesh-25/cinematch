"""DVC stage explain - which features drive the hybrid re-ranker (permutation importance).

Model explainability and feature-importance tracking for the model that ships. It loads
the trained re-ranker (models/reranker.npz.enc), rebuilds exactly the held-out half of
validation users that train_reranker evaluated on (same sample, same split), and measures:

  permutation importance   NDCG@k of the hybrid minus NDCG@k after shuffling one feature
                           across all rows. A big drop = the ranking relies on that
                           feature; about 0 = the feature is not used.
  split counts             how many tree splits use each feature (from train_reranker)

Results go to reports/feature_importance.json (DVC metrics, shown in the Pipeline console)
and to MLflow (run "explain": one metric per feature + a bar chart), tagged with the same
git commit and data hash as the training runs. It reads the model but never changes it,
so it adds no new model version.

Run:  python -m cinematch.analysis.explain --params params.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
import zlib
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np

from cinematch.features.build import load_genres, load_ratings
from cinematch.features.compute import FeatureConfig, movie_features
from cinematch.security.crypto import Keyring, KeyringError, load_npz
from cinematch.serve.rerank import FEATURES, Reranker, SideData
from cinematch.train import train_reranker as tr
from cinematch.utils.config import (
    EVAL_FACTORS_FILE,
    RERANKER_FILE,
    TRAINING_DATA,
    load_params,
    resolve_path,
    training_data_path,
    write_json,
)
from cinematch.utils.logging_utils import get_logger
from cinematch.utils.tracking import TrackingUnavailableError, setup_mlflow, standard_tags

log = get_logger("cinematch.explain")
DEFAULTS = {"users": 5000, "repeats": 2, "seed": 7}

# what each feature means, for the report and the console
DESCRIPTIONS = {
    "als_score": "ALS score of the candidate",
    "als_rank": "position in ALS's list (0 = ALS's top pick)",
    "als_gap": "ALS score minus ALS's best score",
    "content_sim": "plot similarity to the movies the user rated",
    "genre_match": "how much the user rates this movie's genres",
    "movie_bayes_rating": "movie's Bayesian average rating",
    "movie_log_n": "how many ratings the movie has (log)",
    "movie_log_recent": "ratings in the last 4 weeks (log)",
    "movie_log_rank": "popularity rank (log)",
    "movie_liked_share": "share of the movie's ratings that are 4+",
    "user_log_n": "how many movies the user has rated (log)",
}


def settings(params: dict[str, Any]) -> dict[str, Any]:
    """The explain: section of params.yaml with defaults."""
    return {**DEFAULTS, **(params.get("explain") or {})}


def heldout_examples(params: dict[str, Any], keyring: Keyring) -> tuple[dict, dict, dict]:
    """The held-out rows train_reranker compared ALS and hybrid on (same sample and split).

    Mirrors train_reranker.run step by step - the same functions, seed and split rule - so
    the importance is measured on users the trees never trained on.
    """
    cfg = tr.settings(params)
    model_dir = resolve_path(params["paths"].get("model_dir", "models"))
    eval_f = load_npz(model_dir / EVAL_FACTORS_FILE, keyring, allow_plaintext=False)
    val_start = tr._utc(str(params["train"]["val_start"]))
    threshold = float(params["eval"].get("relevance_threshold", 4.0))
    ratings = load_ratings([training_data_path(params)])
    genres = load_genres(params)
    genre_names = sorted({g for gs in genres for g in gs})
    genre_map = {int(m): list(g) for m, g in genres.items()}
    vec_ids, vectors = tr._vectors(params)
    in_hist = ratings["timestamp"].to_numpy() < int(val_start.timestamp())
    hist, val = ratings[in_hist], ratings[~in_hist]
    del ratings, in_hist
    as_of = val_start - timedelta(seconds=1)
    movie_feats = tr._feature_dict(movie_features(hist, as_of, FeatureConfig.from_params(params)))
    side_val = SideData.build(eval_f["item_ids"], vec_ids, vectors, genre_map, genre_names,
                              movie_feats)  # fmt: skip
    good = val[val["rating"].to_numpy() >= threshold]
    liked = {int(u): set(g.tolist()) for u, g in good.groupby("userId")["movieId"]}
    e_users = set(int(u) for u in eval_f["user_ids"])
    users = np.array(sorted(u for u in liked if u in e_users), dtype=np.int64)
    rng = np.random.default_rng(int(cfg["seed"]))
    if len(users) > int(cfg["users"]):
        users = np.sort(rng.choice(users, size=int(cfg["users"]), replace=False))
    history = tr._histories(hist, users)
    n_rated = {u: len(m) for u, m in history.items()}
    del hist, val, good
    ex = tr.build_examples(eval_f, side_val, users, history, liked, int(cfg["candidates"]))
    test = np.array([zlib.crc32(f"rr-{u}".encode()) % 1000 < 1000 * float(cfg["test_share"])
                     for u in ex["user"]], dtype=bool)  # fmt: skip
    return {k: v[test] for k, v in ex.items()}, liked, n_rated


def subsample_users(ex: dict, n_users: int, seed: int) -> dict:
    """Keep at most `n_users` users, with all of their candidate rows."""
    users = np.unique(ex["user"])
    if len(users) <= n_users:
        return ex
    keep = np.random.default_rng(seed).choice(users, size=n_users, replace=False)
    sel = np.isin(ex["user"], keep)
    return {k: v[sel] for k, v in ex.items()}


def permutation_importance(trees, ex: dict, liked: dict, n_rated: dict, k: int, repeats: int,
                           seed: int) -> tuple[float, float, dict[str, float]]:  # fmt: skip
    """(hybrid NDCG@k, ALS NDCG@k, {feature: mean NDCG drop when it is shuffled})."""
    key = f"hybrid_all_ndcg_at_{k}"
    base_eval = tr.evaluate(ex, trees.predict(ex["x"]), liked, n_rated, k, 0)
    base = base_eval[key]
    rng = np.random.default_rng(seed)
    drops: dict[str, float] = {}
    for j, name in enumerate(FEATURES):
        scores = []
        for _ in range(repeats):
            x = ex["x"].copy()
            x[:, j] = x[rng.permutation(len(x)), j]
            scores.append(tr.evaluate({**ex, "x": x}, trees.predict(x), liked, n_rated, k, 0)[key])
        drops[name] = round(float(base - np.mean(scores)), 5)
    return float(base), float(base_eval[f"als_all_ndcg_at_{k}"]), drops


def chart(report: dict[str, Any], path: Path) -> Path:
    """Bar chart of the importance per feature (logged to MLflow)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    imp = report["importance"]
    names = sorted(imp, key=imp.get)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(names, [imp[n] for n in names],
            color=["#2f6fb2" if imp[n] > 0 else "#8a8f98" for n in names])  # fmt: skip
    ax.set_xlabel(f"NDCG@{report['k']} drop when the feature is shuffled")
    ax.set_title("Re-ranker feature importance (held-out users)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def run(params: dict[str, Any]) -> dict[str, Any]:
    """Measure the re-ranker's feature importance, write the report and log it to MLflow."""
    started = time.perf_counter()
    cfg = settings(params)
    keyring = Keyring.load()
    setup_mlflow(params)
    k = int(params["eval"].get("k", 10))
    model_dir = resolve_path(params["paths"].get("model_dir", "models"))
    reports = resolve_path(params["paths"]["reports_dir"])
    reranker = Reranker.load(model_dir / RERANKER_FILE, keyring)
    report: dict[str, Any] = {"k": k, "enabled": reranker.enabled, "trees": reranker.trees.n_trees,
                              "reranker_reason": reranker.info.get("reason", "")}  # fmt: skip
    if not reranker.trees.n_trees:
        report.update(available=False, reason="no trained re-ranker (plain ALS model)")
    else:
        ex, liked, n_rated = heldout_examples(params, keyring)
        ex = subsample_users(ex, int(cfg["users"]), int(cfg["seed"]))
        base, als, drops = permutation_importance(reranker.trees, ex, liked, n_rated, k,
                                                  int(cfg["repeats"]), int(cfg["seed"]))
        used = reranker.trees.feature[~reranker.trees.is_leaf]
        ranking = sorted(drops, key=lambda f: -drops[f])
        report.update(
            available=True, users=int(len(np.unique(ex["user"]))), rows=int(len(ex["y"])),
            repeats=int(cfg["repeats"]), hybrid_ndcg=round(base, 5), als_ndcg=round(als, 5),
            importance=drops, ranking=ranking,
            split_counts={f: int((used == i).sum()) for i, f in enumerate(FEATURES)},
            descriptions=DESCRIPTIONS,
            top_feature=ranking[0], top_feature_drop=drops[ranking[0]],
        )  # fmt: skip
    report["seconds"] = round(time.perf_counter() - started, 1)
    write_json(reports / "feature_importance.json", report)
    _log_mlflow(params, report, reports)
    if report.get("available"):
        log.info("feature importance (NDCG@%d drop): %s", k,
                 ", ".join(f"{f} {report['importance'][f]:+.4f}" for f in report["ranking"]))
    return report


def _log_mlflow(params: dict[str, Any], report: dict[str, Any], reports: Path) -> None:
    import mlflow

    with mlflow.start_run(run_name="explain"):
        mlflow.set_tags({**standard_tags(params, TRAINING_DATA), "run_kind": "explain",
                         "model_type": "hybrid_reranker"})  # fmt: skip
        mlflow.log_params({f"explain_{k}": v for k, v in settings(params).items()})
        metrics = {f"importance_{f}": v for f, v in (report.get("importance") or {}).items()}
        metrics.update({k: float(report[k]) for k in ("hybrid_ndcg", "als_ndcg", "seconds")
                        if k in report})  # fmt: skip
        mlflow.log_metrics(metrics)
        mlflow.log_dict(report, "feature_importance.json")
        if report.get("available"):
            mlflow.log_artifact(str(chart(report, reports / "feature_importance.png")))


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
        log.exception("explain stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
