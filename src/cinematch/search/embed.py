"""DVC stage embed_movies - one vector per movie for semantic search.

    text   = "Title (year). Genres: A, B. <TMDB overview>"
    vector = search.model(text), L2-normalised (cosine similarity = dot product)

Pipeline checks (the stage fails, like the sanity gate, if they don't hold):
  self_retrieval@1   query = a movie's overview alone; the movie itself must come first
                     for >= search.min_self_retrieval of a sample. Catches a broken model,
                     mixed-up ids or a query/passage mismatch.
  genre_overlap@10   share of nearest neighbours sharing a genre (reported, not gated)

Logged to MLflow (run_kind=embed) with example queries and their top results.

Run:  python -m cinematch.search.embed --params params.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cinematch.search.embedder import get_embedder
from cinematch.utils.config import load_params, resolve_path, write_json
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.embed")

VECTORS = "data/search/movie_vectors.npz"
EXAMPLE_QUERIES = [
    "a space adventure with robots",
    "romantic comedy in paris",
    "a heist that goes wrong",
    "toys that come alive",
    "detective hunting a serial killer",
    "a dog finds its way home",
]


def vectors_path(params: dict[str, Any]) -> Path:
    """Where the movie vectors are written (search.vectors in params.yaml)."""
    return resolve_path(params["search"].get("vectors", VECTORS))


def document(title: str, year, genres, overview) -> str:
    """The text embedded for a movie: "Title (year). Genres. Overview"."""
    head = f"{title} ({int(year)})" if pd.notna(year) else str(title)
    parts = [head]
    genres = [g for g in (genres if genres is not None else []) if g != "(no genres listed)"]
    if len(genres):
        parts.append("Genres: " + ", ".join(genres))
    if isinstance(overview, str) and overview.strip():
        parts.append(overview.strip())
    return ". ".join(parts)


def load_movies(params: dict[str, Any]) -> pd.DataFrame:
    """The movies to embed, in movieId order."""
    path = resolve_path(params["paths"]["processed_dir"]) / "movies.parquet"
    cols = ["movieId", "title", "year", "genres", "overview"]
    movies = pd.read_parquet(path, columns=cols).sort_values("movieId").reset_index(drop=True)
    movies["text"] = [document(*r) for r in movies[["title", "year", "genres", "overview"]]
                      .itertuples(index=False)]  # fmt: skip
    return movies


def self_retrieval(movies: pd.DataFrame, vectors: np.ndarray, embedder, n: int, seed: int):
    """Quality check: search with each sampled movie's own overview and count how often that
    movie comes first.
    """
    has = movies.index[movies["overview"].fillna("").str.len() > 40].to_numpy()
    sample = np.random.default_rng(seed).permutation(has)[:n]
    if len(sample) == 0:
        return None, []
    queries = np.stack([embedder.query(movies.at[i, "overview"]) for i in sample])
    top = np.argmax(queries @ vectors.T, axis=1)
    misses = [int(movies.at[i, "movieId"]) for i, t in zip(sample, top) if t != i]
    return 1.0 - len(misses) / len(sample), misses[:20]


def genre_overlap(movies: pd.DataFrame, vectors: np.ndarray, n: int, seed: int, k: int = 10):
    """Quality check: average share of a movie's 10 nearest neighbours that share a genre with
    it.
    """
    genres = [set(g if g is not None else []) - {"(no genres listed)"}
              for g in movies["genres"]]  # fmt: skip
    idx = [i for i in np.random.default_rng(seed + 1).permutation(len(movies)) if genres[i]][:n]
    if not idx:
        return None
    sims = vectors[idx] @ vectors.T
    sims[np.arange(len(idx)), idx] = -np.inf  # not yourself
    k = min(k, len(movies) - 1)
    nn = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    shared = [np.mean([bool(genres[i] & genres[j]) for j in row]) for i, row in zip(idx, nn)]
    return float(np.mean(shared))


def example_results(movies, vectors, embedder, k: int = 5) -> dict[str, list[str]]:
    """Top titles for a few example queries, kept in the report for a quick look."""
    out = {}
    for q in EXAMPLE_QUERIES:
        best = np.argsort(-(vectors @ embedder.query(q)))[:k]
        out[q] = [f"{movies.at[i, 'title']} ({movies.at[i, 'year']})" for i in best]
    return out


def run(params: dict[str, Any]) -> dict[str, Any]:
    """The embed_movies stage: embed every movie, run the quality checks, save the vectors and
    report.
    """
    scfg = params["search"]
    movies = load_movies(params)
    start = time.perf_counter()
    embedder = get_embedder(scfg["model"])
    load_s = time.perf_counter() - start
    log.info("embedding %d movies with %s (dim %d)", len(movies), embedder.model_name, embedder.dim)

    t0 = time.perf_counter()
    vectors = embedder.passages(movies["text"].tolist(), int(scfg.get("batch_size", 256)))
    embed_s = time.perf_counter() - t0
    if vectors.shape != (len(movies), embedder.dim) or not np.isfinite(vectors).all():
        raise ValueError(f"bad embedding matrix {vectors.shape}")

    n_eval, seed = int(scfg.get("eval_sample", 500)), int(scfg.get("seed", 42))
    sr, misses = self_retrieval(movies, vectors, embedder, n_eval, seed)
    overlap = genre_overlap(movies, vectors, n_eval, seed)
    examples = example_results(movies, vectors, embedder)

    out = vectors_path(params)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, movie_ids=movies["movieId"].to_numpy(np.int64), vectors=vectors,
             model=np.array(embedder.model_name))  # fmt: skip
    metrics = {
        "model": embedder.model_name,
        "dim": embedder.dim,
        "movies": len(movies),
        "movies_with_overview": int(movies["overview"].fillna("").str.strip().ne("").sum()),
        "model_load_seconds": round(load_s, 1),
        "embed_seconds": round(embed_s, 1),
        "movies_per_second": round(len(movies) / embed_s, 1) if embed_s else 0.0,
        "self_retrieval_at_1": sr,
        "genre_overlap_at_10": overlap,
        "self_retrieval_misses": misses,
    }
    min_sr = float(scfg.get("min_self_retrieval", 0.7))
    metrics["passed"] = sr is None or sr >= min_sr
    reports = resolve_path(params["paths"]["reports_dir"])
    write_json(reports / "embed_metrics.json", metrics)
    _log_mlflow(params, metrics, examples)
    log.info("%d movies in %.0fs (%.0f/s) | self-retrieval@1 %s | genre overlap@10 %s",
             len(movies), embed_s, metrics["movies_per_second"],
             f"{sr:.3f}" if sr is not None else "n/a",
             f"{overlap:.3f}" if overlap is not None else "n/a")  # fmt: skip
    for q, titles in examples.items():
        log.info("  %-36s -> %s", q, " | ".join(titles[:3]))
    if not metrics["passed"]:
        raise RuntimeError(f"self-retrieval@1 {sr:.3f} < {min_sr} - embeddings look broken")
    return metrics


def _log_mlflow(params: dict[str, Any], metrics: dict[str, Any], examples: dict) -> None:
    from cinematch.utils.tracking import TrackingUnavailableError, setup_mlflow, standard_tags

    try:
        setup_mlflow(params)
    except TrackingUnavailableError as exc:
        log.warning("MLflow not reachable, embedding run not logged: %s", exc)
        return
    try:
        _log_run(params, metrics, examples, standard_tags)
    except Exception as exc:  # noqa: BLE001 - tracking problems must not fail the stage
        log.warning("could not log the embedding run to MLflow: %s", exc)


def _log_run(params, metrics, examples, standard_tags) -> None:
    import mlflow

    with mlflow.start_run(run_name="embed_movies"):
        mlflow.set_tags({**standard_tags(params, "data/processed/movies.parquet"),
                         "run_kind": "embed"})  # fmt: skip
        mlflow.log_params({"model": metrics["model"], "dim": metrics["dim"],
                           "batch_size": params["search"].get("batch_size", 256),
                           "eval_sample": params["search"].get("eval_sample", 500)})  # fmt: skip
        numeric = {k: v for k, v in metrics.items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool)}  # fmt: skip
        mlflow.log_metrics(numeric)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example_queries.json"
            path.write_text(json.dumps(examples, indent=2))
            mlflow.log_artifact(str(path))


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (used by DVC and the MLproject); returns the exit code."""
    parser = argparse.ArgumentParser(description="Embed movie descriptions")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)
    try:
        run(load_params(args.params))
    except Exception:  # noqa: BLE001
        log.exception("embed_movies stage failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
