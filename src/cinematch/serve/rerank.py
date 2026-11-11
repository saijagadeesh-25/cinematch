"""Hybrid re-ranker: re-orders ALS's top candidates with signals ALS cannot see.

Two stages, as in most production recommenders:
  1. candidates  ALS picks the user's top `n_candidates` unseen movies (cheap, personal)
  2. re-rank     gradient-boosted trees score each (user, candidate) pair from

      als_score, als_rank, als_gap      ALS's own opinion
      content_sim                       cosine between the movie's description embedding
                                        (the semantic-search vectors) and the mean embedding
                                        of the movies the user has rated
      genre_match                       share of the user's rated movies in the movie's genres
      movie_bayes_rating, movie_log_n,
      movie_log_recent, movie_log_rank,
      movie_liked_share                 the Phase 2 movie features (same definitions)
      user_log_n                        how much history the user has

This module is the ONLY place these features are computed - the train_reranker stage and
the served model both call `features()`, so training and serving cannot drift apart.

The trees are trained with scikit-learn (HistGradientBoostingClassifier) and then
exported to plain arrays (`TreeEnsemble`): serving needs only numpy, never unpickles
anything, and the export is checked against scikit-learn's own predictions.
Everything is stored in one encrypted file (crypto purpose "model-reranker").
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from cinematch.security.crypto import read_maybe_encrypted, write_encrypted
from cinematch.train.scoring import IdIndex

PURPOSE = "model-reranker"
FEATURES = ["als_score", "als_rank", "als_gap", "content_sim", "genre_match",
            "movie_bayes_rating", "movie_log_n", "movie_log_recent", "movie_log_rank",
            "movie_liked_share", "user_log_n"]  # fmt: skip
MOVIE_COLUMNS = ["movie_bayes_rating", "movie_n_ratings", "movie_ratings_recent",
                 "movie_popularity_rank", "movie_liked_share"]  # fmt: skip


# ------------------------------------------------------------------ side data
@dataclass
class SideData:
    """Per-movie inputs of the features, aligned to `items` (the ALS candidate movies)."""

    items: IdIndex
    embeddings: np.ndarray  # (n_items, dim) float32, L2-normalised; zero row = no embedding
    genres: np.ndarray  # (n_items, n_genres) uint8 one-hot
    movie: np.ndarray  # (n_items, 5) float32 = MOVIE_COLUMNS transformed, NaN if unknown

    @classmethod
    def build(cls, item_ids: np.ndarray, vector_ids: np.ndarray, vectors: np.ndarray,
              movie_genres: dict[int, list[str]], genre_names: list[str],
              movie_features: dict[int, dict[str, float]]) -> "SideData":  # fmt: skip
        """Per-movie side data (normalised description vectors, genres, movie features) for these
        movies.
        """
        items = IdIndex(item_ids)
        dim = vectors.shape[1] if vectors.ndim == 2 else 0
        emb = np.zeros((len(items), dim), dtype=np.float32)
        pos = {int(m): i for i, m in enumerate(vector_ids)}
        for row, m in enumerate(items.ids):
            if int(m) in pos:
                v = vectors[pos[int(m)]].astype(np.float32)
                norm = float(np.linalg.norm(v))
                emb[row] = v / norm if norm > 0 else 0.0
        col = {g: i for i, g in enumerate(genre_names)}
        gen = np.zeros((len(items), len(genre_names)), dtype=np.uint8)
        mov = np.full((len(items), len(MOVIE_COLUMNS)), np.nan, dtype=np.float32)
        for row, m in enumerate(items.ids):
            for g in movie_genres.get(int(m), []):
                if g in col:
                    gen[row, col[g]] = 1
            f = movie_features.get(int(m))
            if f:
                mov[row] = [f["movie_bayes_rating"], np.log1p(f["movie_n_ratings"]),
                            np.log1p(f["movie_ratings_recent"]),
                            np.log(max(f["movie_popularity_rank"], 1)),
                            f["movie_liked_share"]]  # fmt: skip
        return cls(items, emb, gen, mov)


# ------------------------------------------------------------------ features
def features(cand_rows: np.ndarray, als_scores: np.ndarray, rated_rows: np.ndarray,
             n_rated: int, side: SideData) -> np.ndarray:  # fmt: skip
    """Feature matrix (len(cand_rows), len(FEATURES)) for one user.

    cand_rows   candidate positions in side.items, best ALS score first
    als_scores  their ALS scores
    rated_rows  positions of the user's rated movies that are in side.items
    n_rated     number of movies the user has rated (also outside side.items)
    """
    n = len(cand_rows)
    x = np.empty((n, len(FEATURES)), dtype=np.float32)
    x[:, 0] = als_scores
    x[:, 1] = np.arange(n, dtype=np.float32)
    x[:, 2] = als_scores - (als_scores[0] if n else 0.0)
    if len(rated_rows):
        profile = side.embeddings[rated_rows].mean(axis=0)
        norm = float(np.linalg.norm(profile))
        x[:, 3] = side.embeddings[cand_rows] @ (profile / norm) if norm > 0 else 0.0
        share = side.genres[rated_rows].mean(axis=0, dtype=np.float32)
        x[:, 4] = side.genres[cand_rows] @ share
    else:
        x[:, 3] = 0.0
        x[:, 4] = 0.0
    x[:, 5:10] = side.movie[cand_rows]
    x[:, 10] = np.log1p(n_rated)
    return x


# ------------------------------------------------------------------ trees
class TreeEnsemble:
    """A HistGradientBoosting model as flat numpy arrays (no scikit-learn at serving)."""

    def __init__(self, baseline: float, feature: np.ndarray, threshold: np.ndarray,
                 missing_left: np.ndarray, left: np.ndarray, right: np.ndarray,
                 is_leaf: np.ndarray, value: np.ndarray, roots: np.ndarray):  # fmt: skip
        self.baseline = float(baseline)
        self.feature, self.threshold = feature.astype(np.int64), threshold.astype(np.float64)
        self.missing_left, self.is_leaf = missing_left.astype(bool), is_leaf.astype(bool)
        self.left, self.right = left.astype(np.int64), right.astype(np.int64)
        self.value, self.roots = value.astype(np.float64), roots.astype(np.int64)

    @classmethod
    def from_sklearn(cls, model) -> "TreeEnsemble":
        """Export a fitted HistGradientBoostingClassifier to flat arrays."""
        parts = {k: [] for k in ("feature", "threshold", "missing_left", "left", "right",
                                 "is_leaf", "value")}  # fmt: skip
        roots, offset = [], 0
        for (tree,) in model._predictors:  # binary classification: one tree per iteration
            nodes = tree.nodes
            if nodes["is_categorical"].any():
                raise ValueError("categorical splits are not supported")
            roots.append(offset)
            parts["feature"].append(nodes["feature_idx"])
            parts["threshold"].append(nodes["num_threshold"])
            parts["missing_left"].append(nodes["missing_go_to_left"])
            parts["left"].append(nodes["left"].astype(np.int64) + offset)
            parts["right"].append(nodes["right"].astype(np.int64) + offset)
            parts["is_leaf"].append(nodes["is_leaf"])
            parts["value"].append(nodes["value"])
            offset += len(nodes)
        cat = {k: np.concatenate(v) if v else np.zeros(0) for k, v in parts.items()}
        return cls(float(np.ravel(model._baseline_prediction)[0]), roots=np.array(roots), **cat)

    @property
    def n_trees(self) -> int:
        """Number of trees."""
        return len(self.roots)

    CHUNK = 2048  # rows per pass: memory = CHUNK x trees x ~40 bytes, whatever len(x) is

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Raw score (log-odds) per row; higher = more likely to be liked."""
        out = np.full(len(x), self.baseline, dtype=np.float64)
        if not self.n_trees or not len(x):
            return out
        for start in range(0, len(x), self.CHUNK):
            out[start:start + self.CHUNK] += self._predict_chunk(x[start:start + self.CHUNK])
        return out

    def _predict_chunk(self, x: np.ndarray) -> np.ndarray:
        node = np.broadcast_to(self.roots, (len(x), self.n_trees)).copy()
        rows = np.arange(len(x))[:, None]
        for _ in range(64):  # deeper than any tree we train; loop ends when all are leaves
            leaf = self.is_leaf[node]
            if leaf.all():
                break
            val = x[rows, self.feature[node]]
            go_left = np.where(np.isnan(val), self.missing_left[node], val <= self.threshold[node])
            nxt = np.where(go_left, self.left[node], self.right[node])
            node = np.where(leaf, node, nxt)
        return self.value[node].sum(axis=1)

    def arrays(self) -> dict[str, np.ndarray]:
        """The ensemble as named arrays, for saving in the npz file."""
        return {"t_baseline": np.array(self.baseline), "t_feature": self.feature,
                "t_threshold": self.threshold, "t_missing_left": self.missing_left,
                "t_left": self.left, "t_right": self.right, "t_is_leaf": self.is_leaf,
                "t_value": self.value, "t_roots": self.roots}  # fmt: skip

    @classmethod
    def from_arrays(cls, d) -> "TreeEnsemble":
        """Rebuild the ensemble from saved arrays."""
        return cls(float(d["t_baseline"]), d["t_feature"], d["t_threshold"], d["t_missing_left"],
                   d["t_left"], d["t_right"], d["t_is_leaf"], d["t_value"], d["t_roots"])


# ------------------------------------------------------------------ the re-ranker
class RerankerError(RuntimeError):
    """The saved re-ranker does not fit this code (other features)."""
    pass


@dataclass
class Reranker:
    """The trained re-ranker with its side data and whether it is switched on."""
    enabled: bool
    n_candidates: int
    trees: TreeEnsemble
    side: SideData
    info: dict[str, Any]

    def rerank(self, cand_rows: np.ndarray, als_scores: np.ndarray, rated_ids: Iterable[int],
               n_rated: int) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """(candidate rows, scores) re-ordered best first."""
        rated_rows = self.side.items.positions(rated_ids)
        x = features(cand_rows, als_scores, rated_rows, n_rated, self.side)
        score = self.trees.predict(x)
        order = np.argsort(-score, kind="stable")
        return cand_rows[order], score[order]

    def save(self, path: str | Path, keyring=None) -> Path:
        """Save everything into one encrypted npz file (purpose model-reranker)."""
        import io
        import json

        buf = io.BytesIO()
        np.savez_compressed(
            buf, enabled=np.array(self.enabled), n_candidates=np.array(self.n_candidates),
            features=np.array(FEATURES), info=np.array(json.dumps(self.info)),
            item_ids=self.side.items.ids, embeddings=self.side.embeddings.astype(np.float16),
            genres=self.side.genres, movie=self.side.movie, **self.trees.arrays(),
        )  # fmt: skip
        return write_encrypted(path, buf.getvalue(), PURPOSE, keyring)

    @classmethod
    def load(cls, path: str | Path, keyring=None) -> "Reranker":
        """Load and decrypt a saved re-ranker; refuses one trained on other features."""
        import io
        import json

        d = np.load(io.BytesIO(read_maybe_encrypted(path, PURPOSE, keyring,
                                                    allow_plaintext=False)), allow_pickle=False)
        if list(d["features"]) != FEATURES:
            raise RerankerError(f"re-ranker was trained on other features: {list(d['features'])}")
        side = SideData(IdIndex(d["item_ids"]), d["embeddings"].astype(np.float32),
                        d["genres"], d["movie"])  # fmt: skip
        return cls(bool(d["enabled"]), int(d["n_candidates"]), TreeEnsemble.from_arrays(d), side,
                   json.loads(str(d["info"])))
