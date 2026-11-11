"""Spark-free recommender used at serving time.

Loads the factors saved by train_final (models/als_factors.npz.enc, decrypted with the
project keyring - models from before Phase 9 are plain .npz) and answers three
kinds of request with plain NumPy:

  als         - known user: score every candidate movie with the user's ALS vector
  fold_in     - user sends a few ratings (e.g. a new user in the web app): solve for a
                user vector against the fixed item factors, same maths as one ALS
                user step, so no retraining is needed
  popularity  - nobody we know and no usable ratings: Bayesian-average popularity

Only numpy (+ cryptography, for the keyring) is imported here on purpose - this module
ships inside the MLflow model.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from cinematch.security.crypto import DecryptionError, KeyringError, load_npz
from cinematch.train.scoring import IdIndex, topk_excluding_seen

log = logging.getLogger("cinematch.recommender")


class ModelArtifactError(ValueError):
    """The saved factors are missing, empty, inconsistent or contain NaN/inf."""


class BadRequestError(ValueError):
    """The caller sent something we can't use (bad ids, bad ratings, bad k)."""


@dataclass
class RecommenderConfig:
    """Serving settings that must match training (ALS parameters) plus request limits."""
    implicit_prefs: bool = True
    alpha: float = 10.0
    implicit_center: float = 3.0
    reg_param: float = 0.1
    min_item_ratings: int = 20
    min_fold_in_ratings: int = 1
    default_k: int = 10
    max_k: int = 100
    require_encrypted: bool = False  # True for every model trained since Phase 9
    model_version_info: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "RecommenderConfig":
        """Load the config saved next to the model (unknown keys are ignored)."""
        data = json.loads(Path(path).read_text())
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def to_json(self, path: str | Path) -> None:
        """Save the config as JSON (packaged with the model)."""
        Path(path).write_text(json.dumps(asdict(self), indent=2))


@dataclass
class Recommendation:
    """Result of one request: strategy, movie ids, scores and how many ratings were used."""
    strategy: str  # "als" | "fold_in" | "popularity"
    movie_ids: list[int]
    scores: list[float]
    ratings_used: int = 0


class Recommender:
    """Recommendations with numpy only: ALS, fold-in for new users, popularity, plus the optional
    re-ranker.
    """

    def __init__(self, factors_path: str | Path, config: RecommenderConfig,
                 reranker_path: str | Path | None = None):  # fmt: skip
        self.config = config
        try:
            data = load_npz(factors_path, allow_plaintext=not config.require_encrypted)
        except (KeyringError, DecryptionError) as exc:
            raise ModelArtifactError(f"cannot decrypt factor file {factors_path}: {exc}") from exc
        except (OSError, ValueError) as exc:
            raise ModelArtifactError(f"cannot read factor file {factors_path}: {exc}") from exc
        required = {"user_ids", "user_factors", "item_ids", "item_factors", "pop_item_ids",
                    "pop_scores", "pop_counts"}  # fmt: skip
        missing = required - set(data.files)
        if missing:
            raise ModelArtifactError(f"factor file is missing arrays: {sorted(missing)}")

        self.users = IdIndex(data["user_ids"])
        self.user_factors = data["user_factors"].astype(np.float32)
        self.items = IdIndex(data["item_ids"])
        self.item_factors = data["item_factors"].astype(np.float32)
        self._check_factors()

        # popularity fallback only uses movies that are also valid ALS candidates
        candidates = set(self.items.ids.tolist())
        keep = np.array([int(m) in candidates for m in data["pop_item_ids"]], dtype=bool)
        self.pop_ids = data["pop_item_ids"][keep].astype(np.int64)
        self.pop_scores = data["pop_scores"][keep].astype(np.float64)
        if len(self.pop_ids) == 0:
            raise ModelArtifactError("popularity table has no candidate movies")

        # Gram matrix of item factors, reused by every implicit fold-in
        self._yty = self.item_factors.T.astype(np.float64) @ self.item_factors.astype(np.float64)
        self.reranker = self._load_reranker(reranker_path)
        log.info(
            "recommender loaded: %d users, %d candidate movies, rank %d",
            len(self.users),
            len(self.items),
            self.rank,
        )

    def _load_reranker(self, path: str | Path | None):
        """The hybrid re-ranker, if this model has one and training switched it on."""
        if not path or not Path(path).exists():
            return None
        from cinematch.serve.rerank import Reranker, RerankerError

        try:
            reranker = Reranker.load(path)
        except (KeyringError, DecryptionError, RerankerError, OSError, ValueError) as exc:
            raise ModelArtifactError(f"cannot load re-ranker {path}: {exc}") from exc
        if not np.array_equal(reranker.side.items.ids, self.items.ids):
            raise ModelArtifactError("re-ranker was built for other movies than the factors")
        log.info("re-ranker %s: %s", "on" if reranker.enabled else "off",
                 reranker.info.get("reason", ""))  # fmt: skip
        return reranker if reranker.enabled else None

    @property
    def rank(self) -> int:
        """Number of latent factors (64)."""
        return int(self.item_factors.shape[1])

    def _check_factors(self) -> None:
        if len(self.items) == 0 or self.item_factors.size == 0:
            raise ModelArtifactError("item factor matrix is empty")
        if self.user_factors.shape[0] != len(self.users):
            raise ModelArtifactError("user ids and user factors have different lengths")
        if self.item_factors.shape[0] != len(self.items):
            raise ModelArtifactError("item ids and item factors have different lengths")
        if self.user_factors.size and self.user_factors.shape[1] != self.item_factors.shape[1]:
            raise ModelArtifactError("user and item factors have different ranks")
        for name, mat in (("user", self.user_factors), ("item", self.item_factors)):
            if not np.isfinite(mat).all():
                raise ModelArtifactError(f"{name} factors contain NaN or inf")

    # ------------------------------------------------------------------ public API
    def recommend(
        self,
        user_id: int | None = None,
        ratings: Mapping[int, float] | None = None,
        k: int | None = None,
        exclude: Iterable[int] = (),
    ) -> Recommendation:
        """Top-k movies for a request.

        Uses fold-in when ratings of known movies are given, the trained vector for a known user_id,
        and popularity otherwise. Rated and excluded movies are never returned.
        """
        k = self._check_k(k)
        ratings = self._check_ratings(ratings or {})
        excluded = {int(m) for m in exclude} | set(ratings)

        known = {m: r for m, r in ratings.items() if m in self.items}
        if len(known) >= self.config.min_fold_in_ratings and known:
            vec = self.fold_in(known)
            if vec is not None:
                return self._rank(vec, k, excluded, "fold_in", len(known))
        if user_id is not None and user_id in self.users:
            vec = self.user_factors[self.users.position(user_id)]
            return self._rank(vec, k, excluded, "als", 0)
        return self.popular(k, excluded)

    def popular(self, k: int, exclude: Iterable[int] = ()) -> Recommendation:
        """The k best movies by Bayesian average, skipping `exclude`."""
        excluded = set(exclude)
        ids, scores = [], []
        for m, s in zip(self.pop_ids, self.pop_scores):
            if int(m) not in excluded:
                ids.append(int(m))
                scores.append(float(s))
                if len(ids) == k:
                    break
        return Recommendation("popularity", ids, scores, 0)

    def fold_in(self, ratings: Mapping[int, float]) -> np.ndarray | None:
        """User vector for a set of (known) movie ratings, item factors held fixed.

        implicit:  (Y'Y + Y_u'(C_u - I)Y_u + reg*n*I) x = Y_u' C_u p_u
                   with c = 1 + alpha*|r - center|, p = 1 if r > center else 0
        explicit:  (Y_u'Y_u + reg*n*I) x = Y_u' r
        Spark scales the regularisation by the number of ratings (ALS-WR), so do we.
        Returns None if the ratings carry no positive signal (implicit, all dislikes).
        """
        idx = self.items.positions(ratings.keys())
        vals = np.array([ratings[int(m)] for m in self.items.ids[idx]], dtype=np.float64)
        y = self.item_factors[idx].astype(np.float64)
        n = len(idx)
        reg = self.config.reg_param * n * np.eye(self.rank)
        if self.config.implicit_prefs:
            d = vals - self.config.implicit_center
            c = 1.0 + self.config.alpha * np.abs(d)
            p = (d > 0).astype(np.float64)
            if not p.any():
                return None
            a = self._yty + (y.T * (c - 1.0)) @ y + reg
            b = y.T @ (c * p)
        else:
            a = y.T @ y + reg
            b = y.T @ vals
        return np.linalg.solve(a, b).astype(np.float32)

    # ------------------------------------------------------------------ helpers
    def _rank(self, vec: np.ndarray, k: int, excluded: set[int], strategy: str, used: int):
        scores = (self.item_factors @ vec)[None, :]
        seen = [self.items.positions(excluded)]
        n = max(k, self.reranker.n_candidates) if self.reranker else k
        idx, sc = topk_excluding_seen(scores, seen, n)
        keep = np.isfinite(sc[0])
        rows, vals = idx[0][keep], sc[0][keep]
        if self.reranker is not None and len(rows):
            # hybrid: ALS proposes n candidates, the re-ranker orders them (serve/rerank.py)
            rows, vals = self.reranker.rerank(rows, vals, excluded, len(excluded))
        rows, vals = rows[:k], vals[:k]
        return Recommendation(strategy, [int(self.items.ids[i]) for i in rows],
                              [float(s) for s in vals], used)  # fmt: skip

    def _check_k(self, k: int | None) -> int:
        if k is None:
            return self.config.default_k
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise BadRequestError(f"k must be a positive integer, got {k!r}")
        return int(min(k, self.config.max_k))

    @staticmethod
    def _check_ratings(ratings: Mapping[Any, Any]) -> dict[int, float]:
        clean: dict[int, float] = {}
        for m, r in ratings.items():
            try:
                movie, value = int(m), float(r)
            except (TypeError, ValueError) as exc:
                raise BadRequestError(f"bad rating entry {m!r}: {r!r}") from exc
            if not 0.5 <= value <= 5.0:
                raise BadRequestError(f"rating for movie {movie} must be in 0.5..5.0, got {value}")
            clean[movie] = value
        return clean
