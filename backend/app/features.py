"""Online features from the Feast feature store (Phase 2).

The backend reads the SQLite online store through the Feast SDK, in-process (about
+90 MB and a few ms per lookup; a separate `feast serve` container would cost ~400 MB).
Feast is optional at runtime: if the repo, registry or online store is missing or
broken, every lookup returns nothing, the error is counted, and the app works as
before without the extra numbers. The client retries a failed start after a minute,
so features appear as soon as the feature_store stage has run.

App profiles are not in the dataset, so their stats are computed on the fly from the
ratings in the app database with app.feature_logic - an identical copy of
cinematch.features.compute, i.e. the same definition the offline store uses.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from app import feature_logic
from app.metrics import FEATURE_LATENCY, FEATURE_LOOKUPS

log = logging.getLogger("cinematch.backend.features")
RETRY_AFTER_S = 60.0
USER_VIEW, MOVIE_VIEW = "user_stats", "movie_stats"


class FeatureClient:
    """Reads user and movie features from the Feast online store, in the backend process.

    Never raises to the caller: if Feast is unavailable it returns nothing and the API answers
    without the feature fields.
    """

    def __init__(self, repo: Path):
        self.repo = Path(repo)
        self._store = None
        self._error: str | None = None
        self._next_try = 0.0
        self._lock = threading.Lock()  # one SQLite connection is shared by all requests

    # ------------------------------------------------------------ connection
    def _get(self):
        if self._store is not None:
            return self._store
        if time.monotonic() < self._next_try:
            return None
        self._next_try = time.monotonic() + RETRY_AFTER_S
        try:
            if not (self.repo / "feature_store.yaml").exists():
                raise FileNotFoundError(f"no Feast repo at {self.repo}")
            os.environ.setdefault("FEAST_USAGE", "False")
            from feast import FeatureStore

            store = FeatureStore(repo_path=str(self.repo))
            store.get_feature_view(USER_VIEW)  # fails fast if `feast apply` never ran
            self._store, self._error = store, None
            log.info("feature store ready (%s)", self.repo)
        except Exception as exc:  # noqa: BLE001 - optional dependency, degrade quietly
            self._error = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("feature store unavailable: %s", self._error)
        return self._store

    @property
    def error(self) -> str | None:
        """Why the feature store is unavailable, or None when it works."""
        return self._error

    def ping(self) -> bool:
        """True when the Feast online store can be opened."""
        return self._get() is not None

    def _lookup(self, view: str, key: str, ids: list[int], cols: list[str]) -> dict[int, dict]:
        store = self._get()
        if store is None or not ids:
            if ids:
                FEATURE_LOOKUPS.labels(view, "unavailable").inc()
            return {}
        start = time.perf_counter()
        try:
            with self._lock:
                data = store.get_online_features(
                    features=[f"{view}:{c}" for c in cols],
                    entity_rows=[{key: int(i)} for i in ids],
                ).to_dict()
        except Exception as exc:  # noqa: BLE001
            FEATURE_LOOKUPS.labels(view, "error").inc()
            self._error = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("feature lookup failed: %s", self._error)
            return {}
        finally:
            FEATURE_LATENCY.labels(view).observe(time.perf_counter() - start)
        out = {}
        for pos, entity in enumerate(data[key]):
            if data[cols[0]][pos] is None:
                continue
            out[int(entity)] = {c: data[c][pos] for c in cols}
        FEATURE_LOOKUPS.labels(view, "hit").inc(len(out))
        FEATURE_LOOKUPS.labels(view, "miss").inc(len(ids) - len(out))
        return out

    # ------------------------------------------------------------ public
    def user(self, user_id: int) -> dict[str, Any] | None:
        """Online features of one user, or None if unknown or unavailable."""
        return self._lookup(USER_VIEW, "userId", [user_id],
                            feature_logic.USER_FEATURES).get(int(user_id))  # fmt: skip

    def movies(self, movie_ids: list[int]) -> dict[int, dict[str, Any]]:
        """Online features of several movies in one lookup, as {movie_id: features}."""
        ids = list(dict.fromkeys(int(m) for m in movie_ids))
        return self._lookup(MOVIE_VIEW, "movieId", ids, feature_logic.MOVIE_FEATURES)


def live_user_features(ratings: list[dict], genres: dict[int, list[str]],
                       now: datetime | None = None) -> dict[str, Any] | None:  # fmt: skip
    """Stats for an app profile from its own ratings (same definitions as the store)."""
    if not ratings:
        return None
    frame = pd.DataFrame({
        "userId": 0,
        "movieId": [int(r["movie_id"]) for r in ratings],
        "rating": [float(r["rating"]) for r in ratings],
        "timestamp": [int(_unix(r["rated_at"])) for r in ratings],
    })  # fmt: skip
    series = pd.Series({m: genres.get(m, []) for m in frame["movieId"].unique()}, dtype=object)
    now = now or datetime.now(timezone.utc)
    row = feature_logic.user_features(frame, series, now).iloc[0]
    return {c: (list(row[c]) if c == "user_top_genres" else row[c].item())
            for c in feature_logic.USER_FEATURES}  # fmt: skip


def _unix(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.timestamp()
