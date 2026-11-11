"""Top-k recommendation from scores, in plain NumPy.

This is deliberately Spark-free: the same functions are used for offline evaluation
here and for online serving later (the MLflow pyfunc model in Phase 4). Using one
code path for both avoids training/serving skew in how recommendations are picked.
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np


def topk_excluding_seen(
    scores: np.ndarray, seen: list[np.ndarray], k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the k best columns per row, never returning a column listed in `seen`.

    scores: (batch, n_items) array - modified in place (seen items set to -inf)
    seen:   one int array of item column indices per row
    Returns (indices, scores), both (batch, k), sorted best first. If a user has seen
    almost everything, trailing slots hold -inf scores; callers should drop those.
    """
    n_items = scores.shape[1]
    k = min(k, n_items)
    for row, cols in enumerate(seen):
        if len(cols):
            scores[row, cols] = -np.inf
    part = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(part_scores, order, axis=1)


def recommend_batched(
    score_fn: Callable[[np.ndarray], np.ndarray],
    rows: np.ndarray,
    seen: list[np.ndarray],
    item_ids: np.ndarray,
    k: int,
    batch_size: int = 1024,
) -> list[list[int]]:
    """Run score_fn over users in batches and return item ids (not indices).

    score_fn(rows_batch) must return a fresh (len(batch), n_items) float array.
    """
    out: list[list[int]] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        scores = score_fn(batch)
        idx, sc = topk_excluding_seen(scores, seen[start : start + batch_size], k)
        for r_idx, r_sc in zip(idx, sc):
            out.append([int(item_ids[i]) for i, s in zip(r_idx, r_sc) if np.isfinite(s)])
    return out


class IdIndex:
    """Maps external ids (userId / movieId) to row positions in a factor matrix."""

    def __init__(self, ids: Iterable[int]):
        self.ids = np.asarray(list(ids), dtype=np.int64)
        self._pos = {int(i): p for p, i in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    def __contains__(self, key: int) -> bool:
        return int(key) in self._pos

    def position(self, key: int) -> int:
        """Row of one id (KeyError if unknown)."""
        return self._pos[int(key)]

    def positions(self, keys: Iterable[int]) -> np.ndarray:
        """Positions of the keys we know; unknown keys are skipped."""
        return np.fromiter((self._pos[int(k)] for k in keys if int(k) in self._pos), dtype=np.int64)
