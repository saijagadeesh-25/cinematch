"""Offline evaluation metrics for top-k recommendation.

Relevance is binary: a validation rating >= relevance_threshold (4.0 by default)
means the user liked the movie. Users with no liked movie in the validation window
are skipped, since precision/NDCG are undefined for them.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def precision_at_k(recs: Sequence[int], relevant: set[int], k: int) -> float:
    """Share of the top k that the user liked."""
    hits = sum(1 for item in recs[:k] if item in relevant)
    return hits / k


def recall_at_k(recs: Sequence[int], relevant: set[int], k: int) -> float:
    """Share of the user's liked movies that are in the top k."""
    if not relevant:
        return 0.0
    hits = sum(1 for item in recs[:k] if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recs: Sequence[int], relevant: set[int], k: int) -> float:
    """Binary-relevance NDCG: a hit at position i (0-based) is worth 1/log2(i + 2)."""
    dcg = sum(1.0 / math.log2(i + 2) for i, item in enumerate(recs[:k]) if item in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def hit_rate_at_k(recs: Sequence[int], relevant: set[int], k: int) -> float:
    """1 if at least one of the top k was liked, else 0 (same as online hit-rate@k)."""
    return 1.0 if any(item in relevant for item in recs[:k]) else 0.0


def ranking_metrics(
    recs: Mapping[int, Sequence[int]], relevant: Mapping[int, set[int]], k: int
) -> dict[str, float]:
    """Average the per-user metrics over users that have recs and >= 1 relevant item."""
    users = [u for u in recs if relevant.get(u)]
    if not users:
        return {f"precision_at_{k}": 0.0, f"recall_at_{k}": 0.0, f"ndcg_at_{k}": 0.0,
                f"hit_rate_at_{k}": 0.0, "n_users": 0}  # fmt: skip
    return {
        f"precision_at_{k}": float(
            np.mean([precision_at_k(recs[u], relevant[u], k) for u in users])
        ),
        f"recall_at_{k}": float(np.mean([recall_at_k(recs[u], relevant[u], k) for u in users])),
        f"ndcg_at_{k}": float(np.mean([ndcg_at_k(recs[u], relevant[u], k) for u in users])),
        f"hit_rate_at_{k}": float(np.mean([hit_rate_at_k(recs[u], relevant[u], k) for u in users])),
        "n_users": len(users),
    }


def catalogue_coverage(recs: Mapping[int, Sequence[int]], k: int, catalogue_size: int) -> float:
    """Share of the catalogue that shows up in at least one user's top k."""
    if catalogue_size == 0:
        return 0.0
    shown = {item for items in recs.values() for item in items[:k]}
    return len(shown) / catalogue_size


def popularity_percentiles(item_counts: Mapping[int, int]) -> dict[int, float]:
    """Percentile (0-100) of each item by number of training ratings; 100 = most rated."""
    if not item_counts:
        return {}
    items = sorted(item_counts, key=lambda i: item_counts[i])
    n = len(items)
    return {item: 100.0 * rank / max(n - 1, 1) for rank, item in enumerate(items)}


def mean_popularity_percentile(
    recs: Mapping[int, Sequence[int]], k: int, percentiles: Mapping[int, float]
) -> float:
    """Average popularity percentile of recommended items - a popularity-bias measure.

    Close to 100 means the model mostly recommends blockbusters.
    """
    values = [percentiles.get(item, 0.0) for items in recs.values() for item in items[:k]]
    return float(np.mean(values)) if values else 0.0
