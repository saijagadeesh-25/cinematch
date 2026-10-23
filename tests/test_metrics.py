import math

import numpy as np
import pytest

from cinematch.train import metrics as M
from cinematch.train.scoring import IdIndex, recommend_batched, topk_excluding_seen

# recs [1, 2, 3, 4], liked {2, 4, 9}: hits at positions 1 and 3 (0-based)
RECS, LIKED = [1, 2, 3, 4], {2, 4, 9}


def test_precision_recall_hit_rate_by_hand():
    assert M.precision_at_k(RECS, LIKED, 4) == pytest.approx(2 / 4)
    assert M.recall_at_k(RECS, LIKED, 4) == pytest.approx(2 / 3)
    assert M.hit_rate_at_k(RECS, LIKED, 4) == 1.0
    assert M.hit_rate_at_k(RECS, LIKED, 1) == 0.0
    assert M.precision_at_k(RECS, LIKED, 1) == 0.0


def test_ndcg_by_hand():
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)  # 3 liked items -> 3 ideal hits
    assert M.ndcg_at_k(RECS, LIKED, 4) == pytest.approx(dcg / idcg)
    assert M.ndcg_at_k([2, 4, 9], LIKED, 3) == pytest.approx(1.0)  # perfect ranking
    assert M.ndcg_at_k([5, 6], LIKED, 2) == 0.0


def test_ranking_metrics_skips_users_without_liked_items():
    recs = {1: [10, 11], 2: [20, 21], 3: [30, 31]}
    relevant = {1: {10}, 2: set(), 3: {99}}  # user 2 has nothing liked -> skipped
    out = M.ranking_metrics(recs, relevant, 2)
    assert out["n_users"] == 2
    assert out["precision_at_2"] == pytest.approx((0.5 + 0.0) / 2)
    assert out["hit_rate_at_2"] == pytest.approx(0.5)


def test_coverage_and_popularity_bias():
    recs = {1: [1, 2], 2: [2, 3]}
    assert M.catalogue_coverage(recs, 2, catalogue_size=6) == pytest.approx(3 / 6)
    pct = M.popularity_percentiles({1: 10, 2: 500, 3: 50})  # 1 < 3 < 2
    assert pct == {1: 0.0, 3: 50.0, 2: 100.0}
    assert M.mean_popularity_percentile(recs, 2, pct) == pytest.approx((0 + 100 + 100 + 50) / 4)


def test_topk_excludes_seen_and_sorts():
    scores = np.array([[0.1, 0.9, 0.5, 0.7], [0.4, 0.3, 0.2, 0.1]], dtype=np.float32)
    idx, sc = topk_excluding_seen(scores, [np.array([1]), np.array([], dtype=int)], 2)
    assert idx.tolist() == [[3, 2], [0, 1]]
    assert sc[0].tolist() == pytest.approx([0.7, 0.5])


def test_recommend_batched_maps_ids_and_drops_exhausted_slots():
    item_ids = np.array([100, 200, 300])
    factors = np.eye(3, dtype=np.float32)

    def score_fn(rows):
        return factors[rows] @ factors.T

    seen = [np.array([0, 1]), np.array([], dtype=int), np.array([0, 1, 2])]
    out = recommend_batched(score_fn, np.array([0, 1, 2]), seen, item_ids, k=2, batch_size=2)
    assert out[0] == [300]  # only one unseen item left
    assert out[1][0] == 200  # its own factor scores highest
    assert out[2] == []  # has seen everything


def test_id_index():
    idx = IdIndex([7, 3, 9])
    assert idx.position(3) == 1 and 9 in idx and 4 not in idx
    assert idx.positions([9, 4, 7]).tolist() == [2, 0]
