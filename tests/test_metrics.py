import math

import pytest

from intropath.eval.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

RELEVANT = {"anna": 2, "dmitry": 1, "farid": 0}


def test_recall_and_rr():
    assert recall_at_k(["farid", "anna"], RELEVANT, k=2) == 0.5
    assert reciprocal_rank(["farid", "dmitry", "anna"], RELEVANT) == pytest.approx(0.5)
    assert reciprocal_rank(["farid"], RELEVANT) == 0.0


def test_ndcg_is_one_for_ideal_order():
    assert ndcg_at_k(["anna", "dmitry", "farid"], RELEVANT, k=3) == pytest.approx(1.0)
    assert ndcg_at_k(["dmitry", "anna"], RELEVANT, k=2) < 1.0


def test_short_lists_and_empty_labels():
    assert precision_at_k(["anna"], RELEVANT, 3) == pytest.approx(1 / 3)
    assert recall_at_k(["anna"], {}, 5) == 0
    assert ndcg_at_k([], {}, 5) == 0
    assert ndcg_at_k(["farid", "dmitry", "anna"], RELEVANT, 2) == pytest.approx(
        (1 / math.log2(3)) / (3 + 1 / math.log2(3))
    )
