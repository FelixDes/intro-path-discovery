"""Ranking metrics for path evaluation.

`ranked` is the system output (e.g. first-hop contact ids in rank order), `relevant` maps
an item to its graded relevance from the validation set (0 = useless, 2 = best).
Each ranked item must be unique.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence


def recall_at_k[T: Hashable](ranked: Sequence[T], relevant: Mapping[T, int], k: int) -> float:
    wanted = {item for item, grade in relevant.items() if grade > 0}
    if k <= 0 or not wanted:
        return 0.0
    return len(wanted.intersection(ranked[:k])) / len(wanted)


def reciprocal_rank[T: Hashable](ranked: Sequence[T], relevant: Mapping[T, int]) -> float:
    for rank, item in enumerate(ranked, 1):
        if relevant.get(item, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k[T: Hashable](ranked: Sequence[T], relevant: Mapping[T, int], k: int) -> float:
    def dcg(grades: Sequence[int]) -> float:
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))

    if k <= 0:
        return 0.0
    ideal = dcg(sorted(relevant.values(), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return dcg([relevant.get(item, 0) for item in ranked[:k]]) / ideal


def precision_at_k[T: Hashable](ranked: Sequence[T], relevant: Mapping[T, int], k: int) -> float:
    """Fixed denominator k: an unfilled slot counts as a miss."""
    if k <= 0:
        return 0.0
    return sum(relevant.get(item, 0) > 0 for item in set(ranked[:k])) / k
