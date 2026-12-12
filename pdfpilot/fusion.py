"""Reciprocal Rank Fusion."""
from __future__ import annotations


def rrf(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None):
    """Fuse several ranked lists of ids. score(d) = sum_i w_i / (k + rank_i(d)).

    Returns [(id, score)] sorted best-first. Only ranks matter, so BM25 and cosine
    scores (which live on different scales) can be combined without normalisation.
    """
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
