"""Core evaluation metrics for the RAG Evaluation Suite.

Implements the retrieval and ranking metrics from Requirements Section 2.1:

    * Recall@K
    * Precision@K
    * MRR (Mean Reciprocal Rank)
    * NDCG@K   -- linear-gain formulation, validated against
                  ``sklearn.metrics.ndcg_score`` (Success Criteria, Section 6)
    * Cosine similarity (vector-based relevance)

Design notes
------------
All functions are pure and dependency-light so they can be reused by the
evaluator, the CLI, tests, or third-party extensions (Requirements 4.3). They
operate on plain Python types (lists / dicts) rather than Pydantic models to
stay decoupled from the schema layer; thin adapters at the bottom bridge to
``schemas`` for convenience.

NDCG convention
---------------
We use the *linear-gain* discounted cumulative gain, matching scikit-learn's
default (``gains="linear"``):

    DCG@k = sum_{i=1..k} rel_i / log2(i + 1)

with ``i`` the 1-based rank. IDCG@k is the DCG of the ideal ordering of *all*
ground-truth relevances (including relevant documents that were never
retrieved). NDCG@k = DCG@k / IDCG@k, or 0.0 when IDCG@k == 0.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "recall_at_k",
    "precision_at_k",
    "reciprocal_rank",
    "dcg_at_k",
    "ndcg_at_k",
    "cosine_similarity",
    "compute_retrieval_metrics",
]


def _dedupe_preserve_order(ids: Iterable[str]) -> List[str]:
    """Drop duplicate document ids while preserving first-seen rank order."""
    seen: set[str] = set()
    out: List[str] = []
    for doc_id in ids:
        if doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
    return out


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Proportion of relevant documents present in the top-K retrieved.

    Returns 0.0 when there are no relevant documents (nothing to recall).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(relevant)


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Proportion of the top-K retrieved documents that are relevant.

    The denominator is ``min(k, len(retrieved))`` so precision is not unfairly
    penalised when fewer than K documents were returned.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    relevant = set(relevant_ids)
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(top_k)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
) -> float:
    """Reciprocal of the rank of the first relevant document (0.0 if none).

    Averaging this across cases yields MRR (Mean Reciprocal Rank).
    """
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    for rank, doc_id in enumerate(_dedupe_preserve_order(retrieved_ids), start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def dcg_at_k(relevances: Sequence[float], k: Optional[int] = None) -> float:
    """Discounted Cumulative Gain with linear gains (matches sklearn default).

    ``relevances`` is the graded relevance of each item in *ranked* order.
    """
    rels = list(relevances) if k is None else list(relevances)[:k]
    total = 0.0
    for i, rel in enumerate(rels, start=1):  # 1-based rank
        if rel:
            total += rel / math.log2(i + 1)
    return total


def ndcg_at_k(
    ranked_relevances: Sequence[float],
    ideal_relevances: Optional[Sequence[float]] = None,
    k: Optional[int] = None,
) -> float:
    """Normalized DCG@k.

    Parameters
    ----------
    ranked_relevances:
        Graded relevance of each retrieved document, in retrieved order.
    ideal_relevances:
        The full set of ground-truth relevance grades (used to build the ideal
        ranking / IDCG). Defaults to ``ranked_relevances`` when omitted, which
        assumes every relevant document was retrieved.
    k:
        Rank cutoff. ``None`` uses the full list.
    """
    ideal = list(ideal_relevances) if ideal_relevances is not None else list(ranked_relevances)
    dcg = dcg_at_k(ranked_relevances, k)
    idcg = dcg_at_k(sorted(ideal, reverse=True), k)
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two dense vectors, clamped to [-1, 1].

    Returns 0.0 when either vector is all-zeros (undefined direction).
    """
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.shape != vb.shape:
        raise ValueError(f"vector shape mismatch: {va.shape} vs {vb.shape}")
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    sim = float(np.dot(va, vb) / (na * nb))
    return max(-1.0, min(1.0, sim))


def compute_retrieval_metrics(
    retrieved_ids: Sequence[str],
    relevance_by_id: Dict[str, float],
    k_values: Sequence[int],
) -> Dict[str, object]:
    """Compute all retrieval metrics for a single query.

    Parameters
    ----------
    retrieved_ids:
        Document ids in ranked (best-first) order.
    relevance_by_id:
        Mapping of ground-truth relevant document id -> graded relevance (>0).
        Documents absent from this mapping are treated as non-relevant (gain 0).
    k_values:
        Rank cutoffs, e.g. ``[1, 3, 5, 10]``.

    Returns a plain dict shaped like ``schemas.RetrievalMetrics`` fields.
    """
    ranked = _dedupe_preserve_order(retrieved_ids)
    # A document explicitly graded 0 is judged non-relevant: it must not count
    # toward Recall/Precision hits or the relevant denominator. NDCG still uses
    # the full graded map below (zero-gain docs contribute nothing there).
    relevant_ids = [doc_id for doc_id, rel in relevance_by_id.items() if rel > 0]
    ranked_relevances = [relevance_by_id.get(doc_id, 0.0) for doc_id in ranked]
    ideal_relevances = list(relevance_by_id.values())

    recall: Dict[int, float] = {}
    precision: Dict[int, float] = {}
    ndcg: Dict[int, float] = {}
    for k in k_values:
        recall[k] = recall_at_k(ranked, relevant_ids, k)
        precision[k] = precision_at_k(ranked, relevant_ids, k)
        ndcg[k] = ndcg_at_k(ranked_relevances, ideal_relevances, k)

    return {
        "recall_at_k": recall,
        "precision_at_k": precision,
        "ndcg_at_k": ndcg,
        "mrr": reciprocal_rank(ranked, relevant_ids),
    }
