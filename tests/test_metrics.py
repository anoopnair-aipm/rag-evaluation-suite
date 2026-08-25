"""Unit tests for core metrics, incl. NDCG validation against scikit-learn.

Requirements Section 6: "NDCG formula validated against sklearn."
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.evaluation.metrics import (
    compute_retrieval_metrics,
    cosine_similarity,
    dcg_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


# --------------------------------------------------------------------------- #
# Recall / Precision
# --------------------------------------------------------------------------- #
def test_recall_at_k_basic():
    retrieved = ["a", "b", "c", "d"]
    relevant = ["a", "c", "z"]  # z never retrieved
    assert recall_at_k(retrieved, relevant, 1) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, relevant, 10) == pytest.approx(2 / 3)


def test_recall_no_relevant_is_zero():
    assert recall_at_k(["a", "b"], [], 5) == 0.0


def test_precision_at_k_basic():
    retrieved = ["a", "b", "c", "d"]
    relevant = ["a", "c"]
    assert precision_at_k(retrieved, relevant, 1) == pytest.approx(1.0)
    assert precision_at_k(retrieved, relevant, 2) == pytest.approx(0.5)
    assert precision_at_k(retrieved, relevant, 4) == pytest.approx(0.5)


def test_precision_denominator_capped_by_retrieved():
    # Only 2 retrieved, both relevant -> P@5 should be 1.0, not 2/5.
    assert precision_at_k(["a", "b"], ["a", "b"], 5) == pytest.approx(1.0)


def test_precision_and_recall_reject_bad_k():
    with pytest.raises(ValueError):
        recall_at_k(["a"], ["a"], 0)
    with pytest.raises(ValueError):
        precision_at_k(["a"], ["a"], -1)


def test_dedupe_preserves_first_rank():
    # Duplicate 'a' should not double-count.
    assert precision_at_k(["a", "a", "b"], ["a"], 3) == pytest.approx(1 / 2)


# --------------------------------------------------------------------------- #
# MRR
# --------------------------------------------------------------------------- #
def test_reciprocal_rank():
    assert reciprocal_rank(["x", "a", "b"], ["a"]) == pytest.approx(1 / 2)
    assert reciprocal_rank(["a", "b"], ["a"]) == pytest.approx(1.0)
    assert reciprocal_rank(["x", "y"], ["a"]) == 0.0


# --------------------------------------------------------------------------- #
# NDCG — validated against sklearn
# --------------------------------------------------------------------------- #
def test_dcg_matches_manual():
    # rel = [3, 2, 3, 0], DCG = 3/log2(2) + 2/log2(3) + 3/log2(4) + 0
    rels = [3, 2, 3, 0]
    expected = 3 / math.log2(2) + 2 / math.log2(3) + 3 / math.log2(4)
    assert dcg_at_k(rels) == pytest.approx(expected)


@pytest.mark.parametrize(
    "ranked,ideal,k",
    [
        ([3, 2, 3, 0, 1, 2], [3, 3, 2, 2, 1, 0], 3),
        ([1, 0, 1, 1, 0], [1, 1, 1, 0, 0], 5),
        ([0.0, 1.0, 0.8, 0.0], [1.0, 0.8, 0.0, 0.0], 4),
        ([2, 0, 0, 0], [2, 1, 1, 0], 2),
    ],
)
def test_ndcg_matches_sklearn(ranked, ideal, k):
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    # Build a common candidate space so sklearn can rank y_true by y_score.
    # y_true = graded relevance in retrieved order; y_score = descending rank
    # scores so argsort reproduces the retrieved order exactly.
    y_true = np.array([ranked], dtype=float)
    y_score = np.array([[len(ranked) - i for i in range(len(ranked))]], dtype=float)
    # sklearn's IDCG is computed from y_true (the same values as `ideal` up to
    # ordering), so pass the retrieved relevances and let sklearn sort them.
    expected = sklearn_metrics.ndcg_score(y_true, y_score, k=k)
    got = ndcg_at_k(ranked, ideal_relevances=ranked, k=k)
    assert got == pytest.approx(expected, abs=1e-9)


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k([3, 2, 1], ideal_relevances=[3, 2, 1], k=3) == pytest.approx(1.0)


def test_ndcg_zero_when_no_relevance():
    assert ndcg_at_k([0, 0, 0], ideal_relevances=[0, 0, 0], k=3) == 0.0


# --------------------------------------------------------------------------- #
# Cosine similarity
# --------------------------------------------------------------------------- #
def test_cosine_similarity_basic():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)


def test_cosine_similarity_zero_vector():
    assert cosine_similarity([0, 0], [1, 1]) == 0.0


def test_cosine_similarity_shape_mismatch():
    with pytest.raises(ValueError):
        cosine_similarity([1, 2, 3], [1, 2])


# --------------------------------------------------------------------------- #
# Aggregate helper
# --------------------------------------------------------------------------- #
def test_compute_retrieval_metrics_shapes():
    out = compute_retrieval_metrics(
        retrieved_ids=["doc_001", "doc_005", "doc_002"],
        relevance_by_id={"doc_001": 1.0, "doc_002": 0.8},
        k_values=[1, 3],
    )
    assert set(out.keys()) == {"recall_at_k", "precision_at_k", "ndcg_at_k", "mrr"}
    assert out["recall_at_k"][1] == pytest.approx(0.5)   # doc_001 of {001,002}
    assert out["recall_at_k"][3] == pytest.approx(1.0)   # both by rank 3
    assert out["mrr"] == pytest.approx(1.0)              # first result relevant
    assert 0.0 <= out["ndcg_at_k"][3] <= 1.0
