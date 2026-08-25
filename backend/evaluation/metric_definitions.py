"""Static metric definitions for GET /api/metrics/definitions (Requirements 3.3).

Also usable by the frontend to render tooltips/help and by docs generation.
"""

from __future__ import annotations

from typing import List

from ..models.schemas import MetricDefinition

__all__ = ["METRIC_DEFINITIONS", "get_metric_definitions"]

METRIC_DEFINITIONS: List[MetricDefinition] = [
    MetricDefinition(
        name="Recall@K",
        category="retrieval",
        description="Proportion of relevant documents retrieved within the top-K results.",
        formula="|relevant ∩ retrieved@K| / |relevant|",
        range="[0, 1]",
        higher_is_better=True,
    ),
    MetricDefinition(
        name="Precision@K",
        category="retrieval",
        description="Proportion of the top-K retrieved documents that are relevant.",
        formula="|relevant ∩ retrieved@K| / min(K, |retrieved|)",
        range="[0, 1]",
        higher_is_better=True,
    ),
    MetricDefinition(
        name="MRR",
        category="ranking",
        description="Mean Reciprocal Rank — average of 1/rank of the first relevant doc.",
        formula="mean(1 / rank_of_first_relevant)",
        range="[0, 1]",
        higher_is_better=True,
    ),
    MetricDefinition(
        name="NDCG@K",
        category="ranking",
        description=(
            "Normalized Discounted Cumulative Gain with linear gains "
            "(matches sklearn.metrics.ndcg_score)."
        ),
        formula="DCG@K / IDCG@K, DCG@K = Σ rel_i / log2(i+1)",
        range="[0, 1]",
        higher_is_better=True,
    ),
    MetricDefinition(
        name="Cosine Similarity",
        category="relevance",
        description="Vector-space cosine similarity between two dense embeddings.",
        formula="(a · b) / (||a|| · ||b||)",
        range="[-1, 1]",
        higher_is_better=True,
    ),
    MetricDefinition(
        name="Answer Correctness",
        category="end_to_end",
        description=(
            "Agreement between the generated answer and the reference answer, via "
            "token-set F1 (ground-truth mode) or an LLM judgment (llm mode)."
        ),
        formula="token_f1(generated, expected) | llm_judgment",
        range="[0, 1]",
        higher_is_better=True,
    ),
    MetricDefinition(
        name="Latency",
        category="operational",
        description="Wall-clock time to retrieve documents and generate an answer.",
        formula="t_response - t_query",
        range="[0, ∞) ms",
        higher_is_better=False,
    ),
    MetricDefinition(
        name="Cost",
        category="operational",
        description="Estimated API token usage and USD cost during evaluation.",
        formula="Σ tokens × price_per_token",
        range="[0, ∞) USD",
        higher_is_better=False,
    ),
]


def get_metric_definitions() -> List[MetricDefinition]:
    return list(METRIC_DEFINITIONS)
