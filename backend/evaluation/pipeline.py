"""Pipeline assembly helpers shared by the API and the CLI.

Chooses sensible retriever/generator implementations from the data and config so
callers don't have to wire the components by hand, while still allowing full
customisation by constructing :class:`Evaluator` directly.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from ..models.schemas import AnswerScoringMode, EvaluationConfig, TestCase
from .evaluator import Evaluator
from .generator import BaseGenerator, ClaudeGenerator, PrecomputedGenerator
from .retriever import BaseRetriever, PrecomputedRetriever, TfidfRetriever

logger = logging.getLogger(__name__)

__all__ = ["build_evaluator", "has_precomputed_retrieval"]


def has_precomputed_retrieval(cases: Sequence[TestCase]) -> bool:
    """True if any case carries precomputed retrieval candidates."""
    for case in cases:
        extra = case.model_extra or {}
        if extra.get("retrieved_docs"):
            return True
        if isinstance(case.metadata, dict) and case.metadata.get("retrieved_docs"):
            return True
    return False


def _has_precomputed_answers(cases: Sequence[TestCase]) -> bool:
    for case in cases:
        extra = case.model_extra or {}
        if extra.get("generated_answer"):
            return True
        if isinstance(case.metadata, dict) and case.metadata.get("generated_answer"):
            return True
    return False


def build_evaluator(
    cases: Sequence[TestCase],
    config: EvaluationConfig,
    api_key: Optional[str] = None,
    force_live_generation: bool = False,
) -> Evaluator:
    """Assemble an :class:`Evaluator` appropriate for the given data/config.

    Retriever:
        * precomputed candidates present -> :class:`PrecomputedRetriever`
        * otherwise                       -> :class:`TfidfRetriever` (self-contained)
    Generator:
        * precomputed answers present and not forcing live -> :class:`PrecomputedGenerator`
        * live requested + API key available               -> :class:`ClaudeGenerator`
        * otherwise                                         -> :class:`PrecomputedGenerator`
    """
    if has_precomputed_retrieval(cases):
        retriever: BaseRetriever = PrecomputedRetriever()
        logger.info("Using PrecomputedRetriever (offline candidates found)")
    else:
        tfidf = TfidfRetriever()
        tfidf.index_from_cases(cases)
        if not tfidf.has_indexable_text():
            raise ValueError(
                "No retrieval source available: the dataset has neither "
                "precomputed 'retrieved_docs' nor document text in 'relevant_docs'. "
                "Provide 'retrieved_docs' per case (offline evaluation), or include "
                "'text' on relevant_docs so the built-in TF-IDF retriever can run. "
                "Note: the minimal CSV format carries no document text."
            )
        retriever = tfidf
        logger.info("Using TfidfRetriever (self-contained index)")

    want_live = force_live_generation
    generator: BaseGenerator
    if want_live and api_key:
        generator = ClaudeGenerator(model=config.llm_model, api_key=api_key,
                                    max_retries=config.max_retries)
        logger.info("Using ClaudeGenerator for live answer generation")
    else:
        if want_live and not api_key:
            logger.warning("Live generation requested but no API key; using precomputed answers")
        generator = PrecomputedGenerator()

    return Evaluator(retriever=retriever, generator=generator, config=config)
