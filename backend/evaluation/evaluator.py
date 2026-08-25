"""Evaluation orchestration — the main engine (Requirements 2.3).

Ties together the retriever, generator, metrics, and answer scorer to turn a
list of test cases into a fully-populated :class:`EvaluationRun`:

    1. For each case: retrieve documents, generate an answer.
    2. Score retrieval (Recall/Precision/NDCG/MRR) and the answer (correctness).
    3. Track latency and API cost.
    4. Flag retrieval failures for failure analysis.
    5. Aggregate overall and by topic / difficulty.

Per-case errors are isolated: one failing case never aborts the run
(Requirements 4.2). The engine is deliberately synchronous and simple; batching
/ async can layer on top without changing the interface.
"""

from __future__ import annotations

import logging
import statistics
import time
from typing import Dict, List, Optional, Sequence

from ..models.schemas import (
    AnswerMetrics,
    AnswerScoringMode,
    CaseResult,
    CostMetrics,
    EvaluationConfig,
    EvaluationRun,
    GroupAggregate,
    RetrievalMetrics,
    RunStatus,
    RunSummary,
    TestCase,
)
from .generator import BaseGenerator, PrecomputedGenerator
from .metrics import compute_retrieval_metrics
from .retriever import BaseRetriever, PrecomputedRetriever
from .scoring import LLMAnswerScorer, token_f1

logger = logging.getLogger(__name__)

__all__ = ["Evaluator"]


class Evaluator:
    """Runs an evaluation over a set of test cases.

    Parameters
    ----------
    retriever, generator:
        Pluggable pipeline components. Default to the offline (precomputed)
        implementations so a run never requires external services unless asked.
    config:
        Tunable run parameters (k-values, thresholds, scoring mode, ...).
    llm_scorer:
        Optional Claude-based answer scorer; auto-created when the config
        requests LLM scoring and an API key is present.
    """

    def __init__(
        self,
        retriever: Optional[BaseRetriever] = None,
        generator: Optional[BaseGenerator] = None,
        config: Optional[EvaluationConfig] = None,
        llm_scorer: Optional[LLMAnswerScorer] = None,
    ) -> None:
        self.config = config or EvaluationConfig()
        self.retriever = retriever or PrecomputedRetriever()
        self.generator = generator or PrecomputedGenerator()
        self._llm_scorer = llm_scorer

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def evaluate(
        self,
        test_cases: Sequence[TestCase],
        dataset_name: Optional[str] = None,
    ) -> EvaluationRun:
        """Evaluate ``test_cases`` and return a populated run."""
        if not test_cases:
            raise ValueError("Cannot evaluate an empty test set")

        run = EvaluationRun(
            config=self.config,
            dataset_name=dataset_name,
            status=RunStatus.running,
        )
        logger.info(
            "Starting run %s: %d cases, k=%s, scoring=%s",
            run.run_id,
            len(test_cases),
            self.config.k_values,
            self.config.answer_scoring.value,
        )

        results: List[CaseResult] = []
        for case in test_cases:
            results.append(self._evaluate_case(case))

        run.cases = results
        run.summary = self._summarize(results)
        run.by_topic = self._aggregate_by(results, "topic")
        run.by_difficulty = self._aggregate_by(results, "difficulty")
        run.status = RunStatus.completed
        logger.info(
            "Run %s complete: %d cases, failure_rate=%.2f, mean_correctness=%.3f",
            run.run_id,
            run.summary.num_cases,
            run.summary.failure_rate,
            run.summary.mean_correctness,
        )
        return run

    # ------------------------------------------------------------------ #
    # Per-case evaluation
    # ------------------------------------------------------------------ #
    def _evaluate_case(self, case: TestCase) -> CaseResult:
        result = CaseResult(
            case_id=case.id,
            query=case.query,
            expected_answer=case.expected_answer,
            relevant_ids=case.relevant_ids,
            topic=case.topic,
            difficulty=case.difficulty,
        )
        start = time.perf_counter()
        try:
            retrieved = self.retriever.retrieve(
                case.query, self.config.top_k, case=case
            )
            result.retrieved_docs = retrieved

            gen = self.generator.generate(case.query, retrieved, case=case)
            result.generated_answer = gen.answer

            # Retrieval metrics
            retrieval_dict = compute_retrieval_metrics(
                [d.id for d in retrieved],
                case.relevance_by_id,
                self.config.k_values,
            )
            result.retrieval = RetrievalMetrics(**retrieval_dict)

            # Answer scoring
            answer_metrics, scorer_usage = self._score_answer(case, gen.answer)
            result.answer = answer_metrics

            # Cost / latency accounting (generation + scoring)
            latency_ms = (time.perf_counter() - start) * 1000.0
            result.cost = CostMetrics(
                latency_ms=latency_ms,
                input_tokens=gen.input_tokens + scorer_usage.get("input_tokens", 0),
                output_tokens=gen.output_tokens + scorer_usage.get("output_tokens", 0),
                api_calls=gen.api_calls + scorer_usage.get("api_calls", 0),
                usd_cost=gen.usd_cost,
            )
            if gen.error:
                result.error = f"generation: {gen.error}"

            # Failure analysis
            self._flag_failure(result)
        except Exception as exc:  # isolate per-case failures (Requirements 4.2)
            latency_ms = (time.perf_counter() - start) * 1000.0
            result.cost = CostMetrics(latency_ms=latency_ms)
            result.error = str(exc)
            result.is_failure = True
            result.failure_reason = f"exception: {exc}"
            logger.exception("Case %s failed", case.id)
        return result

    def _score_answer(self, case: TestCase, generated: str):
        mode = self.config.answer_scoring
        usage = {"input_tokens": 0, "output_tokens": 0, "api_calls": 0}

        if mode == AnswerScoringMode.llm:
            scorer = self._ensure_llm_scorer()
            if scorer and scorer.available():
                score, rationale, usage = scorer.score(
                    case.query, case.expected_answer, generated
                )
                return (
                    AnswerMetrics(
                        correctness=score,
                        scoring_mode=AnswerScoringMode.llm,
                        rationale=rationale,
                    ),
                    usage,
                )
            logger.warning(
                "LLM scoring requested but unavailable; falling back to ground_truth"
            )

        score = token_f1(generated, case.expected_answer)
        return (
            AnswerMetrics(
                correctness=score,
                scoring_mode=AnswerScoringMode.ground_truth,
                rationale=f"token_f1={score:.3f}",
            ),
            usage,
        )

    def _ensure_llm_scorer(self) -> Optional[LLMAnswerScorer]:
        if self._llm_scorer is None:
            try:
                self._llm_scorer = LLMAnswerScorer(
                    model=self.config.llm_model,
                    max_retries=self.config.max_retries,
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Could not construct LLM scorer: %s", exc)
                return None
        return self._llm_scorer

    def _flag_failure(self, result: CaseResult) -> None:
        if not result.relevant_ids:
            # No ground truth to judge retrieval against; not a retrieval failure.
            return
        best_recall = max(result.retrieval.recall_at_k.values(), default=0.0)
        if best_recall < self.config.failure_recall_threshold:
            result.is_failure = True
            result.failure_reason = (
                f"low recall (best={best_recall:.2f} < "
                f"{self.config.failure_recall_threshold:.2f})"
            )

    # ------------------------------------------------------------------ #
    # Aggregation
    # ------------------------------------------------------------------ #
    def _mean_retrieval(self, results: Sequence[CaseResult]) -> RetrievalMetrics:
        if not results:
            return RetrievalMetrics()
        agg = RetrievalMetrics(
            recall_at_k={}, precision_at_k={}, ndcg_at_k={}, mrr=0.0
        )
        for k in self.config.k_values:
            agg.recall_at_k[k] = statistics.fmean(
                r.retrieval.recall_at_k.get(k, 0.0) for r in results
            )
            agg.precision_at_k[k] = statistics.fmean(
                r.retrieval.precision_at_k.get(k, 0.0) for r in results
            )
            agg.ndcg_at_k[k] = statistics.fmean(
                r.retrieval.ndcg_at_k.get(k, 0.0) for r in results
            )
        agg.mrr = statistics.fmean(r.retrieval.mrr for r in results)
        return agg

    def _summarize(self, results: Sequence[CaseResult]) -> RunSummary:
        n = len(results)
        num_failures = sum(1 for r in results if r.is_failure)
        summary = RunSummary(
            num_cases=n,
            num_failures=num_failures,
            failure_rate=(num_failures / n) if n else 0.0,
            retrieval=self._mean_retrieval(results),
            mean_correctness=statistics.fmean(r.answer.correctness for r in results) if n else 0.0,
            mean_latency_ms=statistics.fmean(r.cost.latency_ms for r in results) if n else 0.0,
            total_cost=CostMetrics(
                latency_ms=sum(r.cost.latency_ms for r in results),
                input_tokens=sum(r.cost.input_tokens for r in results),
                output_tokens=sum(r.cost.output_tokens for r in results),
                api_calls=sum(r.cost.api_calls for r in results),
                usd_cost=sum(r.cost.usd_cost for r in results),
            ),
        )
        return summary

    def _aggregate_by(
        self, results: Sequence[CaseResult], key: str
    ) -> List[GroupAggregate]:
        groups: Dict[str, List[CaseResult]] = {}
        for r in results:
            value = getattr(r, key, None)
            if value is None:
                continue
            groups.setdefault(str(value), []).append(r)

        aggregates: List[GroupAggregate] = []
        for value, items in sorted(groups.items()):
            num_failures = sum(1 for r in items if r.is_failure)
            aggregates.append(
                GroupAggregate(
                    group_key=key,
                    group_value=value,
                    num_cases=len(items),
                    retrieval=self._mean_retrieval(items),
                    mean_correctness=statistics.fmean(r.answer.correctness for r in items),
                    mean_latency_ms=statistics.fmean(r.cost.latency_ms for r in items),
                    failure_rate=num_failures / len(items),
                )
            )
        return aggregates
