"""Pydantic schemas for the RAG Evaluation Suite.

These models are the shared contract between every backend module (metrics,
retriever, generator, evaluator, API) and the frontend. They are intentionally
free of business logic so that other modules can import them without pulling in
heavy dependencies.

Requirements reference: Section 2.2 (Input & Test Data Format), Section 2.1
(metrics), Section 3.3 (API endpoints).
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _utcnow() -> datetime:
    """Timezone-aware UTC timestamp (avoids deprecated ``datetime.utcnow``)."""
    return datetime.now(timezone.utc)


def _new_run_id() -> str:
    return f"run_{uuid4().hex[:12]}"


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #
class Difficulty(str, Enum):
    easy = "easy"
    medium = "medium"
    hard = "hard"


class ExportFormat(str, Enum):
    json = "json"
    csv = "csv"
    html = "html"


class RunStatus(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


class AnswerScoringMode(str, Enum):
    """How answer correctness is judged."""

    ground_truth = "ground_truth"  # deterministic text/similarity comparison
    llm = "llm"                    # Claude API relevance judgment


# --------------------------------------------------------------------------- #
# Test data models (inputs)
# --------------------------------------------------------------------------- #
class RelevantDoc(BaseModel):
    """A ground-truth relevant document for a query."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1, description="Stable document identifier.")
    text: str = Field(default="", description="Document body (optional for pure-id eval).")
    relevance_score: float = Field(
        default=1.0,
        ge=0.0,
        description="Graded relevance (>=0). 1.0 = fully relevant; used by NDCG.",
    )


class TestCase(BaseModel):
    """A single evaluation test case (Requirements 2.2)."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(default_factory=lambda: f"case_{uuid4().hex[:8]}")
    query: str = Field(..., min_length=1)
    expected_answer: str = Field(default="")
    relevant_docs: List[RelevantDoc] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def relevant_ids(self) -> List[str]:
        return [d.id for d in self.relevant_docs]

    @property
    def relevance_by_id(self) -> Dict[str, float]:
        return {d.id: d.relevance_score for d in self.relevant_docs}

    @property
    def topic(self) -> Optional[str]:
        val = self.metadata.get("topic")
        return str(val) if val is not None else None

    @property
    def difficulty(self) -> Optional[str]:
        val = self.metadata.get("difficulty")
        return str(val) if val is not None else None


class RetrievedDoc(BaseModel):
    """A document returned by a retriever, in ranked order."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(..., min_length=1)
    text: str = Field(default="")
    score: Optional[float] = Field(
        default=None, description="Retriever similarity score (higher = better)."
    )
    rank: Optional[int] = Field(
        default=None, ge=1, description="1-based rank position, if provided."
    )


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
class EvaluationConfig(BaseModel):
    """Tunable parameters for an evaluation run (Requirements 2.3, 4.3)."""

    model_config = ConfigDict(extra="forbid")

    k_values: List[int] = Field(
        default=[1, 3, 5, 10],
        description="K cutoffs for Recall@K / Precision@K / NDCG@K.",
    )
    top_k: int = Field(
        default=10, ge=1, description="Number of documents the retriever returns."
    )
    similarity_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum retriever score to keep a document.",
    )
    answer_scoring: AnswerScoringMode = Field(default=AnswerScoringMode.ground_truth)
    llm_model: str = Field(default="claude-sonnet-4-6")
    max_retries: int = Field(default=3, ge=0, description="API retry attempts.")
    # A retrieval run is flagged as a "failure" (for failure analysis) when the
    # best achieved recall across k_values is below this threshold.
    failure_recall_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("k_values")
    @classmethod
    def _validate_k_values(cls, v: List[int]) -> List[int]:
        if not v:
            raise ValueError("k_values must contain at least one positive integer")
        if any(k < 1 for k in v):
            raise ValueError("k_values must all be >= 1")
        return sorted(set(v))

    @model_validator(mode="after")
    def _check_top_k(self) -> "EvaluationConfig":
        if self.top_k < max(self.k_values):
            # Not fatal, but Recall@K for K > top_k can never reach 1.0.
            # Bump top_k so the largest cutoff is answerable.
            self.top_k = max(self.k_values)
        return self


# --------------------------------------------------------------------------- #
# Metric results (outputs)
# --------------------------------------------------------------------------- #
class RetrievalMetrics(BaseModel):
    """Per-case or aggregate retrieval metrics (Requirements 2.1)."""

    model_config = ConfigDict(extra="forbid")

    recall_at_k: Dict[int, float] = Field(default_factory=dict)
    precision_at_k: Dict[int, float] = Field(default_factory=dict)
    ndcg_at_k: Dict[int, float] = Field(default_factory=dict)
    mrr: float = 0.0


class AnswerMetrics(BaseModel):
    """Answer-quality metrics for a case (Requirements 2.1 End-to-End)."""

    model_config = ConfigDict(extra="forbid")

    correctness: float = Field(default=0.0, ge=0.0, le=1.0)
    scoring_mode: AnswerScoringMode = AnswerScoringMode.ground_truth
    rationale: Optional[str] = None


class CostMetrics(BaseModel):
    """Latency + token/cost tracking (Requirements 2.1)."""

    model_config = ConfigDict(extra="forbid")

    latency_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    api_calls: int = Field(default=0, ge=0)
    usd_cost: float = Field(default=0.0, ge=0.0)


class CaseResult(BaseModel):
    """Full evaluation result for one test case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    query: str
    expected_answer: str = ""
    generated_answer: str = ""
    retrieved_docs: List[RetrievedDoc] = Field(default_factory=list)
    relevant_ids: List[str] = Field(default_factory=list)
    retrieval: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    answer: AnswerMetrics = Field(default_factory=AnswerMetrics)
    cost: CostMetrics = Field(default_factory=CostMetrics)
    topic: Optional[str] = None
    difficulty: Optional[str] = None
    is_failure: bool = False
    failure_reason: Optional[str] = None
    error: Optional[str] = None


class GroupAggregate(BaseModel):
    """Aggregated metrics for a group (by topic, difficulty, or 'overall')."""

    model_config = ConfigDict(extra="forbid")

    group_key: str
    group_value: str
    num_cases: int = 0
    retrieval: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    mean_correctness: float = 0.0
    mean_latency_ms: float = 0.0
    failure_rate: float = 0.0


class RunSummary(BaseModel):
    """Top-level summary for a run (drives dashboard summary cards)."""

    model_config = ConfigDict(extra="forbid")

    num_cases: int = 0
    num_failures: int = 0
    failure_rate: float = 0.0
    retrieval: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    mean_correctness: float = 0.0
    mean_latency_ms: float = 0.0
    total_cost: CostMetrics = Field(default_factory=CostMetrics)


class EvaluationRun(BaseModel):
    """A persisted evaluation run (the unit stored in history)."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(default_factory=_new_run_id)
    created_at: datetime = Field(default_factory=_utcnow)
    status: RunStatus = RunStatus.completed
    config: EvaluationConfig = Field(default_factory=EvaluationConfig)
    dataset_name: Optional[str] = None
    summary: RunSummary = Field(default_factory=RunSummary)
    by_topic: List[GroupAggregate] = Field(default_factory=list)
    by_difficulty: List[GroupAggregate] = Field(default_factory=list)
    cases: List[CaseResult] = Field(default_factory=list)
    error: Optional[str] = None


# --------------------------------------------------------------------------- #
# API request / response models (Requirements 3.3)
# --------------------------------------------------------------------------- #
class EvaluateRequest(BaseModel):
    """POST /api/evaluate — inline dataset submission."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: Optional[str] = None
    test_cases: List[TestCase] = Field(..., min_length=1)
    config: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @field_validator("test_cases")
    @classmethod
    def _non_empty(cls, v: List[TestCase]) -> List[TestCase]:
        if not v:
            raise ValueError("test_cases must not be empty")
        return v


class HistoryItem(BaseModel):
    """Lightweight run descriptor for GET /api/history."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    created_at: datetime
    status: RunStatus
    dataset_name: Optional[str] = None
    num_cases: int = 0
    failure_rate: float = 0.0
    mean_correctness: float = 0.0

    @classmethod
    def from_run(cls, run: "EvaluationRun") -> "HistoryItem":
        return cls(
            run_id=run.run_id,
            created_at=run.created_at,
            status=run.status,
            dataset_name=run.dataset_name,
            num_cases=run.summary.num_cases,
            failure_rate=run.summary.failure_rate,
            mean_correctness=run.summary.mean_correctness,
        )


class MetricDefinition(BaseModel):
    """GET /api/metrics/definitions entry."""

    model_config = ConfigDict(extra="forbid")

    name: str
    category: str
    description: str
    formula: str
    range: str
    higher_is_better: bool = True


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detail: str
