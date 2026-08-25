"""Integration tests for the evaluator, dataset loading, and pipeline assembly."""

from __future__ import annotations

import pytest

from backend.evaluation.dataset import load_dataset, parse_csv, parse_jsonl
from backend.evaluation.evaluator import Evaluator
from backend.evaluation.pipeline import build_evaluator, has_precomputed_retrieval
from backend.models.schemas import (
    AnswerScoringMode,
    EvaluationConfig,
    RelevantDoc,
    RunStatus,
    TestCase,
)


@pytest.fixture
def cases(sample_dataset_path):
    return load_dataset(sample_dataset_path)


def test_load_sample_dataset(cases):
    assert len(cases) == 4
    assert cases[0].query.startswith("What are the risks")
    assert cases[0].topic == "RAG_Safety"
    assert cases[0].difficulty == "medium"


def test_precomputed_detection(cases):
    assert has_precomputed_retrieval(cases) is True


def test_end_to_end_precomputed(cases):
    evaluator = build_evaluator(cases, EvaluationConfig(k_values=[1, 3]))
    run = evaluator.evaluate(cases, dataset_name="sample")
    assert run.status == RunStatus.completed
    assert run.summary.num_cases == 4
    # case_003 has no relevant docs retrieved -> should be flagged a failure.
    failures = {c.case_id for c in run.cases if c.is_failure}
    assert "case_003" in failures
    # case_001 retrieves the top relevant doc first -> MRR 1.0 for that case.
    c1 = next(c for c in run.cases if c.case_id == "case_001")
    assert c1.retrieval.mrr == pytest.approx(1.0)
    assert c1.answer.correctness > 0.8  # near-identical generated answer


def test_aggregation_groups(cases):
    run = build_evaluator(cases, EvaluationConfig(k_values=[1, 3])).evaluate(cases)
    topics = {g.group_value for g in run.by_topic}
    assert {"RAG_Safety", "Retrieval_Tuning", "Embeddings"} <= topics
    difficulties = {g.group_value for g in run.by_difficulty}
    assert {"easy", "medium", "hard"} <= difficulties
    # Group case counts sum to total.
    assert sum(g.num_cases for g in run.by_topic) == 4


def test_tfidf_retriever_path():
    # Cases with no precomputed retrieved_docs -> TfidfRetriever is used.
    cases = [
        TestCase(
            query="python web framework",
            expected_answer="FastAPI is a modern Python web framework.",
            relevant_docs=[
                RelevantDoc(id="d1", text="FastAPI is a modern high-performance Python web framework.", relevance_score=1.0),
                RelevantDoc(id="d2", text="A recipe for chocolate cake with flour and sugar.", relevance_score=0.0),
            ],
            metadata={"topic": "frameworks"},
        )
    ]
    assert has_precomputed_retrieval(cases) is False
    run = build_evaluator(cases, EvaluationConfig(k_values=[1, 2])).evaluate(cases)
    c = run.cases[0]
    # The relevant doc d1 should be ranked first by TF-IDF similarity.
    assert c.retrieved_docs[0].id == "d1"
    assert c.retrieval.recall_at_k[1] == pytest.approx(1.0)


def test_empty_test_set_raises():
    with pytest.raises(ValueError):
        Evaluator().evaluate([])


def test_no_retrieval_source_raises_clear_error():
    # No precomputed retrieved_docs and no doc text -> pipeline must fail fast
    # with an actionable message (Requirements 4.2: clear pipeline errors).
    cases = [
        TestCase(
            query="what is rag?",
            expected_answer="retrieval augmented generation",
            relevant_docs=[RelevantDoc(id="d1"), RelevantDoc(id="d2")],  # no text
            metadata={"topic": "basics"},
        )
    ]
    with pytest.raises(ValueError, match="No retrieval source available"):
        build_evaluator(cases, EvaluationConfig(k_values=[1]))


def test_per_case_error_isolation(monkeypatch, cases):
    from backend.evaluation import evaluator as ev_mod

    calls = {"n": 0}
    original = ev_mod.compute_retrieval_metrics

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return original(*args, **kwargs)

    monkeypatch.setattr(ev_mod, "compute_retrieval_metrics", flaky)
    run = Evaluator(config=EvaluationConfig(k_values=[1])).evaluate(cases)
    # First case errored but the run still completed with all 4 cases.
    assert run.summary.num_cases == 4
    assert any(c.error for c in run.cases)


def test_ground_truth_scoring_mode(cases):
    cfg = EvaluationConfig(k_values=[1], answer_scoring=AnswerScoringMode.ground_truth)
    run = build_evaluator(cases, cfg).evaluate(cases)
    for c in run.cases:
        assert c.answer.scoring_mode == AnswerScoringMode.ground_truth


# --------------------------------------------------------------------------- #
# Dataset format parsers
# --------------------------------------------------------------------------- #
def test_parse_csv():
    text = (
        "query,expected_answer,relevant_docs,topic,difficulty\n"
        'What is RAG?,Retrieval augmented generation,doc_1|doc_2,basics,easy\n'
    )
    cases = parse_csv(text)
    assert len(cases) == 1
    assert cases[0].relevant_ids == ["doc_1", "doc_2"]
    assert cases[0].topic == "basics"


def test_parse_jsonl():
    text = (
        '{"query": "q1", "expected_answer": "a1", "relevant_docs": [{"id": "d1"}]}\n'
        '{"query": "q2", "expected_answer": "a2"}\n'
    )
    cases = parse_jsonl(text)
    assert [c.query for c in cases] == ["q1", "q2"]
    assert cases[0].relevant_ids == ["d1"]


def test_parse_csv_requires_query_column():
    with pytest.raises(ValueError):
        parse_csv("foo,bar\n1,2\n")
