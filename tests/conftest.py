"""Shared pytest fixtures and path setup."""

from __future__ import annotations

import os
import sys

import pytest

# Make the project root importable as `backend.*` without installation.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SAMPLE_DATASET = os.path.join(os.path.dirname(__file__), "sample_dataset.json")


@pytest.fixture
def sample_dataset_path() -> str:
    return SAMPLE_DATASET


@pytest.fixture
def evaluated_run():
    """A completed EvaluationRun over the sample dataset, for reporting/export tests."""
    from backend.evaluation.dataset import load_dataset
    from backend.evaluation.pipeline import build_evaluator
    from backend.models.schemas import EvaluationConfig

    cases = load_dataset(SAMPLE_DATASET)
    config = EvaluationConfig(k_values=[1, 3, 5])
    evaluator = build_evaluator(cases, config)
    return evaluator.evaluate(cases, dataset_name="rag_safety_sample")
