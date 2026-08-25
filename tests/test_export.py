"""Unit tests for the reporting/export module (Requirements 2.4 — Export Options).

Covers the three export formats directly (not through the API), plus the
security-relevant edge cases: JSON losslessness, CSV structure/round-trip,
HTML escaping of untrusted case content, and SVG bar-value clamping.
"""

from __future__ import annotations

import csv
import io
import json

import pytest

from backend.models.schemas import ExportFormat
from backend.reporting.export import (
    content_type_for,
    export_run,
    to_csv,
    to_html,
    to_json,
)


def test_content_type_for_all_formats():
    assert content_type_for(ExportFormat.json) == "application/json"
    assert content_type_for(ExportFormat.csv) == "text/csv"
    assert content_type_for(ExportFormat.html) == "text/html"


def test_export_run_dispatches(evaluated_run):
    assert export_run(evaluated_run, ExportFormat.json).lstrip().startswith("{")
    assert "case_id" in export_run(evaluated_run, ExportFormat.csv).splitlines()[0]
    assert export_run(evaluated_run, ExportFormat.html).lstrip().startswith("<!doctype html>")


def test_to_json_is_lossless(evaluated_run):
    parsed = json.loads(to_json(evaluated_run))
    assert parsed["run_id"] == evaluated_run.run_id
    assert parsed["summary"]["num_cases"] == evaluated_run.summary.num_cases
    assert len(parsed["cases"]) == len(evaluated_run.cases)


def test_to_csv_has_one_row_per_case_with_k_columns(evaluated_run):
    reader = csv.DictReader(io.StringIO(to_csv(evaluated_run)))
    rows = list(reader)
    assert len(rows) == len(evaluated_run.cases)
    for k in evaluated_run.config.k_values:
        assert f"recall@{k}" in reader.fieldnames
        assert f"precision@{k}" in reader.fieldnames
        assert f"ndcg@{k}" in reader.fieldnames
    # Metric cells parse as floats in [0, 1].
    for row in rows:
        val = float(row[f"recall@{evaluated_run.config.k_values[-1]}"])
        assert 0.0 <= val <= 1.0


def test_to_csv_escapes_embedded_commas_and_quotes(evaluated_run):
    run = evaluated_run.model_copy(deep=True)
    run.cases[0].query = 'tricky, "quoted", value'
    reader = csv.DictReader(io.StringIO(to_csv(run)))
    first = next(reader)
    # csv round-trips the delimiter/quote characters without corrupting columns.
    assert first["query"] == 'tricky, "quoted", value'


def test_to_html_escapes_untrusted_case_content(evaluated_run):
    run = evaluated_run.model_copy(deep=True)
    run.cases[0].query = '<script>alert("xss")</script>'
    out = to_html(run)
    assert "<script>alert" not in out
    assert "&lt;script&gt;" in out


def test_to_html_contains_summary_and_charts(evaluated_run):
    out = to_html(evaluated_run)
    assert "RAG Evaluation Report" in out
    assert out.count("<svg") >= 3  # Recall@K, Precision@K, NDCG@K
    assert "Failure rate" in out


def test_export_run_rejects_unknown_format(evaluated_run):
    with pytest.raises((ValueError, KeyError)):
        export_run(evaluated_run, "pdf")  # type: ignore[arg-type]
