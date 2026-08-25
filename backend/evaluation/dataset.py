"""Test-dataset loading (Requirements 2.2 — CSV / JSON / JSONL support).

Turns files or raw strings into ``List[TestCase]``. Formats:

* JSON  — either a top-level list of cases, or an object with a ``test_cases``
          (or ``cases``) key.
* JSONL — one JSON object per line.
* CSV   — columns: ``query`` (required), ``expected_answer``, ``relevant_docs``,
          ``topic``, ``difficulty``. ``relevant_docs`` may be a JSON array or a
          ``|``-separated list of doc ids.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from typing import List

from ..models.schemas import RelevantDoc, TestCase

logger = logging.getLogger(__name__)

__all__ = ["load_dataset", "parse_json", "parse_jsonl", "parse_csv"]


def _coerce_case(obj: dict) -> TestCase:
    return TestCase.model_validate(obj)


def parse_json(text: str) -> List[TestCase]:
    data = json.loads(text)
    if isinstance(data, dict):
        data = data.get("test_cases") or data.get("cases") or []
    if not isinstance(data, list):
        raise ValueError("JSON dataset must be a list or contain a 'test_cases' list")
    return [_coerce_case(item) for item in data]


def parse_jsonl(text: str) -> List[TestCase]:
    cases: List[TestCase] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            cases.append(_coerce_case(json.loads(line)))
        except Exception as exc:
            raise ValueError(f"Invalid JSONL on line {lineno}: {exc}") from exc
    return cases


def _parse_relevant_docs(raw: str) -> List[RelevantDoc]:
    raw = (raw or "").strip()
    if not raw:
        return []
    # Try JSON array first.
    if raw.startswith("["):
        try:
            arr = json.loads(raw)
            docs = []
            for item in arr:
                if isinstance(item, str):
                    docs.append(RelevantDoc(id=item))
                else:
                    docs.append(RelevantDoc.model_validate(item))
            return docs
        except Exception:
            logger.debug("relevant_docs not valid JSON, falling back to delimiter split")
    # Fallback: pipe/comma-separated ids.
    delimiter = "|" if "|" in raw else ","
    return [RelevantDoc(id=part.strip()) for part in raw.split(delimiter) if part.strip()]


def parse_csv(text: str) -> List[TestCase]:
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None or "query" not in reader.fieldnames:
        raise ValueError("CSV dataset must have a 'query' column")
    cases: List[TestCase] = []
    for row in reader:
        metadata = {}
        if row.get("topic"):
            metadata["topic"] = row["topic"]
        if row.get("difficulty"):
            metadata["difficulty"] = row["difficulty"]
        cases.append(
            TestCase(
                query=row["query"],
                expected_answer=row.get("expected_answer", "") or "",
                relevant_docs=_parse_relevant_docs(row.get("relevant_docs", "")),
                metadata=metadata,
            )
        )
    return cases


def load_dataset(path: str) -> List[TestCase]:
    """Load a dataset from a file, dispatching on extension."""
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    lower = path.lower()
    if lower.endswith(".jsonl"):
        cases = parse_jsonl(text)
    elif lower.endswith(".json"):
        cases = parse_json(text)
    elif lower.endswith(".csv"):
        cases = parse_csv(text)
    else:
        raise ValueError(f"Unsupported dataset extension: {path} (use .json/.jsonl/.csv)")
    if not cases:
        raise ValueError(f"No test cases parsed from {path}")
    logger.info("Loaded %d test cases from %s", len(cases), path)
    return cases
