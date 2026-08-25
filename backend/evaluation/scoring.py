"""Answer-correctness scorers (Requirements 2.1 End-to-End, 2.3 step 4).

Two strategies:

* :func:`token_f1` -- deterministic, dependency-free ground-truth comparison.
  Token-set F1 between generated and expected answers, in [0, 1].
* :class:`LLMAnswerScorer` -- Claude-based binary/graded relevance judgment,
  with the same retry/backoff resilience as the generator.

The evaluator selects a scorer based on ``EvaluationConfig.answer_scoring`` and
falls back to ``token_f1`` whenever the LLM path is unavailable.
"""

from __future__ import annotations

import logging
import os
import random
import re
import time
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

__all__ = ["normalize_text", "token_f1", "LLMAnswerScorer"]

_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_text(text: str) -> list[str]:
    """Lowercase and tokenise into alphanumeric word tokens."""
    return _WORD_RE.findall((text or "").lower())


def token_f1(generated: str, expected: str) -> float:
    """Token-set F1 overlap between two answers, in [0, 1].

    Returns 0.0 when either side is empty. Symmetric-ish measure that rewards
    both recall (covering the expected answer) and precision (not padding).
    """
    gen_tokens = normalize_text(generated)
    exp_tokens = normalize_text(expected)
    if not gen_tokens or not exp_tokens:
        return 0.0
    gen_set = set(gen_tokens)
    exp_set = set(exp_tokens)
    overlap = gen_set & exp_set
    if not overlap:
        return 0.0
    precision = len(overlap) / len(gen_set)
    recall = len(overlap) / len(exp_set)
    return 2 * precision * recall / (precision + recall)


class LLMAnswerScorer:
    """Judge answer correctness with the Claude API (graded 0.0-1.0)."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        api_key: Optional[str] = None,
        max_retries: int = 3,
        request_timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.max_retries = max_retries
        self.request_timeout = request_timeout
        self._client = None

    def available(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set; LLMAnswerScorer unavailable")
        import anthropic

        self._client = anthropic.Anthropic(api_key=self.api_key, timeout=self.request_timeout)
        return self._client

    @staticmethod
    def _build_prompt(query: str, expected: str, generated: str) -> str:
        return (
            "You are grading a RAG system's answer for correctness against a "
            "reference answer. Reply with ONLY a number between 0.0 and 1.0, "
            "where 1.0 means fully correct and 0.0 means entirely wrong.\n\n"
            f"Question: {query}\n"
            f"Reference answer: {expected}\n"
            f"System answer: {generated}\n\n"
            "Score:"
        )

    @staticmethod
    def _parse_score(text: str) -> float:
        match = re.search(r"(\d+(?:\.\d+)?)", text or "")
        if not match:
            return 0.0
        return max(0.0, min(1.0, float(match.group(1))))

    def score(
        self,
        query: str,
        expected: str,
        generated: str,
    ) -> Tuple[float, str, dict]:
        """Return (score, rationale, usage) — usage has token/cost counters."""
        if not generated.strip():
            return 0.0, "empty answer", {"input_tokens": 0, "output_tokens": 0, "api_calls": 0}
        client = self._get_client()
        prompt = self._build_prompt(query, expected, generated)
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = client.messages.create(
                    model=self.model,
                    max_tokens=16,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = "".join(
                    b.text for b in resp.content if getattr(b, "type", None) == "text"
                )
                in_tok = getattr(resp.usage, "input_tokens", 0) if resp.usage else 0
                out_tok = getattr(resp.usage, "output_tokens", 0) if resp.usage else 0
                score = self._parse_score(text)
                usage = {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "api_calls": attempt + 1,
                }
                return score, f"llm_judgment={text.strip()}", usage
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                backoff = min(2**attempt + random.uniform(0, 0.5), 30.0)
                logger.warning("LLM scoring retry %d: %s", attempt + 1, exc)
                time.sleep(backoff)

        logger.error("LLM scoring failed: %s", last_exc)
        return (
            0.0,
            f"llm_error: {last_exc}",
            {"input_tokens": 0, "output_tokens": 0, "api_calls": self.max_retries + 1},
        )
