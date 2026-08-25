"""Answer-generation interface and built-in implementations.

Requirements reference: Section 2.3 (custom LLM generator, default Claude API)
and Section 4.2 (retry with exponential backoff, graceful API-failure handling).

Built-ins:

* :class:`PrecomputedGenerator` -- returns the answer an external RAG system
  already produced (read from the test case). Offline, no API, deterministic.
* :class:`ClaudeGenerator` -- generates an answer from retrieved context using
  the Anthropic Claude API, with bounded exponential-backoff retries. Import of
  the ``anthropic`` package is lazy so the module loads without it installed.

Subclass :class:`BaseGenerator` to plug in OpenAI, a local model, etc.
"""

from __future__ import annotations

import logging
import os
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from ..models.schemas import RetrievedDoc, TestCase

logger = logging.getLogger(__name__)

__all__ = ["GenerationResult", "BaseGenerator", "PrecomputedGenerator", "ClaudeGenerator"]


@dataclass
class GenerationResult:
    """Answer text plus token/cost accounting for one generation call."""

    answer: str
    input_tokens: int = 0
    output_tokens: int = 0
    api_calls: int = 0
    usd_cost: float = 0.0
    error: Optional[str] = None


class BaseGenerator(ABC):
    """Abstract answer-generation interface."""

    @abstractmethod
    def generate(
        self,
        query: str,
        context_docs: Sequence[RetrievedDoc],
        case: Optional[TestCase] = None,
    ) -> GenerationResult:
        """Produce an answer for ``query`` grounded in ``context_docs``."""
        raise NotImplementedError


class PrecomputedGenerator(BaseGenerator):
    """Returns the RAG system's already-produced answer.

    Reads (in priority order) a top-level ``generated_answer`` extra field on
    the case, then ``metadata['generated_answer']``. Falls back to the empty
    string, which the evaluator scores as an incorrect answer.
    """

    def generate(
        self,
        query: str,
        context_docs: Sequence[RetrievedDoc],
        case: Optional[TestCase] = None,
    ) -> GenerationResult:
        answer = ""
        if case is not None:
            extra = case.model_extra or {}
            if extra.get("generated_answer"):
                answer = str(extra["generated_answer"])
            elif isinstance(case.metadata, dict) and case.metadata.get("generated_answer"):
                answer = str(case.metadata["generated_answer"])
        return GenerationResult(answer=answer)


# Approximate Anthropic pricing (USD per 1M tokens) for rough cost tracking.
# Values are best-effort defaults; override via ``price_per_mtok`` if needed.
_DEFAULT_PRICES = {
    "input": 3.0,
    "output": 15.0,
}


class ClaudeGenerator(BaseGenerator):
    """Generate answers from retrieved context via the Anthropic Claude API."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        api_key: Optional[str] = None,
        max_retries: int = 3,
        max_tokens: int = 512,
        request_timeout: float = 60.0,
        price_per_mtok: Optional[dict] = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.request_timeout = request_timeout
        self.prices = price_per_mtok or dict(_DEFAULT_PRICES)
        self._client = None  # lazily constructed

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set; cannot use ClaudeGenerator. "
                "Set the key or use PrecomputedGenerator for offline evaluation."
            )
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(
                "ClaudeGenerator requires the 'anthropic' package."
            ) from exc
        self._client = anthropic.Anthropic(api_key=self.api_key, timeout=self.request_timeout)
        return self._client

    @staticmethod
    def _build_prompt(query: str, context_docs: Sequence[RetrievedDoc]) -> str:
        context = "\n\n".join(
            f"[{i}] (id={d.id}) {d.text}" for i, d in enumerate(context_docs, start=1)
        ) or "(no documents retrieved)"
        return (
            "You are answering a question using only the retrieved context below. "
            "If the context is insufficient, say so.\n\n"
            f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
        )

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens / 1_000_000 * self.prices.get("input", 0.0)
            + output_tokens / 1_000_000 * self.prices.get("output", 0.0)
        )

    def generate(
        self,
        query: str,
        context_docs: Sequence[RetrievedDoc],
        case: Optional[TestCase] = None,
    ) -> GenerationResult:
        client = self._get_client()
        prompt = self._build_prompt(query, context_docs)
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = "".join(
                    block.text for block in resp.content if getattr(block, "type", None) == "text"
                )
                in_tok = getattr(resp.usage, "input_tokens", 0) if resp.usage else 0
                out_tok = getattr(resp.usage, "output_tokens", 0) if resp.usage else 0
                return GenerationResult(
                    answer=text.strip(),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    api_calls=attempt + 1,
                    usd_cost=self._estimate_cost(in_tok, out_tok),
                )
            except Exception as exc:  # broad: covers anthropic API + network errors
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                backoff = min(2**attempt + random.uniform(0, 0.5), 30.0)
                logger.warning(
                    "Claude generation failed (attempt %d/%d): %s; retrying in %.1fs",
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                    backoff,
                )
                time.sleep(backoff)

        logger.error("Claude generation exhausted retries: %s", last_exc)
        return GenerationResult(
            answer="",
            api_calls=self.max_retries + 1,
            error=str(last_exc) if last_exc else "unknown generation error",
        )
