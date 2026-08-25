"""Retriever interface and built-in implementations.

Requirements reference: Section 2.3 (Configurable RAG Pipeline) and Section 4.3
(custom retriever support via class inheritance).

Two built-ins are provided:

* :class:`PrecomputedRetriever` -- evaluates an *existing* RAG system by reading
  the documents it already returned (offline evaluation). This is the realistic
  default: teams export their retrieval results and score them here.
* :class:`TfidfRetriever` -- a self-contained, CPU-friendly retriever built on
  scikit-learn's TF-IDF vectoriser. Useful for demos and for the sample dataset
  so the suite runs end-to-end with no external services.

Third parties add their own retriever by subclassing :class:`BaseRetriever` and
implementing :meth:`retrieve`.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence

from ..models.schemas import RetrievedDoc, TestCase

logger = logging.getLogger(__name__)

__all__ = ["BaseRetriever", "PrecomputedRetriever", "TfidfRetriever"]


class BaseRetriever(ABC):
    """Abstract retrieval interface.

    Implementations return documents in ranked (best-first) order for a query.
    """

    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int,
        case: Optional[TestCase] = None,
    ) -> List[RetrievedDoc]:
        """Return up to ``top_k`` ranked documents for ``query``.

        ``case`` is passed through so precomputed/offline retrievers can read
        per-case candidates; live retrievers may ignore it.
        """
        raise NotImplementedError

    def _postprocess(
        self,
        docs: Sequence[RetrievedDoc],
        top_k: int,
        similarity_threshold: float = 0.0,
    ) -> List[RetrievedDoc]:
        """Apply threshold filtering, stable rank assignment, and top_k cut."""
        filtered = [
            d
            for d in docs
            if d.score is None or d.score >= similarity_threshold
        ]
        ranked = filtered[:top_k]
        for i, doc in enumerate(ranked, start=1):
            doc.rank = i
        return ranked


def _extract_candidates(case: TestCase) -> List[RetrievedDoc]:
    """Read precomputed retrieval candidates from a test case.

    Looks in (in priority order): a top-level ``retrieved_docs`` extra field,
    then ``metadata['retrieved_docs']``. Each entry may be a dict
    ({id, text, score}) or a bare string id.
    """
    raw = None
    extra = case.model_extra or {}
    if "retrieved_docs" in extra:
        raw = extra["retrieved_docs"]
    elif isinstance(case.metadata, dict) and "retrieved_docs" in case.metadata:
        raw = case.metadata["retrieved_docs"]
    if not raw:
        return []

    docs: List[RetrievedDoc] = []
    for i, item in enumerate(raw, start=1):
        if isinstance(item, str):
            docs.append(RetrievedDoc(id=item, rank=i))
        elif isinstance(item, dict):
            docs.append(
                RetrievedDoc(
                    id=str(item["id"]),
                    text=item.get("text", ""),
                    score=item.get("score"),
                    rank=item.get("rank", i),
                )
            )
        else:
            logger.warning("Skipping malformed retrieved candidate: %r", item)
    return docs


class PrecomputedRetriever(BaseRetriever):
    """Serves retrieval results that were computed outside the suite.

    Candidates can be supplied per-case via the test case itself (a
    ``retrieved_docs`` field), or via an explicit ``by_case_id`` mapping passed
    to the constructor (which takes precedence).
    """

    def __init__(
        self,
        by_case_id: Optional[Dict[str, List[RetrievedDoc]]] = None,
    ) -> None:
        self._by_case_id = by_case_id or {}

    def retrieve(
        self,
        query: str,
        top_k: int,
        case: Optional[TestCase] = None,
    ) -> List[RetrievedDoc]:
        candidates: List[RetrievedDoc] = []
        if case is not None and case.id in self._by_case_id:
            candidates = list(self._by_case_id[case.id])
        elif case is not None:
            candidates = _extract_candidates(case)
        if not candidates:
            logger.debug("No precomputed candidates for query=%r", query)
        return self._postprocess(candidates, top_k)


class TfidfRetriever(BaseRetriever):
    """Self-contained TF-IDF retriever over a fixed document corpus.

    The corpus is the union of documents provided at construction time plus the
    ``relevant_docs`` carried by each test case (so the sample dataset is
    self-scoring). Retrieval scores are cosine similarities in TF-IDF space,
    normalised to [0, 1].
    """

    def __init__(self, documents: Optional[Sequence[RetrievedDoc]] = None) -> None:
        # Lazy import keeps scikit-learn optional at module import time.
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(
                "TfidfRetriever requires scikit-learn. Install it or use "
                "PrecomputedRetriever for offline evaluation."
            ) from exc

        self._vectorizer_cls = TfidfVectorizer
        self._doc_ids: List[str] = []
        self._doc_texts: List[str] = []
        self._doc_objs: Dict[str, RetrievedDoc] = {}
        for d in documents or []:
            self._add_doc(d.id, d.text)
        self._matrix = None  # built lazily on first retrieve
        self._vectorizer = None

    def _add_doc(self, doc_id: str, text: str) -> None:
        if doc_id in self._doc_objs:
            return
        self._doc_ids.append(doc_id)
        self._doc_texts.append(text or "")
        self._doc_objs[doc_id] = RetrievedDoc(id=doc_id, text=text or "")

    def index_from_cases(self, cases: Sequence[TestCase]) -> None:
        """Extend the corpus with every relevant_doc across the given cases."""
        for case in cases:
            for rd in case.relevant_docs:
                self._add_doc(rd.id, rd.text)
        self._matrix = None  # force rebuild

    def has_indexable_text(self) -> bool:
        """True if the corpus contains at least one non-blank document."""
        return any((t or "").strip() for t in self._doc_texts)

    def _build(self) -> None:
        if not self._doc_texts:
            raise ValueError("TfidfRetriever has an empty corpus; index documents first")
        if not self.has_indexable_text():
            raise ValueError(
                "TfidfRetriever corpus has no document text to index. Provide "
                "'text' on relevant_docs, or supply precomputed 'retrieved_docs' "
                "so PrecomputedRetriever is used instead."
            )
        self._vectorizer = self._vectorizer_cls(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(self._doc_texts)

    def retrieve(
        self,
        query: str,
        top_k: int,
        case: Optional[TestCase] = None,
    ) -> List[RetrievedDoc]:
        from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

        # Ensure any per-case relevant docs are in the corpus.
        if case is not None:
            before = len(self._doc_ids)
            for rd in case.relevant_docs:
                self._add_doc(rd.id, rd.text)
            if len(self._doc_ids) != before:
                self._matrix = None
        if self._matrix is None:
            self._build()

        q_vec = self._vectorizer.transform([query])
        sims = sk_cosine(q_vec, self._matrix)[0]
        order = sims.argsort()[::-1]
        docs: List[RetrievedDoc] = []
        for idx in order[: max(top_k, 1)]:
            doc_id = self._doc_ids[idx]
            base = self._doc_objs[doc_id]
            docs.append(
                RetrievedDoc(id=doc_id, text=base.text, score=float(sims[idx]))
            )
        return self._postprocess(docs, top_k)
