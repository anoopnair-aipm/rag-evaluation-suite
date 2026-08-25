"""Persistence for evaluation runs (Requirements 3.1 — JSON file storage).

A minimal, dependency-free JSON file store: one ``<run_id>.json`` file per run
plus an in-memory index for fast history listing. Thread-safe for the modest
concurrency of a single-node prototype. Swappable for SQLite/Postgres later via
the same interface.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import List, Optional

from ..models.schemas import EvaluationRun, HistoryItem

logger = logging.getLogger(__name__)

__all__ = ["RunStore", "RunNotFoundError"]


class RunNotFoundError(KeyError):
    """Raised when a requested run_id does not exist."""


class RunStore:
    """File-backed store of :class:`EvaluationRun` objects."""

    def __init__(self, storage_dir: str) -> None:
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, run_id: str) -> str:
        # Guard against path traversal via crafted run_ids.
        safe = os.path.basename(run_id)
        if safe != run_id or not run_id:
            raise ValueError(f"invalid run_id: {run_id!r}")
        return os.path.join(self.storage_dir, f"{safe}.json")

    def save(self, run: EvaluationRun) -> None:
        path = self._path(run.run_id)
        payload = run.model_dump(mode="json")
        with self._lock:
            tmp = f"{path}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
            os.replace(tmp, path)  # atomic on POSIX
        logger.info("Saved run %s (%d cases)", run.run_id, len(run.cases))

    def get(self, run_id: str) -> EvaluationRun:
        path = self._path(run_id)
        with self._lock:
            if not os.path.exists(path):
                raise RunNotFoundError(run_id)
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        return EvaluationRun.model_validate(data)

    def exists(self, run_id: str) -> bool:
        try:
            return os.path.exists(self._path(run_id))
        except ValueError:
            return False

    def list_history(self, limit: Optional[int] = None) -> List[HistoryItem]:
        """Return run descriptors, newest first."""
        items: List[HistoryItem] = []
        with self._lock:
            for name in os.listdir(self.storage_dir):
                if not name.endswith(".json") or name.endswith(".tmp"):
                    continue
                path = os.path.join(self.storage_dir, name)
                try:
                    with open(path, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                    run = EvaluationRun.model_validate(data)
                    items.append(HistoryItem.from_run(run))
                except Exception as exc:  # skip corrupt files, don't crash history
                    logger.warning("Skipping unreadable run file %s: %s", name, exc)
        items.sort(key=lambda it: it.created_at, reverse=True)
        return items[:limit] if limit else items

    def delete(self, run_id: str) -> bool:
        path = self._path(run_id)
        with self._lock:
            if os.path.exists(path):
                os.remove(path)
                return True
        return False
