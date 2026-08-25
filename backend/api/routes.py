"""FastAPI route handlers (Requirements 3.3).

| Method | Endpoint                     | Purpose                                  |
|--------|------------------------------|------------------------------------------|
| POST   | /api/evaluate                | Run evaluation on a submitted dataset    |
| GET    | /api/results/{run_id}        | Retrieve a stored run                     |
| GET    | /api/history                 | List evaluation runs                      |
| GET/POST | /api/export/{run_id}       | Export a run as JSON / CSV / HTML         |
| GET    | /api/metrics/definitions     | Metric definitions and formulas           |
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from ..config import get_settings
from ..evaluation.metric_definitions import get_metric_definitions
from ..evaluation.pipeline import build_evaluator
from ..models.schemas import (
    EvaluateRequest,
    EvaluationRun,
    ExportFormat,
    HistoryItem,
    MetricDefinition,
)
from ..reporting.export import content_type_for, export_run
from ..storage.run_store import RunNotFoundError, RunStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["evaluation"])


@lru_cache
def get_store() -> RunStore:
    """Process-wide run store (overridable in tests via dependency_overrides)."""
    return RunStore(get_settings().storage_dir)


@router.post("/evaluate", response_model=EvaluationRun, status_code=status.HTTP_201_CREATED)
def evaluate(req: EvaluateRequest, store: RunStore = Depends(get_store)) -> EvaluationRun:
    """Run an evaluation over the submitted test cases and persist the result."""
    try:
        evaluator = build_evaluator(
            req.test_cases,
            req.config,
            api_key=get_settings().anthropic_api_key or None,
        )
        run = evaluator.evaluate(req.test_cases, dataset_name=req.dataset_name)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except Exception as exc:  # pragma: no cover - unexpected engine failure
        logger.exception("Evaluation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"evaluation failed: {exc}",
        )
    store.save(run)
    return run


@router.get("/results/{run_id}", response_model=EvaluationRun)
def get_results(run_id: str, store: RunStore = Depends(get_store)) -> EvaluationRun:
    try:
        return store.get(run_id)
    except RunNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"run '{run_id}' not found")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.get("/history", response_model=List[HistoryItem])
def get_history(
    limit: int = Query(default=50, ge=1, le=1000),
    store: RunStore = Depends(get_store),
) -> List[HistoryItem]:
    return store.list_history(limit=limit)


# Export is a read-only, idempotent operation, so it is served over GET (which
# lets the dashboard link to it via a plain <a download> anchor). POST is kept
# registered for backward compatibility with existing API clients.
@router.api_route("/export/{run_id}", methods=["GET", "POST"])
def export(
    run_id: str,
    format: ExportFormat = Query(default=ExportFormat.json),
    store: RunStore = Depends(get_store),
) -> Response:
    try:
        run = store.get(run_id)
    except RunNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"run '{run_id}' not found")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    body = export_run(run, format)
    ext = format.value
    headers = {"Content-Disposition": f'attachment; filename="{run_id}.{ext}"'}
    return Response(content=body, media_type=content_type_for(format), headers=headers)


@router.get("/metrics/definitions", response_model=List[MetricDefinition])
def metrics_definitions() -> List[MetricDefinition]:
    return get_metric_definitions()
