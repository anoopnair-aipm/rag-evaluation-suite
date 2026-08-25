// Typed client for the RAG Evaluation Suite backend (backend/api/routes.py).
// Uses same-origin relative URLs; the Vite dev server proxies /api to :8000.

import type {
  EvaluateRequest,
  EvaluationRun,
  ExportFormat,
  HistoryItem,
  MetricDefinition,
} from '../types'

const BASE = '/api'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      if (body && typeof body.detail === 'string') detail = body.detail
      else if (Array.isArray(body?.detail)) detail = JSON.stringify(body.detail)
    } catch {
      /* non-JSON error body; keep statusText */
    }
    throw new ApiError(res.status, detail)
  }
  return (await res.json()) as T
}

export const api = {
  getHistory(limit = 50): Promise<HistoryItem[]> {
    return fetch(`${BASE}/history?limit=${limit}`).then((r) => handle<HistoryItem[]>(r))
  },

  getResults(runId: string): Promise<EvaluationRun> {
    return fetch(`${BASE}/results/${encodeURIComponent(runId)}`).then((r) =>
      handle<EvaluationRun>(r),
    )
  },

  evaluate(req: EvaluateRequest): Promise<EvaluationRun> {
    return fetch(`${BASE}/evaluate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    }).then((r) => handle<EvaluationRun>(r))
  },

  getMetricDefinitions(): Promise<MetricDefinition[]> {
    return fetch(`${BASE}/metrics/definitions`).then((r) => handle<MetricDefinition[]>(r))
  },

  exportUrl(runId: string, format: ExportFormat): string {
    return `${BASE}/export/${encodeURIComponent(runId)}?format=${format}`
  },
}
