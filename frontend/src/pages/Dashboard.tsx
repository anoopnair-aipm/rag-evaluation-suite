// Dashboard page: summary cards, trend + breakdown charts, failure analysis,
// and the detailed results table for a selected run (Requirements 2.4).

import { useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api, ApiError } from '../api/client'
import type { EvaluationRun, HistoryItem } from '../types'
import { formatDate } from '../lib/format'
import { MetricSummary } from '../components/MetricSummary'
import { MetricBreakdownChart, MetricTrendChart } from '../components/MetricChart'
import { FailureAnalysis } from '../components/FailureAnalysis'
import { ResultsTable } from '../components/ResultsTable'

export function Dashboard() {
  const [searchParams, setSearchParams] = useSearchParams()
  const runParam = searchParams.get('run')

  const [history, setHistory] = useState<HistoryItem[]>([])
  const [run, setRun] = useState<EvaluationRun | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  // Load history once, then resolve which run to show.
  useEffect(() => {
    let cancelled = false
    api
      .getHistory()
      .then((items) => {
        if (cancelled) return
        setHistory(items)
        if (!runParam && items.length > 0) {
          setSearchParams({ run: items[0].run_id }, { replace: true })
        } else if (items.length === 0) {
          setLoading(false)
        }
      })
      .catch((e) => {
        if (!cancelled) {
          setError(e instanceof ApiError ? e.message : String(e))
          setLoading(false)
        }
      })
    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Load the selected run's full results.
  useEffect(() => {
    if (!runParam) return
    let cancelled = false
    setLoading(true)
    setError(null)
    api
      .getResults(runParam)
      .then((r) => !cancelled && setRun(r))
      .catch((e) => !cancelled && setError(e instanceof ApiError ? e.message : String(e)))
      .finally(() => !cancelled && setLoading(false))
    return () => {
      cancelled = true
    }
  }, [runParam])

  const kValues = useMemo(() => run?.config.k_values ?? [1, 3, 5, 10], [run])

  if (loading && !run) {
    return <Centered>Loading evaluation results…</Centered>
  }

  if (error) {
    return (
      <Centered>
        <div className="text-rose-600">Failed to load: {error}</div>
        <p className="mt-2 text-sm text-gray-500">
          Is the backend running on <code>:8000</code>?
        </p>
      </Centered>
    )
  }

  if (history.length === 0 || !run) {
    return (
      <Centered>
        <div className="text-gray-700">No evaluation runs yet.</div>
        <a
          href="/upload"
          className="mt-3 rounded-lg bg-brand px-4 py-2 text-sm font-medium text-white hover:bg-brand-light"
        >
          Run your first evaluation →
        </a>
      </Centered>
    )
  }

  return (
    <div className="space-y-5">
      {/* Run selector + export controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <label className="text-sm font-medium text-gray-600">Run</label>
          <select
            value={run.run_id}
            onChange={(e) => setSearchParams({ run: e.target.value })}
            className="rounded-lg border border-gray-300 bg-white px-3 py-1.5 text-sm shadow-sm focus:border-brand focus:outline-none"
          >
            {history.map((h) => (
              <option key={h.run_id} value={h.run_id}>
                {(h.dataset_name ?? h.run_id) + ` · ${formatDate(h.created_at)}`}
              </option>
            ))}
          </select>
          <span className="text-xs text-gray-400">
            {run.summary.num_cases} cases · scoring {run.config.answer_scoring}
          </span>
        </div>
        <div className="flex items-center gap-2">
          {(['json', 'csv', 'html'] as const).map((fmt) => (
            <a
              key={fmt}
              href={api.exportUrl(run.run_id, fmt)}
              className="rounded-lg border border-gray-300 bg-white px-3 py-1.5 text-xs font-medium text-gray-600 hover:bg-gray-50"
            >
              Export {fmt.toUpperCase()}
            </a>
          ))}
        </div>
      </div>

      <MetricSummary summary={run.summary} kValues={kValues} />

      <div className="grid gap-4 lg:grid-cols-2">
        <MetricTrendChart history={history} />
        <MetricBreakdownChart title="Breakdown by topic" groups={run.by_topic} kValues={kValues} />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <MetricBreakdownChart
          title="Breakdown by difficulty"
          groups={run.by_difficulty}
          kValues={kValues}
        />
        <FailureAnalysis cases={run.cases} kValues={kValues} />
      </div>

      <ResultsTable cases={run.cases} kValues={kValues} />
    </div>
  )
}

function Centered({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex min-h-[50vh] flex-col items-center justify-center text-center">
      {children}
    </div>
  )
}
