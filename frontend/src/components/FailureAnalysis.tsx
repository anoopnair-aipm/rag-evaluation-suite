// Failure analysis: queries where retrieval failed, with root cause
// (Requirements 2.4 — "Failure analysis: Show queries where retrieval failed").

import type { CaseResult } from '../types'
import { atK, maxK, num } from '../lib/format'

export function FailureAnalysis({
  cases,
  kValues,
}: {
  cases: CaseResult[]
  kValues: number[]
}) {
  const k = maxK(kValues)
  const failures = cases.filter((c) => c.is_failure)

  return (
    <div className="rounded-xl border border-gray-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="text-sm font-semibold text-gray-700">Failure analysis</h3>
        <span className="rounded-full bg-rose-50 px-2.5 py-0.5 text-xs font-medium text-rose-600">
          {failures.length} failing
        </span>
      </div>

      {failures.length === 0 ? (
        <div className="py-6 text-center text-sm text-emerald-600">
          No failures — every query met the retrieval threshold. 🎉
        </div>
      ) : (
        <ul className="divide-y divide-gray-100">
          {failures.map((c) => (
            <li key={c.case_id} className="py-3">
              <div className="flex items-start justify-between gap-4">
                <div className="min-w-0">
                  <p className="truncate font-medium text-gray-800" title={c.query}>
                    {c.query}
                  </p>
                  <p className="mt-1 text-xs text-rose-600">
                    {c.error
                      ? `Error: ${c.error}`
                      : c.failure_reason ?? 'Retrieval below threshold'}
                  </p>
                </div>
                <div className="shrink-0 text-right text-xs text-gray-500">
                  {c.topic && <div className="text-gray-600">{c.topic}</div>}
                  <div>
                    Recall@{k}: {num(atK(c.retrieval.recall_at_k, k), 2)}
                  </div>
                </div>
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
