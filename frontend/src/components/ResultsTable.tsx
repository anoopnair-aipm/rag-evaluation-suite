// Detailed result table: query, expected vs. retrieved answer, and scores
// (Requirements 2.4 — "Detailed result table"). Rows expand to show the
// generated answer and the ranked retrieved documents.

import { Fragment, useState } from 'react'
import type { CaseResult } from '../types'
import { atK, maxK, num } from '../lib/format'

function ScoreCell({ value, warn = 0.5 }: { value: number; warn?: number }) {
  const color =
    value >= 0.75 ? 'text-emerald-600' : value >= warn ? 'text-amber-600' : 'text-rose-600'
  return <span className={`font-medium ${color}`}>{num(value, 2)}</span>
}

function ExpandedDetail({ c, k }: { c: CaseResult; k: number }) {
  return (
    <tr className="bg-gray-50/60">
      <td colSpan={7} className="px-4 py-3">
        <div className="grid gap-3 md:grid-cols-2">
          <div>
            <div className="text-xs font-semibold uppercase text-gray-500">Expected answer</div>
            <p className="mt-1 text-sm text-gray-700">{c.expected_answer || '—'}</p>
            <div className="mt-3 text-xs font-semibold uppercase text-gray-500">
              Generated answer
            </div>
            <p className="mt-1 text-sm text-gray-700">{c.generated_answer || '—'}</p>
          </div>
          <div>
            <div className="text-xs font-semibold uppercase text-gray-500">
              Retrieved documents ({c.retrieved_docs.length})
            </div>
            <ol className="mt-1 space-y-1 text-sm text-gray-700">
              {c.retrieved_docs.length === 0 && <li className="text-gray-400">None retrieved</li>}
              {c.retrieved_docs.map((d, i) => {
                const isRelevant = c.relevant_ids.includes(d.id)
                return (
                  <li key={`${d.id}-${i}`} className="flex items-center gap-2">
                    <span className="text-gray-400">{i + 1}.</span>
                    <span className="font-mono text-xs">{d.id}</span>
                    {isRelevant && (
                      <span className="rounded bg-emerald-50 px-1.5 text-[10px] font-medium text-emerald-600">
                        relevant
                      </span>
                    )}
                    {typeof d.score === 'number' && (
                      <span className="text-xs text-gray-400">({d.score.toFixed(2)})</span>
                    )}
                  </li>
                )
              })}
            </ol>
            <div className="mt-2 text-xs text-gray-500">
              Recall@{k} {num(atK(c.retrieval.recall_at_k, k), 2)} · Precision@{k}{' '}
              {num(atK(c.retrieval.precision_at_k, k), 2)} · NDCG@{k}{' '}
              {num(atK(c.retrieval.ndcg_at_k, k), 2)}
            </div>
          </div>
        </div>
      </td>
    </tr>
  )
}

export function ResultsTable({
  cases,
  kValues,
}: {
  cases: CaseResult[]
  kValues: number[]
}) {
  const k = maxK(kValues)
  const [expanded, setExpanded] = useState<Set<string>>(new Set())

  const toggle = (id: string) =>
    setExpanded((prev) => {
      const next = new Set(prev)
      next.has(id) ? next.delete(id) : next.add(id)
      return next
    })

  return (
    <div className="overflow-hidden rounded-xl border border-gray-200 bg-white shadow-sm">
      <div className="border-b border-gray-100 px-4 py-3">
        <h3 className="text-sm font-semibold text-gray-700">Detailed results</h3>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="bg-gray-50 text-xs uppercase text-gray-500">
            <tr>
              <th className="px-4 py-2 font-medium">Query</th>
              <th className="px-3 py-2 font-medium">Topic</th>
              <th className="px-3 py-2 font-medium">Recall@{k}</th>
              <th className="px-3 py-2 font-medium">MRR</th>
              <th className="px-3 py-2 font-medium">Correctness</th>
              <th className="px-3 py-2 font-medium">Latency</th>
              <th className="px-3 py-2 font-medium">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-100">
            {cases.map((c) => {
              const isOpen = expanded.has(c.case_id)
              return (
                <Fragment key={c.case_id}>
                  <tr
                    className="cursor-pointer hover:bg-gray-50"
                    onClick={() => toggle(c.case_id)}
                  >
                    <td className="max-w-xs px-4 py-2">
                      <span className="mr-1 text-gray-400">{isOpen ? '▾' : '▸'}</span>
                      <span className="truncate align-middle" title={c.query}>
                        {c.query}
                      </span>
                    </td>
                    <td className="px-3 py-2 text-gray-600">{c.topic ?? '—'}</td>
                    <td className="px-3 py-2">
                      <ScoreCell value={atK(c.retrieval.recall_at_k, k)} />
                    </td>
                    <td className="px-3 py-2">
                      <ScoreCell value={c.retrieval.mrr} />
                    </td>
                    <td className="px-3 py-2">
                      <ScoreCell value={c.answer.correctness} />
                    </td>
                    <td className="px-3 py-2 text-gray-600">{Math.round(c.cost.latency_ms)} ms</td>
                    <td className="px-3 py-2">
                      {c.is_failure ? (
                        <span className="rounded-full bg-rose-50 px-2 py-0.5 text-xs font-medium text-rose-600">
                          fail
                        </span>
                      ) : (
                        <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-xs font-medium text-emerald-600">
                          pass
                        </span>
                      )}
                    </td>
                  </tr>
                  {isOpen && <ExpandedDetail c={c} k={k} />}
                </Fragment>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
