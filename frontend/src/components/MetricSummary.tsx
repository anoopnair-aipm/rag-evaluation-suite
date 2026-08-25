// Summary cards: Recall@K, Precision@K, MRR, NDCG@K, correctness, failure rate,
// latency, and cost (Requirements 2.4 — "Metric summary cards").

import type { RunSummary } from '../types'
import { atK, maxK, ms, num, pct, usd } from '../lib/format'

interface CardProps {
  label: string
  value: string
  tone?: 'default' | 'good' | 'bad'
}

function Card({ label, value, tone = 'default' }: CardProps) {
  const valueColor =
    tone === 'good' ? 'text-emerald-600' : tone === 'bad' ? 'text-rose-600' : 'text-brand'
  return (
    <div className="rounded-xl border border-gray-200 bg-white px-4 py-3 shadow-sm">
      <div className={`text-2xl font-bold ${valueColor}`}>{value}</div>
      <div className="mt-1 text-xs font-medium uppercase tracking-wide text-gray-500">
        {label}
      </div>
    </div>
  )
}

export function MetricSummary({
  summary,
  kValues,
}: {
  summary: RunSummary
  kValues: number[]
}) {
  const k = maxK(kValues)
  const r = summary.retrieval
  const failTone = summary.failure_rate > 0.25 ? 'bad' : 'good'

  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 xl:grid-cols-8">
      <Card label={`Recall@${k}`} value={num(atK(r.recall_at_k, k))} />
      <Card label={`Precision@${k}`} value={num(atK(r.precision_at_k, k))} />
      <Card label="MRR" value={num(r.mrr)} />
      <Card label={`NDCG@${k}`} value={num(atK(r.ndcg_at_k, k))} />
      <Card label="Correctness" value={num(summary.mean_correctness)} />
      <Card label="Failure rate" value={pct(summary.failure_rate)} tone={failTone} />
      <Card label="Avg latency" value={ms(summary.mean_latency_ms)} />
      <Card label="Est. cost" value={usd(summary.total_cost.usd_cost)} />
    </div>
  )
}
