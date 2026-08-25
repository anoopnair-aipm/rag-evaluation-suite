// Recharts visualisations (Requirements 2.4):
//   * MetricTrendChart     — metric trends over evaluation runs (time-series)
//   * MetricBreakdownChart  — breakdown by topic / difficulty (grouped bars)

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { GroupAggregate, HistoryItem } from '../types'
import { atK, maxK, num, shortId } from '../lib/format'

function ChartCard({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-xl border border-gray-200 bg-white p-4 shadow-sm">
      <h3 className="mb-3 text-sm font-semibold text-gray-700">{title}</h3>
      <div className="h-64 w-full">{children}</div>
    </div>
  )
}

const UNIT_DOMAIN: [number, number] = [0, 1]

/** Metric trends across historical runs (oldest -> newest). */
export function MetricTrendChart({ history }: { history: HistoryItem[] }) {
  const data = [...history]
    .sort((a, b) => a.created_at.localeCompare(b.created_at))
    .map((h) => ({
      name: shortId(h.run_id),
      Correctness: Number(num(h.mean_correctness)),
      'Failure rate': Number(num(h.failure_rate)),
    }))

  if (data.length < 2) {
    return (
      <ChartCard title="Metric trends across runs">
        <div className="flex h-full items-center justify-center text-sm text-gray-400">
          Run at least two evaluations to see trends.
        </div>
      </ChartCard>
    )
  }

  return (
    <ChartCard title="Metric trends across runs">
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 5, right: 12, bottom: 5, left: -18 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#eef2f7" />
          <XAxis dataKey="name" tick={{ fontSize: 11 }} />
          <YAxis domain={UNIT_DOMAIN} tick={{ fontSize: 11 }} />
          <Tooltip />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Line type="monotone" dataKey="Correctness" stroke="#4f46e5" strokeWidth={2} />
          <Line type="monotone" dataKey="Failure rate" stroke="#f43f5e" strokeWidth={2} />
        </LineChart>
      </ResponsiveContainer>
    </ChartCard>
  )
}

/** Grouped-bar breakdown of retrieval + correctness by a grouping dimension. */
export function MetricBreakdownChart({
  title,
  groups,
  kValues,
}: {
  title: string
  groups: GroupAggregate[]
  kValues: number[]
}) {
  const k = maxK(kValues)
  const data = groups.map((g) => ({
    name: g.group_value,
    [`Recall@${k}`]: Number(num(atK(g.retrieval.recall_at_k, k))),
    [`NDCG@${k}`]: Number(num(atK(g.retrieval.ndcg_at_k, k))),
    Correctness: Number(num(g.mean_correctness)),
  }))

  if (data.length === 0) {
    return (
      <ChartCard title={title}>
        <div className="flex h-full items-center justify-center text-sm text-gray-400">
          No grouping data available.
        </div>
      </ChartCard>
    )
  }

  return (
    <ChartCard title={title}>
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 5, right: 12, bottom: 5, left: -18 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#eef2f7" />
          <XAxis dataKey="name" tick={{ fontSize: 11 }} />
          <YAxis domain={UNIT_DOMAIN} tick={{ fontSize: 11 }} />
          <Tooltip />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Bar dataKey={`Recall@${k}`} fill="#4f46e5" radius={[3, 3, 0, 0]} />
          <Bar dataKey={`NDCG@${k}`} fill="#6366f1" radius={[3, 3, 0, 0]} />
          <Bar dataKey="Correctness" fill="#a5b4fc" radius={[3, 3, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </ChartCard>
  )
}
