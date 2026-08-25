// Small formatting helpers shared across components.

export const num = (x: number | undefined | null, digits = 3): string =>
  (x ?? 0).toFixed(digits)

export const pct = (x: number | undefined | null, digits = 1): string =>
  `${((x ?? 0) * 100).toFixed(digits)}%`

export const ms = (x: number | undefined | null): string => `${Math.round(x ?? 0)} ms`

export const usd = (x: number | undefined | null): string => `$${(x ?? 0).toFixed(4)}`

/** Largest configured K cutoff, used for headline "@K" metrics. */
export const maxK = (kValues: number[]): number =>
  kValues.length ? kValues[kValues.length - 1] : 10

/** Read a K-indexed metric map that arrives with string keys in JSON. */
export const atK = (map: Record<string, number>, k: number): number => map[String(k)] ?? 0

export const shortId = (runId: string): string => runId.replace(/^run_/, '').slice(0, 8)

export const formatDate = (iso: string): string => {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString()
}
