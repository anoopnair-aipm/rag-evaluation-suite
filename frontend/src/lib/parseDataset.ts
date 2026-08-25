// Client-side dataset parsing so the Upload page accepts JSON / JSONL / CSV and
// converts to the structured test_cases the /api/evaluate endpoint expects.
// Mirrors backend/evaluation/dataset.py.

import type { RelevantDocInput, TestCaseInput } from '../types'

export interface ParsedDataset {
  dataset_name?: string
  test_cases: TestCaseInput[]
}

export type DatasetFormat = 'json' | 'jsonl' | 'csv'

export function detectFormat(text: string, filename?: string): DatasetFormat {
  const lower = (filename ?? '').toLowerCase()
  if (lower.endsWith('.jsonl')) return 'jsonl'
  if (lower.endsWith('.csv')) return 'csv'
  if (lower.endsWith('.json')) return 'json'

  const trimmed = text.trim()
  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    // Could be JSON or JSONL (multiple objects on separate lines).
    const lines = trimmed.split('\n').filter((l) => l.trim())
    if (lines.length > 1 && lines.every((l) => l.trim().startsWith('{'))) {
      try {
        JSON.parse(trimmed)
        return 'json' // parses as one document -> real JSON
      } catch {
        return 'jsonl'
      }
    }
    return 'json'
  }
  return 'csv'
}

function coerceCase(obj: Record<string, unknown>): TestCaseInput {
  if (!obj || typeof obj.query !== 'string' || !obj.query.trim()) {
    throw new Error('each test case needs a non-empty "query"')
  }
  return obj as unknown as TestCaseInput
}

export function parseJson(text: string): ParsedDataset {
  const data = JSON.parse(text)
  if (Array.isArray(data)) {
    return { test_cases: data.map(coerceCase) }
  }
  if (data && typeof data === 'object') {
    const cases = (data.test_cases ?? data.cases) as unknown
    if (Array.isArray(cases)) {
      return {
        dataset_name: typeof data.dataset_name === 'string' ? data.dataset_name : undefined,
        test_cases: cases.map(coerceCase),
      }
    }
  }
  throw new Error('JSON must be an array of cases or an object with a "test_cases" array')
}

export function parseJsonl(text: string): ParsedDataset {
  const cases: TestCaseInput[] = []
  text.split('\n').forEach((line, i) => {
    const t = line.trim()
    if (!t) return
    try {
      cases.push(coerceCase(JSON.parse(t)))
    } catch (e) {
      throw new Error(`invalid JSONL on line ${i + 1}: ${(e as Error).message}`)
    }
  })
  if (cases.length === 0) throw new Error('no test cases parsed from JSONL')
  return { test_cases: cases }
}

// Minimal RFC-4180-ish CSV row splitter (handles quoted fields with commas).
function splitCsvLine(line: string): string[] {
  const out: string[] = []
  let cur = ''
  let inQuotes = false
  for (let i = 0; i < line.length; i++) {
    const ch = line[i]
    if (inQuotes) {
      if (ch === '"' && line[i + 1] === '"') {
        cur += '"'
        i++
      } else if (ch === '"') {
        inQuotes = false
      } else {
        cur += ch
      }
    } else if (ch === '"') {
      inQuotes = true
    } else if (ch === ',') {
      out.push(cur)
      cur = ''
    } else {
      cur += ch
    }
  }
  out.push(cur)
  return out
}

function parseRelevantDocs(raw: string): RelevantDocInput[] {
  const t = (raw ?? '').trim()
  if (!t) return []
  if (t.startsWith('[')) {
    try {
      const arr = JSON.parse(t)
      return arr.map((it: unknown) =>
        typeof it === 'string' ? { id: it } : (it as RelevantDocInput),
      )
    } catch {
      /* fall through to delimiter split */
    }
  }
  const delimiter = t.includes('|') ? '|' : ','
  return t
    .split(delimiter)
    .map((s) => s.trim())
    .filter(Boolean)
    .map((id) => ({ id }))
}

export function parseCsv(text: string): ParsedDataset {
  const lines = text.split(/\r?\n/).filter((l) => l.trim())
  if (lines.length === 0) throw new Error('empty CSV')
  const headers = splitCsvLine(lines[0]).map((h) => h.trim())
  if (!headers.includes('query')) throw new Error('CSV must have a "query" column')

  const idx = (name: string) => headers.indexOf(name)
  const cases: TestCaseInput[] = []
  for (let i = 1; i < lines.length; i++) {
    const cols = splitCsvLine(lines[i])
    const get = (name: string) => (idx(name) >= 0 ? cols[idx(name)] ?? '' : '')
    const metadata: Record<string, unknown> = {}
    if (get('topic')) metadata.topic = get('topic')
    if (get('difficulty')) metadata.difficulty = get('difficulty')
    cases.push({
      query: get('query'),
      expected_answer: get('expected_answer'),
      relevant_docs: parseRelevantDocs(get('relevant_docs')),
      metadata,
    })
  }
  if (cases.length === 0) throw new Error('no data rows in CSV')
  return { test_cases: cases }
}

export function parseDataset(text: string, filename?: string): ParsedDataset {
  const fmt = detectFormat(text, filename)
  if (fmt === 'json') return parseJson(text)
  if (fmt === 'jsonl') return parseJsonl(text)
  return parseCsv(text)
}
