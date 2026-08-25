// Upload page: submit a dataset (paste or file) to /api/evaluate, configure the
// run, and navigate to the dashboard for the resulting run (Requirements 2.4).

import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api, ApiError } from '../api/client'
import type { EvaluateRequest } from '../types'
import { parseDataset } from '../lib/parseDataset'

const SAMPLE = `{
  "dataset_name": "quickstart_sample",
  "test_cases": [
    {
      "query": "What are the risks of RAG hallucination?",
      "expected_answer": "RAG systems hallucinate when retrieval fails or the model invents information.",
      "relevant_docs": [
        {"id": "doc_001", "text": "RAG hallucination happens when retrieval returns irrelevant context.", "relevance_score": 1.0}
      ],
      "metadata": {"topic": "RAG_Safety", "difficulty": "medium"},
      "retrieved_docs": [{"id": "doc_001", "score": 0.9}, {"id": "doc_9", "score": 0.4}],
      "generated_answer": "RAG systems hallucinate when retrieval fails or the model invents information."
    }
  ]
}`

function parseKValues(raw: string): number[] {
  const ks = raw
    .split(',')
    .map((s) => parseInt(s.trim(), 10))
    .filter((n) => Number.isInteger(n) && n >= 1)
  return ks.length ? Array.from(new Set(ks)).sort((a, b) => a - b) : [1, 3, 5, 10]
}

export function Upload() {
  const navigate = useNavigate()
  const [text, setText] = useState('')
  const [filename, setFilename] = useState<string | undefined>()
  const [datasetName, setDatasetName] = useState('')
  const [kValuesRaw, setKValuesRaw] = useState('1, 3, 5, 10')
  const [scoring, setScoring] = useState<'ground_truth' | 'llm'>('ground_truth')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [caseCount, setCaseCount] = useState<number | null>(null)

  const onFile = async (file: File) => {
    const content = await file.text()
    setText(content)
    setFilename(file.name)
    setError(null)
    try {
      setCaseCount(parseDataset(content, file.name).test_cases.length)
    } catch {
      setCaseCount(null)
    }
  }

  const onValidate = () => {
    setError(null)
    try {
      const parsed = parseDataset(text, filename)
      setCaseCount(parsed.test_cases.length)
      if (!datasetName && parsed.dataset_name) setDatasetName(parsed.dataset_name)
    } catch (e) {
      setCaseCount(null)
      setError((e as Error).message)
    }
  }

  const onSubmit = async () => {
    setError(null)
    let parsed
    try {
      parsed = parseDataset(text, filename)
    } catch (e) {
      setError(`Could not parse dataset: ${(e as Error).message}`)
      return
    }

    const req: EvaluateRequest = {
      dataset_name: datasetName || parsed.dataset_name || filename || 'unnamed dataset',
      test_cases: parsed.test_cases,
      config: {
        k_values: parseKValues(kValuesRaw),
        answer_scoring: scoring,
      },
    }

    setSubmitting(true)
    try {
      const run = await api.evaluate(req)
      navigate(`/?run=${encodeURIComponent(run.run_id)}`)
    } catch (e) {
      setError(e instanceof ApiError ? `Evaluation failed (${e.status}): ${e.message}` : String(e))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="mx-auto max-w-3xl space-y-5">
      <div>
        <h2 className="text-lg font-semibold text-gray-800">Run an evaluation</h2>
        <p className="mt-1 text-sm text-gray-500">
          Paste a dataset (JSON / JSONL / CSV) or choose a file, then run it against the metrics
          engine. Cases with <code>retrieved_docs</code> are scored offline; otherwise a built-in
          TF-IDF retriever runs over your <code>relevant_docs</code> text.
        </p>
      </div>

      <div className="rounded-xl border border-gray-200 bg-white p-4 shadow-sm">
        <div className="mb-3 flex flex-wrap items-center gap-3">
          <label className="cursor-pointer rounded-lg border border-gray-300 px-3 py-1.5 text-sm font-medium text-gray-600 hover:bg-gray-50">
            Choose file
            <input
              type="file"
              accept=".json,.jsonl,.csv"
              className="hidden"
              onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])}
            />
          </label>
          <button
            type="button"
            onClick={() => {
              setText(SAMPLE)
              setFilename(undefined)
              setCaseCount(null)
            }}
            className="rounded-lg border border-gray-300 px-3 py-1.5 text-sm font-medium text-gray-600 hover:bg-gray-50"
          >
            Load sample
          </button>
          <button
            type="button"
            onClick={onValidate}
            className="rounded-lg border border-gray-300 px-3 py-1.5 text-sm font-medium text-gray-600 hover:bg-gray-50"
          >
            Validate
          </button>
          {filename && <span className="text-xs text-gray-400">{filename}</span>}
          {caseCount !== null && (
            <span className="text-xs font-medium text-emerald-600">{caseCount} cases parsed</span>
          )}
        </div>

        <textarea
          value={text}
          onChange={(e) => {
            setText(e.target.value)
            setFilename(undefined)
            setCaseCount(null)
          }}
          placeholder="Paste JSON / JSONL / CSV dataset here…"
          className="h-64 w-full resize-y rounded-lg border border-gray-300 p-3 font-mono text-xs focus:border-brand focus:outline-none"
        />
      </div>

      <div className="grid gap-4 rounded-xl border border-gray-200 bg-white p-4 shadow-sm sm:grid-cols-3">
        <div>
          <label className="block text-xs font-medium uppercase text-gray-500">Dataset name</label>
          <input
            value={datasetName}
            onChange={(e) => setDatasetName(e.target.value)}
            placeholder="optional"
            className="mt-1 w-full rounded-lg border border-gray-300 px-3 py-1.5 text-sm focus:border-brand focus:outline-none"
          />
        </div>
        <div>
          <label className="block text-xs font-medium uppercase text-gray-500">K values</label>
          <input
            value={kValuesRaw}
            onChange={(e) => setKValuesRaw(e.target.value)}
            className="mt-1 w-full rounded-lg border border-gray-300 px-3 py-1.5 text-sm focus:border-brand focus:outline-none"
          />
        </div>
        <div>
          <label className="block text-xs font-medium uppercase text-gray-500">Answer scoring</label>
          <select
            value={scoring}
            onChange={(e) => setScoring(e.target.value as 'ground_truth' | 'llm')}
            className="mt-1 w-full rounded-lg border border-gray-300 px-3 py-1.5 text-sm focus:border-brand focus:outline-none"
          >
            <option value="ground_truth">ground_truth (token F1)</option>
            <option value="llm">llm (Claude judge)</option>
          </select>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          {error}
        </div>
      )}

      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onSubmit}
          disabled={submitting || !text.trim()}
          className="rounded-lg bg-brand px-5 py-2 text-sm font-semibold text-white shadow-sm hover:bg-brand-light disabled:cursor-not-allowed disabled:opacity-50"
        >
          {submitting ? 'Running…' : 'Run evaluation'}
        </button>
        {scoring === 'llm' && (
          <span className="text-xs text-gray-400">
            LLM scoring needs ANTHROPIC_API_KEY on the backend; it falls back to token F1 otherwise.
          </span>
        )}
      </div>
    </div>
  )
}
