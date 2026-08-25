// TypeScript mirrors of the backend Pydantic schemas (backend/models/schemas.py).
// Note: metric dicts keyed by K arrive as string keys in JSON (e.g. "1", "3").

export interface RetrievalMetrics {
  recall_at_k: Record<string, number>
  precision_at_k: Record<string, number>
  ndcg_at_k: Record<string, number>
  mrr: number
}

export interface AnswerMetrics {
  correctness: number
  scoring_mode: string
  rationale?: string | null
}

export interface CostMetrics {
  latency_ms: number
  input_tokens: number
  output_tokens: number
  api_calls: number
  usd_cost: number
}

export interface RetrievedDoc {
  id: string
  text: string
  score?: number | null
  rank?: number | null
}

export interface CaseResult {
  case_id: string
  query: string
  expected_answer: string
  generated_answer: string
  retrieved_docs: RetrievedDoc[]
  relevant_ids: string[]
  retrieval: RetrievalMetrics
  answer: AnswerMetrics
  cost: CostMetrics
  topic?: string | null
  difficulty?: string | null
  is_failure: boolean
  failure_reason?: string | null
  error?: string | null
}

export interface GroupAggregate {
  group_key: string
  group_value: string
  num_cases: number
  retrieval: RetrievalMetrics
  mean_correctness: number
  mean_latency_ms: number
  failure_rate: number
}

export interface RunSummary {
  num_cases: number
  num_failures: number
  failure_rate: number
  retrieval: RetrievalMetrics
  mean_correctness: number
  mean_latency_ms: number
  total_cost: CostMetrics
}

export interface EvaluationConfig {
  k_values: number[]
  top_k: number
  similarity_threshold: number
  answer_scoring: string
  llm_model: string
  max_retries: number
  failure_recall_threshold: number
}

export interface EvaluationRun {
  run_id: string
  created_at: string
  status: string
  config: EvaluationConfig
  dataset_name?: string | null
  summary: RunSummary
  by_topic: GroupAggregate[]
  by_difficulty: GroupAggregate[]
  cases: CaseResult[]
  error?: string | null
}

export interface HistoryItem {
  run_id: string
  created_at: string
  status: string
  dataset_name?: string | null
  num_cases: number
  failure_rate: number
  mean_correctness: number
}

export interface MetricDefinition {
  name: string
  category: string
  description: string
  formula: string
  range: string
  higher_is_better: boolean
}

// ---- Request payloads ---------------------------------------------------- //
export interface RelevantDocInput {
  id: string
  text?: string
  relevance_score?: number
}

export interface TestCaseInput {
  id?: string
  query: string
  expected_answer?: string
  relevant_docs?: RelevantDocInput[]
  metadata?: Record<string, unknown>
  // Optional offline-evaluation fields understood by the backend:
  retrieved_docs?: unknown[]
  generated_answer?: string
}

export interface EvaluateRequest {
  dataset_name?: string | null
  test_cases: TestCaseInput[]
  config?: Partial<EvaluationConfig>
}

export type ExportFormat = 'json' | 'csv' | 'html'
