# Usage Guide

A complete, task-oriented guide to running the RAG Evaluation Suite: installation,
dataset formats, configuration, metric interpretation, the CLI, the REST API, exports, and
CI integration.

- [1. Prerequisites](#1-prerequisites)
- [2. Installation](#2-installation)
- [3. Running the stack](#3-running-the-stack)
- [4. Using the dashboard](#4-using-the-dashboard)
- [5. Dataset formats](#5-dataset-formats)
- [6. Configuration reference](#6-configuration-reference)
- [7. Answer scoring modes](#7-answer-scoring-modes)
- [8. Metric reference](#8-metric-reference)
- [9. Command-line interface](#9-command-line-interface)
- [10. REST API](#10-rest-api)
- [11. Exports](#11-exports)
- [12. Continuous integration](#12-continuous-integration)
- [13. Troubleshooting](#13-troubleshooting)

---

## 1. Prerequisites

| Component | Requirement |
|-----------|-------------|
| Backend | Python 3.10 or newer |
| Frontend | Node.js 18 or newer (ships with npm) |
| Optional | An Anthropic API key for LLM-as-judge answer scoring |

---

## 2. Installation

Clone the repository, then set up each layer.

### Backend

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
```

### Frontend

```bash
cd frontend
npm install
cd ..
```

### CLI (optional)

Install the project in editable mode to expose the `rag-eval` console command:

```bash
pip install -e .
```

---

## 3. Running the stack

### Start the backend

```bash
uvicorn backend.app:app --reload --port 8000
```

- Health check: `http://localhost:8000/health`
- Interactive API docs (OpenAPI/Swagger): `http://localhost:8000/docs`

### Start the frontend

```bash
cd frontend
npm run dev          # serves http://localhost:5173
```

The Vite dev server proxies `/api` and `/health` to the backend on port 8000, so the
dashboard uses same-origin relative URLs with no CORS configuration required in development.

### Environment variables

All backend configuration is environment-driven (a `.env` file at the repository root or
`backend/.env` is also honored). See `backend/.env.example`.

| Variable | Default | Purpose |
|----------|---------|---------|
| `ANTHROPIC_API_KEY` | *(empty)* | Enables LLM-as-judge answer scoring and live generation |
| `RAG_EVAL_LLM_MODEL` | `claude-sonnet-4-6` | Model used for LLM scoring / generation |
| `RAG_EVAL_STORAGE_DIR` | `./data/runs` | Where run results are persisted |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `RAG_EVAL_CORS_ORIGINS` | `localhost:3000,localhost:5173` | Allowed browser origins for the API |

---

## 4. Using the dashboard

1. Open **http://localhost:5173** and select **Upload**.
2. Provide a dataset by either:
   - clicking **Load sample** for a ready-to-run example, or
   - pasting JSON / JSONL / CSV into the text area, or
   - clicking **Choose file** to upload a `.json`, `.jsonl`, or `.csv` file.
3. Click **Validate** to confirm the dataset parses and see the case count.
4. Configure the run:
   - **Dataset name** — a human-readable label for the run.
   - **K values** — comma-separated cutoffs for Recall@K / Precision@K / NDCG@K (e.g. `1, 3, 5, 10`).
   - **Answer scoring** — `ground_truth` (token-F1) or `llm` (Claude judge).
5. Click **Run evaluation**. You are redirected to the dashboard for the new run.

On the dashboard you can:

- Read the **summary cards** (Recall@K, Precision@K, MRR, NDCG@K, correctness, failure rate,
  latency, estimated cost).
- Track **metric trends** across runs (populated once you have two or more runs).
- Inspect **breakdowns by topic and difficulty**.
- Review **failure analysis** with per-query root causes.
- Expand any row in the **detailed results table** to see the expected answer, generated
  answer, and the ranked retrieved documents.
- **Export** the run as JSON, CSV, or HTML from the top-right controls.

---

## 5. Dataset formats

A dataset is a set of **test cases**. Each case has a required `query`; all other fields are
optional but unlock more metrics when present.

| Field | Type | Description |
|-------|------|-------------|
| `query` | string (required) | The user question. |
| `expected_answer` | string | Ground-truth answer, used for token-F1 correctness. |
| `relevant_docs` | array | The known-relevant documents. Each item is `{ "id", "text", "relevance_score" }` (graded relevance). Documents with `relevance_score` of 0 are treated as non-relevant. |
| `retrieved_docs` | array | What your pipeline retrieved: `{ "id", "score" }`, highest score first. If present, retrieval is scored **offline** from these. |
| `generated_answer` | string | Your pipeline's answer. If present, it is scored as-is. |
| `metadata` | object | Free-form; `topic` and `difficulty` drive the breakdown charts. |

> **Two modes of operation.** If a case includes `retrieved_docs`, the suite scores retrieval
> directly against them. If it does not, the built-in TF-IDF retriever ranks the case's
> `relevant_docs` text to produce a retrieval ordering — so the suite works for both live
> pipeline outputs and fixed golden sets.

### JSON

An object with a `test_cases` array (a bare array of cases is also accepted):

```json
{
  "dataset_name": "quickstart_sample",
  "test_cases": [
    {
      "query": "What are the risks of RAG hallucination?",
      "expected_answer": "RAG systems hallucinate when retrieval fails or the model invents information.",
      "relevant_docs": [
        { "id": "doc_001", "text": "RAG hallucination happens when retrieval returns irrelevant context.", "relevance_score": 1.0 }
      ],
      "metadata": { "topic": "RAG_Safety", "difficulty": "medium" },
      "retrieved_docs": [ { "id": "doc_001", "score": 0.9 }, { "id": "doc_9", "score": 0.4 } ],
      "generated_answer": "RAG systems hallucinate when retrieval fails or the model invents information."
    }
  ]
}
```

### JSONL

One JSON object per line (each line is a single test case):

```
{"query": "What is NDCG?", "expected_answer": "A ranking metric.", "relevant_docs": [{"id": "d1", "text": "NDCG measures ranking quality."}]}
{"query": "What is MRR?", "expected_answer": "Mean reciprocal rank.", "relevant_docs": [{"id": "d2", "text": "MRR is the mean of reciprocal ranks."}]}
```

### CSV

A header row with a required `query` column. Recognized columns: `query`,
`expected_answer`, `relevant_docs`, `topic`, `difficulty`. The `relevant_docs` cell may be a
JSON array or a simple `|`- or `,`-delimited list of document IDs.

```csv
query,expected_answer,relevant_docs,topic,difficulty
"What is NDCG?","A ranking metric.","doc_1|doc_2",Metrics,easy
"What is MRR?","Mean reciprocal rank.","doc_3",Metrics,easy
```

---

## 6. Configuration reference

Configuration is expressed as an `EvaluationConfig`. In the dashboard it is set through the
form; via the API it is the `config` object; via the CLI it is a YAML file passed with
`--config`. Unknown fields are rejected.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `k_values` | list of int | `[1, 3, 5, 10]` | Cutoffs for Recall@K / Precision@K / NDCG@K. |
| `top_k` | int | `10` | Documents the retriever returns (auto-raised to the largest K). |
| `similarity_threshold` | float | `0.0` | Minimum retriever score to keep a document. |
| `answer_scoring` | `ground_truth` \| `llm` | `ground_truth` | How answer correctness is judged. |
| `llm_model` | string | `claude-sonnet-4-6` | Model for LLM scoring / generation. |
| `max_retries` | int | `3` | API retry attempts for LLM calls. |
| `failure_recall_threshold` | float | `0.5` | A case is flagged as a failure when its best Recall@K falls below this value. |

Example `config.yaml`:

```yaml
k_values: [1, 3, 5, 10]
top_k: 10
answer_scoring: ground_truth
failure_recall_threshold: 0.5
```

---

## 7. Answer scoring modes

- **`ground_truth` (default).** Deterministic token-F1 overlap between `generated_answer`
  and `expected_answer`. Fast, free, and fully reproducible — ideal for CI.
- **`llm` (Claude-as-judge).** Uses the Anthropic API to judge answer correctness with
  retry/backoff. Requires `ANTHROPIC_API_KEY`. **If the key is absent, the suite degrades
  gracefully to token-F1** rather than failing the run.

---

## 8. Metric reference

| Metric | Meaning |
|--------|---------|
| **Recall@K** | Fraction of relevant documents that appear in the top-K retrieved. |
| **Precision@K** | Fraction of the top-K retrieved documents that are relevant. |
| **MRR** | Mean reciprocal rank of the first relevant document — rewards putting a relevant doc first. |
| **NDCG@K** | Normalized discounted cumulative gain; rewards correct ordering with graded relevance. Validated against scikit-learn. |
| **Correctness** | Answer quality: token-F1 vs. ground truth, or Claude-as-judge (0–1). |
| **Latency** | Per-case processing time in milliseconds. |
| **Estimated cost** | Approximate token cost when LLM scoring/generation is used. |

**Failure definition.** A case is marked a failure when its best Recall@K across the
configured `k_values` is below `failure_recall_threshold` (default 0.5). Failures surface in
the dashboard's failure-analysis panel with a root-cause label.

---

## 9. Command-line interface

After `pip install -e .`, the `rag-eval` command is available (equivalently,
`python -m backend.cli`).

```bash
rag-eval --dataset tests/sample_dataset.json --config config.yaml
```

| Flag | Description |
|------|-------------|
| `--dataset PATH` | **(required)** Path to a `.json` / `.jsonl` / `.csv` dataset. |
| `--config PATH` | YAML config for `EvaluationConfig`. |
| `--name NAME` | Human-readable dataset name for the run. |
| `--live` | Use the Claude API for live answer generation. |
| `--export {json,csv,html}` | Export the run in the given format. |
| `--out PATH` | Write the export to a file (default: stdout). |
| `--no-store` | Do not persist the run to history. |

**Examples**

```bash
# Print a summary to the terminal only
rag-eval --dataset tests/sample_dataset.json --no-store

# Produce a shareable HTML report
rag-eval --dataset data.csv --export html --out report.html

# Run with a custom configuration
rag-eval --dataset data.jsonl --config config.yaml --name "nightly-eval"
```

**Exit codes** — `0` success; `2` for input or configuration errors (missing dataset,
malformed config, an unrunnable pipeline). This makes the CLI safe to gate a CI job on.

---

## 10. REST API

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `POST` | `/api/evaluate` | Run an evaluation on a submitted dataset. |
| `GET` | `/api/results/{run_id}` | Retrieve a stored run. |
| `GET` | `/api/history` | List evaluation runs. |
| `GET` / `POST` | `/api/export/{run_id}` | Export a run as JSON / CSV / HTML. |
| `GET` | `/api/metrics/definitions` | Metric definitions and formulas. |

**Run an evaluation**

```bash
curl -X POST http://localhost:8000/api/evaluate \
  -H "Content-Type: application/json" \
  -d '{
        "dataset_name": "smoke",
        "test_cases": [
          { "query": "What is NDCG?",
            "expected_answer": "A ranking metric.",
            "relevant_docs": [{ "id": "d1", "text": "NDCG measures ranking quality." }] }
        ],
        "config": { "k_values": [1, 3, 5], "answer_scoring": "ground_truth" }
      }'
```

**Export the resulting run**

```bash
curl "http://localhost:8000/api/export/<run_id>?format=html" -o report.html
```

---

## 11. Exports

| Format | Best for | Notes |
|--------|----------|-------|
| **JSON** | Automation, archival | Full, lossless run payload. |
| **CSV** | Spreadsheet analysis | One row per case with flattened per-K metrics. |
| **HTML** | Sharing with stakeholders | Standalone report with inline SVG charts — no external assets. |

Exports are available from the dashboard (top-right buttons), the API
(`/api/export/{run_id}`), and the CLI (`--export`).

---

## 12. Continuous integration

Because answer scoring defaults to deterministic token-F1 and the CLI returns a non-zero exit
code on failure, evaluations can gate a pipeline. Example GitHub Actions step:

```yaml
- name: RAG evaluation
  run: |
    pip install -e .
    rag-eval --dataset eval/golden_set.json --config eval/config.yaml --no-store
```

To enforce a quality bar, run the evaluation, export JSON, and assert thresholds in a short
script (e.g. fail the job if `failure_rate` exceeds a budget or `mean_correctness` drops below
target).

---

## 13. Troubleshooting

| Symptom | Cause / resolution |
|---------|--------------------|
| Dashboard shows "Failed to load" | The backend is not running on port 8000. Start it with `uvicorn backend.app:app --reload --port 8000`. |
| "Metric trends" panel is empty | Trends need at least two runs; run another evaluation. |
| All cases fail with an empty-corpus error | A CSV/minimal dataset carried no document text for the built-in retriever. Provide `retrieved_docs`, or include `text` in `relevant_docs`. |
| LLM scoring behaves like token-F1 | `ANTHROPIC_API_KEY` is not set; the suite intentionally falls back to token-F1. |
| `rag-eval: command not found` | Run `pip install -e .` in the active virtual environment, or use `python -m backend.cli`. |

---

For the project overview, architecture, and screenshots, see the [README](../README.md).
