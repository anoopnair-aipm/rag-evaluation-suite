# RAG Evaluation Suite

**The production-grade standard for measuring retrieval-augmented generation quality.**

Teams shipping RAG systems are flying blind. They can see that an answer "looks right,"
but they cannot tell you whether retrieval surfaced the right evidence, whether ranking put
it in the right order, or whether last week's prompt change quietly regressed correctness.
The RAG Evaluation Suite closes that gap. It turns RAG quality into a measurable,
trend-able, shareable signal that engineering leaders can put on a dashboard and hold their
systems accountable to.

<p align="center">
  <img src="docs/screenshots/dashboard.png" alt="RAG Evaluation Suite dashboard" width="100%">
</p>

<p align="center">
  <em>One run, every dimension: retrieval quality, ranking accuracy, answer correctness,
  latency, cost, and failure root-cause — trended across your evaluation history.</em>
</p>

---

## Why this exists

Most teams evaluate RAG with a spreadsheet of hand-graded answers. That does not scale, it
is not reproducible, and it hides the two failure modes that matter most: **retrieval that
misses the evidence** and **ranking that buries it**. This suite was built to make RAG
evaluation a first-class engineering discipline:

- **Decision-grade metrics, not vibes.** Recall@K, Precision@K, MRR, and NDCG@K are
  computed with a transparent, tested implementation. NDCG is validated against
  scikit-learn so the numbers you report can withstand scrutiny.
- **Every run is reproducible and comparable.** Results are persisted, versioned, and
  trended, so a prompt change or a retriever swap produces a visible delta — not an
  argument.
- **Failures come with a root cause.** When a query underperforms, the suite tells you
  *why* (e.g. low recall below threshold), so teams fix the retriever instead of guessing.
- **Adopt it in any workflow.** A React dashboard for stakeholders, a REST API for
  automation, and a `rag-eval` CLI for CI — the same engine behind all three.

## What it measures

| Dimension | Metrics | Question it answers |
|-----------|---------|---------------------|
| **Retrieval quality** | Recall@K, Precision@K | Did we surface the relevant evidence? |
| **Ranking accuracy** | MRR, NDCG@K | Did we put the best evidence first? |
| **Answer correctness** | Token-F1 vs. ground truth, or Claude-as-judge | Is the generated answer actually right? |
| **Operational cost** | Latency, estimated token cost | Is it fast and affordable enough to ship? |
| **Failure analysis** | Threshold-based pass/fail + root cause | Where is it breaking, and why? |

## Platform at a glance

The suite is delivered as three interfaces over a single, decoupled evaluation engine, so
the metrics are identical whether a stakeholder clicks a button or CI runs a script.

```
                    ┌───────────────────────────────────────────────┐
                    │            Evaluation Engine (Python)          │
                    │  metrics · scoring · retriever · aggregation   │
                    │   pluggable retriever / generator interfaces   │
                    └───────────────────────────────────────────────┘
                          ▲                 ▲                 ▲
             ┌────────────┘                 │                 └────────────┐
     ┌───────────────┐            ┌──────────────────┐          ┌──────────────────┐
     │  React + TS   │            │   FastAPI REST   │          │   rag-eval CLI   │
     │   dashboard   │  ── HTTP ─▶│       API        │◀── HTTP ──│   (CI-friendly)  │
     │  (Recharts)   │            │  JSON persistence│          │  JSON/CSV/HTML   │
     └───────────────┘            └──────────────────┘          └──────────────────┘
```

- **Backend** — Python 3.10+, FastAPI, Pydantic v2, numpy, scikit-learn. Per-case error
  isolation, structured logging, and atomic JSON persistence.
- **Frontend** — React 18 + TypeScript (strict), Vite, Recharts, Tailwind CSS.
- **CLI** — `rag-eval`, packaged as a console entry point for local runs and CI gates.
- **Quality bar** — 57 automated tests covering metrics (incl. NDCG-vs-sklearn), the
  evaluator, the API, the CLI, and the exporters.

---

## Quickstart

### 1. Backend (evaluation engine + API)

```bash
# From the repository root
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt

# Launch the API on http://localhost:8000  (interactive docs at /docs)
uvicorn backend.app:app --reload --port 8000
```

### 2. Frontend (dashboard)

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173  (proxies /api to the backend)
```

Open **http://localhost:5173**, go to **Upload**, click **Load sample**, and press **Run
evaluation**. You will land on a fully populated dashboard.

### 3. CLI (optional, CI-friendly)

```bash
pip install -e .     # exposes the `rag-eval` command
rag-eval --dataset tests/sample_dataset.json --export html --out report.html
```

> Answer correctness defaults to deterministic token-F1 against ground truth. To enable the
> Claude-as-judge scorer, set `ANTHROPIC_API_KEY`; the suite degrades gracefully to token-F1
> if the key is absent.

A complete walkthrough — dataset formats, configuration, metric interpretation, exports, and
CI integration — lives in **[docs/USAGE.md](docs/USAGE.md)**.

---

## The workflow

### Submit a dataset

Paste or upload JSON, JSONL, or CSV. Cases that already carry `retrieved_docs` are scored
offline; cases with only `relevant_docs` text are run through a built-in TF-IDF retriever, so
the suite works whether you are evaluating a live pipeline or a fixed golden set.

<p align="center">
  <img src="docs/screenshots/upload.png" alt="Upload and configure an evaluation run" width="100%">
</p>

### Share a standalone report

Every run exports to **JSON** (lossless, for automation), **CSV** (for spreadsheet analysis),
and a **standalone HTML report** (charts inlined, no external assets) that can be emailed to a
stakeholder or attached to a release.

<p align="center">
  <img src="docs/screenshots/html-report.png" alt="Standalone shareable HTML report" width="100%">
</p>

---

## API surface

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `POST` | `/api/evaluate` | Run an evaluation on a submitted dataset |
| `GET` | `/api/results/{run_id}` | Retrieve a stored run |
| `GET` | `/api/history` | List evaluation runs (for trend charts) |
| `GET` / `POST` | `/api/export/{run_id}` | Export a run as JSON / CSV / HTML |
| `GET` | `/api/metrics/definitions` | Metric definitions and formulas |

Interactive OpenAPI documentation is available at `/docs` while the backend is running.

## Repository structure

```
backend/            FastAPI app, evaluation engine, storage, reporting
  ├─ evaluation/    metrics, retriever, generator, scoring, evaluator, pipeline
  ├─ models/        Pydantic schemas (the shared contract)
  ├─ api/           REST routes
  ├─ reporting/     JSON / CSV / HTML exporters
  └─ storage/       atomic JSON run store
frontend/           React + TypeScript dashboard (Vite, Recharts, Tailwind)
tests/              57 tests: metrics, evaluator, API, CLI, exporters
tools/              utilities (e.g. documentation screenshot capture)
docs/               usage guide and screenshots
```

## Testing

```bash
python -m pytest -q            # backend: 57 tests
cd frontend && npm run build   # frontend: strict typecheck + production build
```

## Roadmap

The current release is the MVP standard for single-pipeline evaluation. Planned next:

- **BERTScore** and embedding-based semantic correctness scoring
- **Multi-run comparison UI** for side-by-side A/B of retriever and prompt variants
- **Cloud persistence** (Postgres / object storage) and multi-tenant history
- **Containerized deployment** for one-command hosting

## License

Released under the [MIT License](LICENSE). Built to be adopted, extended, and made your own.
