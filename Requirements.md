# RAG Evaluation Suite – Requirements Document

**Project Name:** RAG Evaluation Suite  
**Owner:** Anoop Nair  
**Timeline:** 2–3 weeks (MVP)  
**Scope:** Open-source toolkit for measuring and improving RAG system quality  
**Target Audience:** AI product teams, RAG practitioners, enterprises building LLM applications

---

## Executive Summary

A lightweight, extensible toolkit to evaluate retrieval-augmented generation (RAG) systems across multiple dimensions: retrieval quality, ranking accuracy, relevance, and end-to-end correctness. Includes CLI tools, visualization dashboard, and test harness. Positioned as the production-grade standard for RAG evaluation.

---

## 1. Core Goals

- **MVP Deliverable:** Functional evaluation framework that teams can integrate into their CI/CD pipeline
- **Portfolio Impact:** Demonstrate mastery of RAG systems, evaluation methodologies, and product-grade tooling
- **Market Position:** Address the fragmented RAG evaluation landscape—provide a unified, opinionated approach
- **Extensibility:** Foundation for future commercial or enterprise variants

---

## 2. Functional Requirements

### 2.1 Core Evaluation Metrics

#### Retrieval Metrics
- **Recall@K** (K=1,3,5,10): Proportion of relevant documents retrieved in top-K results
- **Precision@K**: Proportion of retrieved documents that are relevant
- **MRR (Mean Reciprocal Rank)**: Average rank position of the first relevant document
- **NDCG@K (Normalized Discounted Cumulative Gain)**: Quality-weighted ranking metric

#### Ranking & Relevance Metrics
- **BERTScore**: Semantic similarity between retrieved text and ground truth
- **Cosine Similarity**: Vector-based relevance scoring
- **LLM Relevance Score** (Claude API): Binary/multi-class relevance judgment via LLM

#### End-to-End Metrics
- **Answer Correctness** (ground truth comparison): Did the RAG system produce the correct answer?
- **Latency Tracking**: Query-to-response time per retrieval operation
- **Cost Tracking**: API calls and token usage during evaluation

### 2.2 Input & Test Data Format

**Supported Test Dataset Formats:**
- CSV: Questions, expected answers, source documents
- JSON: Structured test cases with metadata (topic, difficulty, etc.)
- JSONL: Streaming format for large datasets

**Test Case Structure (Minimal):**
```json
{
  "query": "What are the risks of RAG hallucination?",
  "expected_answer": "RAG systems hallucinate when retrieval fails or the model invents information.",
  "relevant_docs": [
    {"id": "doc_001", "text": "...", "relevance_score": 1.0},
    {"id": "doc_002", "text": "...", "relevance_score": 0.8}
  ],
  "metadata": {
    "topic": "RAG_Safety",
    "difficulty": "medium"
  }
}
```

### 2.3 Evaluation Engine

**Core Workflow:**
1. Load test dataset
2. Execute RAG pipeline (retrieve documents, generate answer)
3. Score retrieval quality (Recall, Precision, NDCG, BERTScore)
4. Score answer quality (LLM-based or ground truth comparison)
5. Aggregate results by topic/difficulty/custom groupings
6. Export metrics and visualizations

**Configurable RAG Pipeline:**
- Custom retrieval function (support local embeddings + API-based)
- Custom LLM generator (default: Claude API, support OpenAI, local models)
- Tunable retrieval parameters (top-K, similarity threshold)

### 2.4 Visualization & Reporting

**Dashboard (React, single-page app):**
- Metric summary cards (Recall, Precision, MRR, NDCG, latency)
- Metric trends over evaluation runs (time-series chart)
- Breakdown by topic/difficulty (grouped bar charts)
- Failure analysis: Show queries where retrieval failed with root cause
- Detailed result table: Query, expected answer, retrieved answer, scores

**Export Options:**
- JSON: Full evaluation results + metadata
- CSV: Summary metrics for spreadsheet analysis
- HTML Report: Standalone evaluation report with charts (shareable)

---

## 3. Technical Architecture

### 3.1 Tech Stack

**Backend:**
- Python 3.10+
- FastAPI (lightweight API for evaluation execution)
- Pydantic (data validation)
- numpy, pandas (metric computation)
- scikit-learn (BERTScore, similarity scoring)
- sentence-transformers (embedding model for local BERTScore)

**Frontend:**
- React 18
- TypeScript
- Recharts (visualization)
- Tailwind CSS (styling)

**Data:**
- SQLite or JSON file storage (evaluation history)
- Support loading test data from local files or cloud storage (optional Phase 2)

**APIs:**
- Anthropic Claude API (evaluation + answer scoring)
- OpenAI API (optional fallback for embeddings)

### 3.2 Project Structure

```
rag-evaluation-suite/
├── backend/
│   ├── app.py                          # FastAPI app
│   ├── evaluation/
│   │   ├── metrics.py                  # Core metric implementations
│   │   ├── retriever.py                # RAG retrieval interface
│   │   ├── generator.py                # LLM answer generation
│   │   └── evaluator.py                # Main orchestration
│   ├── models/
│   │   └── schemas.py                  # Pydantic schemas
│   ├── api/
│   │   └── routes.py                   # API endpoints
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── MetricSummary.tsx
│   │   │   ├── MetricChart.tsx
│   │   │   ├── FailureAnalysis.tsx
│   │   │   └── ResultsTable.tsx
│   │   ├── pages/
│   │   │   ├── Dashboard.tsx
│   │   │   └── Upload.tsx
│   │   ├── App.tsx
│   │   └── index.tsx
│   ├── package.json
│   └── tailwind.config.js
├── tests/
│   ├── test_metrics.py
│   ├── test_evaluator.py
│   └── sample_dataset.json
├── docs/
│   ├── README.md
│   ├── QUICKSTART.md
│   └── API.md
└── docker-compose.yml
```

### 3.3 API Endpoints (Backend)

| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | `/api/evaluate` | Submit test dataset and run evaluation |
| GET | `/api/results/{run_id}` | Retrieve evaluation results |
| GET | `/api/history` | List all evaluation runs |
| POST | `/api/export/{run_id}` | Export results as JSON/CSV/HTML |
| GET | `/api/metrics/definitions` | Get metric definitions and formulas |

---

## 4. Non-Functional Requirements

### 4.1 Performance
- Evaluation of 100-question dataset: < 5 minutes (with batched API calls)
- Dashboard loads within 2 seconds
- Support datasets up to 10,000 test cases

### 4.2 Reliability
- Graceful error handling for API failures (retry with exponential backoff)
- Evaluation state persistence (resume interrupted runs)
- Clear error messages for misconfigured pipelines

### 4.3 Extensibility
- Plugin-style interface for custom metrics
- Custom retriever/generator support via class inheritance
- Configuration file (.yaml) for test runs

### 4.4 Documentation
- Quick-start guide (5 min setup)
- Example notebook (Jupyter) with annotated RAG evaluation workflow
- API documentation (auto-generated from FastAPI)

---

## 5. MVP Scope (Weeks 1–2)

### Must-Have Features
1. **Evaluation Engine:** Recall@K, Precision@K, NDCG@K, MRR
2. **Answer Scoring:** LLM-based correctness via Claude API
3. **Dashboard:** Summary cards, metric charts, failure analysis
4. **Test Data:** CSV/JSON input support
5. **Export:** JSON results export
6. **CLI:** `rag-eval --dataset test.json --config config.yaml`

### Nice-to-Have Features (Defer to Phase 2)
- BERTScore integration
- Multi-run comparison UI
- Cloud storage integration (S3, GCS)
- Docker containerization for easy deployment
- GitHub Actions CI/CD template

---

## 6. Success Criteria

- ✅ Framework evaluates a sample RAG system in < 5 minutes
- ✅ Metrics match published benchmarks (NDCG formula validated against sklearn)
- ✅ Dashboard renders all metrics clearly and is intuitive
- ✅ Code is well-documented and extensible (clear interfaces for custom metrics)
- ✅ README + quickstart guide allows new user to run evaluation in 10 minutes
- ✅ Open-source (GitHub public repo with MIT/Apache 2.0 license)

---

## 7. Portfolio & Positioning

**GitHub README positioning:**
> "Production-grade evaluation toolkit for RAG systems. Measure retrieval quality, ranking accuracy, and end-to-end correctness with standard metrics. Built for AI product teams who demand rigor."

**Thought Leadership Angle:**
- Blog post: "Why RAG Evaluation Matters: Metrics That Actually Predict Production Performance"
- LinkedIn post linking to GitHub + technical deep-dive on metric selection

**Future Commercialization Path (Phase 2+):**
- Enterprise dashboard (team collaboration, centralized results)
- Real-time monitoring for production RAG systems
- Custom metric marketplace / plugin ecosystem

---

## 8. Dependencies & Configuration

### Required API Keys
- `ANTHROPIC_API_KEY` (Claude API for evaluation scoring)

### Environment Variables (`.env`)
```
ANTHROPIC_API_KEY=sk-...
DATABASE_URL=sqlite:///rag_eval.db
LOG_LEVEL=INFO
```

### Python Dependencies
- anthropic
- fastapi, uvicorn
- pydantic
- pandas, numpy
- scikit-learn
- sentence-transformers (optional, for BERTScore)
- pytest (testing)

---

## 9. Deliverables

By end of Week 2–3:
1. ✅ GitHub repository (public)
2. ✅ README with quick-start (tested)
3. ✅ Backend API (runnable locally)
4. ✅ React dashboard (functional)
5. ✅ Sample evaluation run + results
6. ✅ Unit tests for metrics (pytest)
7. ✅ Example notebook showing end-to-end RAG evaluation

---

## 10. Known Constraints & Assumptions

- **LLM API costs:** Evaluation runs will consume Anthropic API tokens. Budget tracking built into metrics.
- **Local embeddings:** Default to sentence-transformers (CPU-friendly). GPU optional for speed.
- **Test data quality:** Assumes ground truth labels are accurate. No automated validation of test dataset quality.
- **Scale:** MVP designed for 100–1000 test cases. Enterprise scale (10k+) may require cloud backend.

---

## 11. References & Related Work

- **HuggingFace RAGAS:** Existing RAG evaluation framework (inspect for metric design)
- **MLflow:** Evaluation logging inspiration
- **Weights & Biases:** Dashboard UX reference
- **NDCG formula:** https://en.wikipedia.org/wiki/Discounted_cumulative_gain

---

**Document Version:** 1.0  
**Last Updated:** 2026-08-22  
**Status:** Ready for Development
