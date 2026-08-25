"""Export evaluation runs to JSON / CSV / HTML (Requirements 2.4).

* JSON — full run payload (lossless).
* CSV  — one row per test case with flattened metrics (spreadsheet-friendly).
* HTML — standalone, shareable report with summary cards, per-K bar charts
         (inline SVG, no external assets), and a results table.

All functions return ``str`` so callers can stream, write to disk, or attach to
an HTTP response without touching the filesystem.
"""

from __future__ import annotations

import csv
import html
import io
import json
from typing import List

from ..models.schemas import EvaluationRun, ExportFormat

__all__ = ["export_run", "to_json", "to_csv", "to_html", "content_type_for"]

_CONTENT_TYPES = {
    ExportFormat.json: "application/json",
    ExportFormat.csv: "text/csv",
    ExportFormat.html: "text/html",
}


def content_type_for(fmt: ExportFormat) -> str:
    return _CONTENT_TYPES[fmt]


def export_run(run: EvaluationRun, fmt: ExportFormat) -> str:
    if fmt == ExportFormat.json:
        return to_json(run)
    if fmt == ExportFormat.csv:
        return to_csv(run)
    if fmt == ExportFormat.html:
        return to_html(run)
    raise ValueError(f"unsupported export format: {fmt}")


def to_json(run: EvaluationRun) -> str:
    return json.dumps(run.model_dump(mode="json"), ensure_ascii=False, indent=2)


def to_csv(run: EvaluationRun) -> str:
    k_values = run.config.k_values
    buf = io.StringIO()
    fieldnames = (
        ["case_id", "query", "topic", "difficulty", "expected_answer", "generated_answer"]
        + [f"recall@{k}" for k in k_values]
        + [f"precision@{k}" for k in k_values]
        + [f"ndcg@{k}" for k in k_values]
        + ["mrr", "correctness", "latency_ms", "is_failure", "failure_reason"]
    )
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for c in run.cases:
        row = {
            "case_id": c.case_id,
            "query": c.query,
            "topic": c.topic or "",
            "difficulty": c.difficulty or "",
            "expected_answer": c.expected_answer,
            "generated_answer": c.generated_answer,
            "mrr": round(c.retrieval.mrr, 4),
            "correctness": round(c.answer.correctness, 4),
            "latency_ms": round(c.cost.latency_ms, 2),
            "is_failure": c.is_failure,
            "failure_reason": c.failure_reason or "",
        }
        for k in k_values:
            row[f"recall@{k}"] = round(c.retrieval.recall_at_k.get(k, 0.0), 4)
            row[f"precision@{k}"] = round(c.retrieval.precision_at_k.get(k, 0.0), 4)
            row[f"ndcg@{k}"] = round(c.retrieval.ndcg_at_k.get(k, 0.0), 4)
        writer.writerow(row)
    return buf.getvalue()


def _bar_chart_svg(title: str, labels: List[str], values: List[float]) -> str:
    """Minimal inline SVG bar chart, values assumed in [0, 1]."""
    if not values:
        return ""
    width, height, pad = 320, 180, 30
    bar_w = (width - 2 * pad) / max(len(values), 1)
    bars = []
    for i, (label, val) in enumerate(zip(labels, values)):
        h = max(0.0, min(1.0, val)) * (height - 2 * pad)
        x = pad + i * bar_w
        y = height - pad - h
        bars.append(
            f'<rect x="{x + 4:.1f}" y="{y:.1f}" width="{bar_w - 8:.1f}" '
            f'height="{h:.1f}" fill="#4f46e5" rx="3"></rect>'
            f'<text x="{x + bar_w / 2:.1f}" y="{height - pad + 14:.1f}" '
            f'font-size="10" text-anchor="middle" fill="#555">{html.escape(label)}</text>'
            f'<text x="{x + bar_w / 2:.1f}" y="{y - 4:.1f}" font-size="10" '
            f'text-anchor="middle" fill="#333">{val:.2f}</text>'
        )
    return (
        f'<div class="chart"><h3>{html.escape(title)}</h3>'
        f'<svg width="{width}" height="{height}" role="img">'
        f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" '
        f'y2="{height - pad}" stroke="#ccc"></line>{"".join(bars)}</svg></div>'
    )


def to_html(run: EvaluationRun) -> str:
    s = run.summary
    k_values = run.config.k_values

    cards = [
        ("Cases", str(s.num_cases)),
        ("Failure rate", f"{s.failure_rate * 100:.1f}%"),
        ("MRR", f"{s.retrieval.mrr:.3f}"),
        ("Mean correctness", f"{s.mean_correctness:.3f}"),
        ("Mean latency", f"{s.mean_latency_ms:.0f} ms"),
        ("Est. cost", f"${s.total_cost.usd_cost:.4f}"),
    ]
    cards_html = "".join(
        f'<div class="card"><div class="card-value">{html.escape(v)}</div>'
        f'<div class="card-label">{html.escape(label)}</div></div>'
        for label, v in cards
    )

    charts_html = (
        _bar_chart_svg("Recall@K", [f"@{k}" for k in k_values],
                       [s.retrieval.recall_at_k.get(k, 0.0) for k in k_values])
        + _bar_chart_svg("Precision@K", [f"@{k}" for k in k_values],
                         [s.retrieval.precision_at_k.get(k, 0.0) for k in k_values])
        + _bar_chart_svg("NDCG@K", [f"@{k}" for k in k_values],
                         [s.retrieval.ndcg_at_k.get(k, 0.0) for k in k_values])
    )

    def _row(c) -> str:
        cls = ' class="fail"' if c.is_failure else ""
        return (
            f"<tr{cls}><td>{html.escape(c.query)}</td>"
            f"<td>{html.escape(c.topic or '')}</td>"
            f"<td>{c.retrieval.recall_at_k.get(k_values[-1], 0.0):.2f}</td>"
            f"<td>{c.retrieval.mrr:.2f}</td>"
            f"<td>{c.answer.correctness:.2f}</td>"
            f"<td>{c.cost.latency_ms:.0f}</td>"
            f"<td>{html.escape(c.failure_reason or '')}</td></tr>"
        )

    rows_html = "".join(_row(c) for c in run.cases)
    last_k = k_values[-1]

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG Evaluation Report — {html.escape(run.run_id)}</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 2rem;
         color: #1f2937; background: #f9fafb; }}
  h1 {{ font-size: 1.5rem; }} .muted {{ color: #6b7280; font-size: .85rem; }}
  .cards {{ display: flex; flex-wrap: wrap; gap: 1rem; margin: 1.5rem 0; }}
  .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 10px;
          padding: 1rem 1.25rem; min-width: 120px; box-shadow: 0 1px 2px rgba(0,0,0,.04); }}
  .card-value {{ font-size: 1.5rem; font-weight: 700; color: #4f46e5; }}
  .card-label {{ font-size: .8rem; color: #6b7280; margin-top: .25rem; }}
  .charts {{ display: flex; flex-wrap: wrap; gap: 1.5rem; }}
  .chart {{ background:#fff; border:1px solid #e5e7eb; border-radius:10px; padding:1rem; }}
  table {{ border-collapse: collapse; width: 100%; background:#fff; margin-top:1rem; }}
  th, td {{ border-bottom: 1px solid #e5e7eb; padding: .5rem .6rem; text-align: left;
           font-size: .85rem; }}
  th {{ background:#f3f4f6; }} tr.fail td {{ background: #fef2f2; }}
</style></head>
<body>
  <h1>RAG Evaluation Report</h1>
  <div class="muted">Run <code>{html.escape(run.run_id)}</code> ·
    {html.escape(run.dataset_name or 'unnamed dataset')} ·
    {html.escape(run.created_at.isoformat())} · scoring:
    {html.escape(run.config.answer_scoring.value)}</div>
  <div class="cards">{cards_html}</div>
  <div class="charts">{charts_html}</div>
  <h2>Results</h2>
  <table><thead><tr><th>Query</th><th>Topic</th><th>Recall@{last_k}</th>
    <th>MRR</th><th>Correctness</th><th>Latency (ms)</th><th>Failure</th></tr></thead>
    <tbody>{rows_html}</tbody></table>
  <p class="muted">Generated by RAG Evaluation Suite.</p>
</body></html>"""
