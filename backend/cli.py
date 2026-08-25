"""Command-line entry point for the RAG Evaluation Suite (Requirements 5).

Usage:
    python -m backend.cli --dataset tests/sample_dataset.json
    python -m backend.cli --dataset data.csv --config config.yaml --export html --out report.html

A ``config.yaml`` (Requirements 4.3) may set any EvaluationConfig field, e.g.::

    k_values: [1, 3, 5, 10]
    top_k: 10
    answer_scoring: ground_truth
    failure_recall_threshold: 0.5
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Optional

from .config import configure_logging, get_settings
from .evaluation.dataset import load_dataset
from .evaluation.pipeline import build_evaluator
from .models.schemas import EvaluationConfig, ExportFormat
from .reporting.export import export_run
from .storage.run_store import RunStore

logger = logging.getLogger(__name__)


def _load_config(path: Optional[str]) -> EvaluationConfig:
    if not path:
        return EvaluationConfig()
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("PyYAML is required to read --config; install it or omit --config") from exc
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"config file {path} must contain a mapping")
    return EvaluationConfig.model_validate(data)


def _print_summary(run) -> None:
    s = run.summary
    k_values = run.config.k_values
    print(f"\nRun {run.run_id}  ({s.num_cases} cases, {run.dataset_name or 'unnamed'})")
    print("-" * 56)
    print("  Recall@K:    " + "  ".join(f"@{k}={s.retrieval.recall_at_k.get(k, 0):.3f}" for k in k_values))
    print("  Precision@K: " + "  ".join(f"@{k}={s.retrieval.precision_at_k.get(k, 0):.3f}" for k in k_values))
    print("  NDCG@K:      " + "  ".join(f"@{k}={s.retrieval.ndcg_at_k.get(k, 0):.3f}" for k in k_values))
    print(f"  MRR:              {s.retrieval.mrr:.3f}")
    print(f"  Mean correctness: {s.mean_correctness:.3f}")
    print(f"  Failure rate:     {s.failure_rate * 100:.1f}%  ({s.num_failures}/{s.num_cases})")
    print(f"  Mean latency:     {s.mean_latency_ms:.1f} ms")
    if s.total_cost.usd_cost:
        print(f"  Est. cost:        ${s.total_cost.usd_cost:.4f}")
    print("-" * 56)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rag-eval", description="Evaluate a RAG system.")
    p.add_argument("--dataset", required=True, help="Path to dataset (.json/.jsonl/.csv)")
    p.add_argument("--config", help="Optional YAML config for EvaluationConfig")
    p.add_argument("--name", help="Human-readable dataset name for the run")
    p.add_argument("--live", action="store_true", help="Use Claude API for live answer generation")
    p.add_argument("--export", choices=[f.value for f in ExportFormat], help="Export format")
    p.add_argument("--out", help="Write export to this file (default: stdout)")
    p.add_argument("--no-store", action="store_true", help="Do not persist the run to history")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)

    try:
        cases = load_dataset(args.dataset)
        config = _load_config(args.config)
    except (OSError, ValueError, SystemExit) as exc:
        logger.error("Failed to load inputs: %s", exc)
        return 2

    settings = get_settings()
    try:
        evaluator = build_evaluator(
            cases,
            config,
            api_key=settings.anthropic_api_key or None,
            force_live_generation=args.live,
        )
        run = evaluator.evaluate(cases, dataset_name=args.name or args.dataset)
    except ValueError as exc:
        logger.error("Cannot run evaluation: %s", exc)
        return 2
    _print_summary(run)

    if not args.no_store:
        RunStore(settings.storage_dir).save(run)
        print(f"Saved to history: {run.run_id}")

    if args.export:
        body = export_run(run, ExportFormat(args.export))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(body)
            print(f"Exported {args.export} -> {args.out}")
        else:
            print(body)

    return 0


if __name__ == "__main__":
    sys.exit(main())
