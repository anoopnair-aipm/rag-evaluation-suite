"""Tests for the command-line entry point (Requirements 5.6 — CLI).

Exercises the full main() surface: summary output, the three export formats,
writing to a file vs. stdout, history persistence, and the error/exit-code
contract for bad inputs (missing dataset, malformed config).
"""

from __future__ import annotations

import json

import pytest

from backend import config
from backend.cli import build_parser, main
from backend.storage.run_store import RunStore


@pytest.fixture
def isolated_storage(tmp_path, monkeypatch):
    """Point the CLI's settings at a temp storage dir and reset the cache."""
    store_dir = tmp_path / "runs"
    monkeypatch.setenv("RAG_EVAL_STORAGE_DIR", str(store_dir))
    config.get_settings.cache_clear()
    yield store_dir
    config.get_settings.cache_clear()


def test_parser_requires_dataset():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_run_prints_summary_without_storing(sample_dataset_path, capsys):
    code = main(["--dataset", sample_dataset_path, "--no-store"])
    assert code == 0
    out = capsys.readouterr().out
    assert "Recall@K" in out
    assert "Failure rate" in out
    assert "Saved to history" not in out


def test_export_json_to_stdout(sample_dataset_path, capsys):
    code = main(["--dataset", sample_dataset_path, "--no-store", "--export", "json"])
    assert code == 0
    out = capsys.readouterr().out
    # The printed report body is valid JSON containing the run payload.
    start = out.index("{")
    payload = json.loads(out[start:])
    assert payload["summary"]["num_cases"] == 4


def test_export_csv_to_file(sample_dataset_path, tmp_path, capsys):
    out_file = tmp_path / "report.csv"
    code = main(
        ["--dataset", sample_dataset_path, "--no-store", "--export", "csv", "--out", str(out_file)]
    )
    assert code == 0
    assert out_file.exists()
    text = out_file.read_text(encoding="utf-8")
    assert text.splitlines()[0].startswith("case_id,query")
    assert f"Exported csv -> {out_file}" in capsys.readouterr().out


def test_export_html_to_file(sample_dataset_path, tmp_path):
    out_file = tmp_path / "report.html"
    code = main(
        ["--dataset", sample_dataset_path, "--no-store", "--export", "html", "--out", str(out_file)]
    )
    assert code == 0
    assert out_file.read_text(encoding="utf-8").lstrip().startswith("<!doctype html>")


def test_run_persists_to_history(sample_dataset_path, isolated_storage, capsys):
    code = main(["--dataset", sample_dataset_path, "--name", "cli_run"])
    assert code == 0
    assert "Saved to history" in capsys.readouterr().out
    history = RunStore(str(isolated_storage)).list_history()
    assert len(history) == 1
    assert history[0].dataset_name == "cli_run"


def test_missing_dataset_returns_exit_code_2(tmp_path):
    missing = tmp_path / "does_not_exist.json"
    assert main(["--dataset", str(missing), "--no-store"]) == 2


def test_malformed_config_returns_exit_code_2(sample_dataset_path, tmp_path):
    bad_config = tmp_path / "config.yaml"
    bad_config.write_text("- just\n- a\n- list\n", encoding="utf-8")  # not a mapping
    code = main(["--dataset", sample_dataset_path, "--config", str(bad_config), "--no-store"])
    assert code == 2
