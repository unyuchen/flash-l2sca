"""End-to-end tests for CLI (inline text, `.txt`, `.jsonl`, directory batching, CSV/JSON) and schema helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import pytest

from flash_l2sca import (
    COUNTS,
    INDICES,
    describe_measure,
    explain_tree_matches,
    parse_bracketed_tree,
)
from flash_l2sca.cli import main as cli_main


def test_describe_measure_counts_indices_and_invalid_key():
    w_desc = describe_measure("W")
    assert "[W]" in w_desc and "Words" in w_desc

    ct_desc = describe_measure("C/T")
    assert "[C/T]" in ct_desc and "C / T" in ct_desc

    with pytest.raises(KeyError):
        describe_measure("NOT_A_VALID_INDEX")


def test_explain_tree_matches_returns_readable_spans():
    tree = parse_bracketed_tree(
        "(ROOT (S (NP (DT The) (JJ rapid) (NN parser)) (VP (VBD succeeded)) (. .)))"
    )
    explained = explain_tree_matches(tree)
    assert len(explained["T1"]) == 1
    assert len(explained["C1"]) == 1
    assert len(explained["VP1"]) == 1
    assert len(explained["CN1"]) == 1
    assert "The rapid parser" in explained["CN1"][0]


def test_cli_empty_invocation_returns_error_code(capsys):
    rc = cli_main([])
    assert rc == 1
    captured = capsys.readouterr()
    assert "usage:" in captured.err.lower()


def test_cli_missing_file_returns_code_2(capsys):
    rc = cli_main(["/nonexistent/path/essay_missing_xyz.txt"])
    assert rc == 2
    captured = capsys.readouterr()
    assert "not found" in captured.err.lower()


def test_cli_inline_text_json_and_trees(capsys):
    rc = cli_main(["--text", "I went home because I was tired.", "--device", "cpu", "--trees"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["id"] == "inline"
    assert out["status"] == "ok"
    assert out["counts"]["T"] == 1
    assert out["counts"]["C"] == 2
    assert out["indices"]["C/T"] == 2.0
    assert len(out["trees"]) == 1


def test_cli_jsonl_to_csv_export(tmp_path: Path):
    jsonl_file = tmp_path / "sample.jsonl"
    jsonl_file.write_text(
        json.dumps({"id": "doc_coord", "text": "I went home, and I slept."}) + "\n"
        + json.dumps({"id": "doc_sub", "text": "I went home because I was tired."}) + "\n",
        encoding="utf-8",
    )
    csv_out = tmp_path / "scores.csv"
    rc = cli_main([str(jsonl_file), "--device", "cpu", "--format", "csv", "-o", str(csv_out)])
    assert rc == 0
    assert csv_out.is_file()

    with csv_out.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert list(rows[0].keys()) == ["Filename", *COUNTS, *INDICES]
    assert rows[0]["Filename"] == "doc_coord"
    assert float(rows[0]["C/T"]) == pytest.approx(1.0)
    assert rows[1]["Filename"] == "doc_sub"
    assert float(rows[1]["C/T"]) == pytest.approx(2.0)


def test_cli_directory_batch_expansion(tmp_path: Path):
    essays_dir = tmp_path / "student_essays"
    sub_dir = essays_dir / "week1"
    sub_dir.mkdir(parents=True)
    (sub_dir / "a_first.txt").write_text("She studied hard.", encoding="utf-8")
    (sub_dir / "b_second.txt").write_text("She studied hard because the exam was near.", encoding="utf-8")
    # Non-text files in the folder should be ignored cleanly
    (sub_dir / "notes.md").write_text("# Ignored markdown", encoding="utf-8")

    json_out = tmp_path / "dir_results.json"
    rc = cli_main([str(essays_dir), "--device", "cpu", "-o", str(json_out)])
    assert rc == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert [item["id"] for item in payload] == ["a_first.txt", "b_second.txt"]
    assert payload[0]["indices"]["C/T"] == pytest.approx(1.0)
    assert payload[1]["indices"]["C/T"] == pytest.approx(2.0)


def test_cli_csv_stdout_without_output_flag(capsys):
    rc = cli_main(["--text", "I went home, and I slept.", "--device", "cpu", "--format", "csv"])
    assert rc == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(lines) == 2
    assert lines[0].startswith("Filename,W,S,VP,C,T,DC,CT,CP,CN,MLS,")
