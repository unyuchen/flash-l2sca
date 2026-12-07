"""Unit tests for fine-grained diagnostics (subcounts, spans, sentence dispersion) and streaming corpus utilities."""

from __future__ import annotations

import io
import json
from pathlib import Path
import pytest

from flash_l2sca import (
    FlashL2SCA,
    analyze_bracketed_trees,
    describe_measure,
    detokenize_leaves,
    format_progress_bar,
    iter_corpus,
    make_hf_map_fn,
    results_to_dataframe,
    results_to_records,
    stream_jsonl,
)
from flash_l2sca.cli import main as cli_main


def test_detokenize_leaves_handles_clitics_quotes_parens_and_hyphens():
    tokens = [
        "``",
        "State",
        "-",
        "of",
        "-",
        "the",
        "-",
        "art",
        "''",
        "-LRB-",
        "2026",
        "-RRB-",
        "does",
        "n't",
        "fail",
        ".",
    ]
    assert detokenize_leaves(tokens) == '"State-of-the-art" (2026) doesn\'t fail.'
    assert detokenize_leaves([]) == ""


def test_describe_measure_supports_subrules():
    cn1 = describe_measure("CN1")
    assert "[CN1]" in cn1 and "NP !> NP" in cn1
    vp2 = describe_measure("VP2")
    assert "[VP2]" in vp2 and "SQ !< VP" in vp2


def test_diagnostics_on_bracketed_trees_and_engine(cpu_engine: FlashL2SCA):
    t1 = "(ROOT (S (NP (DT The) (JJ fast) (NN model)) (VP (VBD ran)) (. .)))"
    t2 = (
        "(ROOT (S (SBAR (IN Although) (S (NP (PRP it)) (VP (VBD rained)))) "
        "(, ,) (NP (PRP we)) (VP (VBD continued) (NP (DT the) (JJ careful) (NN study))) (. .)))"
    )
    res_trees = analyze_bracketed_trees(
        [t1, t2],
        include_subcounts=True,
        include_spans=True,
        include_sentences=True,
        include_trees=True,
    )
    assert res_trees.subcounts["CN1"] == 2
    assert res_trees.spans["DC"] == ["Although it rained"]
    assert len(res_trees.sentences) == 2
    assert res_trees.sentence_dispersion["W_cv"] > 0.2

    as_dict = res_trees.to_dict()
    assert {"subcounts", "spans", "subspans", "sentences", "sentence_dispersion", "trees"}.issubset(as_dict)
    slim_dict = res_trees.to_dict(include_spans=False, include_sentences=False, include_trees=False)
    assert "spans" not in slim_dict and "sentences" not in slim_dict and "trees" not in slim_dict

    res_eng = cpu_engine.analyze_text(
        "Short sentence. When fuel prices jump sharply, supermarkets pass higher transport costs to families.",
        include_subcounts=True,
        include_spans=True,
        include_sentences=True,
    )
    assert len(res_eng.sentences) == 2
    assert len(res_eng.spans["DC"]) == 1
    assert res_eng.sentence_dispersion["W_std"] > 3.0


def test_progress_bar_formatting_known_and_unknown_totals():
    known = format_progress_bar(50, 100, 2.0, width=10)
    assert "50.0%" in known and "25.0 docs/s" in known
    ascii_bar = format_progress_bar(50, 100, 2.0, width=10, ascii_only=True)
    assert "[#####-----]" in ascii_bar
    unknown = format_progress_bar(250, None, 5.0, width=10)
    assert "250 docs" in unknown and "Elapsed" in unknown


def test_iter_corpus_input_shapes_and_validation(cpu_engine: FlashL2SCA):
    mixed_items = [
        "First plain text.",
        ("custom_2", "Second tuple text because order matters."),
        {"id": "custom_3", "text": "Third dict text."},
    ]
    prog_buf = io.StringIO()
    out = list(
        iter_corpus(
            mixed_items,
            engine=cpu_engine,
            chunk_size=2,
            include_subcounts=True,
            include_sentences=True,
            progress=True,
            progress_stream=prog_buf,
        )
    )
    assert [doc_id for doc_id, _ in out] == ["doc_0", "custom_2", "custom_3"]
    assert "100.0%" in prog_buf.getvalue()

    records = results_to_records(out, include_subcounts=True, include_dispersion=True)
    assert len(records) == 3
    assert "CN1" in records[0] and "W_cv" in records[0]

    with pytest.raises(ValueError):
        list(iter_corpus(["hi"], engine=cpu_engine, chunk_size=0))
    with pytest.raises(TypeError):
        list(iter_corpus([12345], engine=cpu_engine))  # type: ignore[list-item]


def test_stream_jsonl_checkpoint_resume(tmp_path: Path, cpu_engine: FlashL2SCA):
    src = tmp_path / "in.jsonl"
    dst = tmp_path / "out.jsonl"
    docs = [{"id": f"d{i}", "text": f"Sentence number {i} works cleanly."} for i in range(5)]
    src.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")

    # First run only 2 items manually into dst, then resume full 5
    first_stat = stream_jsonl(src, dst, engine=cpu_engine, chunk_size=2, resume=False, progress=True)
    assert first_stat["newly_processed"] == 5

    # Rewrite dst with first 3 lines and verify resume processes only remaining 2
    lines = dst.read_text(encoding="utf-8").splitlines()
    dst.write_text("\n".join(lines[:3]) + "\n", encoding="utf-8")
    resumed = stream_jsonl(src, dst, engine=cpu_engine, chunk_size=2, resume=True, progress=True)
    assert resumed["skipped_existing"] == 3
    assert resumed["newly_processed"] == 2
    assert len(dst.read_text(encoding="utf-8").splitlines()) == 5


def test_hf_map_fn_and_dataframe_bridge_errors(cpu_engine: FlashL2SCA):
    hf_fn = make_hf_map_fn(engine=cpu_engine, prefix="syn_", include_subcounts=True, include_rhythm=True)
    cols = hf_fn({"text": ["I went home because I was tired.", ""]})
    assert cols["syn_status"] == ["ok", "missing"]
    assert cols["syn_C/T"][0] == pytest.approx(2.0)
    assert "syn_CN1" in cols and "syn_W_cv" in cols

    res_list = cpu_engine.analyze_batch(["Simple test sentence."])
    with pytest.raises(ValueError):
        results_to_dataframe(res_list, backend="invalid_df_lib")


def test_cli_jsonl_subcounts_spans_sentences_and_progress(tmp_path: Path, capsys):
    in_file = tmp_path / "batch.jsonl"
    in_file.write_text(
        json.dumps({"id": "p1", "text": "Although it rained, the rapid parser finished."}) + "\n"
        + json.dumps({"id": "p2", "text": "Short clause. Another longer clause with careful modifiers."}) + "\n",
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "out.jsonl"
    rc = cli_main(
        [
            str(in_file),
            "--device",
            "cpu",
            "--format",
            "jsonl",
            "--chunk-size",
            "1",
            "--subcounts",
            "--spans",
            "--sentences",
            "--progress",
            "-o",
            str(out_jsonl),
        ]
    )
    assert rc == 0
    err_text = capsys.readouterr().err
    assert "100.0%" in err_text
    rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert "subcounts" in rows[0] and "spans" in rows[0] and "sentence_dispersion" in rows[1]

    out_csv = tmp_path / "sub.csv"
    rc_csv = cli_main([str(in_file), "--device", "cpu", "--format", "csv", "--subcounts", "-o", str(out_csv)])
    assert rc_csv == 0
    header = out_csv.read_text(encoding="utf-8").splitlines()[0]
    assert "CN1" in header and "VP1" in header


def test_dataframe_bridge_mock_pandas_and_polars(monkeypatch):
    import sys
    import types

    tree = "(ROOT (S (NP (PRP I)) (VP (VBD slept)) (. .)))"
    res = analyze_bracketed_trees([tree])

    fake_pd = types.SimpleNamespace(DataFrame=lambda rows: ("pandas_df", rows))
    fake_pl = types.SimpleNamespace(DataFrame=lambda rows: ("polars_df", rows))
    monkeypatch.setitem(sys.modules, "pandas", fake_pd)
    monkeypatch.setitem(sys.modules, "polars", fake_pl)

    tag_pd, rows_pd = results_to_dataframe([res], doc_ids=["d1"], backend="pandas")
    assert tag_pd == "pandas_df" and rows_pd[0]["id"] == "d1" and rows_pd[0]["W"] == 2

    tag_pl, rows_pl = results_to_dataframe([res], backend="polars")
    assert tag_pl == "polars_df" and rows_pl[0]["id"] == "doc_0"


def test_dataframe_bridge_missing_optional_dependency_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _block_df_imports(name, *args, **kwargs):
        if name in {"pandas", "polars"}:
            raise ImportError(f"No module named {name}")
        return real_import(name, *args, **kwargs)

    tree = "(ROOT (S (NP (PRP I)) (VP (VBD slept)) (. .)))"
    res = analyze_bracketed_trees([tree])
    monkeypatch.setattr(builtins, "__import__", _block_df_imports)

    with pytest.raises(ImportError, match="pandas"):
        results_to_dataframe([res], backend="pandas")
    with pytest.raises(ImportError, match="polars"):
        results_to_dataframe([res], backend="polars")


def test_unicode_fallback_in_progress_stream():
    from flash_l2sca.corpus import _write_progress

    class AsciiOnlyStream(io.StringIO):
        def write(self, s: str) -> int:
            if any(ord(c) > 127 for c in s):
                raise UnicodeEncodeError("ascii", s, 0, 1, "non-ascii")
            return super().write(s)

    s = AsciiOnlyStream()
    _write_progress("[████░░░░] 50.0%", s, final=True)
    assert "[####----] 50.0%" in s.getvalue()


def test_single_sentence_dispersion_zero_variance():
    tree = "(ROOT (S (NP (PRP She)) (VP (VBD smiled)) (. .)))"
    res = analyze_bracketed_trees([tree], include_sentences=True)
    assert res.sentence_dispersion["W_std"] == 0.0
    assert res.sentence_dispersion["W_cv"] == 0.0


def test_analyze_bracketed_trees_whitespace_only_strings():
    res = analyze_bracketed_trees(["   ", "\n\t"])
    assert res.status == "missing"
    assert res.reason == "no_valid_sentences"


def test_hc3_case_study_artifact_integrity():
    report_file = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "alignment_case_study.json"
    data = json.loads(report_file.read_text(encoding="utf-8"))
    assert data["dataset"]["n_documents"] == 2000
    assert data["dataset"]["n_pairs"] == 1000
    assert abs(data["corpus_comparison"]["metrics"]["W"]["cohens_d"]) < 0.08
    assert data["corpus_comparison"]["metrics"]["W_cv"]["cohens_d"] < -0.5
    assert abs(data["debiasing_validation"]["correlations_after"]["CN/T"]) < 1e-4

