"""RFC v0.3.0 acceptance tests using the resident English Stanza pipeline."""

import csv
import io
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

import flash_l2sca as flash
from flash_l2sca import MarkdownConfig, inspect_markdown
from flash_l2sca.cli import main
from flash_l2sca.corpus import MARKDOWN_COLUMNS


def test_t1_classic_and_auto(cpu_engine):
    # Frozen CPU results from v0.2.2, in canonical SUBCOUNT_KEYS order.
    docs = ["The cat sat on the mat.", "I went home because I was tired.", "I slept."]
    expected = [
        (6, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0),
        (7, 1, 2, 0, 2, 0, 1, 0, 1, 1, 0, 0, 0, 0),
        (2, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0),
    ]
    classic = cpu_engine.analyze_batch(docs, mode="classic", include_subcounts=True)
    auto = cpu_engine.analyze_batch(docs, mode="auto", include_subcounts=True)
    for c, a, baseline in zip(classic, auto, expected):
        sub = dict(zip(flash.SUBCOUNT_KEYS, baseline))
        assert a.mode_used == "auto_classic"
        assert c.subcounts == a.subcounts == sub
        assert c.counts == a.counts == flash.rollup_counts(sub)
        assert c.indices == a.indices == flash.compute_indices(c.counts)[0]
        assert len(c.counts) == 9 and len(c.indices) == 14
        assert c.to_dict() == a.primary.to_dict()
    assert cpu_engine.analyze("This is **very** important.", mode="auto").mode_used == "auto_markdown"


def test_t2_code_url_and_w(cpu_engine):
    text = "Use `pytest` to run `a[i] += 1` via https://x.com."
    assert inspect_markdown(text).body_units == ["Use pytest to run Zxcodeplaceholder via Zxlinkplaceholder."]
    for keep in (False, True):
        r = cpu_engine.analyze(
            text,
            mode="markdown",
            md_config=MarkdownConfig(count_placeholders_in_W=keep),
            include_spans=True,
            include_sentences=True,
        )
        assert r.counts["S"] == r.counts["T"] == r.counts["C"] == 1
        assert r.placeholder_count == 2
        assert r.counts["W"] == (7 if keep else 5)
        assert r.diagnostics.coverage["body_words_with_placeholders"] == 7
        assert r.sentences[0]["text"] == "Use pytest to run <CodeExpr> via <WebLink>."
        assert "<CodeExpr>" in r.spans["T"][0] and "<WebLink>" in r.spans["T"][0]


def test_t3_fragments(cpu_engine, monkeypatch):
    r, imperative = cpu_engine.analyze_batch(
        [
            "- Fast execution\n- Low memory footprint\n- Easy speed, low cost",
            "- Run pytest before deploy.",
        ],
        mode="markdown",
        include_sentences=True,
        include_subcounts=True,
    )
    assert r.strata["list"].counts["S"] == 3
    assert r.diagnostics.frag_rate_list == 1.0
    assert r.diagnostics.reliability == "no_prose"
    assert "fragment_heavy" in r.diagnostics.flags
    s = imperative.strata["list"].sentences[0]
    assert s["subcounts"]["C1"] == 1 and s["is_fragment"] is False
    # A root FRAG can have a T-unit even without a finite clause.
    monkeypatch.setattr(
        "flash_l2sca.engine.wrap_stanza_tree",
        lambda _: flash.parse_bracketed_tree("(ROOT (FRAG (NP (NN Speed))))"),
    )
    frag = cpu_engine.analyze("- Speed", mode="markdown", include_subcounts=True).strata["list"]
    assert frag.frag_rate == 1.0
    assert frag.counts["T"] == 1 and frag.subcounts["C1"] == 0


def test_t4_leadins(cpu_engine):
    text = "- **Speed:** It runs in 2ms.\n- **Memory** — It uses very little RAM."
    r = cpu_engine.analyze(text, mode="markdown", include_sentences=True)
    assert r.diagnostics.features["leadins"] == 2
    assert r.diagnostics.leadin_labels == ["Speed", "Memory"]
    assert [s["counts"]["T"] for s in r.strata["list"].sentences] == [1, 1]
    plain = "There are two reasons: it is fast and cheap."
    i = inspect_markdown(plain + "\n\n**Fast execution** reduces total latency.")
    assert i.features["leadins"] == 0
    assert i.body_units == [plain, "Fast execution reduces total latency."]


def test_t5_mixed_blocks(cpu_engine):
    text = r"""<think>Let me plan...</think>
# Heading

---

| Heading |
| --- |
| data |

~~~python
print("<think>$$hidden$$</think>")
~~~
$$E=mc^2$$
\[a^2+b^2=c^2\]
It costs $50 today and $100 tomorrow for $x > 0$ users."""
    i = inspect_markdown(text.replace("~~~", "`" * 3))
    assert len(i.features) == 13
    for k in ("thinking_blocks", "headings", "hr", "tables", "code_blocks", "inline_math"):
        assert i.features[k] == 1
    assert i.features["math_blocks"] == 2
    assert i.body_units == ["It costs $50 today and $100 tomorrow for Zxmathplaceholder users."]
    empty, mixed = cpu_engine.analyze_batch(
        ["$E=mc^2$", text + "\n\n$E=mc^2$"], mode="markdown", include_sentences=True
    )
    assert empty.reason == "no_analyzable_words" and empty.counts is None
    assert empty.diagnostics.features["placeholders"] == 1
    assert mixed.counts["S"] == len(mixed.sentences) == 1
    assert mixed.diagnostics.features["placeholders"] == 2


def test_t6_nested_and_coverage(cpu_engine):
    intro = "This short introduction explains the three main benefits."
    table = "| Header |\n| --- |\n| " + "word " * 120 + "|"
    items = "- Parent item\n  - One child\n  - Another child"
    doc = f"{intro}\n\n{table}\n\n{items}"
    assert inspect_markdown(doc).list_units == ["Parent item", "One child", "Another child"]
    r, strict = cpu_engine.analyze_batch([doc, items], mode="markdown")
    d = r.diagnostics
    assert d.features["list_items"] == 3 and d.coverage["list_words"] == 6
    assert d.coverage["body_words"] == 8 and d.coverage["excluded_words"] == 121
    assert d.reliability == "low_prose" and "low_prose_share" in d.flags and d.warnings
    assert strict.status == "missing" and strict.reason == "no_body_prose"
    fallback = cpu_engine.analyze(
        items, mode="markdown", md_config=MarkdownConfig(primary_stratum="body_or_list")
    )
    assert fallback.primary_stratum_used == "list" and fallback.counts == strict.strata["list"].counts
    assert "fell back" in fallback.diagnostics.warnings[-1]


def test_t7_lazy_import_and_dedup(cpu_engine, monkeypatch):
    env = dict(os.environ, PYTHONPATH=str(Path(flash.__file__).resolve().parents[1]))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys, time
from flash_l2sca import inspect_markdown, inspect_markdown_batch
assert inspect_markdown('# Hi').features['headings'] == 1
start = time.perf_counter()
docs = inspect_markdown_batch([f'# Item {i}\\n\\n- **Speed:** It runs fast.' for i in range(500)])
assert len(docs) == 500 and time.perf_counter() - start < 0.3
assert 'torch' not in sys.modules and 'stanza' not in sys.modules
""",
        ],
        env=env,
        check=True,
    )
    from unittest.mock import Mock

    tok = cpu_engine._get_cpu_tok_pipeline()
    bulk = Mock(wraps=tok.bulk_process)
    score = Mock(wraps=cpu_engine._score_tokenized_docs)
    monkeypatch.setattr(tok, "bulk_process", bulk)
    monkeypatch.setattr(cpu_engine, "_score_tokenized_docs", score)
    docs = ["I slept.\n\n- We left.\n- We left."] * 3 + ["I slept."]
    results = cpu_engine.analyze_batch(docs, mode="auto", include_sentences=True, include_subcounts=True)
    bulk.assert_called_once_with(["I slept.", "We left.", "I slept."])
    score.assert_called_once()
    assert len(score.call_args.args[0]) == 3
    strata = results[0].strata
    assert [s["index"] for s in strata["combined"].sentences] == [0, 1, 2]
    for k in flash.SUBCOUNT_KEYS:
        assert strata["combined"].subcounts[k] == strata["body"].subcounts[k] + strata["list"].subcounts[k]


def test_t8_simpson_shift(cpu_engine):
    prose = "Although the rain continued throughout the night, the experienced team completed the difficult project before the scheduled deadline on Friday."
    doc = prose + "\n\n" + "\n".join(["- We finished the work early."] * 10)
    r = cpu_engine.analyze(doc, mode="markdown")
    assert r.strata["body"].indices["MLT"] == 20
    assert r.diagnostics.simpson_shift["MLT"] < -1.5
    assert r.diagnostics.simpson_shift_warning is True


def test_t9_ecosystem(cpu_engine, capsys, tmp_path):
    samples = ["I slept.", "We bought apples and pears.", "The children walked home after school.", ""]
    texts = [p + "\n\n" + "\n".join(["- They left."] * n) for p in samples for n in range(1, 5)]
    results = cpu_engine.analyze_batch(texts, mode="markdown")
    assert isinstance(results[0], flash.AnalysisResult)
    assert isinstance(flash.get_preset_profile("hc3_human_qa").reward(results[0]), float)
    scores = [float(i % 4 + (i * 7) % 5) for i in range(len(texts))]
    out = flash.debias_scores(scores, results, confounders=("W", "md_list_items", "CP/T"), stratum="combined")
    for key in ("md_list_items", "CP/T"):
        assert abs(out["correlations_before"][key]) > 0.01
        assert abs(out["correlations_after"][key]) < 1e-6
    only = flash.debias_scores([1, 2, 4, 5], results[-4:], confounders=("md_list_items",))
    assert only["r_squared"] > 0.9
    frame = flash.results_to_dataframe(results, include_markdown_diagnostics=True)
    assert set(MARKDOWN_COLUMNS) <= set(frame.columns) and frame.iloc[-1]["md_list_items"] == 4
    assert (
        main(
            [
                "--text",
                texts[0],
                "--mode",
                "markdown",
                "--md-diagnostics",
                "--format",
                "csv",
                "--device",
                "cpu",
                "--primary-stratum",
                "combined",
            ]
        )
        == 0
    )
    row = next(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert row["md_list_items"] == "1" and row["W"] == "4"
    source, dest = tmp_path / "docs.jsonl", tmp_path / "output.jsonl"
    source.write_text(json.dumps({"text": texts[0]}), encoding="utf-8")
    flash.stream_jsonl(source, dest, engine=cpu_engine, mode="markdown")
    assert json.loads(dest.read_text())["strata"]["list"]["counts"]["W"] == 2
    mapper = flash.make_hf_map_fn(engine=cpu_engine, mode="auto", include_markdown_diagnostics=True)
    assert mapper({"text": texts[:2]})["md_list_items"] == [1, 2]


def test_t10_dispersion(cpu_engine):
    r = cpu_engine.analyze(
        "Use `x_train` now. We should always run `--plot-only` before lunch. I slept.",
        mode="markdown",
        include_sentences=True,
    )
    lengths = [s["counts"]["W"] for s in r.sentences]
    assert r.placeholder_count == 2 and lengths == [2, 6, 2]
    assert sum(lengths) == r.counts["W"]
    assert r.sentence_dispersion["W_cv"] == pytest.approx(
        statistics.stdev(lengths) / statistics.mean(lengths)
    )


def test_table_prose_and_serialization(cpu_engine, monkeypatch):
    sentence = "We have eight words in this short sentence."
    doc = "We slept.\n\n| Header | Other |\n|---|---|\n| " + sentence + " | Too short. |"
    cfg = MarkdownConfig(extract_table_prose=True)
    assert MarkdownConfig.from_dict(cfg.to_dict()) == cfg
    assert inspect_markdown(doc, cfg).table_units == [sentence]
    monkeypatch.setattr(flash, "_DEFAULT_ANALYZER", cpu_engine)
    result = flash.analyze(doc, mode="markdown", md_config=cfg, include_sentences=True)
    assert result["strata"]["table_prose"]["counts"]["W"] == 8
    assert result["strata"]["combined"]["counts"]["W"] == 2
    assert result["diagnostics"]["coverage"]["excluded_words"] == 4
    assert result["markdown_config"] == cfg.to_dict()
    assert flash.analyze_batch([doc], mode="markdown")[0]["mode_used"] == "markdown"


def test_inspection_options_and_boundaries():
    cfg = MarkdownConfig(inline_policy="unwrap_all", strip_leadins=False, isolate_list_items=False)
    doc = "- **Speed:** It runs fast.\n- Try `x_y`\n\nBody.\n\n- Third"
    assert inspect_markdown(doc, cfg).list_units == ["Speed: It runs fast.\nTry x_y", "Third"]
    drop = MarkdownConfig(inline_policy="drop")
    assert inspect_markdown("See https://example.org?!", drop).body_units == ["See?!"]
    assert inspect_markdown(r"Use \(x_1\) and $$x=1$$ here.").features["inline_math"] == 2
    assert inspect_markdown(r"\begin{align*}a=b\end{align*}").features["math_blocks"] == 1
    assert inspect_markdown("[read this](https://a.org) and ![alt](image)").body_units == [
        "read this and alt"
    ]
    assert inspect_markdown("~~~\n<think>plan</think>\n~~~").features["thinking_blocks"] == 0
    with pytest.raises(ValueError):
        MarkdownConfig(max_fragment_rate=1.1)


def test_t11_adversarial_edge_cases(cpu_engine):
    # 1) Inline backticks shielding <think> and \[...\] from block pre-scan
    s1 = "Reasoning models wrap thoughts in `<think>plan</think>` and regex uses `\\[0-9\\]` inline."
    i1 = inspect_markdown(s1)
    assert i1.features["thinking_blocks"] == 0 and i1.features["math_blocks"] == 0
    assert i1.features["inline_code"] == 2 and len(i1.body_units) == 1
    r1 = cpu_engine.analyze(s1, mode="markdown")
    assert r1.counts["S"] == 1 and r1.counts["T"] == 1

    # 2) Currency followed by parenthesized inline math vs. numeric inline math
    i2 = inspect_markdown("Cost is $50 ($x$ units) with threshold $0.5$ and $1 + 1 = 2$.")
    assert i2.features["inline_math"] == 3
    assert i2.body_units == [
        "Cost is $50 (Zxmathplaceholder units) with threshold Zxmathplaceholder and Zxmathplaceholder."
    ]

    # 3) Lead-in followed by inline code slots
    s3 = '- **Usage:** Call `analyze_batch` with `mode="markdown"`.'
    i3 = inspect_markdown(s3)
    assert i3.features["leadins"] == 1 and i3.leadin_labels == ["Usage"]

    # 4) extract_table_prose=True includes table prose words in total_content_words / body_share
    s4 = (
        "Short intro.\n\n| Col |\n|---|\n"
        "| This table cell contains a complete English sentence with ten words. |\n"
        "| Another complete English sentence inside a table cell appears right here. |"
    )
    r4 = cpu_engine.analyze(s4, mode="markdown", md_config=MarkdownConfig(extract_table_prose=True))
    cov4 = r4.diagnostics.coverage
    assert cov4["total_content_words"] == (
        cov4["body_words"] + cov4["list_words"] + cov4["table_prose_words"] + cov4["excluded_words"]
    )
    assert cov4["body_share"] < 0.25 and "low_prose_share" in r4.diagnostics.flags

    # 5) Generalized VB-initial imperative repair (ablatable) vs. ambiguous JJ/NN fragments
    bullets = "\n".join(
        [
            "- Run pytest before deploy.",
            "- Install dependencies with pip.",
            "- Set batch_size to 128 on GPU.",
            "- Open source architecture",
            "- Test coverage across three platforms",
            "- Access control and permission checks",
        ]
    )
    r5 = cpu_engine.analyze(bullets, mode="markdown", include_sentences=True)
    sents5 = r5.strata["list"].sentences
    assert [s["is_fragment"] for s in sents5] == [False, False, False, True, True, True]
    r5_off = cpu_engine.analyze(
        "- Install dependencies with pip.",
        mode="markdown",
        md_config=MarkdownConfig(repair_imperatives=False),
        include_sentences=True,
    )
    assert r5_off.strata["list"].sentences[0]["is_fragment"] is True

