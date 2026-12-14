"""Offline acceptance for parser selection and compound-word alignment."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean
from unittest.mock import Mock

import pytest

import flash_l2sca as flash
import flash_l2sca.engine as engine
from flash_l2sca.cli import build_parser
from flash_l2sca.markdown import ALL_SENTINELS

DATA = Path(__file__).resolve().parents[3] / "flash_l2sca/llm_vs_l2sca_bench/results"
EXAMPLE = "The 30-year long-term state-of-the-art 1989-90 contract cost $50."


@pytest.fixture(scope="module")
def engines():
    return {
        policy: flash.FlashL2SCA(device="cpu", profile="fast", hyphen_policy=policy, auto_download=False)
        for policy in ("split", "merge", "ptb_native")
    }


def test_p1_profile_and_hyphen_policy_validation(monkeypatch):
    pipeline = Mock()
    monkeypatch.setattr(engine.stanza, "Pipeline", pipeline)
    with pytest.raises(ValueError, match="profile"):
        flash.FlashL2SCA(profile="unknown")
    with pytest.raises(ValueError, match="hyphen_policy"):
        flash.FlashL2SCA(hyphen_policy="unknown")
    pipeline.assert_not_called()

    original = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: object() if name in ("transformers", "peft") else original(name)
    )
    fast = flash.FlashL2SCA(device="cpu", auto_download=False)
    assert (fast.profile, fast.hyphen_policy, fast.batch_size, fast.pos_batch_size) == (
        "fast",
        "split",
        64,
        1000,
    )
    assert pipeline.call_args.kwargs["package"] == {
        "tokenize": "combined_nocharlm",
        "mwt": "combined",
        "pos": "combined_charlm",
        "constituency": "ptb3-revised_charlm",
    }
    assert flash.PROFILE_SPECS["accurate"]["default_batch_size"] == {"mps": 32, "cuda": 64, "cpu": 16}
    accurate = flash.FlashL2SCA(device="cpu", profile="accurate", auto_download=False)
    assert (accurate.hyphen_policy, accurate.batch_size, accurate.pos_batch_size) == ("ptb_native", 16, 500)
    assert pipeline.call_args.kwargs["package"] == {
        "tokenize": "combined_nocharlm",
        "mwt": "combined",
        "pos": "combined_electra-large",
        "constituency": "ptb3_electra-large",
    }
    assert pipeline.call_args.kwargs["download_method"] is None
    accurate._get_cpu_tok_pipeline()
    accurate._get_no_ssplit_tokenizer()
    for call in pipeline.call_args_list[-2:]:
        assert call.kwargs["processors"] == "tokenize,mwt"
        assert set(call.kwargs["package"]) == {"tokenize", "mwt"}
    explicit = flash.FlashL2SCA(
        profile="accurate",
        hyphen_policy="merge",
        batch_size=7,
        pos_batch_size=19,
        constituency_package="ptb3-revised_electra-large",
    )
    assert (explicit.hyphen_policy, explicit.batch_size, explicit.pos_batch_size) == ("merge", 7, 19)
    assert pipeline.call_args.kwargs["package"]["constituency"] == "ptb3-revised_electra-large"
    monkeypatch.setattr(flash, "_DEFAULT_ANALYZERS", {})
    a = flash._get_default_analyzer()
    assert a is flash._get_default_analyzer("fast", "auto")
    assert a is not flash._get_default_analyzer("fast", "merge")
    assert a is not flash._get_default_analyzer("accurate", "auto")


def test_p2_accurate_missing_transformers_error(monkeypatch):
    pipeline = Mock(side_effect=AssertionError("Unexpected pipeline construction"))
    monkeypatch.setattr(engine.stanza, "Pipeline", pipeline)
    for stub in (
        lambda name: None,
        lambda name: object() if name == "transformers" else None,
        lambda name: object() if name == "peft" else None,
    ):
        monkeypatch.setattr(importlib.util, "find_spec", stub)
        for overrides in (
            {"profile": "accurate"},
            {"pos_package": "combined_electra-large"},
            {"constituency_package": "ptb3_electra-large"},
            {"pos_package": "combined_roberta"},
        ):
            with pytest.raises(ImportError) as err:
                flash.FlashL2SCA(**overrides)
            assert 'pip install "flash-l2sca[accurate]"' in str(err.value)
    pipeline.assert_not_called()


def test_p3_cached_model_check_is_package_specific(tmp_path, monkeypatch):
    (tmp_path / "resources.json").touch()
    for name in ("tokenize/combined_nocharlm", "pos/combined_charlm", "constituency/ptb3-revised_charlm"):
        path = tmp_path / "en" / (name + ".pt")
        path.parent.mkdir(parents=True)
        path.touch()
    assert engine._has_cached_en_models(tmp_path, constituency_package="ptb3-revised_charlm")
    assert not engine._has_cached_en_models(tmp_path, constituency_package="ptb3_electra-large")
    assert not engine._has_cached_en_models(tmp_path, pos_package="combined_electra-large")
    assert not engine._has_cached_en_models(tmp_path, tokenize_package="missing")
    pipeline = Mock()
    monkeypatch.setattr(engine.stanza, "Pipeline", pipeline)
    for offline in (False, True):
        flash.FlashL2SCA(model_dir=tmp_path, auto_download=not offline, constituency_package="ptb3_charlm")
        assert ("download_method" in pipeline.call_args.kwargs) == offline


def test_p4_remerge_intraword_hyphens_edge_cases(cpu_engine):
    tok = cpu_engine._get_cpu_tok_pipeline()
    doc = tok("I slept. We don't need a 30-year long-term state-of-the-art 1989-90 plan.")
    rebuilt = engine._remerge_intraword_hyphens(doc)
    assert rebuilt.sentences[0] is doc.sentences[0]
    sent = rebuilt.sentences[1]
    assert sent.text == doc.sentences[1].text
    assert [w.text for w in sent.words] == [
        "We",
        "do",
        "n't",
        "need",
        "a",
        "30-year",
        "long-term",
        "state-of-the-art",
        "1989-90",
        "plan",
        ".",
    ]
    assert [w.id for w in sent.words] == list(range(1, len(sent.words) + 1))
    assert all(doc.text[w.start_char : w.end_char] == w.text for w in sent.words)
    assert rebuilt.num_words == sum(len(s.words) for s in rebuilt.sentences)
    for text in (
        "No compounds here.",
        "foo -- bar",
        "foo — bar",
        "foo – bar",
        "foo - bar",
        "-5",
        "co- ",
        "foo- bar",
        "foo -bar",
    ):
        doc = tok(text)
        assert engine._remerge_intraword_hyphens(doc) is doc
    for sentinel in ALL_SENTINELS:
        doc = tok(f"a-{sentinel}-b")
        assert engine._remerge_intraword_hyphens(doc) is doc


def test_p5_hyphen_policy_split_vs_merge_vs_ptb_native_real_stanza(engines, cpu_engine):
    opts = dict(include_sentences=True, include_subcounts=True, include_trees=True)
    split, merge, native = [e.analyze_text(EXAMPLE, **opts) for e in engines.values()]
    assert split.to_dict() == cpu_engine.analyze_text(EXAMPLE, **opts).to_dict()
    assert split.counts["W"] == 14  # Measured with the v0.3.0 CPU pipeline.
    assert merge.trees == split.trees
    assert merge.counts == {**split.counts, "W": 8}
    assert merge.subcounts["W"] == merge.sentences[0]["counts"]["W"] == split.counts["W"] - 6
    assert "(PP (SYM -) (NP (CD 90)))" not in native.trees[0]
    assert "(CD 1989-90)" in native.trees[0]
    assert native.counts["W"] == 4
    assert native.counts == flash.analyze_bracketed_trees(native.trees).counts
    for e in engines.values():
        assert e.analyze_sentences_batch([[EXAMPLE]])[0].counts == e.analyze_text(EXAMPLE).counts


def test_p6_markdown_mode_compatibility_with_hyphen_policies(engines):
    text = "**Key-Point:** We use `long-term` and $a - b$ for long-term plans.\n\n- A long-term plan."
    for policy, w in (("merge", 6), ("ptb_native", 5)):
        result = engines[policy].analyze_text(
            text, mode="markdown", include_sentences=True, include_spans=True
        )
        assert result.diagnostics.leadin_labels == ["Key-Point"]
        assert result.placeholder_count == result.diagnostics.features["placeholders"] == 2
        assert result.counts["W"] == result.sentences[0]["counts"]["W"] == w
        assert result.sentences[0]["text"] == "We use <CodeExpr> and <MathExpr> for long-term plans."
        assert result.strata["combined"].counts["W"] == w + result.strata["list"].counts["W"]
        assert engines[policy].analyze(EXAMPLE, mode="auto").counts == engines[policy].analyze(EXAMPLE).counts


def test_p7_cli_and_lazy_import_hygiene(monkeypatch, tmp_path, engines):
    args = build_parser().parse_args(["--profile", "accurate", "--hyphen-policy", "merge"])
    assert (args.profile, args.hyphen_policy) == ("accurate", "merge")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys, flash_l2sca
flash_l2sca.inspect_markdown('# Example')
assert not {'stanza','torch','transformers','peft'}.intersection(sys.modules)
""",
        ],
        check=True,
        env=dict(os.environ, PYTHONPATH=str(Path(flash.__file__).resolve().parents[1])),
    )
    monkeypatch.setattr(flash, "_DEFAULT_ANALYZERS", {("fast", "merge"): engines["merge"]})
    assert flash.analyze_text(EXAMPLE, hyphen_policy="merge")["counts"]["W"] == 8
    assert flash.analyze_batch([EXAMPLE], hyphen_policy="merge")[0]["counts"]["W"] == 8
    from flash_l2sca import corpus

    factory = Mock(return_value=engines["merge"])
    monkeypatch.setattr(corpus, "FlashL2SCA", factory)
    opts = dict(profile="fast", hyphen_policy="merge")
    assert flash.results_to_dataframe([EXAMPLE], **opts).W.iloc[0] == 8
    assert flash.make_hf_map_fn(**opts)({"text": [EXAMPLE]})["W"] == [8]
    source, dest = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    source.write_text(json.dumps({"text": EXAMPLE}))
    flash.stream_jsonl(source, dest, **opts)
    assert json.loads(dest.read_text())["counts"]["W"] == 8
    assert factory.call_count == 3
    for call in factory.call_args_list:
        assert all(call.kwargs[k] == v for k, v in opts.items())


def test_p8_fast_profile_zero_regression_and_merge_improvement_on_ptb(engines):
    path = DATA / "act1_gold_ptb_150.jsonl"
    if not path.is_file():
        pytest.skip("Local PTB benchmark is not installed")
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    sample = [row for tier in ("medium", "long") for row in [r for r in rows if r["tier"] == tier][:15]]
    assert len(sample) == 30
    texts = [r["text"] for r in sample]
    scores = {}
    for policy, e in engines.items():
        results = e.analyze_batch(texts)
        scores[policy] = mean(
            abs(pred.counts["W"] - r["gold_counts"]["W"]) for pred, r in zip(results, sample, strict=True)
        )
    assert scores["merge"] < scores["split"], scores
    assert scores["ptb_native"] < 0.5 * scores["split"], scores
