"""Engine batching invariants, pre-segmented boundaries, and malformed/empty input handling."""

from __future__ import annotations

import math
import pytest

from flash_l2sca import FlashL2SCA, analyze_batch, analyze_text, resolve_device
from flash_l2sca.engine import _has_cached_en_models, resolve_model_dir


def test_empty_and_whitespace_inputs_graceful_status(cpu_engine: FlashL2SCA):
    res_empty = cpu_engine.analyze_text("")
    assert res_empty.status == "missing"
    assert res_empty.counts is None

    batch_res = cpu_engine.analyze_batch(["", "   \n\t  ", "The cat sat on the mat."])
    assert len(batch_res) == 3
    assert batch_res[0].status == "missing"
    assert batch_res[1].status == "missing"
    assert batch_res[2].status == "ok"
    assert batch_res[2].counts["S"] == 1


def test_punctuation_only_input_dropped_safely(cpu_engine: FlashL2SCA):
    res = cpu_engine.analyze_text("...")
    assert res.status in {"missing", "ok"}  # Never raises ZeroDivisionError


def test_presegmented_sentences_preserve_exact_sentence_count(cpu_engine: FlashL2SCA):
    # Caller supplies 3 explicit segments; `analyze_sentences_batch` must preserve S=3
    docs_sents = [
        [
            "Dr. Smith arrived at 9 a.m.",
            "He reviewed the protocol.",
            "Everyone agreed because the evidence was clear.",
        ]
    ]
    res = cpu_engine.analyze_sentences_batch(docs_sents)[0]
    assert res.status == "ok"
    assert res.counts["S"] == 3
    assert res.counts["T"] == 3
    assert res.counts["C"] == 4
    assert math.isclose(res.indices["C/T"], 4.0 / 3.0)


def test_length_sorted_batch_matches_single_doc_trees_exactly(cpu_engine: FlashL2SCA):
    # Mix very short and very long sentences across multiple documents to stress global length sorting + reassembly
    mixed_docs = [
        "Wait here. Although previous implementations spawned external Java processes for each passage, modern neural pipelines batch tensors in memory.",
        "I slept.",
        "Syntactic complexity indices capture clausal embedding and nominal density. Short clauses stay simple.",
        "Run fast, and win!",
    ]
    single_results = [cpu_engine.analyze_text(d, include_trees=True) for d in mixed_docs]
    batched_results = cpu_engine.analyze_batch(mixed_docs, include_trees=True)

    for s_res, b_res in zip(single_results, batched_results):
        assert s_res.counts == b_res.counts
        assert s_res.indices == b_res.indices
        assert s_res.trees == b_res.trees


def test_score_batch_ct_convenience_helper(cpu_engine: FlashL2SCA):
    scores = cpu_engine.score_batch_ct(
        [
            "I went home, and I slept.",
            "",
            "I went home because I was tired.",
        ]
    )
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] is None
    assert scores[2] == pytest.approx(2.0)


def test_set_batch_sizes_and_resolve_device(cpu_engine: FlashL2SCA):
    assert resolve_device("cpu") == "cpu"
    cpu_engine.set_batch_sizes(batch_size=16, pos_batch_size=256)
    assert cpu_engine.batch_size == 16
    assert cpu_engine.pos_batch_size == 256
    # Restore clean defaults for session fixture
    cpu_engine.set_batch_sizes(batch_size=32, pos_batch_size=1000)


def test_offline_cache_detection_and_env_override(tmp_path, monkeypatch):
    assert not _has_cached_en_models(None)
    assert not _has_cached_en_models(tmp_path)
    monkeypatch.setenv("STANZA_RESOURCES_DIR", str(tmp_path))
    assert resolve_model_dir() == str(tmp_path.resolve())


def test_resolve_model_dir_detects_stanza_default_cache(tmp_path, monkeypatch):
    import inspect
    import flash_l2sca.engine as eng

    # 1) FlashL2SCA must default to auto_download=True for fresh PyPI installs
    sig = inspect.signature(FlashL2SCA.__init__)
    assert sig.parameters["auto_download"].default is True

    # 2) Simulate a PyPI install where neither env var, repo cache, nor ~/stanza_resources exists,
    #    but Stanza >=1.15 placed models in its platform default cache directory.
    stanza_cache = tmp_path / "stanza_1_15_cache"
    stanza_cache.mkdir()
    (stanza_cache / "resources.json").write_text("{}", encoding="utf-8")

    monkeypatch.delenv("STANZA_RESOURCES_DIR", raising=False)
    monkeypatch.setattr(eng, "_stanza_default_model_dir", lambda: stanza_cache)
    monkeypatch.setattr(eng.Path, "home", staticmethod(lambda: tmp_path / "empty_home"))
    # Point __file__ inside an empty temp site-packages dir so repo_cache does not exist
    fake_engine_file = tmp_path / "site-packages" / "flash_l2sca" / "engine.py"
    fake_engine_file.parent.mkdir(parents=True)
    fake_engine_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(eng, "__file__", str(fake_engine_file))

    assert resolve_model_dir() == str(stanza_cache.resolve())


def test_top_level_convenience_functions(monkeypatch, cpu_engine: FlashL2SCA):
    import flash_l2sca as pkg

    monkeypatch.setattr(pkg, "_DEFAULT_ANALYZER", cpu_engine)
    single = analyze_text("I went home because I was tired.", include_trees=True)
    assert single["status"] == "ok"
    assert single["indices"]["C/T"] == pytest.approx(2.0)
    assert len(single["trees"]) == 1

    many = analyze_batch(["I slept.", "I slept because I was tired."])
    assert [m["indices"]["C/T"] for m in many] == [pytest.approx(1.0), pytest.approx(2.0)]


@pytest.mark.parametrize(
    "wild_text",
    [
        "Great work! 🚀🎉🔥 The model converged rapidly.",
        "See https://unyuchen.github.io/blog/flash-l2sca/ for **bold** `code` & benchmarks!",
        "Wait... what?! Really?! Yes, it works.",
        "12345 67890",
        "中文混杂测试：Although mixed with CJK tokens, the English clause parses cleanly.",
        "A" * 200 + " works.",
    ],
)
def test_llm_wild_outputs_never_crash(cpu_engine: FlashL2SCA, wild_text: str):
    res = cpu_engine.analyze_text(wild_text)
    assert res.status in {"ok", "missing"}
    if res.status == "ok":
        assert res.counts is not None and res.counts["S"] >= 1


def test_single_item_scorer_and_raw_mode(cpu_engine: FlashL2SCA):
    from flash_l2sca import StructuredSyntaxScorer

    raw_scorer = StructuredSyntaxScorer(engine=cpu_engine, use_presegmented_sentences=False)
    single_out = raw_scorer.score({"status": "ok", "text": "She arrived because she cared."})
    assert single_out["status"] == "ok"
    assert single_out["indices"]["C/T"] == pytest.approx(2.0)

    empty_out = raw_scorer.score({"status": "ok", "text": "   "})
    assert empty_out["status"] == "missing"
