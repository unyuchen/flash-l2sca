"""Contract tests verifying schema parity, zero-denominator handling, and structured batch scoring."""

from __future__ import annotations

from flash_l2sca import COUNTS, DENOMINATORS, FlashL2SCA, INDICES, SYNTAX_GROUPS, StructuredSyntaxScorer
from flash_l2sca.engine import analyze_bracketed_trees


def test_zero_denominator_handling():
    # Synthetic tree with S=1, W=2, but no finite clause or T-unit (`ROOT -> NP`)
    np_only = "(ROOT (NP (NN Chapter) (CD One)))"
    res = analyze_bracketed_trees([np_only])
    assert res.status == "ok"
    assert res.counts["S"] == 1
    assert res.counts["T"] == 0
    assert res.counts["C"] == 0
    assert res.indices["MLS"] == 2.0
    assert res.indices["C/T"] is None
    assert res.missing_reasons["C/T"] == "zero_denominator_T"
    assert res.missing_reasons["MLC"] == "zero_denominator_C"


def test_sentence_ct_floor_mode():
    np_only = "(ROOT (NP (NN Chapter) (CD One)))"
    res = analyze_bracketed_trees([np_only], sentence_ct_floor=True)
    assert res.counts["C"] == 1
    assert res.counts["T"] == 1
    assert res.indices["C/T"] == 1.0


def test_structured_scorer_schema_parity():
    engine = FlashL2SCA(device="cpu", batch_size=16)
    scorer = StructuredSyntaxScorer(engine=engine, use_presegmented_sentences=True)

    processed_ok = {
        "status": "ok",
        "text": "I went home. I slept because I was tired.",
        "sentences": [
            {"start": 0, "end": 12, "text": "I went home."},
            {"start": 13, "end": 41, "text": "I slept because I was tired."},
        ],
    }
    processed_missing = {
        "status": "no_english_prose",
        "text": "",
        "sentences": [],
    }

    batch_out = scorer.score_batch([processed_ok, processed_missing])
    assert len(batch_out) == 2

    ok_out = batch_out[0]
    assert ok_out["status"] == "ok"
    assert set(ok_out["counts"]) == set(COUNTS)
    assert all(isinstance(v, int) for v in ok_out["counts"].values())
    assert set(ok_out["indices"]) == set(INDICES)
    assert set(ok_out["indices_raw"]) == set(DENOMINATORS)
    assert ok_out["groups"] == SYNTAX_GROUPS
    assert ok_out["counts"]["S"] == 2
    assert ok_out["counts"]["C"] == 3
    assert ok_out["counts"]["T"] == 2
    assert ok_out["indices"]["C/T"] == 1.5

    miss_out = batch_out[1]
    assert miss_out == {"status": "missing", "reason": "no_english_prose", "indices": None}
