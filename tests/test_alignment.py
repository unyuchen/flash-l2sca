"""Unit tests for `flash_l2sca.alignment`: profiles, bidirectional rhythm, Best-of-N, TRL hooks, and debiasing."""

from __future__ import annotations

import math
import pytest

from flash_l2sca import (
    AnalysisResult,
    FlashL2SCA,
    SyntacticAlignmentScorer,
    SyntacticProfile,
    compare_corpora,
    debias_scores,
    get_preset_profile,
    list_preset_profiles,
    rank_candidates,
)


def test_preset_profiles_registry_and_lookup():
    presets = list_preset_profiles()
    assert {"lu2011_weccl_level1", "lu2011_weccl_level2", "lu2011_weccl_level3", "hc3_human_qa"}.issubset(presets)
    p1 = get_preset_profile("lu2011_weccl_level1")
    assert p1.means["MLS"] == pytest.approx(14.675)
    hc3 = get_preset_profile("hc3_human_qa")
    assert "W_cv" in hc3.means and "CN/T" in hc3.means

    with pytest.raises(KeyError):
        get_preset_profile("nonexistent_profile")


def test_profile_serialization_and_feature_weights(cpu_engine: FlashL2SCA):
    res = cpu_engine.analyze_text(
        "Although the rain persisted, the students finished their experiment. Short sentences help.",
        include_sentences=True,
    )
    prof = SyntacticProfile.from_results([res], name="single_doc_ref", include_rhythm=True, weights={"MLS": 0.0})
    assert "MLS" not in prof.active_features(include_rhythm=True)
    assert "W_cv" in prof.active_features(include_rhythm=True)
    assert "W_cv" not in prof.active_features(include_rhythm=False)

    roundtrip = SyntacticProfile.from_dict(prof.to_dict())
    assert roundtrip.name == "single_doc_ref"
    assert roundtrip.reward(res, include_rhythm=True) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        SyntacticProfile.from_results([AnalysisResult(status="missing", reason="empty")])


def test_bidirectional_rhythm_protects_parallelism(cpu_engine: FlashL2SCA):
    parallel_refs = [
        "We seek the truth. We share the load. We guard the peace.",
        "They came by land. They fought by sea. They won by grit.",
    ]
    prose_refs = [
        "Honestly, inflation hits groceries first. When fuel prices jump, supermarkets pass that bill straight to families within weeks. Wages lag.",
        "Good coffee takes patience. If you pour boiling water too fast, the grounds channel unevenly and taste bitter. Slow down.",
    ]
    prof_parallel = SyntacticProfile.from_texts(parallel_refs, engine=cpu_engine, include_rhythm=True)
    prof_prose = SyntacticProfile.from_texts(prose_refs, engine=cpu_engine, include_rhythm=True)

    candidate_parallel = "We code for speed. We test for truth. We build for all."
    scorer_par = SyntacticAlignmentScorer(prof_parallel, engine=cpu_engine, include_rhythm=True)
    scorer_pro = SyntacticAlignmentScorer(prof_prose, engine=cpu_engine, include_rhythm=True)

    r_on_parallel = scorer_par.score_rewards([candidate_parallel])[0]
    r_on_prose = scorer_pro.score_rewards([candidate_parallel])[0]
    assert r_on_parallel > 0.85
    assert r_on_parallel > r_on_prose


def test_missing_result_and_invalid_temperature(cpu_engine: FlashL2SCA):
    prof = get_preset_profile("lu2011_weccl_level1")
    missing = AnalysisResult(status="missing", reason="empty")
    assert prof.z_scores(missing) == {}
    assert prof.rms_distance(missing) is None
    assert prof.reward(missing) == 0.0

    with pytest.raises(ValueError):
        prof.reward(missing, temperature=0.0)
    with pytest.raises(ValueError):
        SyntacticAlignmentScorer(prof, engine=cpu_engine, temperature=-1.0)


def test_best_of_n_reranking_and_trl_hook(cpu_engine: FlashL2SCA):
    candidates = [
        "The algorithmic optimization of multi-layered neural architectures necessitates substantial computational expenditure across distributed clusters.",
        "Training large neural networks takes significant computing power because the model updates millions of weights during each step.",
        "",
    ]
    ranked = rank_candidates(candidates, "hc3_human_qa", engine=cpu_engine)
    assert [r["rank"] for r in ranked] == [1, 2, 3]
    assert ranked[0]["reward"] >= ranked[1]["reward"] >= ranked[2]["reward"]
    assert ranked[-1]["reward"] == 0.0

    scorer = SyntacticAlignmentScorer("hc3_human_qa", engine=cpu_engine)
    chat_payload = [
        [{"role": "user", "content": "Explain."}, {"role": "assistant", "content": candidates[1]}],
        {"content": candidates[0]},
        candidates[2],
    ]
    rewards = scorer.trl_reward_func(chat_payload, prompts=["Explain."] * 3)
    assert len(rewards) == 3
    assert rewards[0] > rewards[1] > rewards[2] == 0.0


def test_compare_corpora_effect_sizes(cpu_engine: FlashL2SCA):
    simple = cpu_engine.analyze_batch(
        [
            "The cat slept. Dogs barked loudly at night, and birds sang.",
            "Rain fell early. Kids stayed home, but everyone played games together.",
        ],
        include_sentences=True,
    )
    nominal = cpu_engine.analyze_batch(
        [
            "Macroeconomic fluctuations predominantly manifest within retail sectors through intricate transmission mechanisms. Regional markets adjust.",
            "Elevated energy expenditures systematically amplify logistical distribution costs across interconnected networks. Purchasing power erodes.",
        ],
        include_sentences=True,
    )
    comp = compare_corpora(simple, nominal, reference_label="simple", candidate_label="nominal")
    assert comp["n_reference"] == 2 and comp["n_candidate"] == 2
    assert comp["metrics"]["CN/T"]["cohens_d"] > 0.5
    assert len(comp["top_divergences"]) > 0

    with pytest.raises(ValueError):
        compare_corpora([], nominal)


def test_debias_scores_strips_linear_confounders(cpu_engine: FlashL2SCA):
    texts = [
        "Boiling water kills bacteria quickly because high heat denatures proteins.",
        "Thermal elevation systematically induces macromolecular denaturation across pathogenic microbial populations.",
        "Heat kills germs when you boil water for one full minute.",
        "Pathogenic neutralization necessitates sustained thermodynamic intervention across hydrological substrates.",
        "Clean water matters because contaminated tap water spreads severe illness.",
        "Hydrological sanitization protocols mitigate epidemiological transmission vectors within underserved regions.",
        "",
    ]
    res = cpu_engine.analyze_batch(texts)
    # Orthogonal base scores + strong linear CN/T and W inflation
    true_q = [7.5, 7.6, 7.4, 7.5, 7.7, 7.3, 0.0]
    raw = [
        (q + 2.0 * float(r.indices["CN/T"]) + 0.1 * float(r.counts["W"])) if r.status == "ok" else 0.0
        for q, r in zip(true_q, res)
    ]
    out = debias_scores(raw, res, confounders=("W", "CN/T"))
    assert out["r_squared"] > 0.85
    assert abs(out["correlations_before"]["CN/T"]) > 0.50
    assert abs(out["correlations_after"]["CN/T"]) < 1e-4
    assert abs(out["correlations_after"]["W"]) < 1e-4

    valid_idx = [i for i, r in enumerate(res) if r.status == "ok"]
    mean_before = sum(raw[i] for i in valid_idx) / len(valid_idx)
    mean_after = sum(out["debiased_scores"][i] for i in valid_idx) / len(valid_idx)
    assert math.isclose(mean_before, mean_after, rel_tol=1e-6)

    # Edge cases: empty, <3 items fallback, constant confounder fallback, mismatched lengths
    assert debias_scores([], [])["debiased_scores"] == []
    tiny = debias_scores([1.0, 2.0], res[:2])
    assert tiny["debiased_scores"] == [1.0, 2.0] and tiny["r_squared"] == 0.0
    const_s = debias_scores([1.0, 2.0, 3.0], res[:3], confounders=("S",))
    assert const_s["r_squared"] == 0.0
    with pytest.raises(ValueError):
        debias_scores([1.0], [])


def test_debias_scores_pairwise_baseline_results(cpu_engine: FlashL2SCA):
    cand_texts = [
        "Short hook. Boiling water kills harmful bacteria quickly because high heat denatures essential cellular proteins.",
        "Heat kills germs. Boil water well.",
        "Clean drinking water protects public health, safety, and welfare across rural and urban communities. Simple filters help.",
        "Boiling water removes dangerous microbes cleanly. One full minute is enough for safe daily hydration.",
        "Thermal elevation systematically induces macromolecular denaturation across pathogenic microbial populations.",
        "Water treatment matters. Safe filters remove dirt, rust, and pathogens from household pipes.",
        "Valid candidate text.",
    ]
    base_texts = [
        "Boil water for one minute to kill germs.",
        "Boiling contaminated water rapidly eliminates harmful bacteria, viruses, and parasites across vulnerable households.",
        "Clean water keeps people healthy.",
        "Drinking water needs basic treatment.",
        "Boil water to kill germs.",
        "Filters clean water safely and reliably.",
        "",
    ]
    cand_res = cpu_engine.analyze_batch(cand_texts, include_sentences=True)
    base_res = cpu_engine.analyze_batch(base_texts, include_sentences=True)

    # Construct pairwise preference scores driven by paired deltas (d_W, d_CP/T, d_W_cv)
    base_win = [0.50, 0.52, 0.48, 0.51, 0.49, 0.50, 0.50]
    raw_win = []
    for bw, cr, br in zip(base_win, cand_res, base_res):
        if cr.status == "ok" and br.status == "ok":
            dw = float(cr.counts["W"] - br.counts["W"])
            dcp = float(cr.indices["CP/T"] - br.indices["CP/T"])
            dwcv = float(cr.sentence_dispersion["W_cv"] - br.sentence_dispersion["W_cv"])
            raw_win.append(bw + 0.02 * dw - 0.15 * dcp + 0.25 * dwcv)
        else:
            raw_win.append(bw)

    out = debias_scores(
        raw_win,
        cand_res,
        baseline_results=base_res,
        confounders=("W", "CP/T", "W_cv"),
    )
    assert out["r_squared"] > 0.90
    assert abs(out["correlations_before"]["W"]) > 0.50
    assert abs(out["correlations_after"]["W"]) < 1e-4
    assert abs(out["correlations_after"]["CP/T"]) < 1e-4
    assert abs(out["correlations_after"]["W_cv"]) < 1e-4

    valid_idx = [
        i for i, (cr, br) in enumerate(zip(cand_res, base_res)) if cr.status == "ok" and br.status == "ok"
    ]
    mean_before = sum(raw_win[i] for i in valid_idx) / len(valid_idx)
    mean_after = sum(out["debiased_scores"][i] for i in valid_idx) / len(valid_idx)
    assert math.isclose(mean_before, mean_after, rel_tol=1e-6)
    # Invalid baseline row left untouched
    assert out["debiased_scores"][-1] == pytest.approx(raw_win[-1])

    with pytest.raises(ValueError):
        debias_scores(raw_win, cand_res, baseline_results=base_res[:2])


def test_profile_all_zero_weights_returns_none_distance(cpu_engine: FlashL2SCA):
    res = cpu_engine.analyze_text("Simple clause works.")
    prof = SyntacticProfile(
        name="zero_w",
        means={"MLS": 5.0},
        stds={"MLS": 1.0},
        weights={"MLS": 0.0},
    )
    assert prof.rms_distance(res) is None
    assert prof.reward(res) == 0.0


def test_profile_custom_count_feature_extraction(cpu_engine: FlashL2SCA):
    res = cpu_engine.analyze_text("One short sentence works.")
    prof = SyntacticProfile(name="word_target", means={"W": 4.0}, stds={"W": 1.0})
    assert prof.z_scores(res)["W"] == pytest.approx(0.0)
    assert prof.reward(res) == pytest.approx(1.0)

