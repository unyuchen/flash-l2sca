"""Golden Penn Treebank constituency tree tests for all 9 counts & 14 Lu (2010) indices."""

from __future__ import annotations

import math

from flash_l2sca import analyze_bracketed_trees


def test_coordination_vs_subordination_contrast():
    # Sentence 1: "I went home, and I slept." -> S=1, C=2, T=2, DC=0, C/T=1.0
    coord_tree = (
        "(ROOT (S (S (NP (PRP I)) (VP (VBD went) (ADVP (RB home)))) "
        "(, ,) (CC and) (S (NP (PRP I)) (VP (VBD slept))) (. .)))"
    )
    res_coord = analyze_bracketed_trees([coord_tree], include_subcounts=True)
    assert res_coord.status == "ok"
    assert res_coord.counts == {
        "W": 6,
        "S": 1,
        "VP": 2,
        "C": 2,
        "T": 2,
        "DC": 0,
        "CT": 0,
        "CP": 0,
        "CN": 0,
    }
    assert math.isclose(res_coord.indices["C/T"], 1.0)
    assert math.isclose(res_coord.indices["T/S"], 2.0)

    # Sentence 2: "I went home because I was tired." -> S=1, C=2, T=1, DC=1, CT=1, C/T=2.0
    subord_tree = (
        "(ROOT (S (NP (PRP I)) (VP (VBD went) (ADVP (RB home)) "
        "(SBAR (IN because) (S (NP (PRP I)) (VP (VBD was) (ADJP (JJ tired)))))) (. .)))"
    )
    res_sub = analyze_bracketed_trees([subord_tree], include_subcounts=True)
    assert res_sub.counts == {
        "W": 7,
        "S": 1,
        "VP": 2,
        "C": 2,
        "T": 1,
        "DC": 1,
        "CT": 1,
        "CP": 0,
        "CN": 0,
    }
    assert math.isclose(res_sub.indices["C/T"], 2.0)
    assert math.isclose(res_sub.indices["DC/C"], 0.5)
    assert math.isclose(res_sub.indices["CT/T"], 1.0)


def test_nonfinite_infinitive_is_not_counted_as_clause():
    # "She wanted to leave early." -> xcomp infinitive VP <# TO is NOT a finite clause C
    inf_tree = (
        "(ROOT (S (NP (PRP She)) (VP (VBD wanted) "
        "(S (VP (TO to) (VP (VB leave) (ADVP (RB early)))))) (. .)))"
    )
    res = analyze_bracketed_trees([inf_tree])
    assert res.counts["S"] == 1
    assert res.counts["T"] == 1
    assert res.counts["C"] == 1
    assert res.counts["VP"] == 2  # outer VP > S and infinitival VP > S
    assert math.isclose(res.indices["C/T"], 1.0)
    assert math.isclose(res.indices["VP/T"], 2.0)


def test_imperative_inverted_question_and_fragment():
    # C1 imperative: `S > ROOT <, (VP <# VB)`
    imp_tree = "(ROOT (S (VP (VB Open) (NP (DT the) (NN door))) (. .)))"
    res_imp = analyze_bracketed_trees([imp_tree], include_subcounts=True)
    assert res_imp.subcounts["C1"] == 1
    assert res_imp.counts["C"] == 1
    assert res_imp.counts["T"] == 1

    # VP2 + C1 inverted copula question: `SQ !< VP` with `VBZ` head
    sq_tree = "(ROOT (SQ (VBZ Is) (NP (PRP she)) (ADJP (JJ ready)) (. ?)))"
    res_sq = analyze_bracketed_trees([sq_tree], include_subcounts=True)
    assert res_sq.subcounts["VP2"] == 1
    assert res_sq.counts["VP"] == 1
    assert res_sq.counts["C"] == 1
    assert res_sq.counts["T"] == 1

    # C2 & T2 root fragment without embedded clause
    frag_tree = "(ROOT (FRAG (WHNP (WDT What)) (NP (DT a) (JJ great) (NN idea)) (. !)))"
    res_frag = analyze_bracketed_trees([frag_tree], include_subcounts=True)
    assert res_frag.subcounts["C2"] == 1
    assert res_frag.subcounts["T2"] == 1
    assert res_frag.counts["C"] == 1
    assert res_frag.counts["T"] == 1


def test_complex_nominals_cn1_cn2_cn3_and_cp():
    # CN3 gerund subject + CP coordinated VP: "Swimming and running keep us healthy."
    gerund_tree = (
        "(ROOT (S (S (VP (VP (VBG Swimming)) (CC and) (VP (VBG running)))) "
        "(VP (VBP keep) (S (NP (PRP us)) (ADJP (JJ healthy)))) (. .)))"
    )
    # Note: outer VP of subject S is `(VP (VP VBG) (CC and) (VP VBG))` -> head child is first `VP`,
    # whereas uncoordinated `(S (VP (VBG Swimming)) (VP (VBP keeps) ...))` directly matches CN3 `S < (VP <# VBG|TO) $+ VP`
    res_ger = analyze_bracketed_trees([gerund_tree], include_subcounts=True)
    assert res_ger.counts["CP"] == 1

    cn3_single = (
        "(ROOT (S (S (VP (VBG Swimming) (PP (IN in) (NP (NN winter))))) "
        "(VP (VBZ builds) (NP (JJ strong) (NN endurance))) (. .)))"
    )
    res_cn3 = analyze_bracketed_trees([cn3_single], include_subcounts=True)
    assert res_cn3.subcounts["CN3"] == 1
    assert res_cn3.subcounts["CN1"] == 1  # `(NP (JJ strong) (NN endurance))`
    assert res_cn3.counts["CN"] == 2

    # CN2 nominal SBAR complement of VP: `SBAR <# (IN < that) > VP`
    cn2_tree = (
        "(ROOT (S (NP (PRP We)) (VP (VBP know) "
        "(SBAR (IN that) (S (NP (PRP it)) (VP (VBZ works))))) (. .)))"
    )
    res_cn2 = analyze_bracketed_trees([cn2_tree], include_subcounts=True)
    assert res_cn2.subcounts["CN2"] == 1
    assert res_cn2.subcounts["DC"] == 1


def test_embedded_coordination_inside_sbar_guard_t1():
    # "She said that [I went home, and I slept]." -> `!>> SBAR|VP` blocks embedded coordinated S from counting as T=2!
    embedded_coord = (
        "(ROOT (S (NP (PRP She)) (VP (VBD said) "
        "(SBAR (IN that) (S (S (NP (PRP I)) (VP (VBD went) (ADVP (RB home)))) "
        "(, ,) (CC and) (S (NP (PRP I)) (VP (VBD slept)))))) (. .)))"
    )
    res = analyze_bracketed_trees([embedded_coord], include_subcounts=True)
    assert res.counts["S"] == 1
    assert res.counts["T"] == 1  # Strictly 1 matrix T-unit, NOT 2!
    assert res.counts["C"] == 3  # Matrix S + 2 finite conjuncts
    # Note: In Lu (2010), `DC : SBAR < C1` checks immediate child `<` (here outer coordinating S, not C1)
    assert res.counts["DC"] == 0
    assert math.isclose(res.indices["C/T"], 3.0)


def test_stacked_auxiliary_vp_parent_guard_vp1():
    # "She has been studying." -> 3 nested VPs, but only outermost `VP > S` counts in VP1!
    aux_tree = (
        "(ROOT (S (NP (PRP She)) (VP (VBZ has) (VP (VBN been) (VP (VBG studying)))) (. .)))"
    )
    res = analyze_bracketed_trees([aux_tree], include_subcounts=True)
    assert res.subcounts["VP1"] == 1
    assert res.counts["VP"] == 1
    assert res.counts["C"] == 1
    assert res.counts["T"] == 1


def test_subject_auxiliary_inversion_sinv():
    # "Rarely had they seen such precision." -> SINV headed by VBD counts as T1 and C1
    sinv_tree = (
        "(ROOT (SINV (ADVP (RB Rarely)) (VBD had) (NP (PRP they)) "
        "(VP (VBN seen) (NP (JJ such) (NN precision))) (. .)))"
    )
    res = analyze_bracketed_trees([sinv_tree], include_subcounts=True)
    assert res.subcounts["T1"] == 1
    assert res.subcounts["C1"] == 1
    assert res.subcounts["VP1"] == 1
    assert res.subcounts["CN1"] == 1


def test_appositive_np_and_nested_maximal_np_guard_cn1():
    # Appositive `(NP (NP My friend) (, ,) (NP a doctor) (, ,))` -> outer NP matches CN1 once (`!> NP`)
    appos_tree = (
        "(ROOT (S (NP (NP (PRP$ My) (NN friend)) (, ,) (NP (DT a) (NN doctor)) (, ,)) "
        "(VP (VBD arrived)) (. .)))"
    )
    res = analyze_bracketed_trees([appos_tree], include_subcounts=True)
    assert res.subcounts["CN1"] == 1
    assert res.counts["CN"] == 1


def test_hyphen_and_punctuation_excluded_from_word_count():
    # Hyphens, dashes, and parens are excluded from `W` per Lu (2010) regex
    punct_tree = (
        "(ROOT (S (NP (-LRB- -LRB-) (NN State-of-the-art) (-RRB- -RRB-) (NNS models)) "
        "(: --) (VP (VBP run) (ADVP (RB fast))) (. .)))"
    )
    res = analyze_bracketed_trees([punct_tree])
    # "State-of-the-art" contains hyphens -> excluded by Lu's `[^()—–-]+` token rule; "models", "run", "fast" -> W=3
    assert res.counts["W"] == 3


def test_wh_question_sbarq_and_coordinated_finite_vp():
    # SBARQ direct question + coordinated finite VPs `< CC < (VP <# VBD)` under a single S
    sbarq = "(ROOT (SBARQ (WHNP (WP What)) (SQ (VBD did) (NP (PRP she)) (VP (VB say))) (. ?)))"
    res_q = analyze_bracketed_trees([sbarq], include_subcounts=True)
    assert res_q.subcounts["T1"] == 1
    assert res_q.subcounts["C1"] == 1

    coord_vp = (
        "(ROOT (S (NP (PRP She)) (VP (VP (VBD sang)) (CC and) (VP (VBD danced))) (. .)))"
    )
    res_cvp = analyze_bracketed_trees([coord_vp], include_subcounts=True)
    assert res_cvp.subcounts["C1"] == 1
    assert res_cvp.subcounts["CP"] == 1
    assert res_cvp.counts["T"] == 1 and res_cvp.counts["C"] == 1


def test_whnp_nominal_clause_and_for_to_subject_cn2():
    # CN2 via `<# WHNP > VP`: "I know [what she wrote]."
    wh_cn2 = (
        "(ROOT (S (NP (PRP I)) (VP (VBP know) "
        "(SBAR (WHNP (WP what)) (S (NP (PRP she)) (VP (VBD wrote))))) (. .)))"
    )
    res_wh = analyze_bracketed_trees([wh_cn2], include_subcounts=True)
    assert res_wh.subcounts["CN2"] == 1
    assert res_wh.subcounts["DC"] == 1

    # CN2 via `<# (IN < For) $+ VP`: "[For him to quit] surprised everyone."
    for_to = (
        "(ROOT (S (SBAR (IN For) (S (NP (PRP him)) (VP (TO to) (VP (VB quit))))) "
        "(VP (VBD surprised) (NP (NN everyone))) (. .)))"
    )
    res_ft = analyze_bracketed_trees([for_to], include_subcounts=True)
    assert res_ft.subcounts["CN2"] == 1
    assert res_ft.subcounts["DC"] == 0  # infinitival S is not finite C1!


def test_empty_bracketed_tree_list_returns_missing():
    res = analyze_bracketed_trees([])
    assert res.status == "missing"
    assert res.reason == "empty_trees"


def test_full_60_passage_840_pair_stanford_tregex_regression():
    """Verify all 60 benchmark passages (164 trees, 840 index pairs) match Stanford Tregex 100%."""
    import json
    from pathlib import Path

    acc_file = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "accuracy_alignment.json"
    data = json.loads(acc_file.read_text(encoding="utf-8"))
    assert len(data["documents"]) == 60
    assert data["subcount_discrepancies"] == 0
    for idx_key, m in data["metrics"].items():
        assert math.isclose(m["mae"], 0.0, abs_tol=1e-9), f"Non-zero MAE on {idx_key}"
        assert math.isclose(m["pearson_r"], 1.0, abs_tol=1e-9), f"Imperfect r on {idx_key}"
