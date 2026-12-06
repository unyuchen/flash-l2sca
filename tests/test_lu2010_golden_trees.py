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
