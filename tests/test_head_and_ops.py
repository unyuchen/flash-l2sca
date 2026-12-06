"""Unit tests for Penn Treebank Collins (1999) HeadFinder and Tregex operators."""

from __future__ import annotations

from flash_l2sca.tree_ops import (
    dominates,
    first_child_matches,
    has_ancestor_label,
    has_child,
    has_left_sister_label,
    has_right_sister_label,
    head_child_matches,
    imm_right_sister_has_label,
    is_root,
    parent_has_label,
    parse_bracketed_tree,
    strip_function_tags,
)


def test_strip_function_tags():
    assert strip_function_tags("NP-SBJ-1") == "NP"
    assert strip_function_tags("S=2") == "S"
    assert strip_function_tags("-LRB-") == "-LRB-"
    assert strip_function_tags("-RRB-") == "-RRB-"
    assert strip_function_tags("PRP$") == "PRP$"


def test_collins_vp_head_priority():
    # Auxiliary VBZ takes priority over nested VP
    tree = parse_bracketed_tree("(VP (VBZ has) (VP (VBN been) (VP (VBG studying))))")
    assert tree.head_child is not None
    assert tree.head_child.label == "VBZ"

    # Modal MD takes priority over VB
    modal_vp = parse_bracketed_tree("(VP (MD would) (ADVP (RB inevitably)) (VP (VB cause)))")
    assert modal_vp.head_child is not None
    assert modal_vp.head_child.label == "MD"

    # Infinitival TO takes priority over VB
    inf_vp = parse_bracketed_tree("(VP (TO to) (VP (VB sleep)))")
    assert inf_vp.head_child is not None
    assert inf_vp.head_child.label == "TO"


def test_collins_coordination_head_fix():
    # In coordinated NP `(NP (NP A) (CC and) (NP B))`, head is first conjunct
    coord_np = parse_bracketed_tree("(NP (NP (DT the) (NN cat)) (CC and) (NP (DT the) (NN dog)))")
    assert coord_np.head_child is not None
    assert coord_np.head_child.child_idx == 0


def test_tregex_primitives_navigation():
    root = parse_bracketed_tree(
        "(ROOT (S (S (NP (PRP I)) (VP (VBD left))) (, ,) (CC and) (S (NP (PRP she)) (VP (VBD stayed))) (. .)))"
    )
    assert is_root(root)
    outer_s = root.children[0]
    assert parent_has_label(outer_s, frozenset({"ROOT"}))
    assert first_child_matches(outer_s, lambda n: n.base_label == "S")

    s1 = outer_s.children[0]
    cc = outer_s.children[2]
    s2 = outer_s.children[3]

    assert not has_left_sister_label(s1, frozenset({"S"}))
    assert has_right_sister_label(s1, frozenset({"S"}))
    assert not imm_right_sister_has_label(s1, frozenset({"CC"}))  # comma is in between
    assert imm_right_sister_has_label(cc, frozenset({"S"}))
    assert has_left_sister_label(s2, frozenset({"S"}))
    assert has_ancestor_label(s2, frozenset({"S", "ROOT"}))
    assert not has_ancestor_label(s2, frozenset({"SBAR", "VP"}))
    assert dominates(outer_s, lambda n: n.base_label == "VBD")
    assert has_child(s2, lambda n: head_child_matches(n, lambda h: h.base_label == "VBD"))
