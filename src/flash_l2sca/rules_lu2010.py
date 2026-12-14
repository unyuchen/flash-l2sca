"""Exact Lu (2010) L2SCA syntactic structure rules translated from Stanford Tregex.

Reference:
    Lu, X. (2010). Automatic analysis of syntactic complexity in second language writing.
    International Journal of Corpus Linguistics, 15(4), 474-496.

Every sub-pattern below preserves a strict 1-to-1 correspondence with the original
L2SCA Tregex definitions:
  - S   : `ROOT !> __`
  - VP1 : `VP > S|SINV|SQ`
  - VP2 : `MD|VBZ|VBP|VBD > (SQ !< VP)`
  - C1  : `S|SINV|SQ [> ROOT <, (VP <# VB) | <# MD|VBZ|VBP|VBD | < (VP [<# MD|VBP|VBZ|VBD | < CC < (VP <# MD|VBP|VBZ|VBD)])]`
  - C2  : `FRAG > ROOT !<< C1`
  - T1  : `S|SBARQ|SINV|SQ > ROOT | [$-- S|SBARQ|SINV|SQ !>> SBAR|VP]`
  - T2  : `FRAG > ROOT !<< T1`
  - CN1 : `NP !> NP [<< JJ|POS|PP|S|VBG | << (NP $++ NP !$+ CC)]`
  - CN2 : `SBAR [<# WHNP | <# (IN < That|that|For|for) | <, S] & [$+ VP | > VP]`
  - CN3 : `S < (VP <# VBG|TO) $+ VP`
  - DC  : `SBAR < C1`
  - CT  : `T1 << DC`
  - CP  : `ADJP|ADVP|NP|VP < CC`
  - W   : preterminal `(POS token)` matching `\\([A-Z]+\\$? [^()—–-]+\\)`
"""

from __future__ import annotations

import re
from typing import Callable

from .markdown import SENTINEL_DISPLAY_MAP
from .tree_ops import (
    RichNode,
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
)

# Tag sets used across Lu (2010) rules
_ROOT_SET: frozenset[str] = frozenset({"ROOT"})
_CLAUSE_SET: frozenset[str] = frozenset({"S", "SINV", "SQ"})
_TUNIT_SET: frozenset[str] = frozenset({"S", "SBARQ", "SINV", "SQ"})
_FINITE_VERBS: frozenset[str] = frozenset({"MD", "VBZ", "VBP", "VBD"})
_NONFINITE_GER_INF: frozenset[str] = frozenset({"VBG", "TO"})
_SBAR_VP_SET: frozenset[str] = frozenset({"SBAR", "VP"})
_CN1_DESC_SET: frozenset[str] = frozenset({"JJ", "POS", "PP", "S", "VBG"})
_CN2_COMPLEMENTIZERS: frozenset[str] = frozenset({"That", "that", "For", "for"})
_CP_PHRASE_SET: frozenset[str] = frozenset({"ADJP", "ADVP", "NP", "VP"})
_NP_SET: frozenset[str] = frozenset({"NP"})
_VP_SET: frozenset[str] = frozenset({"VP"})
_CC_SET: frozenset[str] = frozenset({"CC"})

# Word preterminal POS & token patterns matching original L2SCA `\([A-Z]+\$? [^()—–-]+\)`
_WORD_POS_RE = re.compile(r"^[A-Z]+\$?$")
_FORBIDDEN_WORD_CHARS = frozenset({"(", ")", "—", "–", "-"})


def is_word_preterminal(node: RichNode) -> bool:
    """Match preterminal `(POS token)` counted as `W` in original L2SCA."""
    if not node.is_preterminal:
        return False
    if not _WORD_POS_RE.match(node.label):
        return False
    tok = node.children[0].label
    return bool(tok) and not any(ch in _FORBIDDEN_WORD_CHARS for ch in tok)


def _is_nonleaf_label(node: RichNode, target: str) -> bool:
    return (not node.is_leaf) and node.base_label == target


def _is_any_label(node: RichNode, targets: frozenset[str]) -> bool:
    """In Stanford Tregex, a bare category literal matches ANY tree node (including leaves)
    whose basic label equals that literal. Using `base_label in targets` preserves 100%
    parity with Stanford Tregex.
    """
    return node.base_label in targets


def _is_vp_headed_by_vb(node: RichNode) -> bool:
    """Match `VP <# VB`."""
    return node.base_label == "VP" and head_child_matches(node, lambda h: h.base_label == "VB")


def _is_vp_headed_by_finite(node: RichNode) -> bool:
    """Match `VP <# MD|VBP|VBZ|VBD`."""
    return node.base_label == "VP" and head_child_matches(node, lambda h: h.base_label in _FINITE_VERBS)


def _is_finite_or_coord_finite_vp(node: RichNode) -> bool:
    """Match `VP [<# MD|VBP|VBZ|VBD | < CC < (VP <# MD|VBP|VBZ|VBD)]`."""
    if node.base_label != "VP":
        return False
    if head_child_matches(node, lambda h: h.base_label in _FINITE_VERBS):
        return True
    return has_child(node, lambda c: c.base_label == "CC") and has_child(node, _is_vp_headed_by_finite)


# ---------------------------------------------------------------------------
# 12 Tregex Sub-Structure Predicates
# ---------------------------------------------------------------------------


def match_S(node: RichNode) -> bool:
    """`ROOT !> __`"""
    return node.base_label == "ROOT" and is_root(node)


def match_VP1(node: RichNode) -> bool:
    """`VP > S|SINV|SQ`"""
    return node.base_label == "VP" and parent_has_label(node, _CLAUSE_SET)


def match_VP2(node: RichNode) -> bool:
    """`MD|VBZ|VBP|VBD > (SQ !< VP)`"""
    if node.base_label not in _FINITE_VERBS:
        return False
    p = node.parent
    if p is None or p.base_label != "SQ":
        return False
    return not has_child(p, lambda ch: ch.base_label == "VP")


def match_C1(node: RichNode) -> bool:
    """`S|SINV|SQ [> ROOT <, (VP <# VB) | <# MD|VBZ|VBP|VBD | < (VP [<# MD|VBP|VBZ|VBD | < CC < (VP <# MD|VBP|VBZ|VBD)])]`"""
    if node.base_label not in _CLAUSE_SET:
        return False
    # Disjunct 1: imperative root clause `> ROOT <, (VP <# VB)`
    if parent_has_label(node, _ROOT_SET) and first_child_matches(node, _is_vp_headed_by_vb):
        return True
    # Disjunct 2: inverted/direct finite head `<# MD|VBZ|VBP|VBD`
    if head_child_matches(node, lambda h: h.base_label in _FINITE_VERBS):
        return True
    # Disjunct 3: finite VP or coordinated finite VP child
    return has_child(node, _is_finite_or_coord_finite_vp)


def match_C2(node: RichNode) -> bool:
    """`FRAG > ROOT !<< C1`"""
    return (
        node.base_label == "FRAG"
        and parent_has_label(node, _ROOT_SET)
        and not dominates(node, match_C1)
    )


def match_T1(node: RichNode) -> bool:
    """`S|SBARQ|SINV|SQ > ROOT | [$-- S|SBARQ|SINV|SQ !>> SBAR|VP]`"""
    if node.base_label not in _TUNIT_SET:
        return False
    if parent_has_label(node, _ROOT_SET):
        return True
    return has_left_sister_label(node, _TUNIT_SET) and not has_ancestor_label(node, _SBAR_VP_SET)


def match_T2(node: RichNode) -> bool:
    """`FRAG > ROOT !<< T1`"""
    return (
        node.base_label == "FRAG"
        and parent_has_label(node, _ROOT_SET)
        and not dominates(node, match_T1)
    )


def _is_appositive_np(node: RichNode) -> bool:
    """Match `NP $++ NP !$+ CC` inside `CN1`."""
    return (
        node.base_label == "NP"
        and has_right_sister_label(node, _NP_SET)
        and not imm_right_sister_has_label(node, _CC_SET)
    )


def match_CN1(node: RichNode) -> bool:
    """`NP !> NP [<< JJ|POS|PP|S|VBG | << (NP $++ NP !$+ CC)]`"""
    if node.base_label != "NP":
        return False
    if parent_has_label(node, _NP_SET):
        return False
    return dominates(node, lambda d: _is_any_label(d, _CN1_DESC_SET) or _is_appositive_np(d))


def _is_that_for_in(node: RichNode) -> bool:
    """Match `IN < That|that|For|for`."""
    return node.base_label == "IN" and has_child(node, lambda ch: ch.base_label in _CN2_COMPLEMENTIZERS)


def match_CN2(node: RichNode) -> bool:
    """`SBAR [<# WHNP | <# (IN < That|that|For|for) | <, S] & [$+ VP | > VP]`"""
    if node.base_label != "SBAR":
        return False
    in_nominal_position = imm_right_sister_has_label(node, _VP_SET) or parent_has_label(node, _VP_SET)
    if not in_nominal_position:
        return False
    return (
        head_child_matches(node, lambda h: h.base_label == "WHNP")
        or head_child_matches(node, _is_that_for_in)
        or first_child_matches(node, lambda ch: ch.base_label == "S")
    )


def match_CN3(node: RichNode) -> bool:
    """`S < (VP <# VBG|TO) $+ VP`"""
    if node.base_label != "S":
        return False
    if not imm_right_sister_has_label(node, _VP_SET):
        return False
    return has_child(
        node,
        lambda ch: ch.base_label == "VP"
        and head_child_matches(ch, lambda h: h.base_label in _NONFINITE_GER_INF),
    )


def match_DC(node: RichNode) -> bool:
    """`SBAR < C1`"""
    return node.base_label == "SBAR" and has_child(node, match_C1)


def match_CT(node: RichNode) -> bool:
    """`T1 << DC`"""
    return match_T1(node) and dominates(node, match_DC)


def match_CP(node: RichNode) -> bool:
    """`ADJP|ADVP|NP|VP < CC`"""
    return node.base_label in _CP_PHRASE_SET and has_child(node, lambda ch: ch.base_label == "CC")


# Ordered sub-pattern registry for diagnostics & blog transparency
SUBPATTERN_REGISTRY: tuple[tuple[str, Callable[[RichNode], bool]], ...] = (
    ("S", match_S),
    ("VP1", match_VP1),
    ("VP2", match_VP2),
    ("C1", match_C1),
    ("C2", match_C2),
    ("T1", match_T1),
    ("T2", match_T2),
    ("DC", match_DC),
    ("CT", match_CT),
    ("CP", match_CP),
    ("CN1", match_CN1),
    ("CN2", match_CN2),
    ("CN3", match_CN3),
)

SUBCOUNT_KEYS: tuple[str, ...] = (
    "W",
    "S",
    "VP1",
    "VP2",
    "C1",
    "C2",
    "T1",
    "T2",
    "DC",
    "CT",
    "CP",
    "CN1",
    "CN2",
    "CN3",
)


def unmask_surface_text(text: str) -> str:
    """Display parser sentinels as human-readable surface tokens."""
    for word, label in SENTINEL_DISPLAY_MAP.items():
        text = text.replace(word, label)
    return text


def count_tree_structures(
    root: RichNode, *, placeholder_tokens: frozenset[str] | None = None,
    count_placeholders_in_w: bool = True,
) -> dict[str, int]:
    """Count W and the 13 Lu substructures, optionally excluding placeholder leaves."""
    return count_tree_structures_with_placeholders(
        root, placeholder_tokens, count_in_w=count_placeholders_in_w
    )[0]


def count_tree_structures_with_placeholders(
    root: RichNode, placeholder_tokens: frozenset[str] | None, *, count_in_w: bool,
) -> tuple[dict[str, int], int]:
    sub = dict.fromkeys(SUBCOUNT_KEYS, 0)
    hits = 0
    for node in root.iter_preorder():
        if is_word_preterminal(node):
            sub["W"] += 1
            if placeholder_tokens and node.children[0].label in placeholder_tokens:
                hits += 1
        for name, pred in SUBPATTERN_REGISTRY:
            if pred(node):
                sub[name] += 1
    if not count_in_w:
        sub["W"] -= hits
    return sub, hits


def rollup_counts(subcounts: dict[str, int]) -> dict[str, int]:
    """Aggregate sub-pattern counts into the 9 canonical Lu (2010) counts."""
    return {
        "W": subcounts["W"],
        "S": subcounts["S"],
        "VP": subcounts["VP1"] + subcounts["VP2"],
        "C": subcounts["C1"] + subcounts["C2"],
        "T": subcounts["T1"] + subcounts["T2"],
        "DC": subcounts["DC"],
        "CT": subcounts["CT"],
        "CP": subcounts["CP"],
        "CN": subcounts["CN1"] + subcounts["CN2"] + subcounts["CN3"],
    }


SPAN_KEYS: tuple[str, ...] = ("VP", "C", "T", "DC", "CT", "CP", "CN")
SUBSPAN_KEYS: tuple[str, ...] = (
    "VP1",
    "VP2",
    "C1",
    "C2",
    "T1",
    "T2",
    "DC",
    "CT",
    "CP",
    "CN1",
    "CN2",
    "CN3",
)

_PTB_TOKEN_UNESCAPE: dict[str, str] = {
    "-LRB-": "(",
    "-RRB-": ")",
    "-LSB-": "[",
    "-RSB-": "]",
    "-LCB-": "{",
    "-RCB-": "}",
    "``": '"',
    "''": '"',
}
_NO_SPACE_BEFORE: frozenset[str] = frozenset(
    {".", ",", ";", ":", "!", "?", ")", "]", "}", "%", "-", "–", "—", "n't", "'s", "'re", "'ve", "'ll", "'d", "'m", "'"}
)
_NO_SPACE_AFTER: frozenset[str] = frozenset({"(", "[", "{", "$", "#", "-", "–", "—"})


def detokenize_leaves(tokens: list[str]) -> str:
    """Convert Penn Treebank leaf tokens into a clean, natural surface text span."""
    if not tokens:
        return ""
    out: list[str] = []
    open_quote = False
    for raw in tokens:
        tok = _PTB_TOKEN_UNESCAPE.get(raw, raw)
        if tok == '"':
            if not open_quote:
                if out and out[-1] not in _NO_SPACE_AFTER:
                    out.append(" ")
                out.append('"')
                open_quote = True
            else:
                out.append('"')
                open_quote = False
            continue
        lower = tok.lower()
        if not out:
            out.append(tok)
        elif (
            tok in _NO_SPACE_BEFORE
            or lower in _NO_SPACE_BEFORE
            or out[-1] in _NO_SPACE_AFTER
            or (out[-1] == '"' and open_quote)
        ):
            out.append(tok)
        else:
            out.append(" ")
            out.append(tok)
    return "".join(out)


def extract_tree_subspans(root: RichNode) -> dict[str, list[str]]:
    """Extract clean surface-text spans matched by each of the 12 structural sub-patterns."""
    subspans: dict[str, list[str]] = {k: [] for k in SUBSPAN_KEYS}
    for node in root.iter_preorder():
        for name, pred in SUBPATTERN_REGISTRY:
            if name == "S":
                continue
            if pred(node):
                subspans[name].append(detokenize_leaves(node.leaf_words()))
    return subspans


def rollup_spans(subspans: dict[str, list[str]]) -> dict[str, list[str]]:
    """Roll up sub-pattern surface spans into the 7 canonical structural span lists."""
    return {
        "VP": [*subspans["VP1"], *subspans["VP2"]],
        "C": [*subspans["C1"], *subspans["C2"]],
        "T": [*subspans["T1"], *subspans["T2"]],
        "DC": list(subspans["DC"]),
        "CT": list(subspans["CT"]),
        "CP": list(subspans["CP"]),
        "CN": [*subspans["CN1"], *subspans["CN2"], *subspans["CN3"]],
    }


def explain_tree_matches(root: RichNode) -> dict[str, list[str]]:
    """Return human-readable matched subtrees per sub-pattern for debugging and visualization."""
    matches: dict[str, list[str]] = {name: [] for name, _ in SUBPATTERN_REGISTRY}
    for node in root.iter_preorder():
        for name, pred in SUBPATTERN_REGISTRY:
            if pred(node):
                span = " ".join(node.leaf_words())
                matches[name].append(f"{span} :: {node.to_bracketed()}")
    return matches
