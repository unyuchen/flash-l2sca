"""Penn Treebank Collins (1999) head-finding rules for Tregex `<#` / `<<#` operators.

Clean-room MIT implementation of Michael Collins's (1999) Penn Treebank head percolation
table as standardized in Stanford Tregex (Levy & Andrew, 2006).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .tree_ops import RichNode

# Penn Treebank punctuation preterminal tags skipped during coordination head adjustment
PTB_PUNCT_TAGS: frozenset[str] = frozenset({"''", "``", "''``", "-LRB-", "-RRB-", ".", ":", ","})

# Search mode + priority tuple per Penn Treebank phrase label (Collins, 1999, Appendix A)
# Modes:
#   - "left":        iterate target categories in priority order; for each, scan daughters left-to-right
#   - "right":       iterate target categories in priority order; for each, scan daughters right-to-left
#   - "leftdis":     scan daughters left-to-right; return first daughter matching ANY target category
#   - "rightdis":    scan daughters right-to-left; return first daughter matching ANY target category
COLLINS_HEAD_RULES: dict[str, tuple[tuple[str, ...], ...]] = {
    "ADJP": (
        (
            "left",
            "NNS",
            "QP",
            "NN",
            "$",
            "ADVP",
            "JJ",
            "VBN",
            "VBG",
            "ADJP",
            "JJR",
            "NP",
            "JJS",
            "DT",
            "FW",
            "RBR",
            "RBS",
            "SBAR",
            "RB",
        ),
    ),
    "ADVP": (
        (
            "right",
            "RB",
            "RBR",
            "RBS",
            "FW",
            "ADVP",
            "TO",
            "CD",
            "JJR",
            "JJ",
            "IN",
            "NP",
            "JJS",
            "NN",
        ),
    ),
    "CONJP": (("right", "CC", "RB", "IN"),),
    "EDITED": (("left",),),
    "FRAG": (("right",),),
    "INTJ": (("left",),),
    "LST": (("right", "LS", ":"),),
    "NAC": (
        (
            "left",
            "NN",
            "NNS",
            "NNP",
            "NNPS",
            "NP",
            "NAC",
            "EX",
            "$",
            "CD",
            "QP",
            "PRP",
            "VBG",
            "JJ",
            "JJS",
            "JJR",
            "ADJP",
            "FW",
        ),
    ),
    "NP": (
        ("rightdis", "NN", "NNP", "NNPS", "NNS", "NX", "POS", "JJR"),
        ("left", "NP"),
        ("rightdis", "$", "ADJP", "PRN"),
        ("right", "CD"),
        ("rightdis", "JJ", "JJS", "RB", "QP"),
    ),
    "NX": (("left",),),
    "PP": (("right", "IN", "TO", "VBG", "VBN", "RP", "FW"),),
    "PRN": (("left",),),
    "PRT": (("right", "RP"),),
    "QP": (
        (
            "left",
            "$",
            "IN",
            "NNS",
            "NN",
            "JJ",
            "RB",
            "DT",
            "CD",
            "NCD",
            "QP",
            "JJR",
            "JJS",
        ),
    ),
    "RRC": (("right", "VP", "NP", "ADVP", "ADJP", "PP"),),
    "S": (("left", "TO", "IN", "VP", "S", "SBAR", "ADJP", "UCP", "NP"),),
    "SBAR": (
        (
            "left",
            "WHNP",
            "WHPP",
            "WHADVP",
            "WHADJP",
            "IN",
            "DT",
            "S",
            "SQ",
            "SINV",
            "SBAR",
            "FRAG",
        ),
    ),
    "SBARQ": (("left", "SQ", "S", "SINV", "SBARQ", "FRAG"),),
    "SINV": (("left", "VBZ", "VBD", "VBP", "VB", "MD", "VP", "S", "SINV", "ADJP", "NP"),),
    "SQ": (("left", "VBZ", "VBD", "VBP", "VB", "MD", "VP", "SQ"),),
    "TYPO": (("left",),),
    "UCP": (("right",),),
    "VP": (
        (
            "left",
            "TO",
            "VBD",
            "VBN",
            "MD",
            "VBZ",
            "VB",
            "VBG",
            "VBP",
            "AUX",
            "AUXG",
            "VP",
            "ADJP",
            "NN",
            "NNS",
            "NP",
        ),
    ),
    "WHADJP": (("left", "CC", "WRB", "JJ", "ADJP"),),
    "WHADVP": (("right", "CC", "WRB"),),
    "WHNP": (("left", "WDT", "WP", "WP$", "WHADJP", "WHPP", "WHNP"),),
    "WHPP": (("right", "IN", "TO", "FW"),),
    "X": (("right",),),
    "XS": (("right", "IN"),),
}


def _scan_daughters(daughters: tuple["RichNode", ...], rule: tuple[str, ...]) -> int:
    direction = rule[0]
    targets = rule[1:]
    n = len(daughters)

    if direction == "left":
        for cat in targets:
            for idx in range(n):
                if daughters[idx].base_label == cat:
                    return idx
        return -1

    if direction == "right":
        for cat in targets:
            for idx in range(n - 1, -1, -1):
                if daughters[idx].base_label == cat:
                    return idx
        return -1

    target_set = set(targets)
    if direction == "leftdis":
        for idx in range(n):
            if daughters[idx].base_label in target_set:
                return idx
        return -1

    if direction == "rightdis":
        for idx in range(n - 1, -1, -1):
            if daughters[idx].base_label in target_set:
                return idx
        return -1

    raise ValueError(f"Unsupported head search direction: {direction}")


def _coordination_fix(head_idx: int, daughters: tuple["RichNode", ...]) -> int:
    """Collins (1999) coordination adjustment: if the chosen head immediately follows CC/CONJP,
    shift head to the preceding conjunct (skipping intervening punctuation preterminals).
    """
    if head_idx >= 2 and daughters[head_idx - 1].base_label in ("CC", "CONJP"):
        cand = head_idx - 2
        # Match Stanford CollinsHeadFinder.postOperationFix behavior
        first_node = daughters[cand]
        while cand >= 0 and first_node.is_preterminal and first_node.base_label in PTB_PUNCT_TAGS:
            cand -= 1
        if cand >= 0:
            return cand
    return head_idx


def find_head_child(node: "RichNode") -> "RichNode | None":
    """Return the immediate head daughter of `node` under Collins (1999) rules (`<#` operator)."""
    if node.is_leaf or not node.children:
        return None
    daughters = node.children
    if len(daughters) == 1:
        return daughters[0]

    cat = node.base_label
    if cat.startswith("@"):
        cat = cat[1:]

    rules = COLLINS_HEAD_RULES.get(cat)
    if rules is None:
        return None

    last_idx = len(rules) - 1
    for i, rule in enumerate(rules):
        head_idx = _scan_daughters(daughters, rule)
        if head_idx >= 0:
            return daughters[_coordination_fix(head_idx, daughters)]
        if i == last_idx:
            # Fallback to leftmost or rightmost daughter depending on final rule direction
            return daughters[0] if rule[0].startswith("left") else daughters[-1]
    return None
