"""Indexed Penn Treebank constituency tree representation and composable Tregex operators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

from .head_rules import find_head_child

# Labels beginning with `-` (e.g., `-LRB-`, `-RRB-`) keep their full string as basic category.
_UNSET = object()


def strip_function_tags(label: str) -> str:
    """Extract Penn Treebank basic category (e.g., `NP-SBJ-1` -> `NP`, preserving `-LRB-`)."""
    if not label or label[0] == "-":
        return label
    for i, ch in enumerate(label):
        if ch in ("-", "="):
            return label[:i] if i > 0 else label
    return label


@dataclass(slots=True)
class RichNode:
    """Pre-indexed constituency tree node supporting O(1)/O(depth) Tregex relation queries."""

    label: str
    base_label: str
    children: tuple["RichNode", ...] = ()
    parent: "RichNode | None" = None
    child_idx: int = 0
    is_leaf: bool = False
    preorder_id: int = 0
    subtree_end: int = 0
    _head_cache: object = field(default=_UNSET, repr=False)

    @property
    def is_preterminal(self) -> bool:
        return (not self.is_leaf) and len(self.children) == 1 and self.children[0].is_leaf

    @property
    def head_child(self) -> "RichNode | None":
        if self._head_cache is _UNSET:
            self._head_cache = find_head_child(self)
        return self._head_cache  # type: ignore[return-value]

    def iter_preorder(self) -> Iterable["RichNode"]:
        stack: list[RichNode] = [self]
        while stack:
            cur = stack.pop()
            yield cur
            for ch in reversed(cur.children):
                stack.append(ch)

    def iter_proper_descendants(self) -> Iterable["RichNode"]:
        for ch in self.children:
            yield from ch.iter_preorder()

    def leaf_words(self) -> list[str]:
        return [n.label for n in self.iter_preorder() if n.is_leaf]

    def to_bracketed(self) -> str:
        if self.is_leaf:
            return self.label
        inner = " ".join(ch.to_bracketed() for ch in self.children)
        return f"({self.label} {inner})"


def _index_tree(root: RichNode) -> RichNode:
    """Assign preorder intervals [preorder_id, subtree_end) in a single O(N) pass."""
    counter = 0

    def dfs(node: RichNode) -> None:
        nonlocal counter
        node.preorder_id = counter
        counter += 1
        for ch in node.children:
            dfs(ch)
        node.subtree_end = counter

    dfs(root)
    return root


def wrap_stanza_tree(stanza_node) -> RichNode:
    """Wrap a `stanza.models.constituency.parse_tree.Tree` into an indexed `RichNode`."""

    def build(snode, parent: RichNode | None, idx: int) -> RichNode:
        lbl = snode.label
        if snode.is_leaf():
            return RichNode(
                label=lbl,
                base_label=lbl,
                children=(),
                parent=parent,
                child_idx=idx,
                is_leaf=True,
            )
        node = RichNode(
            label=lbl,
            base_label=strip_function_tags(lbl),
            parent=parent,
            child_idx=idx,
            is_leaf=False,
        )
        node.children = tuple(build(ch, node, i) for i, ch in enumerate(snode.children))
        return node

    return _index_tree(build(stanza_node, None, 0))


def parse_bracketed_tree(text: str) -> RichNode:
    """Parse a single Penn Treebank bracketed string `(ROOT (S ...))` into an indexed `RichNode`.

    Used for zero-model unit tests and standalone tree inspection.
    """
    tokens: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in ("(", ")"):
            tokens.append(ch)
            i += 1
        else:
            start = i
            while i < n and (not text[i].isspace()) and text[i] not in ("(", ")"):
                i += 1
            tokens.append(text[start:i])

    if not tokens or tokens[0] != "(":
        raise ValueError("Invalid Penn Treebank bracketed tree string")

    pos = 0

    def parse_node(parent: RichNode | None, idx: int) -> RichNode:
        nonlocal pos
        if tokens[pos] == "(":
            pos += 1
            if pos >= len(tokens) or tokens[pos] in ("(", ")"):
                lbl = ""
            else:
                lbl = tokens[pos]
                pos += 1
            node = RichNode(
                label=lbl,
                base_label=strip_function_tags(lbl),
                parent=parent,
                child_idx=idx,
                is_leaf=False,
            )
            kids: list[RichNode] = []
            k_idx = 0
            while pos < len(tokens) and tokens[pos] != ")":
                kids.append(parse_node(node, k_idx))
                k_idx += 1
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("Unbalanced parentheses in bracketed tree")
            pos += 1
            node.children = tuple(kids)
            return node
        lbl = tokens[pos]
        pos += 1
        return RichNode(
            label=lbl,
            base_label=lbl,
            children=(),
            parent=parent,
            child_idx=idx,
            is_leaf=True,
        )

    root = parse_node(None, 0)
    if pos != len(tokens):
        raise ValueError("Extra trailing tokens after root constituency tree")
    return _index_tree(root)


# ---------------------------------------------------------------------------
# Composable Tregex operator primitives
# ---------------------------------------------------------------------------
Predicate = Callable[[RichNode], bool]


def is_root(node: RichNode) -> bool:
    """Tregex `!> __`: node has no parent."""
    return node.parent is None


def parent_has_label(node: RichNode, labels: set[str] | frozenset[str]) -> bool:
    """Tregex `> L1|L2`: immediate parent exists and its basic label is in `labels`."""
    p = node.parent
    return p is not None and (not p.is_leaf) and p.base_label in labels


def has_child(node: RichNode, pred: Predicate) -> bool:
    """Tregex `< B`: at least one immediate daughter satisfies `pred`."""
    return any(pred(ch) for ch in node.children)


def first_child_matches(node: RichNode, pred: Predicate) -> bool:
    """Tregex `<, B`: first daughter exists and satisfies `pred`."""
    return bool(node.children) and pred(node.children[0])


def dominates(node: RichNode, pred: Predicate) -> bool:
    """Tregex `<< B`: at least one proper descendant satisfies `pred`."""
    return any(pred(desc) for desc in node.iter_proper_descendants())


def has_ancestor_label(node: RichNode, labels: set[str] | frozenset[str]) -> bool:
    """Tregex `>> L1|L2`: at least one proper ancestor has basic label in `labels`."""
    cur = node.parent
    while cur is not None:
        if cur.base_label in labels:
            return True
        cur = cur.parent
    return False


def has_left_sister_label(node: RichNode, labels: set[str] | frozenset[str]) -> bool:
    """Tregex `$-- L1|L2`: some preceding sister under the same parent has basic label in `labels`."""
    p = node.parent
    if p is None or node.child_idx == 0:
        return False
    return any((not sib.is_leaf) and sib.base_label in labels for sib in p.children[: node.child_idx])


def has_right_sister_label(node: RichNode, labels: set[str] | frozenset[str]) -> bool:
    """Tregex `$++ L1|L2`: some following sister under the same parent has basic label in `labels`."""
    p = node.parent
    if p is None:
        return False
    return any((not sib.is_leaf) and sib.base_label in labels for sib in p.children[node.child_idx + 1 :])


def imm_right_sister_has_label(node: RichNode, labels: set[str] | frozenset[str]) -> bool:
    """Tregex `$+ L1|L2`: immediate right sister exists and has basic label in `labels`."""
    p = node.parent
    if p is None:
        return False
    nxt = node.child_idx + 1
    if nxt >= len(p.children):
        return False
    sib = p.children[nxt]
    return (not sib.is_leaf) and sib.base_label in labels


def head_child_matches(node: RichNode, pred: Predicate) -> bool:
    """Tregex `<# B`: immediate Collins head daughter exists and satisfies `pred`."""
    h = node.head_child
    return h is not None and pred(h)
