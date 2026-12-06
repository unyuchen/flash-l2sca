"""`flash_l2sca`: Zero-Java, GPU/MPS-batched Syntactic Complexity Analyzer (Lu, 2010)."""

from __future__ import annotations

from .engine import FlashL2SCA, analyze_bracketed_trees, resolve_device
from .rules_lu2010 import SUBCOUNT_KEYS, count_tree_structures, explain_tree_matches, rollup_counts
from .schema import (
    AnalysisResult,
    COUNT_DESCRIPTIONS,
    COUNT_GLOSSARY,
    COUNTS,
    DENOMINATORS,
    INDEX_DESCRIPTIONS,
    INDEX_GLOSSARY,
    INDICES,
    NUMERATORS,
    SYNTAX_GROUPS,
    compute_indices,
    describe_measure,
)
from .scorer import StructuredSyntaxScorer
from .tree_ops import RichNode, parse_bracketed_tree, wrap_stanza_tree

__version__ = "0.1.1"

_DEFAULT_ANALYZER: FlashL2SCA | None = None


def _get_default_analyzer() -> FlashL2SCA:
    global _DEFAULT_ANALYZER
    if _DEFAULT_ANALYZER is None:
        _DEFAULT_ANALYZER = FlashL2SCA(auto_download=True)
    return _DEFAULT_ANALYZER


def analyze_text(text: str, *, include_trees: bool = False) -> dict:
    """Convenience one-liner to analyze a single English text."""
    return _get_default_analyzer().analyze_text(text, include_trees=include_trees).to_dict(
        include_trees=include_trees
    )


def analyze_batch(texts: list[str], *, include_trees: bool = False) -> list[dict]:
    """Convenience one-liner to batch-analyze multiple English texts."""
    return [
        r.to_dict(include_trees=include_trees)
        for r in _get_default_analyzer().analyze_batch(texts, include_trees=include_trees)
    ]


__all__ = [
    "__version__",
    "AnalysisResult",
    "COUNTS",
    "COUNT_DESCRIPTIONS",
    "COUNT_GLOSSARY",
    "DENOMINATORS",
    "FlashL2SCA",
    "INDEX_DESCRIPTIONS",
    "INDEX_GLOSSARY",
    "INDICES",
    "NUMERATORS",
    "RichNode",
    "SYNTAX_GROUPS",
    "SUBCOUNT_KEYS",
    "StructuredSyntaxScorer",
    "analyze_batch",
    "analyze_bracketed_trees",
    "analyze_text",
    "compute_indices",
    "count_tree_structures",
    "describe_measure",
    "explain_tree_matches",
    "parse_bracketed_tree",
    "resolve_device",
    "rollup_counts",
    "wrap_stanza_tree",
]
