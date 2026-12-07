"""`flash_l2sca`: Zero-Java, GPU/MPS-batched Syntactic Complexity Analyzer (Lu, 2010)."""

from __future__ import annotations

from .alignment import (
    PRESET_PROFILES,
    SyntacticAlignmentScorer,
    SyntacticProfile,
    compare_corpora,
    debias_scores,
    get_preset_profile,
    list_preset_profiles,
    rank_candidates,
)
from .corpus import (
    EXTRA_SUBCOUNT_COLUMNS,
    format_progress_bar,
    iter_corpus,
    make_hf_map_fn,
    results_to_dataframe,
    results_to_records,
    stream_jsonl,
)
from .engine import FlashL2SCA, analyze_bracketed_trees, resolve_device
from .rules_lu2010 import (
    SPAN_KEYS,
    SUBCOUNT_KEYS,
    SUBSPAN_KEYS,
    count_tree_structures,
    detokenize_leaves,
    explain_tree_matches,
    extract_tree_subspans,
    rollup_counts,
    rollup_spans,
)
from .schema import (
    AnalysisResult,
    COUNT_DESCRIPTIONS,
    COUNT_GLOSSARY,
    COUNTS,
    DENOMINATORS,
    DISPERSION_KEYS,
    INDEX_DESCRIPTIONS,
    INDEX_GLOSSARY,
    INDICES,
    NUMERATORS,
    SUBCOUNT_GLOSSARY,
    SYNTAX_GROUPS,
    compute_indices,
    compute_sentence_dispersion,
    describe_measure,
)
from .scorer import StructuredSyntaxScorer
from .tree_ops import RichNode, parse_bracketed_tree, wrap_stanza_tree

__version__ = "0.2.0"

_DEFAULT_ANALYZER: FlashL2SCA | None = None


def _get_default_analyzer() -> FlashL2SCA:
    global _DEFAULT_ANALYZER
    if _DEFAULT_ANALYZER is None:
        _DEFAULT_ANALYZER = FlashL2SCA(auto_download=True)
    return _DEFAULT_ANALYZER


def analyze_text(
    text: str,
    *,
    include_subcounts: bool = False,
    include_trees: bool = False,
    include_spans: bool = False,
    include_sentences: bool = False,
) -> dict:
    """Convenience one-liner to analyze a single English text."""
    return _get_default_analyzer().analyze_text(
        text,
        include_subcounts=include_subcounts,
        include_trees=include_trees,
        include_spans=include_spans,
        include_sentences=include_sentences,
    ).to_dict()


def analyze_batch(
    texts: list[str],
    *,
    include_subcounts: bool = False,
    include_trees: bool = False,
    include_spans: bool = False,
    include_sentences: bool = False,
) -> list[dict]:
    """Convenience one-liner to batch-analyze multiple English texts."""
    return [
        r.to_dict()
        for r in _get_default_analyzer().analyze_batch(
            texts,
            include_subcounts=include_subcounts,
            include_trees=include_trees,
            include_spans=include_spans,
            include_sentences=include_sentences,
        )
    ]


__all__ = [
    "__version__",
    "AnalysisResult",
    "COUNTS",
    "COUNT_DESCRIPTIONS",
    "COUNT_GLOSSARY",
    "DENOMINATORS",
    "DISPERSION_KEYS",
    "EXTRA_SUBCOUNT_COLUMNS",
    "FlashL2SCA",
    "INDEX_DESCRIPTIONS",
    "INDEX_GLOSSARY",
    "INDICES",
    "NUMERATORS",
    "PRESET_PROFILES",
    "RichNode",
    "SPAN_KEYS",
    "SUBCOUNT_GLOSSARY",
    "SUBCOUNT_KEYS",
    "SUBSPAN_KEYS",
    "SYNTAX_GROUPS",
    "StructuredSyntaxScorer",
    "SyntacticAlignmentScorer",
    "SyntacticProfile",
    "analyze_batch",
    "analyze_bracketed_trees",
    "analyze_text",
    "compare_corpora",
    "compute_indices",
    "compute_sentence_dispersion",
    "count_tree_structures",
    "debias_scores",
    "describe_measure",
    "detokenize_leaves",
    "explain_tree_matches",
    "extract_tree_subspans",
    "format_progress_bar",
    "get_preset_profile",
    "iter_corpus",
    "list_preset_profiles",
    "make_hf_map_fn",
    "parse_bracketed_tree",
    "rank_candidates",
    "resolve_device",
    "results_to_dataframe",
    "results_to_records",
    "rollup_counts",
    "rollup_spans",
    "stream_jsonl",
    "wrap_stanza_tree",
]
