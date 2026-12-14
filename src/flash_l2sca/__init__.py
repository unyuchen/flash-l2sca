"""`flash_l2sca`: Zero-Java, GPU/MPS-batched Syntactic Complexity Analyzer (Lu, 2010)."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .markdown import (
    AnalysisMode,
    InlinePolicy,
    MarkdownConfig,
    MarkdownDiagnostics,
    MarkdownInspection,
    PrimaryStratum,
    ReliabilityLevel,
    inspect_markdown,
    inspect_markdown_batch,
)
from .rules_lu2010 import (
    SPAN_KEYS,
    SUBCOUNT_KEYS,
    SUBSPAN_KEYS,
    count_tree_structures,
    count_tree_structures_with_placeholders,
    detokenize_leaves,
    explain_tree_matches,
    extract_tree_subspans,
    rollup_counts,
    rollup_spans,
    unmask_surface_text,
)
from .schema import (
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
    AnalysisResult,
    MarkdownAnalysisResult,
    compute_indices,
    compute_sentence_dispersion,
    describe_measure,
)
from .tree_ops import RichNode, parse_bracketed_tree, wrap_stanza_tree

__version__ = "0.3.0"

if TYPE_CHECKING:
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
    from .engine import (
        FlashL2SCA,
        analyze,
        analyze_batch,
        analyze_bracketed_trees,
        analyze_text,
        resolve_device,
    )
    from .scorer import StructuredSyntaxScorer

_LAZY = {
    **dict.fromkeys(
        (
            "PRESET_PROFILES",
            "SyntacticAlignmentScorer",
            "SyntacticProfile",
            "compare_corpora",
            "debias_scores",
            "get_preset_profile",
            "list_preset_profiles",
            "rank_candidates",
        ),
        ".alignment",
    ),
    **dict.fromkeys(
        (
            "EXTRA_SUBCOUNT_COLUMNS",
            "format_progress_bar",
            "iter_corpus",
            "make_hf_map_fn",
            "results_to_dataframe",
            "results_to_records",
            "stream_jsonl",
        ),
        ".corpus",
    ),
    **dict.fromkeys(
        (
            "FlashL2SCA",
            "analyze_bracketed_trees",
            "resolve_device",
            "analyze",
            "analyze_text",
            "analyze_batch",
        ),
        ".engine",
    ),
    **dict.fromkeys(("StructuredSyntaxScorer",), ".scorer"),
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_LAZY[name], __name__), name)
    globals()[name] = value
    return value


_DEFAULT_ANALYZER: FlashL2SCA | None = None


def _get_default_analyzer() -> FlashL2SCA:
    global _DEFAULT_ANALYZER
    if _DEFAULT_ANALYZER is None:
        from .engine import FlashL2SCA

        _DEFAULT_ANALYZER = FlashL2SCA(auto_download=True)
    return _DEFAULT_ANALYZER


__all__ = [
    "COUNTS",
    "COUNT_DESCRIPTIONS",
    "COUNT_GLOSSARY",
    "DENOMINATORS",
    "DISPERSION_KEYS",
    "EXTRA_SUBCOUNT_COLUMNS",
    "INDEX_DESCRIPTIONS",
    "INDEX_GLOSSARY",
    "INDICES",
    "NUMERATORS",
    "PRESET_PROFILES",
    "SPAN_KEYS",
    "SUBCOUNT_GLOSSARY",
    "SUBCOUNT_KEYS",
    "SUBSPAN_KEYS",
    "SYNTAX_GROUPS",
    "AnalysisMode",
    "AnalysisResult",
    "FlashL2SCA",
    "InlinePolicy",
    "MarkdownAnalysisResult",
    "MarkdownConfig",
    "MarkdownDiagnostics",
    "MarkdownInspection",
    "PrimaryStratum",
    "ReliabilityLevel",
    "RichNode",
    "StructuredSyntaxScorer",
    "SyntacticAlignmentScorer",
    "SyntacticProfile",
    "__version__",
    "analyze",
    "analyze_batch",
    "analyze_bracketed_trees",
    "analyze_text",
    "compare_corpora",
    "compute_indices",
    "compute_sentence_dispersion",
    "count_tree_structures",
    "count_tree_structures_with_placeholders",
    "debias_scores",
    "describe_measure",
    "detokenize_leaves",
    "explain_tree_matches",
    "extract_tree_subspans",
    "format_progress_bar",
    "get_preset_profile",
    "inspect_markdown",
    "inspect_markdown_batch",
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
    "unmask_surface_text",
    "wrap_stanza_tree",
]
