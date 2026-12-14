"""GPU/MPS-resident Stanza constituency batching engine for Lu (2010) L2SCA."""

from __future__ import annotations

import importlib.util
import os
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, fields
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, overload

import stanza
import torch
from stanza.models.common.doc import Document, Sentence, Word

from .markdown import (
    ALL_SENTINELS,
    AnalysisMode,
    MarkdownConfig,
    MarkdownDiagnostics,
    MarkdownInspection,
    inspect_markdown,
    reliability_flags,
)
from .rules_lu2010 import (
    SUBCOUNT_KEYS,
    SUBSPAN_KEYS,
    count_tree_structures,
    count_tree_structures_with_placeholders,
    detokenize_leaves,
    extract_tree_subspans,
    is_word_preterminal,
    rollup_counts,
    rollup_spans,
    unmask_surface_text,
)
from .schema import (
    AnalysisResult,
    MarkdownAnalysisResult,
    compute_indices,
    compute_sentence_dispersion,
)
from .tree_ops import RichNode, parse_bracketed_tree, wrap_stanza_tree


def resolve_device(device: str | None = None) -> str:
    """Select the fastest available accelerator (`mps` -> `cuda` -> `cpu`)."""
    if device is not None:
        return device
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# Measured defaults (see benchmarks/): both sizes count *sentences*. Stanza additionally caps each POS
# batch by a token limit, so a large POS batch size is safe against out-of-memory on long sentences.
# Across Apple Silicon (MPS) and NVIDIA GPUs (T4, L4), `batch_size=128` hits the throughput plateau
# while keeping memory ~2x lower than `256` (friendly to 8 GB laptops and shared GPUs).
DEFAULT_POS_BATCH_SIZE = 1000
DEFAULT_CONSTITUENCY_BATCH_SIZE: dict[str, int] = {"mps": 128, "cuda": 128, "cpu": 64}


ParserProfile = Literal["fast", "accurate"]
HyphenPolicy = Literal["auto", "split", "merge", "ptb_native"]

PROFILE_SPECS: dict[str, dict[str, Any]] = {
    "fast": {
        "tokenize": "combined_nocharlm",
        "mwt": "combined",
        "pos": "combined_charlm",
        "constituency": "ptb3-revised_charlm",
        "default_hyphen_policy": "split",
        "default_batch_size": DEFAULT_CONSTITUENCY_BATCH_SIZE,
        "default_pos_batch_size": DEFAULT_POS_BATCH_SIZE,
    },
    "accurate": {
        "tokenize": "combined_nocharlm",
        "mwt": "combined",
        "pos": "combined_electra-large",
        "constituency": "ptb3_electra-large",
        "default_hyphen_policy": "ptb_native",
        "default_batch_size": {"mps": 32, "cuda": 64, "cpu": 16},
        "default_pos_batch_size": 500,
    },
}


def _has_cached_en_models(
    dir_path: str | Path | None,
    *,
    tokenize_package: str = "combined_nocharlm",
    pos_package: str = "combined_charlm",
    constituency_package: str = "ptb3-revised_charlm",
) -> bool:
    """Check actual weights, since different profiles share a cache directory."""
    if dir_path is None:
        return False
    base = Path(dir_path)
    return (
        (base / "resources.json").is_file()
        and (base / "en" / "tokenize" / f"{tokenize_package}.pt").is_file()
        and (base / "en" / "pos" / f"{pos_package}.pt").is_file()
        and (base / "en" / "constituency" / f"{constituency_package}.pt").is_file()
    )


_HYPHEN_PART_RE = re.compile(r"^[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*$")


def _is_intraword_hyphen_triple(left: Word, mid: Word, right: Word) -> bool:
    return (
        mid.text == "-"
        and left.start_char is not None
        and left.end_char is not None
        and mid.end_char is not None
        and right.end_char is not None
        and left.end_char == mid.start_char
        and mid.end_char == right.start_char
        and left.text not in ALL_SENTINELS
        and right.text not in ALL_SENTINELS
        and _HYPHEN_PART_RE.fullmatch(left.text) is not None
        and _HYPHEN_PART_RE.fullmatch(right.text) is not None
    )


def _hyphen_chains(words: Sequence[Word]) -> Iterator[tuple[int, int]]:
    """Yield inclusive word-index bounds of maximal contiguous chains."""
    i = 0
    while i + 2 < len(words):
        start = i
        while i + 2 < len(words) and _is_intraword_hyphen_triple(words[i], words[i+1], words[i+2]):
            i += 2
        if i > start:
            yield start, i
        i += 1


def _remerge_intraword_hyphens(doc: Document) -> Document:
    """Rebuild only affected sentences, preserving offsets and expanded MWT words."""
    changed = {}
    for index, sentence in enumerate(doc.sentences):
        words = sentence.words
        chains = dict(_hyphen_chains(words))
        if not chains:
            continue
        tokens = []
        i = 0
        while i < len(words):
            end = chains.get(i, i)
            tokens.append({
                "id": len(tokens) + 1,
                "text": "".join(w.text for w in words[i:end+1]),
                "start_char": words[i].start_char,
                "end_char": words[end].end_char,
            })
            i = end + 1
        changed[index] = tokens
    if not changed:
        return doc
    rebuilt = Document(list(changed.values()), text=doc.text)
    sentences = list(doc.sentences)
    for index, sentence in zip(changed, rebuilt.sentences, strict=True):
        sentence.index = index
        sentence.sent_id = sentences[index].sent_id
        sentence.text = sentences[index].text
        sentences[index] = sentence
    rebuilt.sentences = sentences
    rebuilt.num_tokens = sum(len(s.tokens) for s in sentences)
    rebuilt.num_words = sum(len(s.words) for s in sentences)
    return rebuilt


def _count_intraword_hyphen_excess(sent: Sentence, root: RichNode) -> int:
    """Deduct only parts counted by Lu's original preterminal predicate."""
    chains = list(_hyphen_chains(sent.words))
    if not chains:
        return 0
    preterms = [node for node in root.iter_preorder() if node.is_preterminal]
    if len(preterms) != len(sent.words):
        raise ValueError("Constituency leaves do not align with the tokenized sentence")
    excess = 0
    for start, end in chains:
        counted = sum(is_word_preterminal(preterms[i]) for i in range(start, end+1, 2))
        excess += max(0, counted - 1)
    return excess


def _stanza_default_model_dir() -> Path | None:
    """Return Stanza's version-specific default model directory when available."""
    try:
        from stanza.resources import common as stanza_common

        raw_dir = getattr(stanza_common, "DEFAULT_MODEL_DIR", None)
        if raw_dir:
            return Path(raw_dir).expanduser()
    except Exception:
        return None
    return None


def resolve_model_dir(model_dir: str | Path | None = None) -> str | None:
    """Resolve Stanza model directory, preferring explicit path, env var, repo cache, Stanza default cache, or legacy home cache."""
    if model_dir is not None:
        return str(Path(model_dir).expanduser().resolve())
    env_dir = os.environ.get("STANZA_RESOURCES_DIR")
    if env_dir:
        return str(Path(env_dir).expanduser().resolve())
    # Check repository-local `.stanza_resources` if running from a source checkout
    repo_cache = Path(__file__).resolve().parents[2] / ".stanza_resources"
    if (repo_cache / "resources.json").is_file():
        return str(repo_cache)
    # Check Stanza's own default cache directory (e.g., ~/Library/Caches/stanza/<ver>/resources on Stanza >=1.15)
    stanza_default = _stanza_default_model_dir()
    if stanza_default is not None and (stanza_default / "resources.json").is_file():
        return str(stanza_default.resolve())
    home_cache = Path.home() / "stanza_resources"
    if (home_cache / "resources.json").is_file():
        return str(home_cache)
    return None


def analyze_bracketed_trees(
    bracketed_trees: Sequence[str],
    *,
    sentence_ct_floor: bool = False,
    include_subcounts: bool = False,
    include_trees: bool = False,
    include_spans: bool = False,
    include_sentences: bool = False,
) -> AnalysisResult:
    """Compute all 9 counts, 14 indices, and optional diagnostics from Penn Treebank bracketed trees."""
    if not bracketed_trees:
        return AnalysisResult(status="missing", reason="empty_trees")

    doc_sub = {k: 0 for k in SUBCOUNT_KEYS}
    kept_trees: list[str] = []
    doc_subspans: dict[str, list[str]] = {k: [] for k in SUBSPAN_KEYS}
    sent_records: list[dict[str, Any]] = []

    sent_idx = 0
    for tree_str in bracketed_trees:
        s = tree_str.strip()
        if not s:
            continue
        root = parse_bracketed_tree(s)
        sub = count_tree_structures(root)
        if sentence_ct_floor:
            if sub["C1"] + sub["C2"] < 1:
                sub["C1"] = 1 - sub["C2"]
            if sub["T1"] + sub["T2"] < 1:
                sub["T1"] = 1 - sub["T2"]
        for k in SUBCOUNT_KEYS:
            doc_sub[k] += sub[k]
        if include_trees:
            kept_trees.append(s)

        sent_subspans = extract_tree_subspans(root) if (include_spans or include_sentences) else None
        if include_spans and sent_subspans is not None:
            for k in SUBSPAN_KEYS:
                doc_subspans[k].extend(sent_subspans[k])

        if include_sentences:
            s_counts = rollup_counts(sub)
            s_indices, _ = compute_indices(s_counts)
            s_rec: dict[str, Any] = {
                "index": sent_idx,
                "text": detokenize_leaves(root.leaf_words()),
                "counts": s_counts,
                "indices": s_indices,
            }
            if include_subcounts:
                s_rec["subcounts"] = dict(sub)
            if include_spans and sent_subspans is not None:
                s_rec["spans"] = rollup_spans(sent_subspans)
            if include_trees:
                s_rec["tree"] = s
            sent_records.append(s_rec)
        sent_idx += 1

    counts = rollup_counts(doc_sub)
    if counts["S"] == 0:
        return AnalysisResult(status="missing", reason="no_valid_sentences")

    indices, missing_reasons = compute_indices(counts)
    return AnalysisResult(
        status="ok",
        counts=counts,
        indices=indices,
        missing_reasons=missing_reasons,
        subcounts=doc_sub if include_subcounts else None,
        trees=kept_trees if include_trees else None,
        spans=rollup_spans(doc_subspans) if include_spans else None,
        subspans=doc_subspans if (include_spans and include_subcounts) else None,
        sentences=sent_records if include_sentences else None,
        sentence_dispersion=compute_sentence_dispersion(sent_records) if include_sentences else None,
    )


@dataclass(slots=True)
class ParsedSentenceAtom:
    sub: dict[str, int]
    ph_hits: int
    is_fragment: bool
    tree_str: str | None
    subspans: dict[str, list[str]] | None
    sent_rec: dict[str, Any] | None


def _repair_vb_initial_imperative(root: RichNode) -> tuple[RichNode, bool]:
    """Repair subjectless VB-initial imperatives that Stanza brackets under NP/FRAG instead of S -> VP."""
    if not root.children or len(root.children) != 1:
        return root, False
    preterms = [n for n in root.iter_preorder() if n.is_preterminal]
    if (
        not preterms
        or preterms[0].base_label != "VB"
        or preterms[-1].base_label != "."
        or not preterms[-1].children
        or preterms[-1].children[0].label not in {".", "!"}
    ):
        return root, False
    word_count = sum(1 for n in preterms if count_tree_structures(n)["W"] > 0)
    if word_count < 2 or count_tree_structures(root)["C1"] > 0:
        return root, False

    top = root.children[0]
    if top.base_label not in ("S", "NP", "FRAG", "SQ", "VP") or not top.children:
        return root, False
    if top.base_label == "VP":
        return parse_bracketed_tree(f"(ROOT (S {top.to_bracketed()}))"), True

    children = list(top.children)
    punct: list[RichNode] = []
    while children and children[-1].is_preterminal and children[-1].base_label in {".", ",", ":"}:
        punct.append(children.pop())
    punct.reverse()
    if not children:
        return root, False

    c0 = children[0]
    rest = children[1:]
    punct_s = " ".join(p.to_bracketed() for p in punct)
    rest_s = " ".join(r.to_bracketed() for r in rest)

    if not c0.is_preterminal and c0.base_label == "VP":
        body_s = " ".join(x for x in (c0.to_bracketed(), rest_s, punct_s) if x)
        return parse_bracketed_tree(f"(ROOT (S {body_s}))"), True

    vb_str: str | None = None
    obj_nodes: list[RichNode] = []
    if c0.is_preterminal and c0.base_label == "VB":
        vb_str = c0.to_bracketed()
        obj_nodes = rest
        rest = []
        rest_s = ""
    elif not c0.is_preterminal and c0.base_label in ("NP", "NML", "FRAG") and c0.children:
        first_inner = c0.children[0]
        if first_inner.is_preterminal and first_inner.base_label == "VB":
            vb_str = first_inner.to_bracketed()
            obj_nodes = list(c0.children[1:])
        elif (
            not first_inner.is_preterminal
            and first_inner.base_label == "VP"
            and first_inner.children
            and first_inner.children[0].is_preterminal
            and first_inner.children[0].base_label == "VB"
        ):
            vb_str = first_inner.children[0].to_bracketed()
            obj_nodes = [*first_inner.children[1:], *c0.children[1:]]

    if vb_str is None:
        return root, False

    if not obj_nodes:
        obj_s = ""
    elif len(obj_nodes) == 1 and not obj_nodes[0].is_preterminal:
        obj_s = obj_nodes[0].to_bracketed()
    else:
        obj_s = f"(NP {' '.join(n.to_bracketed() for n in obj_nodes)})"

    if top.base_label == "S":
        vp_inner = " ".join(x for x in (vb_str, obj_s) if x)
        s_inner = " ".join(x for x in (f"(VP {vp_inner})", rest_s, punct_s) if x)
    else:
        vp_inner = " ".join(x for x in (vb_str, obj_s, rest_s) if x)
        s_inner = " ".join(x for x in (f"(VP {vp_inner})", punct_s) if x)
    return parse_bracketed_tree(f"(ROOT (S {s_inner}))"), True


def _parse_atoms(
    pairs: list[tuple[int, Any]],
    cfg: MarkdownConfig | None,
    *,
    hyphen_policy: HyphenPolicy,
    sentence_ct_floor: bool,
    include_subcounts: bool,
    include_trees: bool,
    include_spans: bool,
    include_sentences: bool,
) -> list[ParsedSentenceAtom]:
    atoms = []
    for _, sent in sorted(pairs, key=lambda pair: pair[0]):
        if len(sent.words) == 1 and sent.words[0].upos == "PUNCT":
            continue
        root = wrap_stanza_tree(sent.constituency)
        repaired = False
        if cfg and cfg.repair_imperatives:
            root, repaired = _repair_vb_initial_imperative(root)
        sub, hits = count_tree_structures_with_placeholders(
            root, ALL_SENTINELS if cfg else None, count_in_w=not cfg or cfg.count_placeholders_in_W
        )
        if hyphen_policy == "merge":
            sub["W"] = max(0, sub["W"] - _count_intraword_hyphen_excess(sent, root))
        if cfg and not cfg.count_placeholders_in_W and not sub["W"]:
            continue
        fragment = sub["C1"] == 0
        if sentence_ct_floor:
            if not sub["C1"] + sub["C2"]:
                sub["C1"] = 1
            if not sub["T1"] + sub["T2"]:
                sub["T1"] = 1
        tree = (root.to_bracketed() if repaired else str(sent.constituency)) if include_trees else None
        spans = extract_tree_subspans(root) if include_spans else None
        if cfg and spans and hits:
            spans = {k: [unmask_surface_text(s) for s in v] for k, v in spans.items()}
        record: dict[str, Any] | None = None
        if include_sentences:
            counts = rollup_counts(sub)
            text = getattr(sent, "text", None) or detokenize_leaves(root.leaf_words())
            record = {
                "text": unmask_surface_text(text) if cfg and hits else text,
                "counts": counts,
                "indices": compute_indices(counts)[0],
            }
            if cfg:
                record.update(is_fragment=fragment, placeholder_count=hits)
                if repaired:
                    record["imperative_repaired"] = True
            if include_subcounts:
                record["subcounts"] = sub
            if spans is not None:
                record["spans"] = rollup_spans(spans)
            if tree is not None:
                record["tree"] = tree
        atoms.append(ParsedSentenceAtom(sub, hits, fragment, tree, spans, record))
    return atoms


def _aggregate_atoms(
    atoms: list[ParsedSentenceAtom],
    *,
    include_subcounts: bool,
    include_trees: bool,
    include_spans: bool,
    include_sentences: bool,
) -> AnalysisResult:
    sub = {key: sum(a.sub[key] for a in atoms) for key in SUBCOUNT_KEYS}
    counts = rollup_counts(sub)
    if not counts["W"] or not counts["S"]:
        return AnalysisResult(status="missing", reason="no_analyzable_words")
    indices, missing = compute_indices(counts)
    fragments = sum(a.is_fragment for a in atoms)
    result = AnalysisResult(
        status="ok",
        counts=counts,
        indices=indices,
        missing_reasons=missing,
        subcounts=sub if include_subcounts else None,
        fragment_count=fragments,
        frag_rate=fragments / counts["S"],
        placeholder_count=sum(a.ph_hits for a in atoms),
    )
    if include_trees:
        result.trees = [a.tree_str for a in atoms if a.tree_str is not None]
    if include_sentences:
        result.sentences = [dict(a.sent_rec, index=i) for i, a in enumerate(atoms) if a.sent_rec is not None]
        result.sentence_dispersion = compute_sentence_dispersion(result.sentences)
    if include_spans:
        spans = {k: [s for a in atoms if a.subspans for s in a.subspans[k]] for k in SUBSPAN_KEYS}
        result.spans = rollup_spans(spans)
        if include_subcounts:
            result.subspans = spans
    return result


def _markdown_result(
    strata: dict[str, AnalysisResult],
    inspection: MarkdownInspection,
    cfg: MarkdownConfig,
    mode_used,
) -> MarkdownAnalysisResult:
    body, items, combined = (strata[k] for k in ("body", "list", "combined"))
    key = "combined" if cfg.primary_stratum == "combined" else "body"
    if cfg.primary_stratum == "body_or_list" and body.status != "ok" and items.status == "ok":
        key = "list"
    primary = strata[key]
    b = (body.counts or {}).get("W", 0)
    n = (items.counts or {}).get("W", 0)
    t = (strata["table_prose"].counts or {}).get("W", 0) if "table_prose" in strata else 0
    excluded = int(inspection.coverage["excluded_words"]) if mode_used != "auto_classic" else 0
    total = b + n + t + excluded
    coverage = {
        "body_words": b,
        "list_words": n,
        "table_prose_words": t,
        "excluded_words": excluded,
        "placeholder_words": combined.placeholder_count,
        "body_words_with_placeholders": b if cfg.count_placeholders_in_W else b + body.placeholder_count,
        "list_words_with_placeholders": n if cfg.count_placeholders_in_W else n + items.placeholder_count,
        "total_analyzed_words": b + n,
        "total_content_words": total,
        "body_share": b / max(1, total),
    }
    rate = primary.frag_rate if primary.status == "ok" else combined.frag_rate
    reliability, flags, warnings = reliability_flags(cfg, b, total, rate)
    if key == "list":
        warnings.append("Primary stratum fell back from 'body' to 'list' (body_words == 0).")
    shift = {}
    for metric in ("MLS", "MLT", "C/T"):
        x, y = (combined.indices or {}).get(metric), (body.indices or {}).get(metric)
        shift[metric] = x - y if x is not None and y is not None else None
    delta = shift["MLT"]
    warn = n > 0 and delta is not None and abs(delta) >= cfg.simpson_mlt_warn_diff
    if warn:
        warnings.append(f"Including list items shifts MLT by {delta:+.2f} words per T-unit.")
    diagnostics = MarkdownDiagnostics(
        markdown_detected=inspection.markdown_detected,
        features=inspection.features,
        leadin_labels=inspection.leadin_labels,
        coverage=coverage,
        frag_rate_body=body.frag_rate,
        frag_rate_list=items.frag_rate,
        frag_rate_combined=combined.frag_rate,
        fragment_count_body=body.fragment_count,
        fragment_count_list=items.fragment_count,
        simpson_shift=shift,
        simpson_shift_warning=warn,
        reliability=reliability,
        flags=flags,
        warnings=warnings,
    )
    if key == "body" and body.status != "ok" and (n or t):
        body.reason = "no_body_prose"
    return MarkdownAnalysisResult(
        **{f.name: getattr(primary, f.name) for f in fields(AnalysisResult)},
        mode_used=mode_used,
        primary_stratum_used=key,
        config=cfg,
        strata=strata,
        diagnostics=diagnostics,
    )


class FlashL2SCA:
    """In-memory GPU/MPS-batched Syntactic Complexity Analyzer following Lu (2010).

    Key systems optimizations over legacy Java L2SCA and CLI wrappers:
      1. Zero Java / zero subprocess / zero temporary files.
      2. Single resident Stanza neural constituency pipeline (`mps` / `cuda` / `cpu`).
      3. Cross-document sentence flattening + length-sorted micro-batching to minimize
         padding waste and maximize GPU/MPS throughput across hundreds of documents.
    """

    def __init__(
        self,
        device: str | None = None,
        batch_size: int | None = None,
        model_dir: str | Path | None = None,
        auto_download: bool = True,
        max_chunk_sentences: int = 512,
        pos_batch_size: int | None = None,
        *,
        profile: ParserProfile = "fast",
        hyphen_policy: HyphenPolicy = "auto",
        pos_package: str | None = None,
        constituency_package: str | None = None,
    ) -> None:
        """Create a resident pipeline.

        Args:
            batch_size: Constituency-parser batch size in sentences. `None` picks a per-device default.
            pos_batch_size: POS-tagger batch size. Defaults to the selected profile's value.
            profile: Use the original CharLM models or optional ELECTRA-Large models.
            hyphen_policy: Split as before, merge counts only, or merge tokens before parsing.
            pos_package: Override the Stanza POS model.
            constituency_package: Override the Stanza constituency model.
            auto_download: Automatically download English Stanza models on first run if not cached locally.
                Pass `False` on air-gapped compute nodes to strictly forbid network requests.
        """
        if profile not in PROFILE_SPECS:
            raise ValueError(f"Unknown profile: {profile!r}. Expected 'fast' or 'accurate'.")
        if hyphen_policy not in ("auto", "split", "merge", "ptb_native"):
            raise ValueError(f"Unknown hyphen_policy: {hyphen_policy!r}. Expected auto, split, merge or ptb_native.")
        spec = PROFILE_SPECS[profile]
        self.profile = profile
        self.hyphen_policy = spec["default_hyphen_policy"] if hyphen_policy == "auto" else hyphen_policy
        self.pos_package = pos_package or spec["pos"]
        self.constituency_package = constituency_package or spec["constituency"]
        uses_transformer = any(
            name in package.lower() for package in (self.pos_package, self.constituency_package)
            for name in ("electra", "roberta", "bert")
        )
        if profile == "accurate" or uses_transformer:
            missing_deps = [pkg for pkg in ("transformers", "peft") if importlib.util.find_spec(pkg) is None]
            if missing_deps:
                deps_str = ", ".join(repr(pkg) for pkg in missing_deps)
                raise ImportError(
                    f'FlashL2SCA(profile="accurate") requires optional package(s) {deps_str} '
                    '(for Stanza ELECTRA-Large LoRA models). Install with: pip install "flash-l2sca[accurate]"'
                )

        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        self.device = resolve_device(device)
        if batch_size is None:
            batch_size = spec["default_batch_size"].get(self.device, 32)
        if pos_batch_size is None:
            pos_batch_size = spec["default_pos_batch_size"]
        self.batch_size = batch_size
        self.pos_batch_size = pos_batch_size
        self.max_chunk_sentences = max(batch_size, max_chunk_sentences)
        self.auto_download = auto_download
        self.model_dir = resolve_model_dir(model_dir)

        self._tokenizer_packages = {"tokenize": spec["tokenize"], "mwt": spec["mwt"]}
        pipeline_kwargs: dict[str, Any] = {
            "package": {
                **self._tokenizer_packages,
                "pos": self.pos_package,
                "constituency": self.constituency_package,
            },
            "lang": "en",
            "processors": "tokenize,mwt,pos,constituency",
            "device": self.device,
            "pos_batch_size": pos_batch_size,
            "constituency_batch_size": batch_size,
            "verbose": False,
        }
        if self.model_dir is not None:
            pipeline_kwargs["dir"] = self.model_dir
        # Skip unnecessary GitHub `resources.json` HTTP checks whenever models are already cached locally
        if not auto_download or self._models_cached(self.model_dir):
            pipeline_kwargs["download_method"] = None

        self.pipeline = stanza.Pipeline(**pipeline_kwargs)
        if self.model_dir is None:
            pipeline_dir = getattr(self.pipeline, "dir", None)
            if pipeline_dir and self._models_cached(pipeline_dir):
                self.model_dir = str(Path(pipeline_dir).expanduser().resolve())
            else:
                self.model_dir = resolve_model_dir(None)
        self._cpu_tok_pipeline: stanza.Pipeline | None = None
        self._no_ssplit_tokenizer: stanza.Pipeline | None = None

    def _models_cached(self, directory: str | Path | None) -> bool:
        return _has_cached_en_models(
            directory, tokenize_package=self._tokenizer_packages["tokenize"],
            pos_package=self.pos_package, constituency_package=self.constituency_package,
        )

    def set_batch_sizes(self, batch_size: int | None = None, pos_batch_size: int | None = None) -> None:
        """Change batch sizes on the already-loaded models (used by benchmark sweeps)."""
        if batch_size is not None:
            self.batch_size = batch_size
            self.max_chunk_sentences = max(batch_size, self.max_chunk_sentences)
            self.pipeline.processors["constituency"]._batch_size = batch_size
        if pos_batch_size is not None:
            self.pos_batch_size = pos_batch_size
            self.pipeline.processors["pos"].config["batch_size"] = pos_batch_size

    def _get_cpu_tok_pipeline(self) -> stanza.Pipeline:
        """Lightweight 1.1 MB CPU tokenizer using `bulk_process` to avoid GPU kernel launch overhead on char-level tokenization."""
        if self._cpu_tok_pipeline is None:
            kwargs: dict[str, Any] = {
                "lang": "en",
                "processors": "tokenize,mwt",
                "package": self._tokenizer_packages,
                "device": "cpu",
                "verbose": False,
            }
            if self.model_dir is not None:
                kwargs["dir"] = self.model_dir
            if not self.auto_download or self._models_cached(self.model_dir):
                kwargs["download_method"] = None
            self._cpu_tok_pipeline = stanza.Pipeline(**kwargs)
        return self._cpu_tok_pipeline

    def _get_no_ssplit_tokenizer(self) -> stanza.Pipeline:
        """Lazy lightweight CPU tokenizer (`tokenize_no_ssplit=True`) for pre-segmented sentences."""
        if self._no_ssplit_tokenizer is None:
            kwargs: dict[str, Any] = {
                "lang": "en",
                "processors": "tokenize,mwt",
                "package": self._tokenizer_packages,
                "tokenize_no_ssplit": True,
                "device": "cpu",
                "verbose": False,
            }
            if self.model_dir is not None:
                kwargs["dir"] = self.model_dir
            if not self.auto_download or self._models_cached(self.model_dir):
                kwargs["download_method"] = None
            self._no_ssplit_tokenizer = stanza.Pipeline(**kwargs)
        return self._no_ssplit_tokenizer

    @overload
    def _score_tokenized_docs(
        self,
        tok_docs: list[Document | None],
        *,
        atom_configs: list[MarkdownConfig | None],
        drop_punct_only_sentences: bool = True,
        sentence_ct_floor: bool = False,
        include_subcounts: bool = False,
        include_trees: bool = False,
        include_spans: bool = False,
        include_sentences: bool = False,
    ) -> list[list[ParsedSentenceAtom]]: ...

    @overload
    def _score_tokenized_docs(
        self,
        tok_docs: list[Document | None],
        *,
        atom_configs: None = None,
        drop_punct_only_sentences: bool = True,
        sentence_ct_floor: bool = False,
        include_subcounts: bool = False,
        include_trees: bool = False,
        include_spans: bool = False,
        include_sentences: bool = False,
    ) -> list[AnalysisResult]: ...

    def _score_tokenized_docs(
        self,
        tok_docs: list[Document | None],
        *,
        atom_configs: list[MarkdownConfig | None] | None = None,
        drop_punct_only_sentences: bool = True,
        sentence_ct_floor: bool = False,
        include_subcounts: bool = False,
        include_trees: bool = False,
        include_spans: bool = False,
        include_sentences: bool = False,
    ) -> list[AnalysisResult] | list[list[ParsedSentenceAtom]]:
        """Sort all sentences across documents by word length, run batched GPU/MPS
        POS + Constituency parsing, and re-aggregate per document.
        """
        flat: list[tuple[int, int, Any]] = []
        for doc_idx, doc in enumerate(tok_docs):
            if doc is None or not doc.sentences:
                continue
            if self.hyphen_policy == "ptb_native":
                doc = _remerge_intraword_hyphens(doc)
            for sent_idx, sent in enumerate(doc.sentences):
                if sent.words:
                    flat.append((doc_idx, sent_idx, sent))

        parsed_by_doc: list[list[tuple[int, Any]]] = [[] for _ in tok_docs]

        if flat:
            # Sort globally by token length to minimize padding bubbles inside POS & Constituency batches
            flat_sorted = sorted(flat, key=lambda item: len(item[2].words))

            with torch.inference_mode():
                for start in range(0, len(flat_sorted), self.max_chunk_sentences):
                    chunk = flat_sorted[start : start + self.max_chunk_sentences]
                    mega_doc = Document([])
                    mega_doc.sentences = [item[2] for item in chunk]
                    mega_doc.num_tokens = sum(len(s.tokens) for s in mega_doc.sentences)
                    mega_doc.num_words = sum(len(s.words) for s in mega_doc.sentences)

                    mega_doc = self.pipeline(mega_doc, processors=["pos", "constituency"])
                    for (doc_idx, sent_idx, _), parsed_sent in zip(chunk, mega_doc.sentences):
                        parsed_by_doc[doc_idx].append((sent_idx, parsed_sent))

        if atom_configs is not None:
            return [
                _parse_atoms(
                    pairs, cfg, hyphen_policy=self.hyphen_policy,
                    sentence_ct_floor=sentence_ct_floor, include_subcounts=include_subcounts,
                    include_trees=include_trees, include_spans=include_spans, include_sentences=include_sentences,
                )
                for pairs, cfg in zip(parsed_by_doc, atom_configs, strict=True)
            ]

        results: list[AnalysisResult] = []
        for doc_idx, tok_doc in enumerate(tok_docs):
            if tok_doc is None:
                results.append(AnalysisResult(status="missing", reason="empty_text"))
                continue

            sent_pairs = sorted(parsed_by_doc[doc_idx], key=lambda p: p[0])
            doc_sub = {k: 0 for k in SUBCOUNT_KEYS}
            kept_trees: list[str] = []
            doc_subspans: dict[str, list[str]] | None = {k: [] for k in SUBSPAN_KEYS} if include_spans else None
            sent_records: list[dict[str, Any]] | None = [] if include_sentences else None

            kept_sent_idx = 0
            for _, sent in sent_pairs:
                if (
                    drop_punct_only_sentences
                    and len(sent.words) == 1
                    and sent.words[0].upos == "PUNCT"
                ):
                    continue
                rich_root = wrap_stanza_tree(sent.constituency)
                sub = count_tree_structures(rich_root)
                if self.hyphen_policy == "merge":
                    sub["W"] = max(0, sub["W"] - _count_intraword_hyphen_excess(sent, rich_root))
                if sentence_ct_floor:
                    if sub["C1"] + sub["C2"] < 1:
                        sub["C1"] = 1 - sub["C2"]
                    if sub["T1"] + sub["T2"] < 1:
                        sub["T1"] = 1 - sub["T2"]
                for k in SUBCOUNT_KEYS:
                    doc_sub[k] += sub[k]

                tree_str = str(sent.constituency) if include_trees else None
                if tree_str is not None:
                    kept_trees.append(tree_str)

                s_subspans = extract_tree_subspans(rich_root) if include_spans else None
                if doc_subspans is not None and s_subspans is not None:
                    for k in SUBSPAN_KEYS:
                        doc_subspans[k].extend(s_subspans[k])

                if sent_records is not None:
                    s_counts = rollup_counts(sub)
                    s_indices, _ = compute_indices(s_counts)
                    s_text = getattr(sent, "text", None) or detokenize_leaves(rich_root.leaf_words())
                    s_rec: dict[str, Any] = {
                        "index": kept_sent_idx,
                        "text": s_text,
                        "counts": s_counts,
                        "indices": s_indices,
                    }
                    if include_subcounts:
                        s_rec["subcounts"] = dict(sub)
                    if s_subspans is not None:
                        s_rec["spans"] = rollup_spans(s_subspans)
                    if tree_str is not None:
                        s_rec["tree"] = tree_str
                    sent_records.append(s_rec)
                kept_sent_idx += 1

            counts = rollup_counts(doc_sub)
            if counts["S"] == 0 or counts["W"] == 0:
                results.append(AnalysisResult(status="missing", reason="no_analyzable_words"))
                continue

            indices, missing_reasons = compute_indices(counts)
            results.append(
                AnalysisResult(
                    status="ok",
                    counts=counts,
                    indices=indices,
                    missing_reasons=missing_reasons,
                    subcounts=doc_sub if include_subcounts else None,
                    trees=kept_trees if include_trees else None,
                    spans=rollup_spans(doc_subspans) if doc_subspans is not None else None,
                    subspans=doc_subspans if (doc_subspans is not None and include_subcounts) else None,
                    sentences=sent_records,
                    sentence_dispersion=(
                        compute_sentence_dispersion(sent_records) if sent_records is not None else None
                    ),
                )
            )
        return results

    def _analyze_markdown_batch(
        self,
        texts: Sequence[str],
        mode: AnalysisMode,
        cfg: MarkdownConfig,
        sentence_ct_floor: bool,
        **options: bool,
    ) -> list[AnalysisResult]:
        if mode not in ("markdown", "auto"):
            raise ValueError(f"Invalid mode: {mode!r}")
        pool: dict[tuple[bool, str], int] = {}
        units: list[str] = []
        routes = []
        for text in texts:
            inspection = inspect_markdown(text, cfg)
            md = mode == "markdown" or inspection.markdown_detected
            layers = {
                "body": inspection.body_units if md else [text],
                "list": inspection.list_units if md else [],
            }
            if cfg.extract_table_prose:
                layers["table_prose"] = inspection.table_units if md else []
            indices: dict[str, list[int]] = {}
            for key, strings in layers.items():
                indices[key] = []
                for unit in strings:
                    if not unit or not unit.strip():
                        continue
                    digest = (md, sha256(unit.encode("utf-8")).hexdigest())
                    if digest not in pool:
                        pool[digest] = len(units)
                        units.append(unit)
                    indices[key].append(pool[digest])
            routes.append((inspection, md, indices))

        parsed = []
        if units:
            with torch.inference_mode():
                docs = self._get_cpu_tok_pipeline().bulk_process(units)
            parsed = self._score_tokenized_docs(
                docs,
                atom_configs=[cfg if md else None for md, _ in pool],
                sentence_ct_floor=sentence_ct_floor,
                **options,
            )
        results = []
        for inspection, md, indices in routes:
            by_layer = {k: [atom for i in ids for atom in parsed[i]] for k, ids in indices.items()}
            if md:
                by_layer["combined"] = by_layer["body"] + by_layer["list"]
            strata = {k: _aggregate_atoms(atoms, **options) for k, atoms in by_layer.items()}
            if not md:
                if not indices["body"]:
                    strata["body"].reason = "empty_text"
                strata["combined"] = strata["body"]
            used = "markdown" if mode == "markdown" else ("auto_markdown" if md else "auto_classic")
            results.append(_markdown_result(strata, inspection, cfg, used))
        return results

    def analyze_batch(
        self,
        texts: Sequence[str],
        *,
        mode: AnalysisMode = "classic",
        md_config: MarkdownConfig | None = None,
        sentence_ct_floor: bool = False,
        include_subcounts: bool = False,
        include_trees: bool = False,
        include_spans: bool = False,
        include_sentences: bool = False,
    ) -> list[AnalysisResult]:
        """Batch-analyze raw English documents using hybrid CPU `bulk_process` tokenization
        followed by length-sorted GPU/MPS `pos + constituency` parsing.
        """
        if mode != "classic":
            return self._analyze_markdown_batch(
                texts,
                mode,
                md_config or MarkdownConfig(),
                sentence_ct_floor,
                include_subcounts=include_subcounts,
                include_trees=include_trees,
                include_spans=include_spans,
                include_sentences=include_sentences,
            )
        tok_docs: list[Document | None] = [None] * len(texts)
        non_empty_indices: list[int] = []
        non_empty_texts: list[str] = []
        for idx, text in enumerate(texts):
            if text and text.strip():
                non_empty_indices.append(idx)
                non_empty_texts.append(text)

        if non_empty_texts:
            with torch.inference_mode():
                if len(non_empty_texts) > 1 or self.device != "cpu":
                    parsed_toks = self._get_cpu_tok_pipeline().bulk_process(non_empty_texts)
                else:
                    parsed_toks = [self.pipeline(non_empty_texts[0], processors=["tokenize", "mwt"])]
            for idx, doc in zip(non_empty_indices, parsed_toks):
                tok_docs[idx] = doc

        return self._score_tokenized_docs(
            tok_docs,
            drop_punct_only_sentences=True,
            sentence_ct_floor=sentence_ct_floor,
            include_subcounts=include_subcounts,
            include_trees=include_trees,
            include_spans=include_spans,
            include_sentences=include_sentences,
        )

    def analyze_text(
        self,
        text: str,
        *,
        mode: AnalysisMode = "classic",
        md_config: MarkdownConfig | None = None,
        sentence_ct_floor: bool = False,
        include_subcounts: bool = False,
        include_trees: bool = False,
        include_spans: bool = False,
        include_sentences: bool = False,
    ) -> AnalysisResult:
        """Analyze a single English text string."""
        return self.analyze_batch(
            [text], mode=mode, md_config=md_config,
            sentence_ct_floor=sentence_ct_floor,
            include_subcounts=include_subcounts,
            include_trees=include_trees,
            include_spans=include_spans,
            include_sentences=include_sentences,
        )[0]

    analyze = analyze_text

    def analyze_sentences_batch(
        self,
        sentences_per_doc: Sequence[Sequence[str]],
        *,
        drop_punct_only_sentences: bool = False,
        sentence_ct_floor: bool = False,
        include_subcounts: bool = False,
        include_trees: bool = False,
        include_spans: bool = False,
        include_sentences: bool = False,
    ) -> list[AnalysisResult]:
        """Batch-analyze pre-segmented documents (e.g., from external `pysbd` segmentation),
        strictly preserving caller-supplied sentence boundaries (`\n\n` under `tokenize_no_ssplit`).
        """
        tok_pipe = self._get_no_ssplit_tokenizer()
        tok_docs: list[Document | None] = [None] * len(sentences_per_doc)
        non_empty_indices: list[int] = []
        joined_texts: list[str] = []
        for idx, sents in enumerate(sentences_per_doc):
            cleaned = [s.strip() for s in sents if s and s.strip()]
            if cleaned:
                non_empty_indices.append(idx)
                joined_texts.append("\n\n".join(cleaned))

        if joined_texts:
            with torch.inference_mode():
                parsed_toks = tok_pipe.bulk_process(joined_texts) if len(joined_texts) > 1 else [tok_pipe(joined_texts[0])]
            for idx, doc in zip(non_empty_indices, parsed_toks):
                tok_docs[idx] = doc

        return self._score_tokenized_docs(
            tok_docs,
            drop_punct_only_sentences=drop_punct_only_sentences,
            sentence_ct_floor=sentence_ct_floor,
            include_subcounts=include_subcounts,
            include_trees=include_trees,
            include_spans=include_spans,
            include_sentences=include_sentences,
        )

    def score_batch_ct(
        self,
        texts: Sequence[str],
        *,
        sentence_ct_floor: bool = False,
    ) -> list[float | None]:
        """Ultra-concise helper returning `C/T` (Clauses per T-unit) for each text in `texts`."""
        results = self.analyze_batch(texts, sentence_ct_floor=sentence_ct_floor)
        return [r.indices["C/T"] if (r.status == "ok" and r.indices is not None) else None for r in results]


def analyze_text(
    text: str,
    *,
    profile: ParserProfile = "fast",
    hyphen_policy: HyphenPolicy = "auto",
    mode: AnalysisMode = "classic",
    md_config: MarkdownConfig | None = None,
    include_subcounts: bool = False,
    include_trees: bool = False,
    include_spans: bool = False,
    include_sentences: bool = False,
) -> dict:
    """Convenience one-liner to analyze a single English text."""
    from . import _get_default_analyzer

    return (
        _get_default_analyzer(profile, hyphen_policy)
        .analyze_text(
            text,
            mode=mode,
            md_config=md_config,
            include_subcounts=include_subcounts,
            include_trees=include_trees,
            include_spans=include_spans,
            include_sentences=include_sentences,
        )
        .to_dict()
    )


def analyze_batch(
    texts: list[str],
    *,
    profile: ParserProfile = "fast",
    hyphen_policy: HyphenPolicy = "auto",
    mode: AnalysisMode = "classic",
    md_config: MarkdownConfig | None = None,
    include_subcounts: bool = False,
    include_trees: bool = False,
    include_spans: bool = False,
    include_sentences: bool = False,
) -> list[dict]:
    """Convenience one-liner to batch-analyze multiple English texts."""
    from . import _get_default_analyzer

    return [
        r.to_dict()
        for r in _get_default_analyzer(profile, hyphen_policy).analyze_batch(
            texts,
            mode=mode,
            md_config=md_config,
            include_subcounts=include_subcounts,
            include_trees=include_trees,
            include_spans=include_spans,
            include_sentences=include_sentences,
        )
    ]


analyze = analyze_text
