"""GPU/MPS-resident Stanza constituency batching engine for Lu (2010) L2SCA."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import stanza
from stanza.models.common.doc import Document
import torch

from .rules_lu2010 import (
    SPAN_KEYS,
    SUBCOUNT_KEYS,
    SUBSPAN_KEYS,
    count_tree_structures,
    detokenize_leaves,
    extract_tree_subspans,
    rollup_counts,
    rollup_spans,
)
from .schema import AnalysisResult, COUNTS, compute_indices, compute_sentence_dispersion
from .tree_ops import parse_bracketed_tree, wrap_stanza_tree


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


def _has_cached_en_models(dir_path: str | Path | None) -> bool:
    """Return True if English `tokenize`, `pos`, and `constituency` models already exist in `dir_path`."""
    if dir_path is None:
        return False
    base = Path(dir_path)
    return (
        (base / "resources.json").is_file()
        and (base / "en" / "tokenize").is_dir()
        and (base / "en" / "pos").is_dir()
        and (base / "en" / "constituency").is_dir()
    )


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
    ) -> None:
        """Create a resident pipeline.

        Args:
            batch_size: Constituency-parser batch size in sentences. `None` picks a per-device default.
            pos_batch_size: POS-tagger batch size in sentences. `None` uses `DEFAULT_POS_BATCH_SIZE`.
            auto_download: Automatically download English Stanza models on first run if not cached locally.
                Pass `False` on air-gapped compute nodes to strictly forbid network requests.
        """
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        self.device = resolve_device(device)
        if batch_size is None:
            batch_size = DEFAULT_CONSTITUENCY_BATCH_SIZE.get(self.device, 64)
        if pos_batch_size is None:
            pos_batch_size = DEFAULT_POS_BATCH_SIZE
        self.batch_size = batch_size
        self.pos_batch_size = pos_batch_size
        self.max_chunk_sentences = max(batch_size, max_chunk_sentences)
        self.auto_download = auto_download
        self.model_dir = resolve_model_dir(model_dir)

        pipeline_kwargs: dict[str, Any] = {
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
        if not auto_download or _has_cached_en_models(self.model_dir):
            pipeline_kwargs["download_method"] = None

        self.pipeline = stanza.Pipeline(**pipeline_kwargs)
        if self.model_dir is None:
            pipeline_dir = getattr(self.pipeline, "dir", None)
            if pipeline_dir and _has_cached_en_models(pipeline_dir):
                self.model_dir = str(Path(pipeline_dir).expanduser().resolve())
            else:
                self.model_dir = resolve_model_dir(None)
        self._cpu_tok_pipeline: stanza.Pipeline | None = None
        self._no_ssplit_tokenizer: stanza.Pipeline | None = None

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
                "device": "cpu",
                "verbose": False,
            }
            if self.model_dir is not None:
                kwargs["dir"] = self.model_dir
            if not self.auto_download or _has_cached_en_models(self.model_dir):
                kwargs["download_method"] = None
            self._cpu_tok_pipeline = stanza.Pipeline(**kwargs)
        return self._cpu_tok_pipeline

    def _get_no_ssplit_tokenizer(self) -> stanza.Pipeline:
        """Lazy lightweight CPU tokenizer (`tokenize_no_ssplit=True`) for pre-segmented sentences."""
        if self._no_ssplit_tokenizer is None:
            kwargs: dict[str, Any] = {
                "lang": "en",
                "processors": "tokenize,mwt",
                "tokenize_no_ssplit": True,
                "device": "cpu",
                "verbose": False,
            }
            if self.model_dir is not None:
                kwargs["dir"] = self.model_dir
            if not self.auto_download or _has_cached_en_models(self.model_dir):
                kwargs["download_method"] = None
            self._no_ssplit_tokenizer = stanza.Pipeline(**kwargs)
        return self._no_ssplit_tokenizer

    def _score_tokenized_docs(
        self,
        tok_docs: list[Document | None],
        *,
        drop_punct_only_sentences: bool = True,
        sentence_ct_floor: bool = False,
        include_subcounts: bool = False,
        include_trees: bool = False,
        include_spans: bool = False,
        include_sentences: bool = False,
    ) -> list[AnalysisResult]:
        """Sort all sentences across documents by word length, run batched GPU/MPS
        POS + Constituency parsing, and re-aggregate per document.
        """
        flat: list[tuple[int, int, Any]] = []
        for doc_idx, doc in enumerate(tok_docs):
            if doc is None or not doc.sentences:
                continue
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

    def analyze_batch(
        self,
        texts: Sequence[str],
        *,
        sentence_ct_floor: bool = False,
        include_subcounts: bool = False,
        include_trees: bool = False,
        include_spans: bool = False,
        include_sentences: bool = False,
    ) -> list[AnalysisResult]:
        """Batch-analyze raw English documents using hybrid CPU `bulk_process` tokenization
        followed by length-sorted GPU/MPS `pos + constituency` parsing.
        """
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
        sentence_ct_floor: bool = False,
        include_subcounts: bool = False,
        include_trees: bool = False,
        include_spans: bool = False,
        include_sentences: bool = False,
    ) -> AnalysisResult:
        """Analyze a single English text string."""
        return self.analyze_batch(
            [text],
            sentence_ct_floor=sentence_ct_floor,
            include_subcounts=include_subcounts,
            include_trees=include_trees,
            include_spans=include_spans,
            include_sentences=include_sentences,
        )[0]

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
