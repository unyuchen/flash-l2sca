"""Constant-memory chunked corpus streaming, visual progress reporting,
and zero-hard-dependency DataFrame / HuggingFace Datasets bridges.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence, TextIO

from .engine import FlashL2SCA, HyphenPolicy, ParserProfile
from .markdown import AnalysisMode, MarkdownConfig
from .rules_lu2010 import SUBCOUNT_KEYS
from .schema import (
    COUNTS,
    DISPERSION_KEYS,
    INDICES,
    AnalysisResult,
    MarkdownAnalysisResult,
)

EXTRA_SUBCOUNT_COLUMNS: tuple[str, ...] = tuple(k for k in SUBCOUNT_KEYS if k not in COUNTS)


def format_progress_bar(
    completed: int,
    total: int | None,
    elapsed_sec: float,
    *,
    width: int = 20,
    ascii_only: bool = False,
) -> str:
    """Render a crisp single-line visual progress bar (`[████████░░░░] 66.7% ...`)."""
    rate = completed / elapsed_sec if elapsed_sec > 1e-6 else 0.0
    fill_ch = "#" if ascii_only else "█"
    empty_ch = "-" if ascii_only else "░"

    if total is not None and total > 0:
        ratio = max(0.0, min(1.0, completed / total))
        filled = int(round(ratio * width))
        bar = (fill_ch * filled) + (empty_ch * (width - filled))
        pct = ratio * 100.0
        rem_docs = max(0, total - completed)
        eta_sec = int(round(rem_docs / rate)) if rate > 1e-6 else 0
        eta_str = f"{eta_sec // 60:02d}:{eta_sec % 60:02d}"
        return (
            f"[{bar}] {pct:5.1f}% ({completed:,}/{total:,}) | "
            f"{rate:5.1f} docs/s | ETA {eta_str}"
        )

    el_int = int(round(elapsed_sec))
    el_str = f"{el_int // 60:02d}:{el_int % 60:02d}"
    return f"[{fill_ch * min(width, (completed // 100) % (width + 1)):<{width}}] {completed:,} docs | {rate:5.1f} docs/s | Elapsed {el_str}"


def _write_progress(line: str, stream: TextIO, *, final: bool = False) -> None:
    suffix = "\n" if final else ""
    try:
        stream.write(f"\r{line}{suffix}")
    except UnicodeEncodeError:
        ascii_line = line.replace("█", "#").replace("░", "-")
        stream.write(f"\r{ascii_line}{suffix}")
    stream.flush()


def _normalize_corpus_item(item: Any, idx: int) -> tuple[str, str]:
    """Normalize `str`, `(id, text)`, or `{"id": ..., "text": ...}` into `(doc_id, text)`."""
    if isinstance(item, str):
        return (f"doc_{idx}", item)
    if isinstance(item, tuple) and len(item) == 2:
        return (str(item[0]), str(item[1]))
    if isinstance(item, dict):
        doc_id = str(item.get("id", f"doc_{idx}"))
        text = str(item.get("text", ""))
        return (doc_id, text)
    raise TypeError(
        f"Unsupported corpus item at index {idx}: expected str, (id, text) tuple, or dict with 'text'."
    )


def iter_corpus(
    items: Iterable[str | tuple[str, str] | dict[str, Any]],
    *,
    engine: FlashL2SCA | None = None,
    profile: ParserProfile = "fast",
    hyphen_policy: HyphenPolicy = "auto",
    mode: AnalysisMode = "classic",
    md_config: MarkdownConfig | None = None,
    device: str | None = None,
    batch_size: int | None = None,
    chunk_size: int = 512,
    total: int | None = None,
    include_subcounts: bool = False,
    include_trees: bool = False,
    include_spans: bool = False,
    include_sentences: bool = False,
    progress: bool = False,
    progress_stream: TextIO | None = None,
) -> Iterator[tuple[str, AnalysisResult]]:
    """Stream an arbitrarily large corpus in constant-memory GPU/MPS chunks.

    Yields `(doc_id, AnalysisResult)` in exact input order while sorting sentences by
    length inside each `chunk_size` window for maximum neural parsing throughput.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if total is None and isinstance(items, Sequence):
        total = len(items)

    analyzer = engine or FlashL2SCA(
        device=device, batch_size=batch_size, profile=profile, hyphen_policy=hyphen_policy,
    )
    stream = progress_stream or sys.stderr
    t0 = time.perf_counter()
    completed = 0

    chunk_ids: list[str] = []
    chunk_texts: list[str] = []
    emitted_final_bar = False

    def _flush_chunk() -> list[tuple[str, AnalysisResult]]:
        nonlocal completed, emitted_final_bar
        results = analyzer.analyze_batch(
            chunk_texts,
            mode=mode, md_config=md_config,
            include_subcounts=include_subcounts,
            include_trees=include_trees,
            include_spans=include_spans,
            include_sentences=include_sentences,
        )
        completed += len(results)
        if progress:
            is_done = total is not None and completed >= total
            bar_line = format_progress_bar(completed, total, time.perf_counter() - t0)
            _write_progress(bar_line, stream, final=is_done)
            if is_done:
                emitted_final_bar = True
        pairs = list(zip(chunk_ids, results))
        chunk_ids.clear()
        chunk_texts.clear()
        return pairs

    for idx, raw_item in enumerate(items):
        doc_id, text = _normalize_corpus_item(raw_item, idx)
        chunk_ids.append(doc_id)
        chunk_texts.append(text)
        if len(chunk_texts) >= chunk_size:
            for pair in _flush_chunk():
                yield pair

    if chunk_texts:
        for pair in _flush_chunk():
            yield pair

    if progress and completed > 0 and not emitted_final_bar:
        bar_line = format_progress_bar(completed, total or completed, time.perf_counter() - t0)
        _write_progress(bar_line, stream, final=True)


def stream_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    *,
    engine: FlashL2SCA | None = None,
    profile: ParserProfile = "fast",
    hyphen_policy: HyphenPolicy = "auto",
    mode: AnalysisMode = "classic",
    md_config: MarkdownConfig | None = None,
    text_key: str = "text",
    id_key: str = "id",
    chunk_size: int = 512,
    resume: bool = True,
    include_subcounts: bool = False,
    include_spans: bool = False,
    include_sentences: bool = False,
    progress: bool = False,
) -> dict[str, Any]:
    """Stream a large `.jsonl` file to an annotated `.jsonl` output with optional checkpoint resume."""
    in_file = Path(input_path)
    out_file = Path(output_path)
    seen_ids: set[str] = set()
    if resume and out_file.is_file():
        with out_file.open(encoding="utf-8") as existing:
            for line in existing:
                s = line.strip()
                if not s:
                    continue
                try:
                    seen_ids.add(str(json.loads(s)["id"]))
                except (KeyError, json.JSONDecodeError):
                    continue

    # Count remaining lines in one lightweight pass when progress is requested
    total_remaining: int | None = None
    if progress:
        rem = 0
        with in_file.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                obj = json.loads(line)
                doc_id = str(obj.get(id_key, f"{in_file.stem}:{idx}"))
                if doc_id not in seen_ids:
                    rem += 1
        total_remaining = rem

    def _record_gen() -> Iterator[tuple[str, str]]:
        with in_file.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                doc_id = str(obj.get(id_key, f"{in_file.stem}:{idx}"))
                if doc_id in seen_ids:
                    continue
                yield (doc_id, str(obj.get(text_key, "")))

    out_file.parent.mkdir(parents=True, exist_ok=True)
    file_mode = "a" if (resume and seen_ids) else "w"
    written = 0
    t0 = time.perf_counter()
    with out_file.open(file_mode, encoding="utf-8") as out_f:
        for doc_id, res in iter_corpus(
            _record_gen(),
            engine=engine,
            profile=profile, hyphen_policy=hyphen_policy,
            chunk_size=chunk_size,
            total=total_remaining,
            mode=mode, md_config=md_config,
            include_subcounts=include_subcounts,
            include_spans=include_spans,
            include_sentences=include_sentences,
            progress=progress,
        ):
            payload = {"id": doc_id, **res.to_dict()}
            out_f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            written += 1
            if written % chunk_size == 0:
                out_f.flush()

    elapsed = time.perf_counter() - t0
    return {
        "skipped_existing": len(seen_ids),
        "newly_processed": written,
        "elapsed_sec": elapsed,
        "docs_per_sec": (written / elapsed) if elapsed > 1e-6 else 0.0,
    }


_MD_FEATURES = ("headings", "list_items", "tables", "code_blocks", "math_blocks", "leadins")
MARKDOWN_COLUMNS = (
    "mode_used", "reliability", "body_share", "frag_rate_body", "frag_rate_list",
    "simpson_mlt_shift", *(f"md_{k}" for k in _MD_FEATURES),
)


def markdown_columns(res: AnalysisResult) -> dict[str, Any]:
    if not isinstance(res, MarkdownAnalysisResult) or res.diagnostics is None:
        return {}
    d = res.diagnostics
    return {
        "mode_used": res.mode_used, "reliability": d.reliability,
        "body_share": d.coverage["body_share"], "frag_rate_body": d.frag_rate_body,
        "frag_rate_list": d.frag_rate_list, "simpson_mlt_shift": d.simpson_shift["MLT"],
        **{f"md_{k}": d.features[k] for k in _MD_FEATURES},
    }


def results_to_records(
    results: Sequence[AnalysisResult | tuple[str, AnalysisResult]],
    *,
    doc_ids: Sequence[str] | None = None,
    include_subcounts: bool = False,
    include_dispersion: bool = False,
    include_markdown_diagnostics: bool = False,
) -> list[dict[str, Any]]:
    """Flatten `AnalysisResult` objects into uniform tabular dictionaries."""
    records: list[dict[str, Any]] = []
    for idx, item in enumerate(results):
        if isinstance(item, tuple) and len(item) == 2:
            doc_id, res = str(item[0]), item[1]
        else:
            res = item  # type: ignore[assignment]
            doc_id = str(doc_ids[idx]) if doc_ids is not None else f"doc_{idx}"

        row: dict[str, Any] = {"id": doc_id, "status": res.status}
        ok = res.status == "ok" and res.counts is not None and res.indices is not None
        for k in COUNTS:
            row[k] = res.counts[k] if ok and res.counts else None
        for k in INDICES:
            row[k] = res.indices[k] if ok and res.indices else None
        if include_subcounts:
            for k in EXTRA_SUBCOUNT_COLUMNS:
                row[k] = res.subcounts[k] if (ok and res.subcounts and k in res.subcounts) else None
        if include_dispersion:
            for k in DISPERSION_KEYS:
                row[k] = (
                    res.sentence_dispersion[k]
                    if (ok and res.sentence_dispersion and k in res.sentence_dispersion)
                    else None
                )
        if include_markdown_diagnostics:
            row.update(markdown_columns(res))
        records.append(row)
    return records


def results_to_dataframe(
    results: Sequence[AnalysisResult | tuple[str, AnalysisResult]] | Sequence[str],
    *,
    engine: FlashL2SCA | None = None,
    profile: ParserProfile = "fast",
    hyphen_policy: HyphenPolicy = "auto",
    mode: AnalysisMode = "classic",
    md_config: MarkdownConfig | None = None,
    doc_ids: Sequence[str] | None = None,
    include_subcounts: bool = False,
    include_dispersion: bool = False,
    include_markdown_diagnostics: bool = False,
    backend: str = "pandas",
) -> Any:
    """Flatten results or analyze a sequence of raw texts with the selected engine."""
    if len(results) and isinstance(results[0], str):
        if not all(isinstance(item, str) for item in results):
            raise TypeError("Pass either raw texts or analysis results, not both.")
        results = [
            result for _, result in iter_corpus(
                results, engine=engine, profile=profile, hyphen_policy=hyphen_policy,
                mode=mode, md_config=md_config, include_subcounts=include_subcounts,
                include_sentences=include_dispersion,
            )
        ]
    rows = results_to_records(
        results,
        doc_ids=doc_ids,
        include_subcounts=include_subcounts,
        include_dispersion=include_dispersion,
        include_markdown_diagnostics=include_markdown_diagnostics,
    )
    if backend == "pandas":
        try:
            import pandas as pd  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Optional dependency 'pandas' is required for results_to_dataframe(backend='pandas'). "
                "Install it with `pip install pandas`."
            ) from exc
        return pd.DataFrame(rows)
    if backend == "polars":
        try:
            import polars as pl  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Optional dependency 'polars' is required for results_to_dataframe(backend='polars'). "
                "Install it with `pip install polars`."
            ) from exc
        return pl.DataFrame(rows)
    raise ValueError(f"Unsupported DataFrame backend '{backend}'. Choose 'pandas' or 'polars'.")


def make_hf_map_fn(
    *,
    engine: FlashL2SCA | None = None,
    profile: ParserProfile = "fast",
    hyphen_policy: HyphenPolicy = "auto",
    mode: AnalysisMode = "classic",
    md_config: MarkdownConfig | None = None,
    device: str | None = None,
    text_column: str = "text",
    prefix: str = "",
    include_subcounts: bool = False,
    include_rhythm: bool = False,
    include_markdown_diagnostics: bool = False,
) -> Callable[[dict[str, list[Any]]], dict[str, list[Any]]]:
    """Create a batched transform function for HuggingFace `datasets.Dataset.map(..., batched=True)`."""
    analyzer = engine or FlashL2SCA(device=device, profile=profile, hyphen_policy=hyphen_policy)

    def _map_batch(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        texts = [str(t) if t is not None else "" for t in batch[text_column]]
        results = analyzer.analyze_batch(
            texts,
            mode=mode, md_config=md_config,
            include_subcounts=include_subcounts,
            include_sentences=include_rhythm,
        )
        rows = results_to_records(
            results,
            include_markdown_diagnostics=include_markdown_diagnostics,
            include_subcounts=include_subcounts,
            include_dispersion=include_rhythm,
        )
        col_keys = [k for k in rows[0].keys() if k != "id"] if rows else ["status", *COUNTS, *INDICES]
        return {f"{prefix}{k}": [r.get(k) for r in rows] for k in col_keys}

    return _map_batch
