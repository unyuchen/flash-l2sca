"""Command-line interface for `flash-l2sca`."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Iterator

from .corpus import (
    EXTRA_SUBCOUNT_COLUMNS,
    MARKDOWN_COLUMNS,
    iter_corpus,
    markdown_columns,
)
from .engine import FlashL2SCA
from .markdown import MarkdownConfig
from .schema import COUNTS, INDICES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flash-l2sca",
        description="Zero-Java, GPU/MPS-batched Syntactic Complexity Analyzer (Lu, 2010).",
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Input `.txt` / `.jsonl` files or directories containing them (omit to use `--text`).",
    )
    parser.add_argument("--text", "-t", type=str, help="Analyze an inline text string directly.")
    parser.add_argument("--output", "-o", type=str, help="Optional output file path (CSV, JSON, or JSONL).")
    parser.add_argument(
        "--format",
        choices=("json", "csv", "jsonl"),
        default="json",
        help="Output format (default: json; use 'jsonl' or 'csv' for incremental streaming).",
    )
    parser.add_argument("--device", type=str, default=None, help="Device (`mps`, `cuda`, or `cpu`).")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Constituency parser batch size in sentences (default: per-device tuned value).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Documents per constant-memory streaming chunk (default: 512).",
    )
    parser.add_argument("--subcounts", action="store_true", help="Include 13 Tregex sub-rule counts.")
    parser.add_argument("--spans", action="store_true", help="Include matched surface-text spans in JSON/JSONL.")
    parser.add_argument(
        "--sentences",
        action="store_true",
        help="Include per-sentence trajectory and rhythm dispersion in JSON/JSONL.",
    )
    parser.add_argument("--trees", action="store_true", help="Include bracketed constituency trees in JSON/JSONL.")
    parser.add_argument("--progress", action="store_true", help="Display real-time visual progress bar on stderr.")
    parser.add_argument("--profile", choices=("fast", "accurate"), default="fast")
    parser.add_argument("--hyphen-policy", choices=("auto", "split", "merge", "ptb_native"), default="auto")
    parser.add_argument("--mode", choices=("classic", "markdown", "auto"), default="classic")
    parser.add_argument("--primary-stratum", choices=("body", "combined", "body_or_list"), default="body")
    parser.add_argument("--md-diagnostics", action="store_true", help="Append Markdown diagnostics to CSV")
    return parser


def _iter_input_files(raw_inputs: list[str]) -> list[Path]:
    """Expand file and directory paths into a deterministic list of `.txt`/`.jsonl` files."""
    expanded: list[Path] = []
    for raw in raw_inputs:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in {".txt", ".jsonl"}:
                    expanded.append(child)
        else:
            expanded.append(p)
    return expanded


def _count_total_records(inline_text: str | None, files: list[Path]) -> int:
    total = 1 if inline_text else 0
    for p in files:
        if p.suffix.lower() == ".jsonl":
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        total += 1
        else:
            total += 1
    return total


def _iter_records(inline_text: str | None, files: list[Path]) -> Iterator[tuple[str, str]]:
    if inline_text:
        yield ("inline", inline_text)
    for p in files:
        if p.suffix.lower() == ".jsonl":
            with p.open(encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    s = line.strip()
                    if not s:
                        continue
                    obj = json.loads(s)
                    doc_id = str(obj.get("id", f"{p.stem}:{idx}"))
                    yield (doc_id, str(obj["text"]))
        else:
            yield (p.name, p.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    files = _iter_input_files(args.inputs)
    for p in files:
        if not p.is_file():
            print(f"Error: input path not found: {p}", file=sys.stderr)
            return 2

    total_records = _count_total_records(args.text, files)
    if total_records == 0:
        build_parser().print_help(sys.stderr)
        return 1

    analyzer = FlashL2SCA(
        device=args.device, batch_size=args.batch_size, auto_download=True,
        profile=args.profile, hyphen_policy=args.hyphen_policy,
    )
    result_stream = iter_corpus(
        _iter_records(args.text, files),
        engine=analyzer, mode=args.mode,
        md_config=MarkdownConfig(primary_stratum=args.primary_stratum),
        chunk_size=max(1, args.chunk_size),
        total=total_records,
        include_subcounts=args.subcounts,
        include_trees=args.trees,
        include_spans=args.spans,
        include_sentences=args.sentences,
        progress=args.progress,
    )

    if args.format == "csv":
        extra_cols = list(EXTRA_SUBCOUNT_COLUMNS) if args.subcounts else []
        if args.md_diagnostics:
            extra_cols.extend(MARKDOWN_COLUMNS)
        fieldnames = ["Filename", *COUNTS, *INDICES, *extra_cols]
        out_stream = open(args.output, "w", newline="", encoding="utf-8") if args.output else sys.stdout
        try:
            writer = csv.DictWriter(out_stream, fieldnames=fieldnames)
            writer.writeheader()
            for idx, (doc_id, res) in enumerate(result_stream, start=1):
                row: dict[str, object] = {"Filename": doc_id}
                if res.status == "ok" and res.counts and res.indices:
                    for k in COUNTS:
                        row[k] = res.counts[k]
                    for k in INDICES:
                        val = res.indices[k]
                        row[k] = f"{val:.4f}" if val is not None else ""
                    if args.subcounts and res.subcounts:
                        for k in EXTRA_SUBCOUNT_COLUMNS:
                            row[k] = res.subcounts[k]
                if args.md_diagnostics:
                    row.update(markdown_columns(res))
                writer.writerow(row)
                if idx % max(1, args.chunk_size) == 0:
                    out_stream.flush()
        finally:
            if args.output:
                out_stream.close()
        return 0

    if args.format == "jsonl":
        out_stream = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
        try:
            for idx, (doc_id, res) in enumerate(result_stream, start=1):
                line_obj = {"id": doc_id, **res.to_dict()}
                out_stream.write(json.dumps(line_obj, ensure_ascii=False) + "\n")
                if idx % max(1, args.chunk_size) == 0:
                    out_stream.flush()
        finally:
            if args.output:
                out_stream.close()
        return 0

    # Default JSON output
    payload = [{"id": doc_id, **res.to_dict()} for doc_id, res in result_stream]
    rendered = json.dumps(payload[0] if len(payload) == 1 and args.text else payload, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
