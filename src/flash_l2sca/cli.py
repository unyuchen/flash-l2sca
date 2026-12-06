"""Command-line interface for `flash-l2sca`."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

from .engine import FlashL2SCA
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
    parser.add_argument("--output", "-o", type=str, help="Optional output file path (CSV or JSON).")
    parser.add_argument(
        "--format",
        choices=("json", "csv"),
        default="json",
        help="Output format (default: json).",
    )
    parser.add_argument("--device", type=str, default=None, help="Device (`mps`, `cuda`, or `cpu`).")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Constituency parser batch size in sentences (default: per-device tuned value).",
    )
    parser.add_argument("--trees", action="store_true", help="Include bracketed constituency trees in JSON.")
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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    records: list[tuple[str, str]] = []
    if args.text:
        records.append(("inline", args.text))

    for p in _iter_input_files(args.inputs):
        if not p.is_file():
            print(f"Error: input path not found: {p}", file=sys.stderr)
            return 2
        if p.suffix.lower() == ".jsonl":
            for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                obj = json.loads(line)
                doc_id = str(obj.get("id", f"{p.stem}:{idx}"))
                records.append((doc_id, str(obj["text"])))
        else:
            records.append((p.name, p.read_text(encoding="utf-8")))

    if not records:
        build_parser().print_help(sys.stderr)
        return 1

    analyzer = FlashL2SCA(device=args.device, batch_size=args.batch_size, auto_download=True)
    results = analyzer.analyze_batch([text for _, text in records], include_trees=args.trees)

    if args.format == "csv":
        fieldnames = ["Filename", *COUNTS, *INDICES]
        out_stream = open(args.output, "w", newline="", encoding="utf-8") if args.output else sys.stdout
        try:
            writer = csv.DictWriter(out_stream, fieldnames=fieldnames)
            writer.writeheader()
            for (doc_id, _), res in zip(records, results):
                row: dict[str, object] = {"Filename": doc_id}
                if res.status == "ok" and res.counts and res.indices:
                    for k in COUNTS:
                        row[k] = res.counts[k]
                    for k in INDICES:
                        val = res.indices[k]
                        row[k] = f"{val:.4f}" if val is not None else ""
                writer.writerow(row)
        finally:
            if args.output:
                out_stream.close()
    else:
        payload = [
            {"id": doc_id, **res.to_dict(include_trees=args.trees)}
            for (doc_id, _), res in zip(records, results)
        ]
        rendered = json.dumps(payload[0] if len(payload) == 1 and args.text else payload, indent=2)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
