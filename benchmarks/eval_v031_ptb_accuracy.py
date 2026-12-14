"""Compare parser profiles on read-only WSJ gold passages and Markdown pairs.

Run the three cached fast configurations by default. Explicit accurate selections
can fetch ELECTRA weights unless --offline is set. Install the bench extra for SciPy.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from scipy.stats import spearmanr

from flash_l2sca import FlashL2SCA, __version__

DEFAULT_DATA = Path(__file__).resolve().parents[3] / "flash_l2sca/llm_vs_l2sca_bench/results"
FAST = ("fast:split", "fast:merge", "fast:ptb_native")
ACCURATE = ("accurate:ptb_native", "accurate:ptb3-revised")
INDICES = ("MLT", "MLC", "C/T", "DC/C", "CP/T", "CN/T")


def load(path, size):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != size:
        raise ValueError(f"Expected {size} records in {path}, found {len(rows)}")
    return rows


def percentage_errors(reference, prediction):
    """Absolute percentage errors on positive references, as in Act 1."""
    return [
        100 * abs((actual or 0) - target) / target
        for target, actual in zip(reference, prediction, strict=True)
        if target is not None and target > 0
    ]


def evaluate(engine, gold, pairs):
    texts = [row["text"] for row in gold]
    start = perf_counter()
    parsed = engine.analyze_batch(texts, mode="classic")
    ms = 1000 * (perf_counter() - start) / len(parsed)
    if any(r.status != "ok" for r in parsed):
        raise ValueError("Missing predictions on PTB passages")
    word_mae = [
        mean(
            abs(r.counts["W"] - g["gold_counts"]["W"])
            for r, g in zip(parsed, gold, strict=True)
            if g["tier"] == tier
        )
        for tier in ("short", "medium", "long")
    ]
    mape = {}
    for key in INDICES:
        target = [g["gold_indices"][key] for g in gold]
        actual = [r.indices[key] for r in parsed]
        mape[key] = mean(percentage_errors(target, actual))
    rho = spearmanr(
        [g["gold_indices"]["CN/T"] for g in gold], [r.indices["CN/T"] or 0 for r in parsed]
    ).statistic

    # Keep the two arms in separate batches so identical units cannot be
    # deduplicated across conditions. The default primary stratum is body.
    clean, wrapped = [
        engine.analyze_batch([pair[key] for pair in pairs], mode="markdown")
        for key in ("clean_text", "wrapped_text")
    ]
    if any(r.status != "ok" for r in clean + wrapped):
        raise ValueError("Missing body prose in Markdown pairs")
    drift = []
    for key in ("W", "T", "MLT", "CN/T", "CP/T", "DC/C"):
        left, right = [
            [(r.counts if key in ("W", "T") else r.indices)[key] for r in arm] for arm in (clean, wrapped)
        ]
        drift.append(median(percentage_errors(left, right)))
    return (*word_mae, mean(mape.values()), mape["CN/T"], mape["DC/C"], rho, *drift, ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=list(FAST),
        choices=[f"{p}:{h}" for p in ("fast", "accurate") for h in ("auto", "split", "merge", "ptb_native")]
        + [ACCURATE[1]],
    )
    parser.add_argument(
        "--include-accurate", action="store_true", help="Add both ELECTRA parsers, holding ptb_native fixed"
    )
    parser.add_argument("--offline", action="store_true", help="Require cached accurate weights too")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    if args.include_accurate:
        if any(importlib.util.find_spec(pkg) is None for pkg in ("transformers", "peft")):
            print('Skipping ELECTRA. Install with pip install "flash-l2sca[accurate]".', file=sys.stderr)
        else:
            args.profiles.extend(ACCURATE)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    gold = load(args.data_dir / "act1_gold_ptb_150.jsonl", 150)
    pairs = load(args.data_dir / "act2_clean_vs_wrapped_40.jsonl", 40)
    print(f"flash-l2sca {__version__} | PTB n={len(gold)} | Markdown pairs n={len(pairs)}")
    print("W_MAE by length | MAPE (%) on positive gold | CN/T Spearman | median body drift (%) | PTB latency")
    headings = (
        "W50",
        "W180",
        "W450",
        "6-MAPE",
        "CN/T",
        "DC/C",
        "rho",
        "MD-W",
        "MD-T",
        "MD-MLT",
        "MD-CN/T",
        "MD-CP/T",
        "MD-DC/C",
        "ms/doc",
    )
    print(f"{'Profile':24} {'Device':6} " + " ".join(f"{key:>8}" for key in headings), flush=True)
    for name in dict.fromkeys(args.profiles):
        profile, policy = name.split(":")
        revised = policy == "ptb3-revised"
        engine = FlashL2SCA(
            device=args.device,
            profile=profile,
            hyphen_policy="ptb_native" if revised else policy,
            constituency_package="ptb3-revised_electra-large" if revised else None,
            auto_download=profile == "accurate" and not args.offline,
        )
        values = evaluate(engine, gold, pairs)
        print(f"{name:24} {engine.device:6} " + " ".join(f"{v:8.4f}" for v in values), flush=True)
        del engine


if __name__ == "__main__":
    main()
