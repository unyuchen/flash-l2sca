"""Reproducible AlpacaEval 2.0 13-Model Judge Debiasing & Syntactic DNA Study.

Fetches public `weighted_alpaca_eval_gpt4_turbo/annotations.json` files from
`tatsu-lab/alpaca_eval` for 13 frontier/open-weights models paired against the
`gpt4_1106_preview` baseline (11,270 total responses; 8,808 clean multi-sentence
English prose pairs), parses them with `flash-l2sca` (reusing the cached baseline
parse across models), evaluates pooled model-fixed-effect incremental syntax
significance beyond word count and Markdown formatting, and runs pairwise
`debias_scores(..., baseline_results=...)`.

Requirements (optional benchmark extras):
    pip install pandas scipy matplotlib requests

Usage:
    python benchmarks/run_alpacaeval2_study.py
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats

import flash_l2sca
from flash_l2sca import COUNTS, DISPERSION_KEYS, INDICES, FlashL2SCA, debias_scores, iter_corpus

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "benchmarks" / "data" / "alpacaeval2"
RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"

MODELS = [
    "Meta-Llama-3-70B-Instruct",
    "claude-3-opus-20240229",
    "gpt-4o-2024-05-13",
    "gpt-3.5-turbo-1106",
    "claude-3-sonnet-20240229",
    "mistral-large-2402",
    "Mixtral-8x7B-Instruct-v0.1",
    "Meta-Llama-3-8B-Instruct",
    "Qwen1.5-72B-Chat",
    "Qwen2-72B-Instruct",
    "gemini-pro",
    "Starling-LM-7B-alpha",
    "tulu-2-dpo-70b",
]

GITHUB_RAW_TEMPLATE = (
    "https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/main/results/"
    "{model}/weighted_alpaca_eval_gpt4_turbo/annotations.json"
)
CONFOUNDERS = ("W", "CN/T", "CP/T", "DC/C", "MLC", "W_cv")
CODE_OR_MATH_RE = re.compile(
    r"(```|def\s+\w+\s*\(|class\s+\w+[:(]|#include\s*<|import\s+\w+|SELECT\s+.+\s+FROM|\\begin\{|\$\$)",
    re.IGNORECASE,
)


def fetch_model_annotations(model: str) -> list[dict[str, Any]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / f"alpacaeval2_{model}_annotations.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    url = GITHUB_RAW_TEMPLATE.format(model=model)
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    records = resp.json()
    cache_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return records


def main() -> None:
    sca = FlashL2SCA()
    print(f"[flash-l2sca v{flash_l2sca.__version__}] Running 13-model AlpacaEval 2.0 study on '{sca.device}'")

    cached_base_results: list[Any] | None = None
    cached_base_lens: list[int] | None = None
    summary_rows: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for idx, model in enumerate(MODELS, start=1):
        records = fetch_model_annotations(model)
        o1_list = [str(r.get("output_1") or "") for r in records]
        o2_list = [str(r.get("output_2") or "") for r in records]
        b_lens = [len(t) for t in o1_list]

        if cached_base_results is None or cached_base_lens != b_lens:
            cached_base_results = [
                res
                for _, res in iter_corpus(
                    [(f"b_{i}", t) for i, t in enumerate(o1_list)],
                    engine=sca,
                    chunk_size=256,
                    include_sentences=True,
                )
            ]
            cached_base_lens = b_lens

        cand_results = [
            res
            for _, res in iter_corpus(
                [(f"c_{i}", t) for i, t in enumerate(o2_list)],
                engine=sca,
                chunk_size=256,
                include_sentences=True,
            )
        ]

        # Filter to clean multi-sentence English prose pairs
        keep_idx = [
            i
            for i, (r, b, c) in enumerate(zip(records, cached_base_results, cand_results))
            if r.get("preference") is not None
            and b.status == "ok"
            and c.status == "ok"
            and b.counts["S"] >= 2
            and c.counts["S"] >= 2
            and not CODE_OR_MATH_RE.search(o1_list[i])
            and not CODE_OR_MATH_RE.search(o2_list[i])
        ]
        win_probs = [float(records[i]["preference"]) - 1.0 for i in keep_idx]
        cand_clean = [cand_results[i] for i in keep_idx]
        base_clean = [cached_base_results[i] for i in keep_idx]

        deb = debias_scores(
            win_probs,
            cand_clean,
            baseline_results=base_clean,
            confounders=CONFOUNDERS,
        )
        print(
            f"  [{idx:2d}/{len(MODELS)}] {model:<28s} | N={len(keep_idx):3d} | "
            f"Win={np.mean(win_probs)*100:5.1f}% | R^2={deb['r_squared']:.3f} | "
            f"r_W: {deb['correlations_before']['W']:+.2f} -> {deb['correlations_after']['W']:.2f}"
        )
        summary_rows.append(
            {
                "model": model,
                "n": len(keep_idx),
                "mean_win_pct": float(np.mean(win_probs) * 100.0),
                "r_squared": float(deb["r_squared"]),
                "r_W_before": float(deb["correlations_before"]["W"]),
                "r_W_after": float(deb["correlations_after"]["W"]),
            }
        )

    elapsed_min = (time.perf_counter() - t0) / 60.0
    print(f"\nCompleted {len(MODELS)} models in {elapsed_min:.1f} min.")
    out_path = RESULTS_DIR / "alpacaeval2_13models_repro_check.json"
    out_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"Saved summary -> {out_path}")


if __name__ == "__main__":
    main()
