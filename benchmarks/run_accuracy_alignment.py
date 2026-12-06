"""Accuracy alignment & genre syntactic fingerprint evaluation on `public_eval_corpus.jsonl`."""

from __future__ import annotations

import json
from pathlib import Path
import re
import statistics
import sys

from scipy.stats import pearsonr, spearmanr

from flash_l2sca import COUNTS, FlashL2SCA, INDICES, SUBCOUNT_KEYS, analyze_bracketed_trees, compute_indices, rollup_counts

ROOT_DIR = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT_DIR / "benchmarks" / "data" / "public_eval_corpus.jsonl"
RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"
NEOSCA_REF_SRC = ROOT_DIR / ".local_verify" / "neosca_ref" / "src"

WORD_RE = re.compile(r"\([A-Z]+\$? [^()—–-]+\)")


def load_reference_tregex():
    if NEOSCA_REF_SRC.is_dir():
        sys.path.insert(0, str(NEOSCA_REF_SRC))
    from neosca.ns_sca import l2sca
    from neosca.ns_tregex.tree import Tree

    searchers = {k: getattr(l2sca, k) for k in SUBCOUNT_KEYS if k != "W"}
    return Tree, searchers


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    records = [
        json.loads(line)
        for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    texts = [r["text"] for r in records]

    analyzer = FlashL2SCA(device="cpu", batch_size=64)
    fast_results = analyzer.analyze_batch(texts, include_trees=True, include_subcounts=True)

    Tree, searchers = load_reference_tregex()

    subcount_diffs = 0
    ours_series: dict[str, list[float]] = {k: [] for k in (*COUNTS, *INDICES)}
    ref_series: dict[str, list[float]] = {k: [] for k in (*COUNTS, *INDICES)}
    doc_records: list[dict] = []

    for rec, res in zip(records, fast_results):
        assert res.status == "ok" and res.trees is not None and res.counts is not None and res.indices is not None
        forest = "\n".join(res.trees)
        ours_tree_check = analyze_bracketed_trees(res.trees, include_subcounts=True)
        assert ours_tree_check.subcounts == res.subcounts

        ref_trees = list(Tree.fromstring(forest))
        ref_sub: dict[str, int] = {"W": len(WORD_RE.findall(forest))}
        for k, searcher in searchers.items():
            cnt = 0
            for rt in ref_trees:
                cnt += len({id(m) for m in searcher.searchNodeIterator(rt)})
            ref_sub[k] = cnt

        if res.subcounts != ref_sub:
            subcount_diffs += 1

        ref_counts = rollup_counts(ref_sub)
        ref_indices, _ = compute_indices(ref_counts)

        for k in COUNTS:
            ours_series[k].append(float(res.counts[k]))
            ref_series[k].append(float(ref_counts[k]))
        for k in INDICES:
            ov = res.indices[k]
            rv = ref_indices[k]
            if ov is not None and rv is not None:
                ours_series[k].append(float(ov))
                ref_series[k].append(float(rv))

        doc_records.append(
            {
                "id": rec["id"],
                "genre": rec["genre"],
                "counts": res.counts,
                "indices": res.indices,
                "ref_counts": ref_counts,
                "ref_indices": ref_indices,
            }
        )

    metrics_table: dict[str, dict[str, float | int]] = {}
    for k in (*COUNTS, *INDICES):
        xs = ours_series[k]
        ys = ref_series[k]
        abs_errs = [abs(a - b) for a, b in zip(xs, ys)]
        # Guard against constant arrays (though across 60 multi-genre docs all vary)
        if statistics.pstdev(xs) > 0 and statistics.pstdev(ys) > 0:
            r_val = float(pearsonr(xs, ys).statistic)
            rho_val = float(spearmanr(xs, ys).statistic)
        else:
            r_val = 1.0 if max(abs_errs) == 0 else 0.0
            rho_val = r_val
        metrics_table[k] = {
            "n": len(xs),
            "pearson_r": r_val,
            "spearman_rho": rho_val,
            "mae": float(statistics.mean(abs_errs)),
            "max_abs_err": float(max(abs_errs)),
            "mean_flash_l2sca": float(statistics.mean(xs)),
            "sd_flash_l2sca": float(statistics.pstdev(xs)),
        }

    # Summarize per-genre syntactic profile
    genres = sorted({r["genre"] for r in records})
    genre_summary: dict[str, dict[str, dict[str, float]]] = {}
    for g in genres:
        g_docs = [d for d in doc_records if d["genre"] == g]
        genre_summary[g] = {}
        for idx_key in ("MLS", "MLT", "MLC", "C/T", "T/S", "DC/C", "CP/T", "CN/T"):
            vals = [float(d["indices"][idx_key]) for d in g_docs if d["indices"][idx_key] is not None]
            genre_summary[g][idx_key] = {
                "mean": float(statistics.mean(vals)),
                "sd": float(statistics.pstdev(vals)),
            }

    summary = {
        "n_documents": len(records),
        "total_sentences": sum(d["counts"]["S"] for d in doc_records),
        "total_words": sum(d["counts"]["W"] for d in doc_records),
        "subcount_discrepancies": subcount_diffs,
        "metrics": metrics_table,
        "genre_profiles": genre_summary,
        "documents": doc_records,
    }
    out_path = RESULTS_DIR / "accuracy_alignment.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved accuracy alignment report to {out_path}")
    print(
        f"Docs={summary['n_documents']}, Sentences={summary['total_sentences']}, "
        f"Words={summary['total_words']}, Subcount Diffs={subcount_diffs}"
    )
    for k in ("C/T", "MLT", "MLC", "DC/C", "CN/T", "VP/T", "T/S"):
        m = metrics_table[k]
        print(f"  {k:5s}: Pearson r={m['pearson_r']:.6f}, Spearman rho={m['spearman_rho']:.6f}, MAE={m['mae']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
