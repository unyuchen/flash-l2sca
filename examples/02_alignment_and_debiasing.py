"""Runnable Example 02: Syntactic profile alignment, Best-of-N reranking, and judge debiasing."""

from __future__ import annotations

from flash_l2sca import FlashL2SCA, SyntacticAlignmentScorer, debias_scores


def main() -> None:
    sca = FlashL2SCA(auto_download=True)
    scorer = SyntacticAlignmentScorer("hc3_human_qa", engine=sca, include_rhythm=True)

    candidates = [
        "Thermal elevation systematically induces macromolecular denaturation across pathogenic microbial populations.",
        "Boiling water kills bacteria quickly because high heat denatures essential cellular proteins. Short checks confirm safety.",
    ]

    print("=== Best-of-N Candidate Reranking ===")
    for item in scorer.rank_candidates(candidates):
        print(f"Rank #{item['rank']} | reward={item['reward']:.3f} | {item['text']}")

    print("\n=== Judge Complexity-Bias Removal ===")
    texts = [
        "Boiling water kills bacteria quickly because high heat denatures proteins.",
        "Thermal elevation systematically induces macromolecular denaturation across microbial populations.",
        "Heat kills germs when you boil water for one full minute.",
        "Pathogenic neutralization necessitates sustained thermodynamic intervention across hydrological substrates.",
    ]
    results = sca.analyze_batch(texts)
    true_quality = [9.2, 6.1, 8.8, 5.9]
    biased_scores = [q + 2.0 * float(r.indices["CN/T"]) for q, r in zip(true_quality, results)]
    deb = debias_scores(biased_scores, results, confounders=("W", "CN/T"))
    print("Correlation with CN/T before debiasing:", round(deb["correlations_before"]["CN/T"], 3))
    print("Correlation with CN/T after debiasing :", round(deb["correlations_after"]["CN/T"], 6))


if __name__ == "__main__":
    main()
