"""Runnable Example 01: Batched scoring, sub-rule breakdown, span extraction, and sentence rhythm."""

from __future__ import annotations

from flash_l2sca import FlashL2SCA, describe_measure


def main() -> None:
    sca = FlashL2SCA(auto_download=True)

    passages = [
        "Honestly, inflation hits groceries first. When fuel prices jump, supermarkets pass higher costs to families. Wages lag.",
        "Macroeconomic pressures predominantly manifest within retail sectors through complex supply-chain transmission mechanisms.",
    ]

    results = sca.analyze_batch(
        passages,
        include_subcounts=True,
        include_spans=True,
        include_sentences=True,
    )

    for idx, res in enumerate(results):
        print(f"=== Passage {idx + 1} (status={res.status}) ===")
        print("Counts (W, S, T, C, DC, CN):", {k: res.counts[k] for k in ("W", "S", "T", "C", "DC", "CN")})
        print("Key Indices (MLT, C/T, DC/C, CN/T):", {k: round(res.indices[k], 3) for k in ("MLT", "C/T", "DC/C", "CN/T")})
        print("Sentence rhythm dispersion (W_cv):", round(res.sentence_dispersion["W_cv"], 3))
        print("Extracted DC spans:", res.spans["DC"])
        print("Extracted CN1 spans:", res.subspans["CN1"])
        print()

    print(describe_measure("CN1"))


if __name__ == "__main__":
    main()
