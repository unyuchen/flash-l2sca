"""Structured dictionary adapter for pre-segmented and raw evaluation pipelines."""

from __future__ import annotations

from typing import Any, Sequence

from .engine import FlashL2SCA
from .schema import AnalysisResult, DENOMINATORS, INDICES, SYNTAX_GROUPS

SCORER_ADAPTER_VERSION = "flash-l2sca-0.2.0"


class StructuredSyntaxScorer:
    """High-throughput batch scorer accepting structured `{"status", "text", "sentences"}` items.

    Supports both:
      - `score(processed)`       : single-document dictionary interface
      - `score_batch(processed)` : GPU/MPS-batched scoring across candidate pools
    """

    def __init__(
        self,
        engine: FlashL2SCA | None = None,
        *,
        device: str | None = None,
        batch_size: int | None = None,
        model_dir: str | None = None,
        use_presegmented_sentences: bool = False,
        sentence_ct_floor: bool = False,
    ) -> None:
        self.engine = engine or FlashL2SCA(device=device, batch_size=batch_size, model_dir=model_dir)
        self.use_presegmented_sentences = use_presegmented_sentences
        self.sentence_ct_floor = sentence_ct_floor
        self.provenance: dict[str, Any] = {
            "implementation": "flash-l2sca",
            "version": SCORER_ADAPTER_VERSION,
            "reference_definition": "Lu (2010) Penn Treebank Tregex specification",
            "parser_backend": f"stanza-{self._stanza_version()}",
            "device": self.engine.device,
            "use_presegmented_sentences": self.use_presegmented_sentences,
            "sentence_ct_floor": self.sentence_ct_floor,
        }

    @staticmethod
    def _stanza_version() -> str:
        import stanza

        return getattr(stanza, "__version__", "unknown")

    def _format_payload(self, res: AnalysisResult) -> dict[str, Any]:
        if res.status != "ok" or res.counts is None or res.indices is None:
            return {
                "status": "missing",
                "reason": res.reason or "empty_or_failed_parse",
                "indices": None,
            }
        counts = dict(res.counts)
        indices = dict(res.indices)
        # Original L2SCA CSV emits 0.0 when denominator is 0; preserve `indices_raw` parity
        indices_raw = {k: (float(indices[k]) if indices[k] is not None else 0.0) for k in INDICES}
        missing_reasons = {
            k: f"zero_denominator_{d}" for k, d in DENOMINATORS.items() if not counts[d]
        }
        return {
            "status": "ok",
            "version": SCORER_ADAPTER_VERSION,
            "provenance": self.provenance,
            "counts": counts,
            "indices_raw": indices_raw,
            "indices": indices,
            "missing_reasons": missing_reasons,
            "groups": SYNTAX_GROUPS,
        }

    def score_batch(self, processed_items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Batch-score a sequence of preprocessed document dictionaries in one GPU/MPS pass."""
        valid_indices: list[int] = []
        raw_texts: list[str] = []
        preseg_sents: list[list[str]] = []

        outputs: list[dict[str, Any] | None] = [None] * len(processed_items)

        for idx, item in enumerate(processed_items):
            status = item.get("status", "ok")
            if status != "ok":
                outputs[idx] = {"status": "missing", "reason": status, "indices": None}
                continue
            valid_indices.append(idx)
            if self.use_presegmented_sentences and "sentences" in item:
                preseg_sents.append([s["text"] if isinstance(s, dict) else str(s) for s in item["sentences"]])
            else:
                raw_texts.append(item.get("text", ""))

        if valid_indices:
            if self.use_presegmented_sentences and preseg_sents:
                batch_res = self.engine.analyze_sentences_batch(
                    preseg_sents,
                    sentence_ct_floor=self.sentence_ct_floor,
                )
            else:
                batch_res = self.engine.analyze_batch(
                    raw_texts,
                    sentence_ct_floor=self.sentence_ct_floor,
                )
            for orig_idx, res in zip(valid_indices, batch_res):
                outputs[orig_idx] = self._format_payload(res)

        return [out for out in outputs if out is not None]

    def score(self, processed: dict[str, Any]) -> dict[str, Any]:
        """Single-document structured scoring interface."""
        return self.score_batch([processed])[0]
