"""Syntactic profile alignment, Best-of-N reranking, RLHF/GRPO verifiable rewards,
and judge complexity-bias debiasing built on Lu (2010) L2SCA.

All computations in this module are deterministic, offline, and dependency-free.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

from .engine import FlashL2SCA
from .schema import DISPERSION_KEYS, INDICES, AnalysisResult

MIN_PROFILE_STD = 1e-3


def _as_dict_result(item: AnalysisResult | dict[str, Any]) -> dict[str, Any]:
    if isinstance(item, AnalysisResult):
        return item.to_dict()
    return item


def _extract_feature_value(res_dict: dict[str, Any], key: str) -> float | None:
    """Extract a numeric feature from `indices`, `counts`, or `sentence_dispersion`."""
    if key.startswith("md_"):
        diag = res_dict.get("diagnostics") or {}
        features = diag.get("features", {})
        coverage = diag.get("coverage", {})
        name = key[3:]
        if name == "list_density" and diag:
            return 100.0 * features["list_items"] / max(1, coverage["total_content_words"])
        if name in features:
            return float(features[name])
        if name in coverage:
            return float(coverage[name])
        if name.startswith("frag_rate_") and name in diag:
            return float(diag[name])
        return None
    if res_dict.get("status") != "ok":
        return None
    indices = res_dict.get("indices")
    if indices and key in indices and indices[key] is not None:
        return float(indices[key])
    counts = res_dict.get("counts")
    if counts and key in counts and counts[key] is not None:
        return float(counts[key])
    disp = res_dict.get("sentence_dispersion")
    if disp and key in disp and disp[key] is not None:
        return float(disp[key])
    return None


def _mean_and_std(vals: list[float], fallback_std: float = 0.25) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, fallback_std
    mean = sum(vals) / n
    if n < 2:
        # Pragmatic scale floor (~20% of magnitude or fallback_std) when fitted on a single doc
        return mean, max(abs(mean) * 0.20, fallback_std, MIN_PROFILE_STD)
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    return mean, max(math.sqrt(var), MIN_PROFILE_STD)


@dataclass(slots=True)
class SyntacticProfile:
    """Target syntactic complexity distribution for stylistic/pedagogical alignment and RL rewards.

    Notice that rhythm (`W_cv`) is matched *bidirectionally* against the profile's own target
    mean and SD (`(x - mean) / std`), rather than assuming higher variance is universally better.
    Consequently:
      - Conversational/essay profiles (`W_cv ~ 0.45`) reward varied sentence rhythm;
      - Parallelism/verse profiles (`W_cv ~ 0.08`) reward tight rhythmic symmetry;
      - Leaving `include_rhythm=False` (the default) evaluates only Lu (2010) syntactic indices.
    """

    name: str
    means: dict[str, float]
    stds: dict[str, float]
    weights: dict[str, float] = field(default_factory=dict)
    citation: str | None = None
    n_docs: int | None = None

    def active_features(self, *, include_rhythm: bool = False) -> list[str]:
        """Return ordered feature keys with positive weight available in this profile."""
        ordered: list[str] = [k for k in INDICES if k in self.means and self.weights.get(k, 1.0) > 0.0]
        if include_rhythm:
            for rk in DISPERSION_KEYS:
                if rk in self.means and self.weights.get(rk, 1.0) > 0.0:
                    ordered.append(rk)
        for extra in self.means:
            if extra not in ordered and extra not in DISPERSION_KEYS and self.weights.get(extra, 1.0) > 0.0:
                ordered.append(extra)
        return ordered

    def z_scores(
        self,
        result: AnalysisResult | dict[str, Any],
        *,
        include_rhythm: bool = False,
    ) -> dict[str, float]:
        """Signed standardized deviations `(value - target_mean) / target_std`."""
        res_dict = _as_dict_result(result)
        if res_dict.get("status") != "ok":
            return {}
        out: dict[str, float] = {}
        for feat in self.active_features(include_rhythm=include_rhythm):
            val = _extract_feature_value(res_dict, feat)
            if val is None:
                continue
            sd = max(float(self.stds.get(feat, 1.0)), MIN_PROFILE_STD)
            out[feat] = (val - float(self.means[feat])) / sd
        return out

    def rms_distance(
        self,
        result: AnalysisResult | dict[str, Any],
        *,
        include_rhythm: bool = False,
    ) -> float | None:
        """Weighted root-mean-square z-distance from the target profile (`1.0` = 1 SD away on average)."""
        zs = self.z_scores(result, include_rhythm=include_rhythm)
        if not zs:
            return None
        num = 0.0
        den = 0.0
        for feat, z in zs.items():
            w = float(self.weights.get(feat, 1.0))
            if w > 0.0:
                num += w * (z * z)
                den += w
        if den <= 0.0:
            return None
        return math.sqrt(num / den)

    def reward(
        self,
        result: AnalysisResult | dict[str, Any],
        *,
        include_rhythm: bool = False,
        temperature: float = 1.0,
    ) -> float:
        """Smooth bounded alignment reward `exp(-0.5 * (rms_z / temperature)^2)` in `[0.0, 1.0]`."""
        if temperature <= 0.0:
            raise ValueError("temperature must be strictly positive")
        dist = self.rms_distance(result, include_rhythm=include_rhythm)
        if dist is None:
            return 0.0
        return math.exp(-0.5 * ((dist / temperature) ** 2))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "means": dict(self.means),
            "stds": dict(self.stds),
            "weights": dict(self.weights),
            "citation": self.citation,
            "n_docs": self.n_docs,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SyntacticProfile":
        return cls(
            name=str(payload["name"]),
            means={k: float(v) for k, v in payload["means"].items()},
            stds={k: float(v) for k, v in payload["stds"].items()},
            weights={k: float(v) for k, v in payload.get("weights", {}).items()},
            citation=payload.get("citation"),
            n_docs=payload.get("n_docs"),
        )

    @classmethod
    def from_results(
        cls,
        results: Sequence[AnalysisResult | dict[str, Any]],
        *,
        name: str = "empirical_profile",
        features: Sequence[str] = INDICES,
        include_rhythm: bool = False,
        weights: dict[str, float] | None = None,
        citation: str | None = None,
    ) -> "SyntacticProfile":
        """Fit target means and sample SDs directly from analyzed reference documents."""
        dicts = [_as_dict_result(r) for r in results]
        valid = [d for d in dicts if d.get("status") == "ok"]
        if not valid:
            raise ValueError("Cannot fit SyntacticProfile from zero valid AnalysisResult items.")

        target_keys = list(features)
        if include_rhythm and "W_cv" not in target_keys:
            target_keys.append("W_cv")

        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        for k in target_keys:
            vals = [v for d in valid if (v := _extract_feature_value(d, k)) is not None]
            if vals:
                m, s = _mean_and_std(vals)
                means[k] = m
                stds[k] = s

        return cls(
            name=name,
            means=means,
            stds=stds,
            weights=dict(weights or {}),
            citation=citation,
            n_docs=len(valid),
        )

    @classmethod
    def from_texts(
        cls,
        texts: Sequence[str],
        *,
        engine: FlashL2SCA | None = None,
        name: str = "empirical_profile",
        features: Sequence[str] = INDICES,
        include_rhythm: bool = False,
        weights: dict[str, float] | None = None,
        citation: str | None = None,
    ) -> "SyntacticProfile":
        """Analyze reference texts in one GPU/MPS batch and fit a `SyntacticProfile`."""
        analyzer = engine or FlashL2SCA(auto_download=True)
        results = analyzer.analyze_batch(texts, include_sentences=include_rhythm)
        return cls.from_results(
            results,
            name=name,
            features=features,
            include_rhythm=include_rhythm,
            weights=weights,
            citation=citation,
        )


# Published literature benchmarks from Lu (2011, TESOL Quarterly, 45(1), 36-62, WECCL timed argumentative essays).
# Only exact published digits are included (no extrapolated values).
# Methodological Note on Parser Provenance:
#   - `lu2011_weccl_level1..3` report historical means/SDs published by Lu (2011) using the 2003
#     Stanford Java PCFG parser; treat them as approximate pedagogical reference anchors when
#     comparing against Stanza-parsed texts.
#   - `hc3_human_qa` is calibrated natively with `flash-l2sca` (Stanza neural constituency parser).
#     For controlled downstream experiments, prefer Stanza-native presets or fit a domain-matched
#     profile directly via `SyntacticProfile.from_results(...)`.
PRESET_PROFILES: dict[str, SyntacticProfile] = {
    "lu2011_weccl_level1": SyntacticProfile(
        name="lu2011_weccl_level1",
        means={
            "MLS": 14.675,
            "MLT": 13.178,
            "MLC": 8.796,
            "C/S": 1.689,
            "C/T": 1.513,
            "DC/C": 0.334,
            "DC/T": 0.524,
            "T/S": 1.112,
            "CT/T": 0.397,
            "CP/T": 0.326,
            "CP/C": 0.221,
            "CN/C": 0.943,
        },
        stds={
            "MLS": 3.674,
            "MLT": 2.559,
            "MLC": 1.439,
            "C/S": 0.426,
            "C/T": 0.267,
            "DC/C": 0.090,
            "DC/T": 0.220,
            "T/S": 0.151,
            "CT/T": 0.138,
            "CP/T": 0.181,
            "CP/C": 0.127,
            "CN/C": 0.283,
        },
        citation="Lu, X. (2011). TESOL Quarterly, 45(1), 36-62 (WECCL Level 1 timed argumentative essays, N=695).",
        n_docs=695,
    ),
    "lu2011_weccl_level2": SyntacticProfile(
        name="lu2011_weccl_level2",
        means={
            "MLS": 14.665,
            "MLT": 13.320,
            "MLC": 9.098,
            "C/S": 1.627,
            "C/T": 1.475,
            "DC/C": 0.320,
            "DC/T": 0.489,
            "T/S": 1.102,
            "CT/T": 0.378,
            "CP/T": 0.338,
            "CP/C": 0.233,
            "CN/C": 0.987,
        },
        stds={
            "MLS": 3.341,
            "MLT": 2.632,
            "MLC": 1.504,
            "C/S": 0.340,
            "C/T": 0.242,
            "DC/C": 0.099,
            "DC/T": 0.216,
            "T/S": 0.136,
            "CT/T": 0.142,
            "CP/T": 0.184,
            "CP/C": 0.128,
            "CN/C": 0.283,
        },
        citation="Lu, X. (2011). TESOL Quarterly, 45(1), 36-62 (WECCL Level 2 timed argumentative essays, N=441).",
        n_docs=441,
    ),
    "lu2011_weccl_level3": SyntacticProfile(
        name="lu2011_weccl_level3",
        means={
            "MLS": 15.748,
            "MLT": 14.431,
            "MLC": 9.627,
            "C/S": 1.656,
            "C/T": 1.514,
            "DC/C": 0.327,
            "DC/T": 0.514,
            "T/S": 1.092,
            "CT/T": 0.386,
            "CP/T": 0.418,
            "CP/C": 0.283,
            "CN/C": 1.101,
        },
        stds={
            "MLS": 3.510,
            "MLT": 2.953,
            "MLC": 1.736,
            "C/S": 0.354,
            "C/T": 0.268,
            "DC/C": 0.089,
            "DC/T": 0.220,
            "T/S": 0.104,
            "CT/T": 0.134,
            "CP/T": 0.203,
            "CP/C": 0.144,
            "CN/C": 0.331,
        },
        citation="Lu, X. (2011). TESOL Quarterly, 45(1), 36-62 (WECCL Level 3 timed argumentative essays, N=504).",
        n_docs=504,
    ),
    "hc3_human_qa": SyntacticProfile(
        name="hc3_human_qa",
        means={
            "MLS": 20.624,
            "MLT": 18.498,
            "MLC": 9.893,
            "C/S": 2.135,
            "VP/T": 2.566,
            "C/T": 1.901,
            "DC/C": 0.407,
            "DC/T": 0.824,
            "T/S": 1.138,
            "CT/T": 0.526,
            "CP/T": 0.437,
            "CP/C": 0.233,
            "CN/T": 1.886,
            "CN/C": 1.006,
            "W_cv": 0.525,
        },
        stds={
            "MLS": 6.626,
            "MLT": 5.830,
            "MLC": 2.175,
            "C/S": 0.674,
            "VP/T": 0.873,
            "C/T": 0.549,
            "DC/C": 0.136,
            "DC/T": 0.466,
            "T/S": 0.260,
            "CT/T": 0.221,
            "CP/T": 0.336,
            "CP/C": 0.170,
            "CN/T": 0.814,
            "CN/C": 0.361,
            "W_cv": 0.184,
        },
        citation="Stanza-calibrated via flash-l2sca on 300 English human Q&A answers from HC3 (Guo et al., 2023, CC-BY-SA 4.0).",
        n_docs=300,
    ),
}


def list_preset_profiles() -> list[str]:
    """Return available built-in reference profile names."""
    return sorted(PRESET_PROFILES.keys())


def get_preset_profile(name: str) -> SyntacticProfile:
    """Retrieve a built-in `SyntacticProfile` by name.

    Note: `hc3_human_qa` is natively calibrated on Stanza constituency parses via `flash-l2sca`,
    whereas `lu2011_weccl_level1..3` reproduce historical Lu (2011) statistics computed with the
    legacy 2003 PCFG parser. For strict controlled comparisons, keep a single parser fixed by
    using `hc3_human_qa` or fitting custom profiles via `SyntacticProfile.from_results()`.
    """
    if name not in PRESET_PROFILES:
        raise KeyError(f"Unknown preset profile '{name}'. Available presets: {list_preset_profiles()}")
    return PRESET_PROFILES[name]


def _resolve_profile(profile: SyntacticProfile | str) -> SyntacticProfile:
    return get_preset_profile(profile) if isinstance(profile, str) else profile


def compare_corpora(
    reference_results: Sequence[AnalysisResult | dict[str, Any]],
    candidate_results: Sequence[AnalysisResult | dict[str, Any]],
    *,
    features: Sequence[str] = ("W", *INDICES, "W_cv"),
    reference_label: str = "reference",
    candidate_label: str = "candidate",
) -> dict[str, Any]:
    """Quantify syntactic alignment divergence (Cohen's d & mean shift) between two corpora."""
    ref_valid = [d for r in reference_results if (d := _as_dict_result(r)).get("status") == "ok"]
    cand_valid = [d for r in candidate_results if (d := _as_dict_result(r)).get("status") == "ok"]
    if not ref_valid or not cand_valid:
        raise ValueError("Both reference_results and candidate_results must contain >= 1 valid document.")

    metrics: dict[str, dict[str, float]] = {}
    for feat in features:
        r_vals = [v for d in ref_valid if (v := _extract_feature_value(d, feat)) is not None]
        c_vals = [v for d in cand_valid if (v := _extract_feature_value(d, feat)) is not None]
        if not r_vals or not c_vals:
            continue
        r_mean, r_std = _mean_and_std(r_vals, fallback_std=1e-6)
        c_mean, c_std = _mean_and_std(c_vals, fallback_std=1e-6)
        n1, n2 = len(r_vals), len(c_vals)
        if n1 + n2 > 2:
            v1 = r_std * r_std if n1 > 1 else 0.0
            v2 = c_std * c_std if n2 > 1 else 0.0
            pooled_var = (((n1 - 1) * v1) + ((n2 - 1) * v2)) / max(n1 + n2 - 2, 1)
            pooled_sd = math.sqrt(max(pooled_var, 1e-12))
        else:
            pooled_sd = max((r_std + c_std) * 0.5, 1e-6)
        cohens_d = (c_mean - r_mean) / pooled_sd if pooled_sd > 1e-9 else 0.0
        metrics[feat] = {
            f"{reference_label}_mean": r_mean,
            f"{reference_label}_std": r_std,
            f"{candidate_label}_mean": c_mean,
            f"{candidate_label}_std": c_std,
            "diff": c_mean - r_mean,
            "cohens_d": cohens_d,
        }

    ranked = sorted(
        (k for k in metrics if k != "W"),
        key=lambda k: abs(metrics[k]["cohens_d"]),
        reverse=True,
    )
    return {
        "n_reference": len(ref_valid),
        "n_candidate": len(cand_valid),
        "metrics": metrics,
        "top_divergences": [
            {"feature": k, "cohens_d": metrics[k]["cohens_d"], "diff": metrics[k]["diff"]}
            for k in ranked[:5]
        ],
    }


def _extract_completion_text(item: Any) -> str:
    """Normalize plain strings or HuggingFace TRL chat message lists into plain text."""
    if isinstance(item, str):
        return item
    if isinstance(item, Sequence) and item and isinstance(item[-1], dict):
        return str(item[-1].get("content", ""))
    if isinstance(item, dict):
        return str(item.get("content", item.get("text", "")))
    return str(item)


class SyntacticAlignmentScorer:
    """GPU/MPS-batched alignment reward scorer and Best-of-N reranker for LLM pipelines."""

    def __init__(
        self,
        profile: SyntacticProfile | str,
        *,
        engine: FlashL2SCA | None = None,
        device: str | None = None,
        include_rhythm: bool = False,
        temperature: float = 1.0,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be strictly positive")
        self.profile = _resolve_profile(profile)
        self.engine = engine or FlashL2SCA(device=device, auto_download=True)
        self.include_rhythm = include_rhythm
        self.temperature = temperature

    def score_results(self, results: Sequence[AnalysisResult | dict[str, Any]]) -> list[float]:
        """Compute bounded `[0.0, 1.0]` alignment rewards from pre-computed `AnalysisResult`s."""
        return [
            self.profile.reward(
                r,
                include_rhythm=self.include_rhythm,
                temperature=self.temperature,
            )
            for r in results
        ]

    def score_rewards(self, texts: Sequence[str]) -> list[float]:
        """Batch-parse `texts` on GPU/MPS and return `[0.0, 1.0]` alignment rewards."""
        results = self.engine.analyze_batch(texts, include_sentences=self.include_rhythm)
        return self.score_results(results)

    def trl_reward_func(self, completions: Sequence[Any], **kwargs: Any) -> list[float]:
        """Drop-in `reward_funcs` callable for HuggingFace `trl.GRPOTrainer`."""
        del kwargs
        texts = [_extract_completion_text(c) for c in completions]
        return self.score_rewards(texts)

    def rank_candidates(self, candidates: Sequence[str]) -> list[dict[str, Any]]:
        """Best-of-N reranker: score all candidate generations in one batch and sort best-first."""
        results = self.engine.analyze_batch(candidates, include_sentences=self.include_rhythm)
        scored: list[dict[str, Any]] = []
        for idx, (txt, res) in enumerate(zip(candidates, results)):
            zs = self.profile.z_scores(res, include_rhythm=self.include_rhythm)
            dist = self.profile.rms_distance(res, include_rhythm=self.include_rhythm)
            rew = self.profile.reward(
                res,
                include_rhythm=self.include_rhythm,
                temperature=self.temperature,
            )
            worst_feat = max(zs.items(), key=lambda kv: abs(kv[1])) if zs else None
            scored.append(
                {
                    "candidate_index": idx,
                    "text": txt,
                    "reward": rew,
                    "rms_distance": dist,
                    "most_deviant_feature": (
                        {"feature": worst_feat[0], "z_score": worst_feat[1]} if worst_feat else None
                    ),
                    "z_scores": zs,
                    "indices": dict(res.indices) if res.indices else None,
                }
            )
        scored.sort(key=lambda item: item["reward"], reverse=True)
        for rank_idx, item in enumerate(scored, start=1):
            item["rank"] = rank_idx
        return scored


def rank_candidates(
    candidates: Sequence[str],
    target_profile: SyntacticProfile | str,
    *,
    engine: FlashL2SCA | None = None,
    include_rhythm: bool = False,
    temperature: float = 1.0,
) -> list[dict[str, Any]]:
    """Convenience Best-of-N candidate reranker."""
    scorer = SyntacticAlignmentScorer(
        target_profile,
        engine=engine,
        include_rhythm=include_rhythm,
        temperature=temperature,
    )
    return scorer.rank_candidates(candidates)


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve `A x = b` via Gaussian elimination with partial pivoting (pure Python)."""
    p = len(b)
    aug = [ [*a[i], b[i]] for i in range(p) ]
    for col in range(p):
        pivot = max(range(col, p), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-15:
            continue
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        for j in range(col, p + 1):
            aug[col][j] /= div
        for r in range(p):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                for j in range(col, p + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][p] for i in range(p)]


def _pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0
    return num / (dx * dy)


def debias_scores(
    raw_scores: Sequence[float],
    results: Sequence[AnalysisResult | dict[str, Any]],
    *,
    baseline_results: Sequence[AnalysisResult | dict[str, Any]] | None = None,
    confounders: Sequence[str] = ("W", "CN/T", "MLC", "DC/C"),
    stratum: Literal["primary", "body", "list", "combined"] = "primary",
    ridge: float = 1e-6,
) -> dict[str, Any]:
    """Strip linear length & syntactic-complexity bluffing bias from judge or reward scores.

    Supports both pointwise scores (`baseline_results=None`, regressing on `results` features)
    and pairwise preference/win-probability scores (`baseline_results` provided, regressing on
    paired deltas `feature(results[i]) - feature(baseline_results[i])`, as in AlpacaEval 2.0
    or Chatbot Arena).

    Fits in-sample standardized ridge/OLS regression `y = b0 + sum_j b_j * z_j + e` across valid
    items and returns mean-preserving residualized scores `mean(y) + e`, standardized regression
    weights `standardized_betas`, explained bias variance `r_squared`, and before/after in-sample
    Pearson correlations with each confounder. Note that unconstrained linear residualization on
    bounded `[0, 1]` probabilities may occasionally place extreme outliers slightly outside `[0, 1]`.
    """
    if len(raw_scores) != len(results):
        raise ValueError("raw_scores and results must have identical length.")
    if baseline_results is not None and len(baseline_results) != len(results):
        raise ValueError("baseline_results and results must have identical length.")
    n_total = len(raw_scores)
    if n_total == 0:
        return {
            "debiased_scores": [],
            "r_squared": 0.0,
            "standardized_betas": {},
            "correlations_before": {},
            "correlations_after": {},
        }

    if stratum not in ("primary", "body", "list", "combined"):
        raise ValueError(f"Invalid stratum: {stratum!r}")

    def select(item):
        d = _as_dict_result(item)
        if stratum != "primary" and "strata" in d:
            return {**d["strata"][stratum], "diagnostics": d.get("diagnostics")}
        return d

    md_only = all(k.startswith("md_") for k in confounders)

    def valid(d):
        return d.get("diagnostics") is not None if md_only else d.get("status") == "ok"

    dicts = [select(r) for r in results]
    base_dicts = [select(r) for r in baseline_results] if baseline_results is not None else None
    valid_rows = [i for i, d in enumerate(dicts)
                  if valid(d) and (base_dicts is None or valid(base_dicts[i]))]
    if len(valid_rows) < 3 or not confounders:
        return {
            "debiased_scores": [float(s) for s in raw_scores],
            "r_squared": 0.0,
            "standardized_betas": {c: 0.0 for c in confounders},
            "correlations_before": {c: 0.0 for c in confounders},
            "correlations_after": {c: 0.0 for c in confounders},
        }

    y_valid = [float(raw_scores[i]) for i in valid_rows]
    y_mean = sum(y_valid) / len(y_valid)
    y_std = _mean_and_std(y_valid, fallback_std=1.0)[1]

    # Build standardized confounder columns (imputing rare None values with column mean = 0 in z-space)
    active_confounders: list[str] = []
    z_cols: list[list[float]] = []
    raw_cols: dict[str, list[float]] = {}

    for c_key in confounders:
        if base_dicts is None:
            col_raw: list[float | None] = [_extract_feature_value(dicts[i], c_key) for i in valid_rows]
        else:
            col_raw = []
            for i in valid_rows:
                v_cand = _extract_feature_value(dicts[i], c_key)
                v_base = _extract_feature_value(base_dicts[i], c_key)
                col_raw.append((v_cand - v_base) if (v_cand is not None and v_base is not None) else None)
        present = [v for v in col_raw if v is not None]
        if len(present) < 2:
            continue
        c_mean = sum(present) / len(present)
        filled = [c_mean if v is None else v for v in col_raw]
        _, c_sd = _mean_and_std(filled, fallback_std=0.0)
        if c_sd < 1e-12:
            continue
        active_confounders.append(c_key)
        raw_cols[c_key] = filled
        z_cols.append([(v - c_mean) / c_sd for v in filled])

    if not active_confounders:
        return {
            "debiased_scores": [float(s) for s in raw_scores],
            "r_squared": 0.0,
            "standardized_betas": {c: 0.0 for c in confounders},
            "correlations_before": {c: 0.0 for c in confounders},
            "correlations_after": {c: 0.0 for c in confounders},
        }

    p = len(active_confounders)
    m = len(valid_rows)
    y_centered = [yv - y_mean for yv in y_valid]

    # Solve (Z^T Z + m * ridge * I) w = Z^T y_centered
    ztz = [[0.0] * p for _ in range(p)]
    zty = [0.0] * p
    for row_idx in range(m):
        yc = y_centered[row_idx]
        for j in range(p):
            zj = z_cols[j][row_idx]
            zty[j] += zj * yc
            for k in range(j, p):
                ztz[j][k] += zj * z_cols[k][row_idx]
    for j in range(p):
        for k in range(j):
            ztz[j][k] = ztz[k][j]
        ztz[j][j] += m * ridge

    weights = _solve_linear_system(ztz, zty)

    debiased = [float(s) for s in raw_scores]
    clean_valid: list[float] = []
    ss_res = 0.0
    ss_tot = sum(yc * yc for yc in y_centered)

    for row_idx, orig_i in enumerate(valid_rows):
        pred = sum(weights[j] * z_cols[j][row_idx] for j in range(p))
        resid = y_centered[row_idx] - pred
        ss_res += resid * resid
        clean_val = y_mean + resid
        debiased[orig_i] = clean_val
        clean_valid.append(clean_val)

    r_sq = max(0.0, min(1.0, 1.0 - (ss_res / ss_tot))) if ss_tot > 1e-12 else 0.0
    std_betas = {
        c_key: (weights[j] / y_std if y_std > 1e-12 else 0.0)
        for j, c_key in enumerate(active_confounders)
    }
    for c_key in confounders:
        std_betas.setdefault(c_key, 0.0)

    corr_before = {
        c_key: (_pearson_r(raw_cols[c_key], y_valid) if c_key in raw_cols else 0.0)
        for c_key in confounders
    }
    corr_after = {
        c_key: (_pearson_r(raw_cols[c_key], clean_valid) if c_key in raw_cols else 0.0)
        for c_key in confounders
    }

    return {
        "debiased_scores": debiased,
        "r_squared": r_sq,
        "standardized_betas": std_betas,
        "correlations_before": corr_before,
        "correlations_after": corr_after,
    }
