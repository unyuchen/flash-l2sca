"""Canonical constants, index definitions, and result schemas for Lu (2010) L2SCA."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

from .markdown import MarkdownConfig, MarkdownDiagnostics

# 9 foundational syntactic structure counts defined in Lu (2010, Table 1)
COUNTS: tuple[str, ...] = ("W", "S", "VP", "C", "T", "DC", "CT", "CP", "CN")
"""Intuitive guide to the 9 foundational syntactic units (`COUNTS`):

- W  (Words): Non-punctuation lexical tokens.
     Example: "I went home, and I slept." -> W = 6 (comma & period excluded).
- S  (Sentences): Orthographic sentences segmented by terminal punctuation (`.`, `?`, `!`).
     Example: "I went home, and I slept." -> S = 1.
- VP (Verb Phrases): Clause-level finite or non-finite verb phrases (plus inverted copula/modal questions).
     Example: "She wanted to leave." -> VP = 2 ("wanted to leave" + infinitival "to leave").
- C  (Clauses): Finite clauses only (subject + tensed verb or modal; excludes `to`-infinitives & participles).
     Example: "She wanted to leave." -> C = 1 ("to leave" is non-finite);
              "I went home, and I slept." -> C = 2 (two finite clauses).
- T  (T-units): Minimal terminable units (Hunt, 1965) = 1 independent main clause + all its attached dependent clauses.
     Scissors rule: cut `and/but/so` between independent clauses; never cut `because/although` clauses.
     Example: "I went home, and I slept." -> T = 2; "I went home because I was tired." -> T = 1.
- DC (Dependent Clauses): Finite subordinate clauses wrapped in `SBAR` (adverbial, complement, or relative clauses).
     Example: "I went home because I was tired." -> DC = 1 ("because I was tired").
- CT (Complex T-units): Any T-unit that dominates at least one dependent clause (`DC`).
     Example: "I left. She stayed because it rained." -> T = 2, CT = 1 (only the 2nd T-unit has a `DC`).
- CP (Coordinate Phrases): Coordinated adjective, adverb, noun, or verb phrases (`ADJP|ADVP|NP|VP < CC`),
     excluding clause-level sentence coordination.
     Example: "She bought apples and pears, and she sang and danced." -> CP = 2.
- CN (Complex Nominals): Information-dense nominal structures = (1) NPs with pre/post-modifiers (`JJ, PP, POS, S, VBG`,
     or appositives), (2) nominal `SBAR` clauses (`that/wh-` subject or object clauses), and (3) gerund/infinitive subjects.
     Example: "The tall student in the lab knows that data matters." -> CN = 2.
"""

COUNT_DESCRIPTIONS: dict[str, str] = {
    "W": "Words",
    "S": "Sentences",
    "VP": "Verb Phrases",
    "C": "Clauses",
    "T": "T-units",
    "DC": "Dependent Clauses",
    "CT": "Complex T-units",
    "CP": "Coordinate Phrases",
    "CN": "Complex Nominals",
}

COUNT_GLOSSARY: dict[str, dict[str, str]] = {
    "W": {
        "name": "Words",
        "intuition_en": "Total lexical words excluding punctuation and hyphens.",
        "intuition_zh": "总词数（排除标点符号与独立连字符）。",
        "example": '"I went home, and I slept." -> W = 6',
    },
    "S": {
        "name": "Sentences",
        "intuition_en": "Physical sentences delimited by end punctuation (. ? !); easily inflated by run-on 'and' chains.",
        "intuition_zh": "物理句子数（按句末句号/问号/感叹号切分；容易被 and 流水账长句虚高）。",
        "example": '"I went home, and I slept." -> S = 1',
    },
    "VP": {
        "name": "Verb Phrases",
        "intuition_en": "Clause-attached verb phrases (both finite predicates and non-finite infinitives/participles), without double-counting auxiliary stacks.",
        "intuition_zh": "动词短语数（含限定谓语与 to do / doing 非限定短语；但 has been studying 助动词叠套只算 1 个）。",
        "example": '"She wanted to leave." -> VP = 2 ("wanted..." + "to leave")',
    },
    "C": {
        "name": "Clauses",
        "intuition_en": "Finite clauses containing a subject + tensed/modal verb (plus imperatives/fragments); non-finite 'to do' does NOT count.",
        "intuition_zh": "限定子句数（有主语+时态动词/情态动词才算；to do 不定式没时态不算 C！）。",
        "example": '"She wanted to leave." -> C = 1; "I went home, and I slept." -> C = 2',
    },
    "T": {
        "name": "T-units",
        "intuition_en": "Minimal Terminable Unit: 1 independent main clause + all subordinate clauses hanging on it. Independent 'and/but/so' clauses split into separate T-units.",
        "intuition_zh": "最小可终结单位：1 个独立主句 + 挂在它身上的所有从句；用 and/but/so 并列的独立分句要剪开各算 1 个 T。",
        "example": '"I went home, and I slept." -> T = 2; "I went home because I was tired." -> T = 1',
    },
    "DC": {
        "name": "Dependent Clauses",
        "intuition_en": "Subordinate finite clauses introduced by subordinating conjunctions or wh-words (because, although, that, which).",
        "intuition_zh": "从属子句/挂件从句数（被 because/although/that/which 包裹、不能独立成句的限定子句）。",
        "example": '"I went home because I was tired." -> DC = 1',
    },
    "CT": {
        "name": "Complex T-units",
        "intuition_en": "T-units that contain at least one dependent clause (DC).",
        "intuition_zh": "复杂 T-unit 数（身上至少挂了 1 个从属子句 DC 的主干单位）。",
        "example": '"I left. She stayed because it rained." -> T = 2, CT = 1',
    },
    "CP": {
        "name": "Coordinate Phrases",
        "intuition_en": "Phrase-level coordination (A and B inside NP, VP, ADJP, or ADVP), excluding whole-clause coordination.",
        "intuition_zh": "并列短语数（名词/动词/形容词/副词词组内部的 and/or 并列，不含并列大句子）。",
        "example": '"She bought apples and pears, and she sang and danced." -> CP = 2',
    },
    "CN": {
        "name": "Complex Nominals",
        "intuition_en": "Information-packed noun structures: modified NPs (adjectives, PPs, relative clauses, appositives), nominal that/wh- clauses, and gerund subjects.",
        "intuition_zh": "复杂名词数（带修饰语的名词短语、同位语、主语/宾语从句、动名词主语——衡量学术凝练度的核心！）。",
        "example": '"The tall student in the lab knows that data matters." -> CN = 2',
    },
}

# 14 syntactic complexity indices defined in Lu (2010, Table 2)
NUMERATORS: dict[str, str] = {
    "MLS": "W",
    "MLT": "W",
    "MLC": "W",
    "C/S": "C",
    "VP/T": "VP",
    "C/T": "C",
    "DC/C": "DC",
    "DC/T": "DC",
    "T/S": "T",
    "CT/T": "CT",
    "CP/T": "CP",
    "CP/C": "CP",
    "CN/T": "CN",
    "CN/C": "CN",
}

DENOMINATORS: dict[str, str] = {
    "MLS": "S",
    "MLT": "T",
    "MLC": "C",
    "C/S": "S",
    "VP/T": "T",
    "C/T": "T",
    "DC/C": "C",
    "DC/T": "T",
    "T/S": "S",
    "CT/T": "T",
    "CP/T": "T",
    "CP/C": "C",
    "CN/T": "T",
    "CN/C": "C",
}

INDICES: tuple[str, ...] = (
    "MLS",
    "MLT",
    "MLC",
    "C/S",
    "VP/T",
    "C/T",
    "DC/C",
    "DC/T",
    "T/S",
    "CT/T",
    "CP/T",
    "CP/C",
    "CN/T",
    "CN/C",
)

INDEX_DESCRIPTIONS: dict[str, str] = {
    "MLS": "Mean Length of Sentence (W / S)",
    "MLT": "Mean Length of T-unit (W / T)",
    "MLC": "Mean Length of Clause (W / C)",
    "C/S": "Clauses per Sentence (C / S)",
    "VP/T": "Verb Phrases per T-unit (VP / T)",
    "C/T": "Clauses per T-unit (C / T)",
    "DC/C": "Dependent Clauses per Clause (DC / C)",
    "DC/T": "Dependent Clauses per T-unit (DC / T)",
    "T/S": "T-units per Sentence (T / S)",
    "CT/T": "Complex T-units per T-unit (CT / T)",
    "CP/T": "Coordinate Phrases per T-unit (CP / T)",
    "CP/C": "Coordinate Phrases per Clause (CP / C)",
    "CN/T": "Complex Nominals per T-unit (CN / T)",
    "CN/C": "Complex Nominals per Clause (CN / C)",
}

# Intuitive guide to all 14 syntactic complexity indices across Lu (2010)'s 5 dimensions
INDEX_GLOSSARY: dict[str, dict[str, str]] = {
    # 1. Length of production unit (`unit_length`)
    "MLS": {
        "name": "Mean Length of Sentence",
        "formula": "W / S",
        "group": "unit_length",
        "intuition_en": "Average words per punctuation-delimited sentence; vulnerable to 'and' run-on inflation.",
        "intuition_zh": "平均句长：每个句号之间平均多少词（最容易被 and 流水账长句骗高）。",
    },
    "MLT": {
        "name": "Mean Length of T-unit",
        "formula": "W / T",
        "group": "unit_length",
        "intuition_en": "Average words per independent T-unit after cutting run-on coordination; true structural span.",
        "intuition_zh": "平均 T-unit 长度：剪断 and 并列流水账后，每个独立主干单位的真实长度。",
    },
    "MLC": {
        "name": "Mean Length of Clause",
        "formula": "W / C",
        "group": "unit_length",
        "intuition_en": "Average words inside a single finite clause; rises sharply with dense prepositional/nominal packing.",
        "intuition_zh": "平均子句长度：单个小子句内部的平均词数（越高说明内部词组修饰越密集、越像学术论文）。",
    },
    # 2. Sentence complexity (`sentence_structure`)
    "C/S": {
        "name": "Clauses per Sentence",
        "formula": "C / S",
        "group": "sentence_structure",
        "intuition_en": "Total finite clauses packed into each orthographic sentence (combines coordination + subordination).",
        "intuition_zh": "每句平均子句数：一个物理句子里塞了几个主谓结构（混合了并列与主从嵌套）。",
    },
    "T/S": {
        "name": "T-units per Sentence",
        "formula": "T / S",
        "group": "sentence_structure",
        "intuition_en": "Clause-level coordination index: >1.0 reveals multi-clause 'and/but/so' compound sentences.",
        "intuition_zh": "每句独立分句数：专门抓“爱不爱用 and/but/so 把几句话连成一句写”（不连写时恒为 1.0）。",
    },
    "C/T": {
        "name": "Clauses per T-unit",
        "formula": "C / T",
        "group": "sentence_structure",
        "intuition_en": "Core clausal embedding density per independent T-unit; immune to 'and' run-on inflation.",
        "intuition_zh": "每 T-unit 子句密度：滤掉 and 流水账水分后，每个主干里真正嵌套了多少层子句（核心指标！）。",
    },
    "VP/T": {
        "name": "Verb Phrases per T-unit",
        "formula": "VP / T",
        "group": "sentence_structure",
        "intuition_en": "Total finite + non-finite verb structures (infinitives, gerunds, clauses) per T-unit.",
        "intuition_zh": "每 T-unit 动词短语数：把不定式（to do）和分词短语也算进来的广义谓语丰富度。",
    },
    # 3. Subordination (`subordination`)
    "DC/C": {
        "name": "Dependent Clauses per Clause",
        "formula": "DC / C",
        "group": "subordination",
        "intuition_en": "Proportion of all finite clauses that are subordinate (0.0 = all main clauses; 0.5 = 1 DC per main clause).",
        "intuition_zh": "从句占比：所有限定子句里，从属挂件子句占了多大比例（1 主 + 1 从时等于 0.5）。",
    },
    "DC/T": {
        "name": "Dependent Clauses per T-unit",
        "formula": "DC / T",
        "group": "subordination",
        "intuition_en": "Average number of subordinate clauses hanging off each independent T-unit.",
        "intuition_zh": "每主干挂载从句数：平均每个独立主干 T 身上挂了几个从属子句。",
    },
    "CT/T": {
        "name": "Complex T-units per T-unit",
        "formula": "CT / T",
        "group": "subordination",
        "intuition_en": "Share of T-units (0.0 to 1.0) that contain at least one subordinate clause.",
        "intuition_zh": "复杂主干比例：全文所有主干 T 里，带从句的复杂主干占百分之几（取值 0~1）。",
    },
    # 4. Coordination (`coordination`)
    "CP/T": {
        "name": "Coordinate Phrases per T-unit",
        "formula": "CP / T",
        "group": "coordination",
        "intuition_en": "Frequency of phrase-level 'A and/or B' coordination per T-unit.",
        "intuition_zh": "每 T-unit 并列短语数：每个主干里出现了多少次词组级并列（如 apples and pears）。",
    },
    "CP/C": {
        "name": "Coordinate Phrases per Clause",
        "formula": "CP / C",
        "group": "coordination",
        "intuition_en": "Frequency of phrase-level coordination normalized by finite clause count.",
        "intuition_zh": "每子句并列短语数：平均每个限定子句内部的并列词组密度。",
    },
    # 5. Phrasal sophistication (`complex_nominals`)
    "CN/T": {
        "name": "Complex Nominals per T-unit",
        "formula": "CN / T",
        "group": "complex_nominals",
        "intuition_en": "Complex noun structures per T-unit (combines clause nesting + phrasal noun elaboration).",
        "intuition_zh": "每 T-unit 复杂名词数：每个独立主干里塞进了多少个复杂名词短语/名词性从句。",
    },
    "CN/C": {
        "name": "Complex Nominals per Clause",
        "formula": "CN / C",
        "group": "complex_nominals",
        "intuition_en": "Pure phrasal nominalization density per clause — the strongest hallmark of compact academic prose.",
        "intuition_zh": "每子句复杂名词密度：剥离从句数量后，纯粹衡量单句内部的学术名词化凝练程度！",
    },
}


SUBCOUNT_GLOSSARY: dict[str, dict[str, str]] = {
    "VP1": {
        "name": "Clause-parented Verb Phrase",
        "tregex": "VP > S|SINV|SQ",
        "intuition_en": "Main or non-finite verb phrase directly attached to a clause node (excludes stacked auxiliaries).",
        "intuition_zh": "直接挂在子句节点下的限定或非限定动词短语（避免助动词叠套重复计数）。",
    },
    "VP2": {
        "name": "Inverted Auxiliary/Copula in SQ",
        "tregex": "MD|VBZ|VBP|VBD > (SQ !< VP)",
        "intuition_en": "Standalone finite modal or copula in inverted questions lacking an inner VP (e.g., 'Is she ready?').",
        "intuition_zh": "无内部 VP 的倒装疑问句中的独立情态动词或系动词（如 'Is she ready?'）。",
    },
    "C1": {
        "name": "Finite or Imperative Clause",
        "tregex": "S|SINV|SQ [> ROOT <, (VP <# VB) | <# MD|VBZ|VBP|VBD | < (VP ...)]",
        "intuition_en": "Standard finite clause with tensed verb/modal or root-level imperative clause.",
        "intuition_zh": "含时态动词/情态动词的标准限定子句，或句首祈使句。",
    },
    "C2": {
        "name": "Root Clausal Fragment",
        "tregex": "FRAG > ROOT !<< C1",
        "intuition_en": "Standalone root fragment lacking an embedded finite clause.",
        "intuition_zh": "不含内嵌限定子句的独立根级残缺句片段。",
    },
    "T1": {
        "name": "Standard T-unit",
        "tregex": "S|SBARQ|SINV|SQ > ROOT | [$-- S|SBARQ|SINV|SQ !>> SBAR|VP]",
        "intuition_en": "Root clause or coordinated independent clause outside SBAR/VP.",
        "intuition_zh": "根级独立主句，或未被从句/动词短语包裹的并列独立分句。",
    },
    "T2": {
        "name": "Root Fragment T-unit",
        "tregex": "FRAG > ROOT !<< T1",
        "intuition_en": "Standalone root fragment counted as a minimal terminable unit.",
        "intuition_zh": "独立成句的根级片段 T-unit。",
    },
    "CN1": {
        "name": "Modified Complex NP",
        "tregex": "NP !> NP [<< JJ|POS|PP|S|VBG | << (NP $++ NP !$+ CC)]",
        "intuition_en": "Maximal noun phrase with adjectives, possessives, PPs, relative/participial clauses, or appositives.",
        "intuition_zh": "带形容词、所有格、介词短语、定语/分词从句或同位语修饰的最大名词短语（AI 学术腔最爱堆砌的结构）。",
    },
    "CN2": {
        "name": "Nominal SBAR Clause",
        "tregex": "SBAR [<# WHNP | <# (IN < That|that|For|for) | <, S] & [$+ VP | > VP]",
        "intuition_en": "Subject or object nominal clause introduced by that/wh-/for.",
        "intuition_zh": "充当主语或宾语的 that / wh- / for 名词性从句。",
    },
    "CN3": {
        "name": "Gerund or Infinitival Subject",
        "tregex": "S < (VP <# VBG|TO) $+ VP",
        "intuition_en": "Non-finite gerund (-ing) or infinitive (to-do) clause functioning as grammatical subject.",
        "intuition_zh": "充当句子主语的动名词短语（-ing）或不定式短语（to do）。",
    },
}


def describe_measure(code: str) -> str:
    """Return a human-readable bilingual explanation for any count, index, or sub-rule."""
    if code in COUNT_GLOSSARY:
        info = COUNT_GLOSSARY[code]
        return (
            f"[{code}] {info['name']}\n"
            f"  • EN: {info['intuition_en']}\n"
            f"  • ZH: {info['intuition_zh']}\n"
            f"  • Example: {info['example']}"
        )
    if code in INDEX_GLOSSARY:
        info = INDEX_GLOSSARY[code]
        return (
            f"[{code}] {info['name']} = {info['formula']} (group: {info['group']})\n"
            f"  • EN: {info['intuition_en']}\n"
            f"  • ZH: {info['intuition_zh']}"
        )
    if code in SUBCOUNT_GLOSSARY:
        info = SUBCOUNT_GLOSSARY[code]
        return (
            f"[{code}] {info['name']} (Tregex: `{info['tregex']}`)\n"
            f"  • EN: {info['intuition_en']}\n"
            f"  • ZH: {info['intuition_zh']}"
        )
    raise KeyError(
        f"Unknown L2SCA measure '{code}'. Valid codes: {(*COUNTS, *INDICES, *SUBCOUNT_GLOSSARY)}"
    )

# Five theoretical dimensions of syntactic complexity from Lu (2010)
SYNTAX_GROUPS: dict[str, list[str]] = {
    "unit_length": ["MLS", "MLT", "MLC"],
    "sentence_structure": ["C/S", "T/S", "C/T", "VP/T"],
    "subordination": ["DC/C", "DC/T", "CT/T"],
    "coordination": ["CP/T", "CP/C"],
    "complex_nominals": ["CN/T", "CN/C"],
}


def compute_indices(counts: dict[str, int]) -> tuple[dict[str, float | None], dict[str, str]]:
    """Compute all 14 Lu (2010) indices safely; zero denominators yield None + reason."""
    indices: dict[str, float | None] = {}
    missing_reasons: dict[str, str] = {}
    for idx_name in INDICES:
        num_key = NUMERATORS[idx_name]
        den_key = DENOMINATORS[idx_name]
        den_val = counts[den_key]
        if den_val == 0:
            indices[idx_name] = None
            missing_reasons[idx_name] = f"zero_denominator_{den_key}"
        else:
            indices[idx_name] = counts[num_key] / den_val
    return indices, missing_reasons


DISPERSION_KEYS: tuple[str, ...] = (
    "W_std",
    "W_cv",
    "MLT_std",
    "MLC_std",
    "C/T_std",
    "DC/C_std",
    "CP/T_std",
    "CN/T_std",
)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(var)


def compute_sentence_dispersion(sentences: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Compute sentence-to-sentence rhythm dispersion (burstiness) across a document.

    Higher `W_cv` (coefficient of variation of sentence length) and `*_std` indicate
    varied human prose rhythm; abnormally low dispersion signals uniform, metronomic
    sentence generation common in unaligned LLM outputs.
    """
    w_vals = [float(s["counts"]["W"]) for s in sentences if s.get("counts")]
    w_std = _sample_std(w_vals)
    w_mean = (sum(w_vals) / len(w_vals)) if w_vals else 0.0
    w_cv = (w_std / w_mean) if w_mean > 0.0 else 0.0

    tracked_indices = ("MLT", "MLC", "C/T", "DC/C", "CP/T", "CN/T")
    out: dict[str, float] = {"W_std": w_std, "W_cv": w_cv}
    for idx_key in tracked_indices:
        vals = [
            float(s["indices"][idx_key])
            for s in sentences
            if s.get("indices") and s["indices"].get(idx_key) is not None
        ]
        out[f"{idx_key}_std"] = _sample_std(vals)
    return out


@dataclass(slots=True)
class AnalysisResult:
    """Structured result for a single document."""

    status: str
    counts: dict[str, int] | None = None
    indices: dict[str, float | None] | None = None
    missing_reasons: dict[str, str] = field(default_factory=dict)
    reason: str | None = None
    subcounts: dict[str, int] | None = None
    trees: list[str] | None = None
    spans: dict[str, list[str]] | None = None
    subspans: dict[str, list[str]] | None = None
    sentences: list[dict[str, Any]] | None = None
    sentence_dispersion: dict[str, float] | None = None

    fragment_count: int = 0
    frag_rate: float = 0.0
    placeholder_count: int = 0

    def to_dict(
        self,
        include_subcounts: bool | None = None,
        include_trees: bool | None = None,
        include_spans: bool | None = None,
        include_sentences: bool | None = None,
    ) -> dict[str, Any]:
        if self.status != "ok":
            return {
                "status": self.status,
                "reason": self.reason,
                "counts": None,
                "indices": None,
            }
        payload: dict[str, Any] = {
            "status": "ok",
            "counts": dict(self.counts or {}),
            "indices": dict(self.indices or {}),
            "missing_reasons": dict(self.missing_reasons),
            "groups": SYNTAX_GROUPS,
        }
        show_sub = (self.subcounts is not None) if include_subcounts is None else include_subcounts
        show_trees = (self.trees is not None) if include_trees is None else include_trees
        show_spans = (self.spans is not None) if include_spans is None else include_spans
        show_sents = (self.sentences is not None) if include_sentences is None else include_sentences

        if show_sub and self.subcounts is not None:
            payload["subcounts"] = dict(self.subcounts)
        if show_spans and self.spans is not None:
            payload["spans"] = {k: list(v) for k, v in self.spans.items()}
            if show_sub and self.subspans is not None:
                payload["subspans"] = {k: list(v) for k, v in self.subspans.items()}
        if show_sents and self.sentences is not None:
            payload["sentences"] = list(self.sentences)
            if self.sentence_dispersion is not None:
                payload["sentence_dispersion"] = dict(self.sentence_dispersion)
        if show_trees and self.trees is not None:
            payload["trees"] = list(self.trees)
        return payload


@dataclass(slots=True)
class MarkdownAnalysisResult(AnalysisResult):
    mode_used: Literal["markdown", "auto_markdown", "auto_classic"] = "markdown"
    primary_stratum_used: str = "body"
    config: MarkdownConfig | None = None
    strata: dict[str, AnalysisResult] = field(default_factory=dict)
    diagnostics: MarkdownDiagnostics | None = None

    @property
    def primary(self) -> AnalysisResult:
        return self.strata[self.primary_stratum_used]

    def to_dict(
        self,
        include_subcounts: bool | None = None,
        include_trees: bool | None = None,
        include_spans: bool | None = None,
        include_sentences: bool | None = None,
    ) -> dict[str, Any]:
        options = (include_subcounts, include_trees, include_spans, include_sentences)
        payload = super(MarkdownAnalysisResult, self).to_dict(*options)
        payload.update(
            mode_used=self.mode_used,
            primary_stratum_used=self.primary_stratum_used,
            markdown_config=self.config.to_dict() if self.config else None,
            strata={k: v.to_dict(*options) for k, v in self.strata.items()},
            diagnostics=self.diagnostics.to_dict() if self.diagnostics else None,
        )
        return payload
