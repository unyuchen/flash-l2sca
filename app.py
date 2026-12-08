"""Hugging Face Spaces / Gradio interactive v0.2.2 web workbench for `flash-l2sca`."""

from __future__ import annotations

import time
from typing import Any
import gradio as gr

from flash_l2sca import (
    COUNTS,
    FlashL2SCA,
    SYNTAX_GROUPS,
    SyntacticAlignmentScorer,
    explain_tree_matches,
    list_preset_profiles,
    parse_bracketed_tree,
)

ANALYZER = FlashL2SCA(auto_download=True)
DEFAULT_SCORER = SyntacticAlignmentScorer("hc3_human_qa", engine=ANALYZER, include_rhythm=True)

SAMPLES: tuple[str, ...] = (
    "I went home, and I slept.",
    "I went home because I was tired.",
    (
        "Honestly, inflation hits groceries first. When fuel prices jump, supermarkets pass that bill "
        "straight to families within weeks. Wages rarely catch up."
    ),
    (
        "Syntactic complexity measurement in corpus linguistics relies on hierarchical phrase-structure representations "
        "of written production across developmental stages. Phrasal elaboration through prepositional post-modification "
        "characterizes advanced academic register far more reliably than clausal subordination alone."
    ),
)

PK_HUMAN_DEFAULT = (
    "Honestly, inflation hits groceries first. When fuel prices jump, trucking gets expensive, and supermarkets "
    "pass that bill straight to families within weeks. Wages rarely catch up."
)
PK_LLM_DEFAULT = (
    "Inflationary pressures predominantly manifest within essential consumer retail sectors through complex "
    "supply-chain transmission mechanisms. Elevated energy expenditures amplify logistical distribution costs "
    "across interconnected regional markets. Household purchasing power consequently experiences sustained erosion."
)
RERANK_CANDIDATES_DEFAULT = (
    "The algorithmic optimization of multi-layered neural architectures necessitates substantial computational expenditure across distributed clusters.\n---\n"
    "Training large neural networks takes significant computing power because the model updates millions of weights during each step. Short batches help.\n---\n"
    "Computers run fast. Models learn."
)

UI_TEXT: dict[str, dict[str, Any]] = {
    "en": {
        "toggle_btn": "中",
        "banner": (
            "# 🌲 `flash-l2sca v0.2.2` · Syntactic Complexity Microscope & LLM Alignment\n"
            "Zero-Java constituency analysis powered by **Stanford Stanza** and pure-Python Lu 2010 tree rules."
        ),
        "accordion": "📖 New to These Letters and Formulas? 30-Second Plain-English Guide",
        "cheatsheet": (
            "### 🧭 How to Read Every Code and Division Formula in 30 Seconds\n\n"
            "**1. Nine Building-Block Letters**\n"
            "- **`W` Words** & **`S` Sentences**: `W` counts words excluding punctuation, while `S` counts sentences ending in `. ? !`. Linking ten short clauses with `and` still leaves `S = 1`.\n"
            "- **`T` T-units**: Cut compound `and / but / so` sentences apart first. Each independent main clause together with every subordinate clause attached to it counts as `1` T-unit. `\"I went home, and I slept.\"` splits into `T = 2`, whereas `\"I went home because I was tired.\"` stays `T = 1`.\n"
            "- **`C` Clauses**, **`DC` Dependent Clauses** & **`CT` Complex T-units**: `C` counts clauses with a tensed verb or modal, `DC` counts subordinate clauses introduced by words like `because`, `that`, or `which`, and `CT` counts T-units carrying at least one `DC`.\n"
            "- **`VP` Verb Phrases**, **`CP` Coordinate Phrases** & **`CN` Complex Nominals**: `VP` counts all finite and non-finite verb actions, `CP` counts phrase-level `A and B` pairs like `apples and pears`, and `CN` counts modifier-packed noun structures.\n\n"
            "**2. Why Every Index Uses Division: Three Rulers in the Denominator**\n"
            "Raw counts naturally grow in longer texts, so L2SCA divides by three structural rulers to measure true density:\n"
            "1. **`÷ S` Per Sentence**, including `MLS = W ÷ S` and `T ÷ S`: Measures how much is packed inside one period, which is easily inflated by run-on `and` chains.\n"
            "2. **`÷ T` Per Independent T-unit**, including `MLT = W ÷ T`, `C ÷ T`, `CP ÷ T`, and `CN ÷ T`: Strips out run-on coordination first to measure the true span, clause depth, and noun density of each independent unit.\n"
            "3. **`÷ C` Per Finite Clause**, including `MLC = W ÷ C`, `CN ÷ C`, and `DC ÷ C`: Removes multi-clause nesting bonuses to measure how tightly modifiers are compressed inside a single clause, or what share of clauses are subordinate.\n\n"
            "**3. Two LLM Alignment Metrics**\n"
            "- **`W_cv` Sentence Rhythm** equals sentence-length standard deviation divided by mean sentence length. Natural human Q&A mixes short and long sentences near `0.52`, whereas uniform LLM prose drops near `0.35`.\n"
            "- **`Reward` Alignment Score** ranges from `0` to `1`, where higher scores match the target style profile across both syntax and rhythm."
        ),
        "tab1": "🔍 Single-Passage Microscope",
        "inp_label": "Input English Passage",
        "inp_placeholder": "Paste any English sentence, paragraph, essay, or LLM output...",
        "sample_hint": "**Quick Contrast Samples** · Click any preset to analyze immediately:",
        "sample_btns": [
            '1. Compound "and" Sentence',
            '2. Subordinate "because" Sentence',
            "3. Conversational Human Q&A",
            "4. Dense Academic Prose",
        ],
        "analyze_btn": "Analyze Syntactic Structure",
        "indices_label": "14 Syntactic Complexity Indices · Lu 2010",
        "indices_headers": ["Category", "Index", "Formula", "Value", "What It Measures in Plain English"],
        "counts_label": "9 Foundational Building-Block Counts",
        "counts_headers": ["Letter", "Building Block", "Count", "Plain-English Meaning"],
        "spans_label": "Matched Surface Phrases · DC, CN, CP & Sentence Trajectory",
        "trees_label": "Penn Treebank Constituency Trees & Matched Sub-Rules",
        "tab2": "⚖️ Human vs. LLM Side-by-Side",
        "pk_intro": "Paste two passages side by side to compare sentence rhythm `W_cv`, phrase coordination `CP ÷ T`, complex nominals `CN ÷ T`, and natural Q&A alignment.",
        "pk_a_label": "Passage A · Human Writing Sample",
        "pk_b_label": "Passage B · LLM Response Sample",
        "pk_btn": "Compare Two Passages",
        "pk_tbl_label": "Side-by-Side Syntactic & Rhythm Comparison",
        "pk_headers": ["Metric", "Formula", "Passage A", "Passage B", "Diff B - A", "What Higher or Lower Values Mean"],
        "pk_spans_label": "Extracted Subordinate Clauses & Modified Noun Phrases",
        "tab3": "🎯 Best-of-N Candidate Reranker",
        "rk_intro": "Separate candidate LLM outputs with `---` on its own line, pick a target style profile, and rank them by structural fit.",
        "cand_label": "Candidate Passages · Separated by ---",
        "prof_label": "Target Style Profile",
        "rhythm_label": "Include Bidirectional Sentence Rhythm W_cv",
        "rank_btn": "Rank Candidates",
        "rank_tbl_label": "Best-of-N Syntactic Alignment Ranking",
        "rank_headers": ["Rank", "Reward 0-1", "RMS Z-Distance", "Most Deviant Feature", "Candidate Text"],
    },
    "zh": {
        "toggle_btn": "EN",
        "banner": (
            "# 🌲 `flash-l2sca v0.2.2` · 零 Java 句法复杂度显微镜与大模型对齐工作台\n"
            "基于 **Stanford Stanza** 神经网络句法解析与纯 Python 陆小飞 2010 句法树规则构建。"
        ),
        "accordion": "📖 第一次看这些字母和除法公式？30 秒零基础白话指南",
        "cheatsheet": (
            "### 🧭 30 秒看懂所有字母与除法：先数 9 种积木，再用 3 把尺子做除法\n\n"
            "**1. 公式里的 9 个字母各自在数什么积木？**\n"
            "- **`W` 有效单词数** 与 **`S` 句号句子数**：`W` 统计剔除标点后的纯单词数，`S` 统计按句号、问号或感叹号切开的表面句子数。如果用十个 `and` 连写不打句号，`S` 依然只有 `1`。\n"
            "- **`T` 独立主干车厢**：先拿语法剪刀把 `and / but / so` 并列的独立分句剪开，每一节独立主句加上挂在它身上的所有从句合起来算 `1` 个 `T`。例如 `\"I went home, and I slept.\"` 会被剪成 `T = 2`，而 `\"I went home because I was tired.\"` 剪不开，算 `T = 1`。\n"
            "- **`C` 带时态小子句**、**`DC` 从属挂件子句** 与 **`CT` 复杂主干**：`C` 统计含时态动词或情态动词的子句，`DC` 统计由 `because / that / which` 等引导的挂件从句，身上至少挂了一个 `DC` 的主干算作 `CT`。\n"
            "- **`VP` 动词短语**、**`CP` 词组并列** 与 **`CN` 复杂名词块**：`VP` 统计全部谓语与非限定动作短语，`CP` 统计词组内部的 `apples and pears` 并列，`CN` 统计塞满修饰语的高密度长名词块。\n\n"
            "**2. 为什么 14 项指标全都是除法？看懂分母里的 3 把标尺**\n"
            "文章越长，积木总数自然越多，所以必须做除法求平均密度。分母只有三种：\n"
            "1. **`÷ S` 按句号平摊**，例如 `MLS = W ÷ S` 与 `T ÷ S`：看一个句号里表面塞了多少词或主干，最容易被不打句号的 `and` 流水账虚高。\n"
            "2. **`÷ T` 按独立主干平摊**，例如 `MLT = W ÷ T`、`C ÷ T`、`CP ÷ T` 与 `CN ÷ T`：先剪掉 `and` 流水账水分，公平衡量每一节真实主干的长度、从句层数与复杂名词密度，是最核心的主力标尺。\n"
            "3. **`÷ C` 按最小子句平摊**，例如 `MLC = W ÷ C`、`CN ÷ C` 与 `DC ÷ C`：剥离从句套娃的数量加成，纯粹测量单个小子句内部被修饰词压缩得有多紧实，或统计从属挂件在全部子句中的占比。\n\n"
            "**3. 两个大模型句法对齐新指标**\n"
            "- **`W_cv` 句长呼吸节奏** 等于各句词数标准差除以平均句长。真人自然问答通常长短句交错，均值约 `0.52`；大模型往往句句等长，常掉到 `0.35` 左右。\n"
            "- **`Reward` 画像对齐分** 取值 `0` 到 `1`，越接近 `1.0` 说明句法骨架和呼吸节奏越贴合目标文体画像。"
        ),
        "tab1": "🔍 单篇句法显微镜",
        "inp_label": "输入英文句子或段落",
        "inp_placeholder": "在此粘贴任意英文句子、短文或大模型生成的回答...",
        "sample_hint": "**经典对比样例** · 点击任意按钮即可一键填入并解析：",
        "sample_btns": [
            "样例 1：and 并列句",
            "样例 2：because 主从句",
            "样例 3：真人日常问答",
            "样例 4：高密度学术英语",
        ],
        "analyze_btn": "一键解析句法结构",
        "indices_label": "14 项句法复杂度指标与除法解读 · Lu 2010",
        "indices_headers": ["测量维度", "指标代号", "除法公式", "当前数值", "通俗白话解读：代表了什么？"],
        "counts_label": "9 项基础语法积木计数",
        "counts_headers": ["字母", "语法积木", "数量", "通俗白话定义"],
        "spans_label": "命中原话片段定位 · DC 从句 / CN 复杂名词 / CP 并列词组与逐句轨迹",
        "trees_label": "Penn Treebank 成分句法树与子规则命中明细",
        "tab2": "⚖️ 真人 vs. 大模型同台对比",
        "pk_intro": "左右粘贴两段英文，直观对比句长呼吸节奏 `W_cv`、词组并列 `CP ÷ T`、复杂名词密度 `CN ÷ T` 与真人问答贴合度。",
        "pk_a_label": "段落 A · 真人写作样本",
        "pk_b_label": "段落 B · 大模型生成样本",
        "pk_btn": "开始双文本句法对比",
        "pk_tbl_label": "核心句法与节奏指标同台对比",
        "pk_headers": ["指标", "计算公式", "段落 A", "段落 B", "差值 B - A", "数值高低代表什么？"],
        "pk_spans_label": "提取出的原话从属子句与修饰语复杂名词对比",
        "tab3": "🎯 候选文本对齐重排器",
        "rk_intro": "粘贴多段大模型候选输出，使用单独一行的 `---` 分隔，选择目标文体画像即可按句法与节奏贴合度自动排序。",
        "cand_label": "候选英文段落 · 用单独一行 --- 分隔",
        "prof_label": "目标句法画像",
        "rhythm_label": "启用双向句长呼吸节奏匹配 W_cv",
        "rank_btn": "按目标画像重排",
        "rank_tbl_label": "Best-of-N 句法对齐排行榜",
        "rank_headers": ["排名", "对齐得分 0-1", "均方根 Z 偏离度", "最偏离目标的特征", "候选原文"],
    },
}

GROUP_LABELS: dict[str, dict[str, str]] = {
    "unit_length": {"en": "1. Unit Length", "zh": "1. 长度标尺"},
    "sentence_structure": {"en": "2. Sentence Structure", "zh": "2. 句子骨架"},
    "subordination": {"en": "3. Subordination", "zh": "3. 从句挂载"},
    "coordination": {"en": "4. Coordination", "zh": "4. 并列结构"},
    "complex_nominals": {"en": "5. Complex Nominals", "zh": "5. 复杂名词"},
}

PLAIN_COUNTS: dict[str, dict[str, str]] = {
    "W": {
        "en_name": "Words",
        "zh_name": "有效单词数",
        "en": "Total words excluding punctuation tokens, measuring raw text volume.",
        "zh": "剔除标点符号后的纯单词总数，用来衡量纯字数。",
    },
    "S": {
        "en_name": "Sentences",
        "zh_name": "表面句子数",
        "en": "Sentences delimited by end punctuation, staying artificially low in run-on chains.",
        "zh": "按句号、问号或感叹号切开的物理句子数，一直用 and 连写不打句号时偏小。",
    },
    "VP": {
        "en_name": "Verb Phrases",
        "zh_name": "动词短语数",
        "en": "Finite verb predicates plus non-finite infinitive or participle verb actions.",
        "zh": "包含带时态的谓语动词与 to do 或 doing 非限定动作短语，助动词叠套只计一次。",
    },
    "C": {
        "en_name": "Finite Clauses",
        "zh_name": "带时态小子句数",
        "en": "Clauses built around a tensed verb or modal auxiliary, excluding untensed infinitives.",
        "zh": "含主语与时态动词或情态动词的最小子句，没有时态的 to do 不定式不算入内。",
    },
    "T": {
        "en_name": "T-units",
        "zh_name": "独立主干车厢数",
        "en": "Each independent main clause together with every subordinate clause attached to it.",
        "zh": "剪断 and/but/so 并列分句后，每一节独立主句加上挂在它身上的所有从句算 1 个 T。",
    },
    "DC": {
        "en_name": "Dependent Clauses",
        "zh_name": "从属挂件子句数",
        "en": "Subordinate clauses introduced by words like because, although, that, or which.",
        "zh": "由 because、although、that、which 等引导且无法独立成句的挂件子句。",
    },
    "CT": {
        "en_name": "Complex T-units",
        "zh_name": "复杂主干车厢数",
        "en": "Independent T-units carrying at least one subordinate dependent clause.",
        "zh": "身上至少挂载了 1 个从属子句 DC 的独立主干 T。",
    },
    "CP": {
        "en_name": "Coordinate Phrases",
        "zh_name": "词组级并列数",
        "en": "Phrase-level A-and-B pairs inside noun, verb, adjective, or adverb phrases.",
        "zh": "句子内部用 and 或 or 并列的名词、动词、形容词或副词词组，不含整句并列。",
    },
    "CN": {
        "en_name": "Complex Nominals",
        "zh_name": "复杂名词块数",
        "en": "Modifier-packed noun phrases, nominal clauses, or gerund subjects.",
        "zh": "塞有形容词、介词短语、定语从句、同位语的名词块或名词性从句。",
    },
}

PLAIN_INDICES: dict[str, dict[str, str]] = {
    "MLS": {
        "formula": "W ÷ S",
        "en": "Average words per punctuated sentence, easily inflated by run-on 'and' chains.",
        "zh": "每个句号之间平均几个词，一直用 and 不打句号的流水账很容易把这项骗高。",
    },
    "MLT": {
        "formula": "W ÷ T",
        "en": "Average words per independent T-unit after splitting compound clauses apart.",
        "zh": "剪断 and 流水账后每一节独立主干车厢的平均词数，反映真实骨架跨度。",
    },
    "MLC": {
        "formula": "W ÷ C",
        "en": "Average words packed inside one finite clause, rising with dense phrasal modifiers.",
        "zh": "单个最小子句内部平均塞了几个词，越高说明越擅长用介词和修饰语把单句压实。",
    },
    "C/S": {
        "formula": "C ÷ S",
        "en": "Finite clauses per punctuated sentence across both coordination and subordination.",
        "zh": "每个句号里一共塞了几个带时态的小子句，同时混杂了并列连写与从句套娃。",
    },
    "VP/T": {
        "formula": "VP ÷ T",
        "en": "Total finite and non-finite verb actions attached to each independent T-unit.",
        "zh": "每节独立主干里包含多少个动作短语，把 to do 和分词动作也一并计入。",
    },
    "C/T": {
        "formula": "C ÷ T",
        "en": "Core clause-nesting ratio per T-unit, equaling 1.0 when no subordinate clauses exist.",
        "zh": "核心嵌套指标：滤掉 and 流水账后每节主干套了几层子句，完全无从句时等于 1.0。",
    },
    "DC/C": {
        "formula": "DC ÷ C",
        "en": "Share of all finite clauses from 0.0 to 1.0 that are subordinate clauses.",
        "zh": "所有子句里有多大比例是从属挂件子句，取值 0 到 1，一主一从时恰好等于 0.5。",
    },
    "DC/T": {
        "formula": "DC ÷ T",
        "en": "Average subordinate clauses hanging on each independent T-unit.",
        "zh": "平均每节独立主干车厢身上挂载了几个从属挂件子句。",
    },
    "T/S": {
        "formula": "T ÷ S",
        "en": "Independent T-units per sentence, where values above 1.0 reveal compound 'and' chains.",
        "zh": "平均每个句号里并列连写了几个独立主干，不用连词串整句时等于 1.0。",
    },
    "CT/T": {
        "formula": "CT ÷ T",
        "en": "Share of independent T-units from 0.0 to 1.0 carrying at least one dependent clause.",
        "zh": "全部独立主干车厢里，挂了从句的复杂车厢占多大比例，取值 0 到 1。",
    },
    "CP/T": {
        "formula": "CP ÷ T",
        "en": "Phrase-level A-and-B pairs per T-unit, spiking when LLMs stack paired phrases.",
        "zh": "每节主干里出现了几次词组级 A and B 并列，大模型爱凑对偶排比词组时显著偏高。",
    },
    "CP/C": {
        "formula": "CP ÷ C",
        "en": "Phrase-level A-and-B pairs normalized by finite clause count.",
        "zh": "平均每个最小子句内部出现了几次词组级并列。",
    },
    "CN/T": {
        "formula": "CN ÷ T",
        "en": "Complex noun structures per T-unit, hallmark of academic prose and formal LLM style.",
        "zh": "每节主干里塞了多少个高密度复杂名词块，数值越高则学术浓度或 AI 书面腔越强。",
    },
    "CN/C": {
        "formula": "CN ÷ C",
        "en": "Pure within-clause complex noun density after removing multi-clause nesting bonuses.",
        "zh": "剥离从句数量加成后，纯粹测量单个小子句内部的复杂名词压缩密度。",
    },
}


def _build_plain_takeaway(
    mls: float,
    mlt: float,
    ct: float,
    cnt: float,
    ts: float,
    w_cv: float,
    s_count: int,
    lang: str,
) -> str:
    notes: list[str] = []
    if lang == "zh":
        if ts > 1.05:
            notes.append(
                f"检测到句内用连词并列了独立分句，`T ÷ S = {ts:.2f}`，因此句号表面句长 `MLS = {mls:.1f}` 高于真实主干长度 `MLT = {mlt:.1f}`。"
            )
        if ct >= 1.8:
            notes.append(f"从句嵌套较深，平均每节主干套了 `{ct:.2f}` 个带时态子句。")
        elif ct <= 1.05:
            notes.append(f"几乎没有挂载从属子句，`C ÷ T = {ct:.2f}`，主干属于直白的单层骨架。")
        else:
            notes.append(f"主从嵌套适中，平均每节主干包含 `{ct:.2f}` 个子句。")

        if cnt >= 2.2:
            notes.append(f"复杂名词密度很高，`CN ÷ T = {cnt:.2f}`，大量信息被压缩进了修饰语长名词块，呈现典型学术书面语或高密度 AI 风格。")
        elif cnt <= 1.0:
            notes.append(f"复杂名词较少，`CN ÷ T = {cnt:.2f}`，表达直白轻快，接近日常口语或叙事文风。")
        else:
            notes.append(f"复杂名词密度均衡，`CN ÷ T = {cnt:.2f}`，兼顾了信息密度与可读性。")

        if s_count >= 2:
            if w_cv >= 0.42:
                notes.append(f"句间长短交错自然，呼吸节奏 `W_cv = {w_cv:.3f}` 富有变化。")
            elif w_cv <= 0.25:
                notes.append(f"各句字数高度整齐划一，`W_cv = {w_cv:.3f}`，节奏偏均一或呈工整排比。")
        else:
            notes.append("当前仅输入了单句，输入两句以上的完整段落即可观察句间呼吸节奏 `W_cv` 与多句问答对齐得分。")
        return "💡 **通俗白话诊断**：" + " ".join(notes)

    if ts > 1.05:
        notes.append(
            f"Compound clause coordination detected at `T ÷ S = {ts:.2f}`, making surface sentence length `MLS = {mls:.1f}` higher than true T-unit length `MLT = {mlt:.1f}`."
        )
    if ct >= 1.8:
        notes.append(f"Deep clausal nesting with `{ct:.2f}` finite clauses per T-unit.")
    elif ct <= 1.05:
        notes.append(f"Minimal subordination at `C ÷ T = {ct:.2f}`, keeping the clause backbone direct and single-layered.")
    else:
        notes.append(f"Moderate clausal nesting averaging `{ct:.2f}` finite clauses per T-unit.")

    if cnt >= 2.2:
        notes.append(f"High complex nominal density at `CN ÷ T = {cnt:.2f}`, compressing dense meaning into modified noun phrases typical of academic or formal LLM prose.")
    elif cnt <= 1.0:
        notes.append(f"Light noun-phrase load at `CN ÷ T = {cnt:.2f}`, matching clear conversational or narrative style.")
    else:
        notes.append(f"Balanced noun-phrase elaboration at `CN ÷ T = {cnt:.2f}`.")

    if s_count >= 2:
        if w_cv >= 0.42:
            notes.append(f"Natural sentence-length variety with `W_cv = {w_cv:.3f}`.")
        elif w_cv <= 0.25:
            notes.append(f"Uniform sentence lengths with `W_cv = {w_cv:.3f}`.")
    else:
        notes.append("Enter two or more sentences to evaluate multi-sentence rhythm `W_cv` and paragraph-level alignment `Reward`.")
    return "💡 **Plain-English Takeaway**: " + " ".join(notes)


def inspect_english_text(
    text: str,
    lang: str = "en",
) -> tuple[str, list[list[object]], list[list[object]], str, str]:
    is_zh = lang == "zh"
    if not text or not text.strip():
        msg = "请输入至少一句英文文本。" if is_zh else "Please enter at least one English sentence."
        return msg, [], [], "", ""

    t0 = time.perf_counter()
    res = ANALYZER.analyze_text(
        text,
        include_trees=True,
        include_subcounts=True,
        include_spans=True,
        include_sentences=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if res.status != "ok" or res.counts is None or res.indices is None:
        msg = f"无法解析当前输入：`{res.reason}`" if is_zh else f"Unable to analyze input: `{res.reason}`"
        return msg, [], [], "", ""

    mls = res.indices["MLS"]
    mlt = res.indices["MLT"]
    ct = res.indices["C/T"]
    cnt = res.indices["CN/T"]
    ts = res.indices["T/S"]
    w_cv = (res.sentence_dispersion or {}).get("W_cv", 0.0)
    align_rew = DEFAULT_SCORER.score_results([res])[0]

    if ct is not None and mlt is not None and cnt is not None and mls is not None and ts is not None and res.subcounts is not None:
        takeaway = _build_plain_takeaway(mls, mlt, ct, cnt, ts, w_cv, res.counts["S"], lang)
        if is_zh:
            summary_md = (
                f"### ⚡ 解析耗时 **{elapsed_ms:.1f} ms** · 运行设备 `{ANALYZER.device.upper()}`\n"
                f"- **基础积木**：句号句子 `S = {res.counts['S']}` | 单词总数 `W = {res.counts['W']}` | "
                f"独立主干 `T = {res.counts['T']}` | 带时态子句 `C = {res.counts['C']}`\n"
                f"- **核心密度**：子句嵌套 `C÷T =` **`{ct:.4f}`** | 主干平均词数 `MLT = W÷T =` **`{mlt:.2f}`** | "
                f"复杂名词密度 `CN÷T =` **`{cnt:.4f}`** | 句长呼吸节奏 `W_cv =` **`{w_cv:.3f}`** | "
                f"真人问答对齐分 `Reward =` **`{align_rew:.3f}`**\n"
                f"- **复杂名词拆解**：修饰语长名词块 `CN1 = {res.subcounts['CN1']}` · "
                f"名词性从句 `CN2 = {res.subcounts['CN2']}` · 动名词或不定式主语 `CN3 = {res.subcounts['CN3']}`\n\n"
                f"{takeaway}"
            )
        else:
            summary_md = (
                f"### ⚡ Parsed in **{elapsed_ms:.1f} ms** on `{ANALYZER.device.upper()}`\n"
                f"- **Building Blocks**: Sentences `S = {res.counts['S']}` | Words `W = {res.counts['W']}` | "
                f"Independent T-units `T = {res.counts['T']}` | Finite Clauses `C = {res.counts['C']}`\n"
                f"- **Core Densities**: Clause Nesting `C÷T =` **`{ct:.4f}`** | T-unit Length `MLT = W÷T =` **`{mlt:.2f}`** | "
                f"Complex Nominals `CN÷T =` **`{cnt:.4f}`** | Sentence Rhythm `W_cv =` **`{w_cv:.3f}`** | "
                f"Human Q&A Alignment `Reward =` **`{align_rew:.3f}`**\n"
                f"- **Complex Nominal Breakdown**: Modified Noun Phrases `CN1 = {res.subcounts['CN1']}` · "
                f"Nominal Clauses `CN2 = {res.subcounts['CN2']}` · Gerund or Infinitive Subjects `CN3 = {res.subcounts['CN3']}`\n\n"
                f"{takeaway}"
            )
    else:
        summary_md = (
            f"### ⚡ 解析耗时 **{elapsed_ms:.1f} ms** · 当前输入无完整主谓主干 `T = 0`"
            if is_zh
            else f"### ⚡ Parsed in **{elapsed_ms:.1f} ms** · Fragment input with `T = 0`"
        )

    lang_key = "zh" if is_zh else "en"
    index_rows: list[list[object]] = []
    for group_name, keys in SYNTAX_GROUPS.items():
        grp_label = GROUP_LABELS[group_name][lang_key]
        for k in keys:
            val = res.indices[k]
            info = PLAIN_INDICES[k]
            index_rows.append(
                [
                    grp_label,
                    k,
                    info["formula"],
                    round(val, 4) if val is not None else "N/A",
                    info[lang_key],
                ]
            )

    name_key = "zh_name" if is_zh else "en_name"
    count_rows: list[list[object]] = [
        [k, PLAIN_COUNTS[k][name_key], res.counts[k], PLAIN_COUNTS[k][lang_key]]
        for k in COUNTS
    ]

    span_lines: list[str] = []
    if res.spans:
        span_titles = {
            "DC": "DC 从属挂件子句" if is_zh else "DC Dependent Clauses",
            "CN": "CN 高密度复杂名词块" if is_zh else "CN Complex Nominals",
            "CP": "CP 词组级并列" if is_zh else "CP Coordinate Phrases",
        }
        for sk in ("DC", "CN", "CP"):
            vals = res.spans.get(sk, [])
            if vals:
                span_lines.append(f"[{span_titles[sk]}] ({len(vals)}):")
                for v in vals:
                    span_lines.append(f"  • {v}")
    if res.sentences:
        traj_title = "[逐句词数与复杂名词轨迹]" if is_zh else "[Per-Sentence Trajectory]"
        span_lines.append(f"\n{traj_title}")
        for s in res.sentences:
            s_w = s["counts"]["W"]
            s_cnt = s["indices"].get("CN/T")
            s_cnt_str = f"{s_cnt:.2f}" if s_cnt is not None else "N/A"
            span_lines.append(f"  S{s['index'] + 1} · W={s_w}, CN÷T={s_cnt_str}: {s['text']}")
    empty_spans = "未命中从句、复杂名词或并列词组。" if is_zh else "No DC, CN, or CP spans matched."
    spans_text = "\n".join(span_lines) if span_lines else empty_spans

    tree_blocks: list[str] = []
    sent_prefix = "第 " if is_zh else "Sentence "
    sent_suffix = " 句成分句法树" if is_zh else " Constituency Tree"
    for idx, t_str in enumerate(res.trees or [], start=1):
        tree_blocks.append(f"=== {sent_prefix}{idx}{sent_suffix} ===\n{t_str}")
        matches = explain_tree_matches(parse_bracketed_tree(t_str))
        hit_lines = [
            f"  [{sub_k}] ({len(v)}): " + " | ".join(x.split(" :: ")[0] for x in v)
            for sub_k, v in matches.items()
            if v
        ]
        if hit_lines:
            tree_blocks.append("\n".join(hit_lines))

    return summary_md, index_rows, count_rows, spans_text, "\n\n".join(tree_blocks)


def compare_two_passages(
    text_a: str,
    text_b: str,
    lang: str = "en",
) -> tuple[str, list[list[object]], str]:
    is_zh = lang == "zh"
    if not text_a.strip() or not text_b.strip():
        msg = "请在左右两个输入框都填入英文段落后再对比。" if is_zh else "Please enter English passages in both boxes to compare."
        return msg, [], ""

    t0 = time.perf_counter()
    res_a, res_b = ANALYZER.analyze_batch(
        [text_a, text_b],
        include_subcounts=True,
        include_spans=True,
        include_sentences=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if res_a.status != "ok" or res_b.status != "ok":
        msg = "两段输入均需包含可解析的英文句子。" if is_zh else "Both inputs must contain analyzable English prose."
        return msg, [], ""

    rew_a, rew_b = DEFAULT_SCORER.score_results([res_a, res_b])
    if is_zh:
        winner = "段落 A" if rew_a >= rew_b else "段落 B"
        header = (
            f"### ⚖️ 双文本批处理对比完成 · 耗时 **{elapsed_ms:.1f} ms**\n"
            f"- **更贴近真人自然问答句法与呼吸节奏**：**{winner}** · 段落 A `{rew_a:.3f}` vs. 段落 B `{rew_b:.3f}`"
        )
    else:
        winner = "Passage A" if rew_a >= rew_b else "Passage B"
        header = (
            f"### ⚖️ Batch Comparison Completed in **{elapsed_ms:.1f} ms**\n"
            f"- **Closer to Natural Human Q&A Syntax & Rhythm**: **{winner}** · Passage A `{rew_a:.3f}` vs. Passage B `{rew_b:.3f}`"
        )

    def _fmt(val: float | None) -> str:
        return f"{val:.3f}" if val is not None else "N/A"

    wcv_a = (res_a.sentence_dispersion or {}).get("W_cv", 0.0)
    wcv_b = (res_b.sentence_dispersion or {}).get("W_cv", 0.0)

    rows: list[list[object]] = [
        [
            "W",
            "纯单词计数" if is_zh else "Word count",
            res_a.counts["W"],
            res_b.counts["W"],
            res_b.counts["W"] - res_a.counts["W"],
            "控制总字数长短干扰" if is_zh else "Controls for raw passage length",
        ],
        [
            "W_cv",
            "句长标准差 ÷ 均长" if is_zh else "SD(W) ÷ Mean(W)",
            _fmt(wcv_a),
            _fmt(wcv_b),
            f"{wcv_b - wcv_a:+.3f}",
            "句间长短错落度；真人问答均值约 0.52，大模型常低至 0.35" if is_zh else "Sentence-length variety; human Q&A averages ~0.52 vs uniform LLMs ~0.35",
        ],
        [
            "CN/T",
            "CN ÷ T",
            _fmt(res_a.indices["CN/T"]),
            _fmt(res_b.indices["CN/T"]),
            f"{(res_b.indices['CN/T'] or 0) - (res_a.indices['CN/T'] or 0):+.3f}",
            "每节主干塞进的复杂名词块数；越高越偏学术压缩或 AI 大词堆砌" if is_zh else "Complex noun structures per T-unit; higher means denser nominal packing",
        ],
        [
            "CP/T",
            "CP ÷ T",
            _fmt(res_a.indices["CP/T"]),
            _fmt(res_b.indices["CP/T"]),
            f"{(res_b.indices['CP/T'] or 0) - (res_a.indices['CP/T'] or 0):+.3f}",
            "每节主干里的 A and B 词组并列数；AI 爱凑对偶三联词组时偏高" if is_zh else "Phrase-level A-and-B pairs per T-unit; elevated in rhythmic LLM lists",
        ],
        [
            "DC/C",
            "DC ÷ C",
            _fmt(res_a.indices["DC/C"]),
            _fmt(res_b.indices["DC/C"]),
            f"{(res_b.indices['DC/C'] or 0) - (res_a.indices['DC/C'] or 0):+.3f}",
            "全部子句中从属挂件子句所占比例，取值 0 到 1" if is_zh else "Fraction of finite clauses from 0 to 1 that are subordinate",
        ],
        [
            "MLT",
            "W ÷ T",
            _fmt(res_a.indices["MLT"]),
            _fmt(res_b.indices["MLT"]),
            f"{(res_b.indices['MLT'] or 0) - (res_a.indices['MLT'] or 0):+.3f}",
            "剪断 and 流水账后每节独立主干的平均词数" if is_zh else "Average words per independent T-unit after cutting run-on coordination",
        ],
        [
            "Reward",
            "0 ~ 1 对齐分" if is_zh else "0-1 Alignment",
            _fmt(rew_a),
            _fmt(rew_b),
            f"{rew_b - rew_a:+.3f}",
            "与真人自然问答画像的综合贴合度，越高越自然" if is_zh else "Closeness to natural human Q&A syntax and sentence cadence",
        ],
    ]

    cn_a = (res_a.subspans or {}).get("CN1", [])
    cn_b = (res_b.subspans or {}).get("CN1", [])
    dc_a = (res_a.spans or {}).get("DC", [])
    dc_b = (res_b.spans or {}).get("DC", [])
    if is_zh:
        span_report = (
            f"=== 段落 A 提取结构 ===\n"
            f"  DC 从属子句 ({len(dc_a)}): {dc_a}\n"
            f"  CN1 修饰语长名词块 ({len(cn_a)}): {cn_a}\n\n"
            f"=== 段落 B 提取结构 ===\n"
            f"  DC 从属子句 ({len(dc_b)}): {dc_b}\n"
            f"  CN1 修饰语长名词块 ({len(cn_b)}): {cn_b}"
        )
    else:
        span_report = (
            f"=== Passage A Extracted Structures ===\n"
            f"  DC Dependent Clauses ({len(dc_a)}): {dc_a}\n"
            f"  CN1 Modified Noun Phrases ({len(cn_a)}): {cn_a}\n\n"
            f"=== Passage B Extracted Structures ===\n"
            f"  DC Dependent Clauses ({len(dc_b)}): {dc_b}\n"
            f"  CN1 Modified Noun Phrases ({len(cn_b)}): {cn_b}"
        )
    return header, rows, span_report


def rerank_candidate_texts(
    raw_block: str,
    profile_name: str,
    include_rhythm: bool,
    lang: str = "en",
) -> tuple[str, list[list[object]]]:
    is_zh = lang == "zh"
    candidates = [c.strip() for c in raw_block.split("\n---\n") if c.strip()]
    if not candidates:
        msg = "请使用单独一行的 `---` 分隔多段候选英文文本。" if is_zh else "Separate candidate passages with `---` on its own line."
        return msg, []

    t0 = time.perf_counter()
    scorer = SyntacticAlignmentScorer(profile_name, engine=ANALYZER, include_rhythm=include_rhythm)
    ranked = scorer.rank_candidates(candidates)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    table_rows: list[list[object]] = []
    for item in ranked:
        dev = item["most_deviant_feature"]
        dev_str = f"{dev['feature']} · z={dev['z_score']:+.2f}" if dev else "N/A"
        dist_str = f"{item['rms_distance']:.2f}" if item["rms_distance"] is not None else "N/A"
        table_rows.append(
            [
                f"#{item['rank']}",
                round(item["reward"], 4),
                dist_str,
                dev_str,
                item["text"],
            ]
        )

    if is_zh:
        summary = (
            f"### 🎯 已对 **{len(ranked)}** 段候选文本按 `{profile_name}` 画像重排 · 耗时 **{elapsed_ms:.1f} ms**\n"
            f"- **最佳匹配**：第 1 名 `Reward = {ranked[0]['reward']:.3f}` · 均方根 Z 偏离度越小代表越贴合目标文风"
        )
    else:
        summary = (
            f"### 🎯 Ranked **{len(ranked)}** Candidates Against `{profile_name}` in **{elapsed_ms:.1f} ms**\n"
            f"- **Best Match**: Rank #1 with `Reward = {ranked[0]['reward']:.3f}` · Lower RMS Z-distance means closer structural fit"
        )
    return summary, table_rows


def load_sample_and_analyze(sample_idx: int, lang: str) -> tuple[str, str, list[list[object]], list[list[object]], str, str]:
    sample_text = SAMPLES[sample_idx]
    s_md, idx_rows, cnt_rows, sp_txt, tr_txt = inspect_english_text(sample_text, lang)
    return sample_text, s_md, idx_rows, cnt_rows, sp_txt, tr_txt


def toggle_language(
    current_lang: str,
    inp_val: str,
    pk_a_val: str,
    pk_b_val: str,
    cand_val: str,
    prof_val: str,
    rhythm_val: bool,
) -> tuple[Any, ...]:
    new_lang = "zh" if current_lang == "en" else "en"
    ui = UI_TEXT[new_lang]

    s_md, idx_rows, cnt_rows, sp_txt, tr_txt = inspect_english_text(inp_val, new_lang)
    pk_md, pk_rows, pk_sp = compare_two_passages(pk_a_val, pk_b_val, new_lang)
    rk_md, rk_rows = rerank_candidate_texts(cand_val, prof_val, rhythm_val, new_lang)

    return (
        new_lang,
        gr.update(value=ui["toggle_btn"]),
        ui["banner"],
        gr.update(label=ui["accordion"]),
        ui["cheatsheet"],
        gr.update(label=ui["tab1"]),
        gr.update(label=ui["inp_label"], placeholder=ui["inp_placeholder"]),
        ui["sample_hint"],
        gr.update(value=ui["sample_btns"][0]),
        gr.update(value=ui["sample_btns"][1]),
        gr.update(value=ui["sample_btns"][2]),
        gr.update(value=ui["sample_btns"][3]),
        gr.update(value=ui["analyze_btn"]),
        s_md,
        gr.update(label=ui["indices_label"], headers=ui["indices_headers"], value=idx_rows),
        gr.update(label=ui["counts_label"], headers=ui["counts_headers"], value=cnt_rows),
        gr.update(label=ui["spans_label"], value=sp_txt),
        gr.update(label=ui["trees_label"], value=tr_txt),
        gr.update(label=ui["tab2"]),
        ui["pk_intro"],
        gr.update(label=ui["pk_a_label"]),
        gr.update(label=ui["pk_b_label"]),
        gr.update(value=ui["pk_btn"]),
        pk_md,
        gr.update(label=ui["pk_tbl_label"], headers=ui["pk_headers"], value=pk_rows),
        gr.update(label=ui["pk_spans_label"], value=pk_sp),
        gr.update(label=ui["tab3"]),
        ui["rk_intro"],
        gr.update(label=ui["cand_label"]),
        gr.update(label=ui["prof_label"]),
        gr.update(label=ui["rhythm_label"]),
        gr.update(value=ui["rank_btn"]),
        rk_md,
        gr.update(label=ui["rank_tbl_label"], headers=ui["rank_headers"], value=rk_rows),
    )


CUSTOM_CSS = """
#top-bar { align-items: flex-start; justify-content: space-between; }
#lang-toggle-col { display: flex; justify-content: flex-end; align-items: flex-start; padding-top: 6px; }
#lang-toggle-btn { max-width: 68px; min-width: 56px; font-weight: 700; font-size: 15px; }
"""

EN_UI = UI_TEXT["en"]

with gr.Blocks(title="flash-l2sca v0.2.2: Syntactic Microscope & LLM Alignment") as demo:
    lang_state = gr.State("en")

    with gr.Row(elem_id="top-bar"):
        with gr.Column(scale=10):
            banner_md = gr.Markdown(value=EN_UI["banner"])
        with gr.Column(scale=1, min_width=80, elem_id="lang-toggle-col"):
            lang_btn = gr.Button(value=EN_UI["toggle_btn"], size="sm", variant="secondary", elem_id="lang-toggle-btn")

    guide_acc = gr.Accordion(label=EN_UI["accordion"], open=True)
    with guide_acc:
        cheatsheet_md = gr.Markdown(value=EN_UI["cheatsheet"])

    with gr.Tabs():
        tab1 = gr.Tab(label=EN_UI["tab1"])
        with tab1:
            inp = gr.Textbox(
                label=EN_UI["inp_label"],
                lines=4,
                value=SAMPLES[2],
                placeholder=EN_UI["inp_placeholder"],
            )
            sample_hint_md = gr.Markdown(value=EN_UI["sample_hint"])
            with gr.Row():
                sample_btn_0 = gr.Button(value=EN_UI["sample_btns"][0], size="sm")
                sample_btn_1 = gr.Button(value=EN_UI["sample_btns"][1], size="sm")
                sample_btn_2 = gr.Button(value=EN_UI["sample_btns"][2], size="sm")
                sample_btn_3 = gr.Button(value=EN_UI["sample_btns"][3], size="sm")
            analyze_btn = gr.Button(value=EN_UI["analyze_btn"], variant="primary")
            summary_out = gr.Markdown()
            indices_tbl = gr.Dataframe(
                headers=EN_UI["indices_headers"],
                label=EN_UI["indices_label"],
                interactive=False,
                wrap=True,
            )
            counts_tbl = gr.Dataframe(
                headers=EN_UI["counts_headers"],
                label=EN_UI["counts_label"],
                interactive=False,
                wrap=True,
            )
            spans_out = gr.Code(label=EN_UI["spans_label"], language=None)
            trees_out = gr.Code(label=EN_UI["trees_label"], language=None)

            analyze_btn.click(
                inspect_english_text,
                inputs=[inp, lang_state],
                outputs=[summary_out, indices_tbl, counts_tbl, spans_out, trees_out],
            )
            sample_btn_0.click(
                lambda lg: load_sample_and_analyze(0, lg),
                inputs=[lang_state],
                outputs=[inp, summary_out, indices_tbl, counts_tbl, spans_out, trees_out],
            )
            sample_btn_1.click(
                lambda lg: load_sample_and_analyze(1, lg),
                inputs=[lang_state],
                outputs=[inp, summary_out, indices_tbl, counts_tbl, spans_out, trees_out],
            )
            sample_btn_2.click(
                lambda lg: load_sample_and_analyze(2, lg),
                inputs=[lang_state],
                outputs=[inp, summary_out, indices_tbl, counts_tbl, spans_out, trees_out],
            )
            sample_btn_3.click(
                lambda lg: load_sample_and_analyze(3, lg),
                inputs=[lang_state],
                outputs=[inp, summary_out, indices_tbl, counts_tbl, spans_out, trees_out],
            )
            demo.load(
                inspect_english_text,
                inputs=[inp, lang_state],
                outputs=[summary_out, indices_tbl, counts_tbl, spans_out, trees_out],
            )

        tab2 = gr.Tab(label=EN_UI["tab2"])
        with tab2:
            pk_intro_md = gr.Markdown(value=EN_UI["pk_intro"])
            with gr.Row():
                pk_a = gr.Textbox(label=EN_UI["pk_a_label"], lines=6, value=PK_HUMAN_DEFAULT)
                pk_b = gr.Textbox(label=EN_UI["pk_b_label"], lines=6, value=PK_LLM_DEFAULT)
            pk_btn = gr.Button(value=EN_UI["pk_btn"], variant="primary")
            pk_summary = gr.Markdown()
            pk_tbl = gr.Dataframe(
                headers=EN_UI["pk_headers"],
                label=EN_UI["pk_tbl_label"],
                interactive=False,
                wrap=True,
            )
            pk_spans = gr.Code(label=EN_UI["pk_spans_label"], language=None)
            pk_btn.click(
                compare_two_passages,
                inputs=[pk_a, pk_b, lang_state],
                outputs=[pk_summary, pk_tbl, pk_spans],
            )
            demo.load(
                compare_two_passages,
                inputs=[pk_a, pk_b, lang_state],
                outputs=[pk_summary, pk_tbl, pk_spans],
            )

        tab3 = gr.Tab(label=EN_UI["tab3"])
        with tab3:
            rk_intro_md = gr.Markdown(value=EN_UI["rk_intro"])
            cand_box = gr.Textbox(label=EN_UI["cand_label"], lines=8, value=RERANK_CANDIDATES_DEFAULT)
            with gr.Row():
                prof_drop = gr.Dropdown(
                    choices=list_preset_profiles(),
                    value="hc3_human_qa",
                    label=EN_UI["prof_label"],
                )
                rhythm_chk = gr.Checkbox(value=True, label=EN_UI["rhythm_label"])
            rank_btn = gr.Button(value=EN_UI["rank_btn"], variant="primary")
            rank_summary = gr.Markdown()
            rank_tbl = gr.Dataframe(
                headers=EN_UI["rank_headers"],
                label=EN_UI["rank_tbl_label"],
                interactive=False,
                wrap=True,
            )
            rank_btn.click(
                rerank_candidate_texts,
                inputs=[cand_box, prof_drop, rhythm_chk, lang_state],
                outputs=[rank_summary, rank_tbl],
            )
            demo.load(
                rerank_candidate_texts,
                inputs=[cand_box, prof_drop, rhythm_chk, lang_state],
                outputs=[rank_summary, rank_tbl],
            )

    lang_btn.click(
        toggle_language,
        inputs=[lang_state, inp, pk_a, pk_b, cand_box, prof_drop, rhythm_chk],
        outputs=[
            lang_state,
            lang_btn,
            banner_md,
            guide_acc,
            cheatsheet_md,
            tab1,
            inp,
            sample_hint_md,
            sample_btn_0,
            sample_btn_1,
            sample_btn_2,
            sample_btn_3,
            analyze_btn,
            summary_out,
            indices_tbl,
            counts_tbl,
            spans_out,
            trees_out,
            tab2,
            pk_intro_md,
            pk_a,
            pk_b,
            pk_btn,
            pk_summary,
            pk_tbl,
            pk_spans,
            tab3,
            rk_intro_md,
            cand_box,
            prof_drop,
            rhythm_chk,
            rank_btn,
            rank_summary,
            rank_tbl,
        ],
    )


if __name__ == "__main__":
    demo.launch(css=CUSTOM_CSS)
