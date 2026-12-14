"""Model-free Markdown routing and coverage diagnostics."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any, Literal

from markdown_it import MarkdownIt
from markdown_it.rules_inline import StateInline
from markdown_it.token import Token

InlinePolicy = Literal["smart_placeholder", "drop", "unwrap_all"]
PrimaryStratum = Literal["body", "combined", "body_or_list"]
AnalysisMode = Literal["classic", "markdown", "auto"]
ReliabilityLevel = Literal["ok", "no_prose", "low_prose", "fragment_heavy", "low_prose_share"]

SENTINEL_CODE = "Zxcodeplaceholder"
SENTINEL_MATH = "Zxmathplaceholder"
SENTINEL_LINK = "Zxlinkplaceholder"
ALL_SENTINELS: frozenset[str] = frozenset({SENTINEL_CODE, SENTINEL_MATH, SENTINEL_LINK})


SENTINEL_DISPLAY_MAP: dict[str, str] = {
    SENTINEL_CODE: "<CodeExpr>",
    SENTINEL_MATH: "<MathExpr>",
    SENTINEL_LINK: "<WebLink>",
}


@dataclass(frozen=True, slots=True)
class MarkdownConfig:
    """Routing, inline repair, and reliability thresholds for English Markdown."""

    inline_policy: InlinePolicy = "smart_placeholder"
    strip_leadins: bool = True
    strip_thinking_blocks: bool = True
    extract_table_prose: bool = False
    isolate_list_items: bool = True
    count_placeholders_in_W: bool = False
    repair_imperatives: bool = True
    primary_stratum: PrimaryStratum = "body"

    min_prose_words: int = 30
    max_fragment_rate: float = 0.30
    min_prose_share: float = 0.25
    simpson_mlt_warn_diff: float = 1.5

    def __post_init__(self) -> None:
        if self.inline_policy not in ("smart_placeholder", "drop", "unwrap_all"):
            raise ValueError(f"Invalid inline_policy: {self.inline_policy!r}")
        if self.primary_stratum not in ("body", "combined", "body_or_list"):
            raise ValueError(f"Invalid primary_stratum: {self.primary_stratum!r}")
        if self.min_prose_words < 0:
            raise ValueError("min_prose_words must be >= 0")
        if not (0.0 <= self.max_fragment_rate <= 1.0):
            raise ValueError("max_fragment_rate must be in [0.0, 1.0]")
        if not (0.0 <= self.min_prose_share <= 1.0):
            raise ValueError("min_prose_share must be in [0.0, 1.0]")
        if self.simpson_mlt_warn_diff < 0.0:
            raise ValueError("simpson_mlt_warn_diff must be >= 0.0")
        if not isinstance(self.repair_imperatives, bool):
            raise ValueError("repair_imperatives must be a bool")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MarkdownConfig:
        return cls(**payload)


@dataclass(slots=True)
class MarkdownInspection:
    """Cleaned parser units and pre-tokenization word estimates."""

    markdown_detected: bool
    features: dict[str, int]
    coverage: dict[str, int | float]
    leadin_labels: list[str]
    body_units: list[str]
    list_units: list[str]
    table_units: list[str]
    reliability_preview: ReliabilityLevel
    flags_preview: tuple[str, ...]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MarkdownDiagnostics:
    """Post-parse coverage, fragment rates, and sensitivity to list mixing."""

    markdown_detected: bool
    features: dict[str, int]
    leadin_labels: list[str]
    coverage: dict[str, int | float]

    frag_rate_body: float
    frag_rate_list: float
    frag_rate_combined: float
    fragment_count_body: int
    fragment_count_list: int
    simpson_shift: dict[str, float | None]
    simpson_shift_warning: bool
    reliability: ReliabilityLevel
    flags: tuple[str, ...]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_FEATURES = (
    "headings",
    "list_items",
    "tables",
    "code_blocks",
    "math_blocks",
    "blockquotes",
    "hr",
    "thinking_blocks",
    "inline_code",
    "inline_math",
    "links",
    "leadins",
    "placeholders",
)
_WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})[^\n]*\n", re.MULTILINE)
_ICODE = re.compile(r"(?<!\x60)(\x60+)(?!\x60)(?:(?!\n[ \t]*\n)[\s\S])+?(?<!\x60)\1(?!\x60)")
_THINK = re.compile(r"<(thinking|think)>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
_BLOCK = re.compile(
    r"^[ \t]*\$\$((?:(?!\$\$).)+?)\$\$[ \t]*$|\\\[(.+?)\\\]|"
    r"\\begin\{((?:equation|align|gather|multline|eqnarray)\*?)\}(.+?)\\end\{\3\}",
    re.MULTILINE | re.DOTALL,
)
_MARKER = "<!--FLASH_L2SCA_MATH_BLOCK-->"
_URL = re.compile(r"https?://[^\s<>\]]+")
_FORMULA = re.compile(r"\\\((.+?)\\\)|\$\$(.+?)\$\$|(?<![\\$])\$(?!\s)([^$\n]+?)(?<![\\\s])\$(?!\d)")


def _words(text: str) -> int:
    return sum(word not in ALL_SENTINELS for word in _WORD.findall(text))


def _prepare(text: str, cfg: MarkdownConfig, features: dict[str, int]) -> tuple[str, int]:
    """Scan left-to-right so fenced/inline code shields contents while external think/math blocks are isolated."""
    parts: list[str] = []
    excluded = 0
    pos = 0
    n = len(text)
    while pos < n:
        candidates: list[tuple[int, str, re.Match[str]]] = []
        if m_fence := _FENCE.search(text, pos):
            candidates.append((m_fence.start(), "fence", m_fence))
        if m_icode := _ICODE.search(text, pos):
            candidates.append((m_icode.start(), "icode", m_icode))
        if cfg.strip_thinking_blocks and (m_think := _THINK.search(text, pos)):
            candidates.append((m_think.start(), "think", m_think))
        if m_block := _BLOCK.search(text, pos):
            candidates.append((m_block.start(), "math", m_block))
        if not candidates:
            parts.append(text[pos:])
            break
        start, kind, match = min(candidates, key=lambda item: item[0])
        if start > pos:
            parts.append(text[pos:start])
        if kind == "fence":
            mark = match[1]
            end = re.compile(r"^ {0,3}" + mark + mark[0] + r"*[ \t]*$", re.MULTILINE).search(text, match.end())
            stop = end.end() if end else n
            parts.append(text[start:stop])
            pos = stop
        elif kind == "icode":
            parts.append(match[0])
            pos = match.end()
        elif kind == "think":
            features["thinking_blocks"] += 1
            excluded += _words(match[2])
            parts.append("\n\n")
            pos = match.end()
        else:
            features["math_blocks"] += 1
            inner = match[1] or match[2] or match[4]
            excluded += _words(inner)
            parts.append(f"\n\n{_MARKER}\n\n")
            pos = match.end()
    return "".join(parts), excluded


def is_likely_math_span(inner: str) -> bool:
    if not inner[:1].isdigit():
        return True
    if re.fullmatch(r"\d+(?:[.,]\d+)?%?", inner):
        return True
    return bool(re.search(r"[=+*/^_\\{}<>]| - ", inner))


def _math_rule(state: StateInline, silent: bool) -> bool:
    # Capture delimiters before CommonMark consumes backslashes or parses underscores.
    match = _FORMULA.match(state.src, state.pos, state.posMax)
    if not match or (match[3] and not is_likely_math_span(match[3])):
        return False
    if not silent:
        state.push("math_inline", "", 0).content = match[0]
    state.pos = match.end()
    return True


MD_PARSER = MarkdownIt("commonmark").enable(["table", "strikethrough"])
MD_PARSER.inline.ruler.before("escape", "math_inline", _math_rule)


def _rest_word_slots(tokens: list[Token], cfg: MarkdownConfig) -> int:
    slots = 0
    for t in tokens:
        if t.type == "text":
            slots += _words(_URL.sub(" " if cfg.inline_policy == "drop" else " link ", t.content))
        elif t.type in ("code_inline", "math_inline") and t.content.strip():
            if cfg.inline_policy == "unwrap_all":
                slots += max(1, _words(t.content))
            elif cfg.inline_policy != "drop":
                slots += 1
        elif t.type == "image" and t.children:
            slots += _rest_word_slots(t.children, cfg)
    return slots


def _leadin(children: list[Token], cfg: MarkdownConfig) -> tuple[str, list[Token]]:
    start = next((i for i, t in enumerate(children) if t.type != "text" or t.content.strip()), len(children))
    if start == len(children) or children[start].type not in ("strong_open", "em_open"):
        return "", children
    first = children[start]
    end = next(
        i for i, t in enumerate(children) if i > start and t.level == first.level and t.tag == first.tag
    )
    raw = "".join("\n" if t.type.endswith("break") else t.content for t in children[start + 1 : end]).strip()
    label = raw.rstrip(":：").strip()
    if "\n" in raw or not 1 <= len(re.findall(r"\w+", label)) <= 6:
        return "", children
    rest = children[end + 1 :]
    if not raw.endswith((":", "：")):
        if not rest or rest[0].type != "text":
            return "", children
        sep = re.match(r"\s*[:：—–]| - ", rest[0].content)
        if not sep:
            return "", children
        rest[0] = rest[0].copy(content=rest[0].content[sep.end() :])
    if _rest_word_slots(rest, cfg) < 3:
        return "", children
    return label, rest


def clean_inline_token(token: Token, cfg: MarkdownConfig, features: dict[str, int], labels: list[str]) -> str:
    children = token.children or []
    if cfg.strip_leadins:
        label, children = _leadin(children, cfg)
        if label:
            labels.append(label)
            features["leadins"] += 1

    def replace(raw: str, sentinel: str) -> str:
        if cfg.inline_policy == "drop":
            return " "
        if cfg.inline_policy == "unwrap_all":
            return raw
        features["placeholders"] += 1
        return f" {sentinel} "

    def url(match: re.Match) -> str:
        raw = match[0]
        end = len(raw)
        excess = raw.count(")") - raw.count("(")
        while end and (raw[end - 1] in ".,;:!?" or (raw[end - 1] == ")" and excess > 0)):
            end -= 1
            excess -= int(raw[end] == ")")
        features["links"] += 1
        return replace(raw[:end], SENTINEL_LINK).rstrip() + raw[end:]

    def render(nodes: list[Token]) -> str:
        out = []
        i = 0
        while i < len(nodes):
            t = nodes[i]
            i += 1
            if t.type == "link_open":
                features["links"] += 1
                end = next(j for j in range(i, len(nodes)) if nodes[j].type == "link_close")
                anchor = "".join(x.content for x in nodes[i:end]).strip()
                out.append(
                    replace(anchor, SENTINEL_LINK)
                    if re.fullmatch(r"https?://\S+", anchor)
                    else render(nodes[i:end])
                )
                i = end + 1
            elif t.type == "image":
                out.append(render(t.children or []))
            elif t.type == "code_inline":
                features["inline_code"] += 1
                raw = t.content.strip()
                if cfg.inline_policy == "smart_placeholder" and re.fullmatch(
                    r"[A-Za-z][A-Za-z0-9]{0,24}", raw
                ):
                    out.append(raw)
                else:
                    out.append(replace(raw, SENTINEL_CODE))
            elif t.type == "math_inline":
                features["inline_math"] += 1
                out.append(replace(t.content, SENTINEL_MATH))
            elif t.type in ("softbreak", "hardbreak") or (
                t.type == "html_inline" and re.match(r"<br\b", t.content, re.IGNORECASE)
            ):
                out.append(" ")
            elif t.type == "text":
                out.append(_URL.sub(url, t.content))
        return "".join(out)

    compact = " ".join(render(children).split())
    compact = re.sub(r"([(\[])\s+", r"\1", compact)
    return re.sub(r"\s+([.,;:!?\])])", r"\1", compact)


def reliability_flags(
    cfg: MarkdownConfig, body: int, total: int, frag_rate: float = 0.0
) -> tuple[ReliabilityLevel, tuple[str, ...], list[str]]:
    flags: list[ReliabilityLevel] = []
    warnings = []
    if not body:
        flags.append("no_prose")
        warnings.append("No analyzable body prose.")
    elif body < cfg.min_prose_words:
        flags.append("low_prose")
        warnings.append(f"Only {body} body words, below the minimum of {cfg.min_prose_words}.")
    if frag_rate > cfg.max_fragment_rate:
        flags.append("fragment_heavy")
        warnings.append(f"Fragment rate {frag_rate:.1%} exceeds {cfg.max_fragment_rate:.1%}.")
    if total and body / total < cfg.min_prose_share:
        flags.append("low_prose_share")
        warnings.append(f"Body prose accounts for only {body / total:.1%} of content.")
    return flags[0] if flags else "ok", tuple(flags), warnings


def inspect_markdown(text: str, config: MarkdownConfig | None = None) -> MarkdownInspection:
    """Route Markdown to independent body, list and optional table units."""
    cfg = config or MarkdownConfig()
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    features = dict.fromkeys(_FEATURES, 0)
    prepared, excluded = _prepare(raw, cfg, features)
    labels: list[str] = []
    body: list[str] = []
    tables: list[str] = []
    groups: list[list[list[str]]] = []
    stack: list[list[str]] = []
    heading = table = cell = 0
    emphasis = False
    for token in MD_PARSER.parse(prepared):
        kind = token.type
        if kind in ("heading_open", "heading_close"):
            heading += token.nesting
            features["headings"] += int(token.nesting > 0)
        elif kind in ("table_open", "table_close"):
            table += token.nesting
            features["tables"] += int(token.nesting > 0)
        elif kind in ("td_open", "td_close"):
            cell += token.nesting
        elif kind in ("fence", "code_block"):
            features["code_blocks"] += 1
            excluded += _words(token.content)
        elif kind == "html_block":
            if token.content.strip() != _MARKER:
                excluded += _words(token.content)
        elif kind == "hr":
            features["hr"] += 1
        elif kind == "blockquote_open":
            features["blockquotes"] += 1
        elif kind in ("bullet_list_open", "ordered_list_open") and not stack:
            groups.append([])
        elif kind == "list_item_open":
            # Reserve the parent's position but only route direct paragraphs to it.
            stack.append([])
            groups[-1].append(stack[-1])
        elif kind == "list_item_close":
            features["list_items"] += int(bool(stack.pop()))
        elif kind == "inline":
            if heading or table:
                if cell and cfg.extract_table_prose:
                    local = features.copy()
                    cell_labels: list[str] = []
                    unit = clean_inline_token(token, cfg, local, cell_labels)
                    if _words(unit) >= 8 and unit.endswith((".", "!", "?")):
                        tables.append(unit)
                        features.update(local)
                        labels.extend(cell_labels)
                        continue
                excluded += _words(token.content)
                continue
            emphasis |= any(t.type in ("strong_open", "em_open", "s_open") for t in token.children or [])
            unit = clean_inline_token(token, cfg, features, labels)
            if unit:
                (stack[-1] if stack else body).append(unit)

    items: list[str] = []
    for group in groups:
        units = ["\n\n".join(bucket) for bucket in group if bucket]
        if units:
            items.extend(units if cfg.isolate_list_items else ["\n".join(units)])
    b, list_words, t = (_words(" ".join(units)) for units in (body, items, tables))
    total = b + list_words + t + excluded
    coverage = {
        "body_words_est": b,
        "list_words_est": list_words,
        "table_prose_words_est": t,
        "excluded_words": excluded,
        "total_raw_words": _words(raw),
        "body_share_est": b / max(1, total),
    }
    detected = emphasis or any(v for k, v in features.items() if k != "placeholders")
    return MarkdownInspection(
        detected, features, coverage, labels, body, items, tables, *reliability_flags(cfg, b, total)
    )


def inspect_markdown_batch(
    texts: Iterable[str], config: MarkdownConfig | None = None
) -> list[MarkdownInspection]:
    cfg = config or MarkdownConfig()
    return [inspect_markdown(text, cfg) for text in texts]
