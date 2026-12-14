# `flash-l2sca` Complete API, Schema & CLI Reference (`v0.3.2`)

This document provides the complete technical reference for `flash-l2sca`: installation and air-gapped model caching, all 9 counts, 14 syntactic complexity indices, 13 Tregex sub-rules, 8 sentence-rhythm dispersion metrics, Python APIs across `engine`, `corpus`, `alignment`, and `scorer`, CLI flags, and methodological guardrails.

---

## 1. Installation, Model Cache Discovery & Device Selection

### 1.1 Installation

```bash
pip install -U flash-l2sca

# Optional extras
pip install "flash-l2sca[accurate]"  # transformers>=4.40.0, peft>=0.10.0
pip install "flash-l2sca[dev]"    # pytest, pytest-cov
pip install "flash-l2sca[bench]"  # scipy, matplotlib, pandas, requests
pip install "flash-l2sca[demo]"   # gradio>=4.0.0
```

- **Python**: `>= 3.10` (tested continuously on Linux Python 3.10–3.12, macOS, and Windows).
- **Core Runtime Dependencies**: `torch>=2.0.0`, `stanza>=1.8.0` and `markdown-it-py>=3.0.0,<4.0.0` (zero Java/JVM, zero desktop GUI libraries).

### 1.2 Offline & Air-Gapped Stanza Model Cache Resolution

On first use with the fast profile, `FlashL2SCA(auto_download=True)` (the default in `v0.2.2+`) automatically downloads ~390 MB of Stanza English `tokenize`, `pos`, and `constituency` weights (`ptb3-revised_charlm`). `resolve_model_dir()` searches local directories in strict priority order:

1. Explicit `model_dir` argument passed to `FlashL2SCA(model_dir=...)`
2. Environment variable `STANZA_RESOURCES_DIR`
3. Repository-local `.stanza_resources/` (when running from a source checkout)
4. Stanza's platform default cache (`stanza.resources.common.DEFAULT_MODEL_DIR`, e.g., `~/Library/Caches/stanza/<ver>/resources` on Stanza 1.15+)
5. Legacy `~/stanza_resources/`

Whenever English models are already present in the resolved directory, `flash-l2sca` automatically passes `download_method=None` to skip redundant GitHub `resources.json` HTTP checks. On air-gapped compute clusters, pre-copy the cache directory, export `STANZA_RESOURCES_DIR=/path/to/stanza_resources`, and pass `FlashL2SCA(auto_download=False)` to strictly forbid network calls.

### 1.3 Accelerator Resolution

`resolve_device(device=None)` selects the fastest available backend in order: **`mps` -> `cuda` -> `cpu`**, and sets `PYTORCH_ENABLE_MPS_FALLBACK=1` by default on macOS Apple Silicon.

### 1.4 Parser profiles and hyphen policies

`FlashL2SCA` accepts four keyword-only options after `pos_batch_size`. The defaults are `profile="fast"`, `hyphen_policy="auto"`, `pos_package=None` and `constituency_package=None`. The resolved model names and policy are available on the engine. The package exports `ParserProfile`, `HyphenPolicy` and `PROFILE_SPECS`.

| Profile | POS | Constituency | Auto policy | Parser batch (MPS / CUDA / CPU) | POS batch |
|---|---|---|---|---|---|
| fast | `combined_charlm` | `ptb3-revised_charlm` | split | 128 / 128 / 64 | 1000 |
| accurate | `combined_electra-large` | `ptb3_electra-large` | ptb_native | 32 / 64 / 16 | 500 |

Both profiles use `combined_nocharlm` for tokenization and `combined` for multiword token expansion. Explicit batch sizes and model packages override the table. For example, `FlashL2SCA(profile="accurate", constituency_package="ptb3-revised_electra-large")` changes only the constituency model. Install `flash-l2sca[accurate]` for the accurate profile or a Transformer model override. Allow for model downloads on first use. Cache detection checks the requested tokenizer, POS and constituency weight files. For offline ELECTRA runs, pre-cache the Hugging Face backbone too and set `HF_HUB_OFFLINE=1` before starting Python.

| Policy | Input to the parser | Contribution of a split *state-of-the-art* to W |
|---|---|---|
| `split` | Original Stanza tokens | 4 |
| `merge` | Original tokens and tree. Deduct excess counted parts in each sentence. | 1 |
| `ptb_native` | One rejoined token before POS tagging and parsing. The original Lu predicate excludes hyphenated leaves. | 0 |

Only adjacent ASCII alphanumeric parts joined by a single ASCII hyphen qualify. Spaces, dashes, negative signs, missing offsets and Markdown placeholders break a chain. The policy applies to classic, auto, Markdown and pre-segmented analyses. Bracketed trees already have fixed leaves and retain their original scoring rules.

Package-level `analyze_text`, `analyze` and `analyze_batch` reuse an engine per requested profile and policy. Configure resident engines at construction. `iter_corpus`, `stream_jsonl`, `make_hf_map_fn` and `results_to_dataframe` accept the same profile and policy when analyzing raw texts. An explicit engine takes precedence. Previously computed results are flattened without reanalysis.

For the local WSJ benchmark, install the bench extra and provide a directory containing `act1_gold_ptb_150.jsonl` and `act2_clean_vs_wrapped_40.jsonl`.

```bash
python benchmarks/eval_v031_ptb_accuracy.py --data-dir /path/to/results --profiles fast:split fast:merge fast:ptb_native
```

The default comparison uses cached fast models. Add `--include-accurate` to compare both ELECTRA constituency packages with `ptb_native` held fixed. Add `--offline` to require cached ELECTRA weights. The table reports word-count MAE per length tier, the mean of six positive-gold MAPEs (MLT, MLC, C/T, DC/C, CP/T and CN/T), individual CN/T and DC/C MAPEs, CN/T Spearman correlation, median absolute percentage drift relative to positive clean values and batch runtime per PTB passage. Timing excludes initialization.

Verified Apple Silicon MPS results (`N=150` unseen WSJ Sections 00–01 gold passages; `N=40` Clean vs. Markdown pairs):

| Configuration | 50w / 180w / 450w `W_MAE` | 6-Index MAPE | `CN/T` MAPE | `DC/C` MAPE | `CN/T` `ρ` | Median MD Drift | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fast:split` *(default)* | 1.22 / 4.44 / 12.48 | 6.34% | 7.34% | 4.59% | 0.9145 | 0.00% | 198 ms/doc |
| `fast:merge` | 0.62 / 2.22 / 6.70 | 5.98% | 7.34% | 4.59% | 0.9145 | 0.00% | 169 ms/doc |
| `fast:ptb_native` | 0.06 / 0.20 / 1.28 | 5.47% | 7.18% | 4.66% | 0.9166 | 0.00% | 168 ms/doc |
| `accurate:merge` | 0.62 / 2.20 / 6.62 | 2.92% | 6.03% | 1.55% | 0.9284 | 0.00% | 762 ms/doc |
| `accurate:ptb_native` | **0.06 / 0.26 / 1.28** | **2.57%** | 5.61% | **1.59%** | 0.9405 | **0.00%** | 661 ms/doc |
| `accurate:ptb3-revised` | 0.06 / 0.26 / 1.28 | 3.76% | **5.26%** | 2.46% | **0.9517** | 0.00% | 580 ms/doc |

---

## 2. Complete Metric & Diagnostic Schema

### 2.1 Nine Foundational Structural Counts (`COUNTS`)

| Code | Name | Definition & Underlying Lu (2010) Tree Rule |
| :---: | :--- | :--- |
| `W` | Words | Non-punctuation preterminal leaves matching `^[A-Z]+\$?$` excluding `()—–-` tokens |
| `S` | Sentences | Root sentence trees (`ROOT !> __`) |
| `VP` | Verb Phrases | Finite and non-finite verb phrases without double-counting stacked auxiliaries (`VP1 + VP2`) |
| `C` | Clauses | Finite clauses (`S\|SINV\|SQ` headed by finite verb/modal or imperatives) plus root fragments (`C1 + C2`) |
| `T` | T-units | Minimal terminable units: main clause plus all attached subordinate clauses (`T1 + T2`) |
| `DC` | Dependent Clauses | Subordinate clauses (`SBAR < C1`) |
| `CT` | Complex T-units | T-units dominating at least one dependent clause (`T1 << DC`) |
| `CP` | Coordinate Phrases | Phrase-level coordination (`ADJP\|ADVP\|NP\|VP < CC`) |
| `CN` | Complex Nominals | Modified maximal NPs, nominal clauses, and gerund/infinitive subjects (`CN1 + CN2 + CN3`) |

### 2.2 Fourteen Syntactic Complexity Indices (`INDICES` & `SYNTAX_GROUPS`)

| Dimension (`SYNTAX_GROUPS`) | Index | Formula | Interpretation |
| :--- | :---: | :---: | :--- |
| `unit_length` | `MLS` | `W / S` | Mean length of sentence |
| | `MLT` | `W / T` | Mean length of T-unit (immune to `and`-chained independent clauses) |
| | `MLC` | `W / C` | Mean length of clause (intra-clause phrasal compression) |
| `sentence_structure` | `C/S` | `C / S` | Clauses per sentence |
| | `T/S` | `T / S` | T-units per sentence (sentence-level coordination index) |
| | `C/T` | `C / T` | Clauses per T-unit |
| | `VP/T` | `VP / T` | Verb phrases per T-unit |
| `subordination` | `DC/C` | `DC / C` | Dependent clauses per clause (`[0, 1]`) |
| | `DC/T` | `DC / T` | Dependent clauses per T-unit |
| | `CT/T` | `CT / T` | Complex T-units per T-unit (`[0, 1]`) |
| `coordination` | `CP/T` | `CP / T` | Coordinate phrases per T-unit |
| | `CP/C` | `CP / C` | Coordinate phrases per clause |
| `complex_nominals` | `CN/T` | `CN / T` | Complex nominals per T-unit |
| | `CN/C` | `CN / C` | Complex nominals per clause |

- **Zero-Denominator Safety**: If any denominator is `0`, `res.indices[k]` returns `None` and `res.missing_reasons[k]` records `"zero_denominator_<DEN>"` (never raising `ZeroDivisionError`).

### 2.3 Sub-Rule Diagnostics (`include_subcounts=True`) & Spans (`include_spans=True`)

- `res.subcounts` exposes all 14 sub-pattern counts (`W, S, VP1, VP2, C1, C2, T1, T2, DC, CT, CP, CN1, CN2, CN3`; `EXTRA_SUBCOUNT_COLUMNS` lists the 9 sub-rules `VP1..CN3`).
- `res.spans` returns detokenized surface strings matched by each top-level construct (`VP, C, T, DC, CT, CP, CN`).
- Enabling **both** `include_spans=True` and `include_subcounts=True` additionally populates `res.subspans` (`CN1` vs `CN2` vs `CN3`, etc.).

### 2.4 Inter-Sentence Rhythm Dispersion (`include_sentences=True`)

Populates `res.sentences` (per-sentence counts/indices) and `res.sentence_dispersion` (`DISPERSION_KEYS`):
- `W_std`: Sample standard deviation of per-sentence word counts (`0.0` when `S <= 1`)
- `W_cv`: Coefficient of variation `W_std / mean(W)` capturing sentence-length burstiness / cadence
- `MLT_std`, `MLC_std`, `C/T_std`, `DC/C_std`, `CP/T_std`, `CN/T_std`: Per-sentence index standard deviations

---

## 3. Python API Reference

### 3.1 Top-Level Convenience Functions

```python
from flash_l2sca import analyze_text, analyze_batch, describe_measure

doc_dict = analyze_text(
    "I went home because I was tired.",
    include_subcounts=True,
    include_spans=True,
    include_sentences=True,
)
batch_dicts = analyze_batch(["First text.", "Second text."], include_sentences=True)
print(describe_measure("CN/T"))
```

### 3.2 Resident Batched Engine (`FlashL2SCA`)

```python
from flash_l2sca import FlashL2SCA

sca = FlashL2SCA(
    profile="fast",
    hyphen_policy="auto",
    device=None,             # None -> mps -> cuda -> cpu
    batch_size=None,         # None -> 128 on cuda/mps, 64 on cpu
    model_dir=None,          # Optional local Stanza directory
    auto_download=True,      # Auto-download English models on first run; pass False on air-gapped nodes
    max_chunk_sentences=512,
    pos_batch_size=None,     # None -> 1000
)

res = sca.analyze_text("Short hook. When fuel prices jump, supermarkets pass higher costs to families.", include_sentences=True)
results = sca.analyze_batch(["Passage A.", "Passage B."], include_subcounts=True, include_sentences=True)
preseg = sca.analyze_sentences_batch([["Sent 1.", "Sent 2 because reason."]], include_sentences=True)
ct_scores = sca.score_batch_ct(["I went home, and I slept.", "I went home because I was tired."])  # [1.0, 2.0]
```

### 3.3 `AnalysisResult` Dataclass Contract

```python
@dataclass(slots=True)
class AnalysisResult:
    status: str                                  # "ok" or "missing"
    counts: dict[str, int] | None
    indices: dict[str, float | None] | None
    missing_reasons: dict[str, str]
    reason: str | None                           # Populated when status == "missing"
    subcounts: dict[str, int] | None
    trees: list[str] | None
    spans: dict[str, list[str]] | None
    subspans: dict[str, list[str]] | None
    sentences: list[dict[str, Any]] | None
    sentence_dispersion: dict[str, float] | None
    fragment_count: int = 0
    frag_rate: float = 0.0
    placeholder_count: int = 0

    def to_dict(self) -> dict[str, Any]: ...
```

### 3.4 Offline Bracketed-Tree Engine (Zero Stanza / Zero GPU)

```python
from flash_l2sca import analyze_bracketed_trees, explain_tree_matches, parse_bracketed_tree

tree_str = "(ROOT (S (NP (PRP I)) (VP (VBD slept)) (. .)))"
res = analyze_bracketed_trees([tree_str], include_subcounts=True, include_spans=True)
matches = explain_tree_matches(parse_bracketed_tree(tree_str))
```

### 3.5 Corpus Streaming, Resumable `.jsonl`, DataFrames & HuggingFace Datasets (`corpus.py`)

```python
from flash_l2sca import iter_corpus, stream_jsonl, results_to_records, results_to_dataframe, make_hf_map_fn

for doc_id, res in iter_corpus(items, engine=sca, chunk_size=512, include_sentences=True, progress=True):
    pass

stats = stream_jsonl(
    "rollouts.jsonl",
    "annotated_rollouts.jsonl",
    engine=sca,
    text_key="text",
    id_key="id",
    chunk_size=512,
    resume=True,             # Skips IDs already present in output JSONL
    include_subcounts=True,
    include_sentences=True,
    progress=True,
)

rows = results_to_records(results, doc_ids=ids, include_subcounts=True, include_dispersion=True)
df = results_to_dataframe(results, doc_ids=ids, backend="pandas")  # or backend="polars"
hf_ds = hf_ds.map(make_hf_map_fn(engine=sca, text_column="response", include_rhythm=True), batched=True, batch_size=512)
```

### 3.6 Syntactic Profile Alignment, Best-of-N, TRL GRPO Rewards & Judge Debiasing (`alignment.py`)

```python
from flash_l2sca import (
    SyntacticProfile,
    SyntacticAlignmentScorer,
    list_preset_profiles,
    get_preset_profile,
    rank_candidates,
    compare_corpora,
    debias_scores,
)

# 1) Built-in profiles: "hc3_human_qa" (Stanza-calibrated), "lu2011_weccl_level1..3" (legacy PCFG benchmarks)
print(list_preset_profiles())
custom_profile = SyntacticProfile.from_results(ref_results, name="custom_target", include_rhythm=True)

# 2) Best-of-N reranking & HuggingFace TRL GRPOTrainer reward adapter
scorer = SyntacticAlignmentScorer("hc3_human_qa", engine=sca, include_rhythm=True, temperature=1.0)
ranked = scorer.rank_candidates([cand_1, cand_2, cand_3])
rewards = scorer.trl_reward_func([[{"role": "assistant", "content": "Clear explanation."}]])

# 3) Corpus-level syntactic divergence report (Cohen's d, mean diff)
diff_report = compare_corpora(human_results, llm_results, reference_label="human", candidate_label="llm")

# 4) Pointwise OR pairwise (`baseline_results`) judge confounder residualization
pointwise_deb = debias_scores(raw_scores, cand_results, confounders=("W", "CN/T", "MLC", "DC/C"))
pairwise_deb = debias_scores(
    raw_win_probs,
    cand_results,
    baseline_results=base_results,  # Pairwise feature deltas (cand - base) for AlpacaEval / Arena
    confounders=("W", "CN/T", "CP/T", "DC/C", "MLC", "W_cv"),
)
```

### 3.7 Markdown-aware analysis

`analyze_text` (alias `analyze`) and `analyze_batch` accept `mode="classic"` and `md_config=None` on the resident engine and at package level. Package functions return dictionaries. Engine methods return objects.

| Mode | Input and result |
|---|---|
| `classic` | Raw text and the existing `AnalysisResult` schema. |
| `markdown` | Cleaned Markdown and a `MarkdownAnalysisResult` with `mode_used="markdown"`. |
| `auto` | Per-document detection, including emphasis. Returns `auto_markdown` or `auto_classic`. Plain text uses its original input and shares its body result with combined. |

**Model-free inspection.** Import `inspect_markdown(text, config=None)` or `inspect_markdown_batch(texts, config=None)` directly from `flash_l2sca`. Neither loads Torch or Stanza. Each `MarkdownInspection` provides `markdown_detected`, `body_units`, `list_units`, `table_units`, `leadin_labels`, `features`, estimated `coverage`, `reliability_preview`, `flags_preview` and `warnings`. Preview coverage reports `body_words_est`, `list_words_est`, `table_prose_words_est`, `excluded_words`, `total_raw_words` and `body_share_est`. Fragment rates require parsing.

**Configuration.** `MarkdownConfig` is immutable and supports `to_dict()` and `from_dict(payload)`.

| Option | Default | Effect |
|---|---|---|
| `inline_policy` | `"smart_placeholder"` | Keep simple code identifiers and link labels. Replace other inline code, math and exposed URLs with alphabetic tokens. Use `"drop"` to remove them or `"unwrap_all"` to keep their content. |
| `strip_leadins` | `True` | Remove short emphasized labels with a colon or dash when at least three words follow. |
| `strip_thinking_blocks` | `True` | Exclude paired think and thinking tags and their contents outside fences. |
| `extract_table_prose` | `False` | Route data cells ending in sentence punctuation with at least eight non-placeholder words to a separate `table_prose` layer. |
| `isolate_list_items` | `True` | Tokenize each item independently. Disabling this joins adjacent items within each list. |
| `count_placeholders_in_W` | `False` | Exclude placeholder leaves from sentence and document lengths and discard zero-word sentences. Set to true to count the leaves. |
| `repair_imperatives` | `True` | Repair punctuated (`.` / `!`) `VB`-initial subjectless imperatives that Stanza brackets under `NP`/`FRAG` (`C1 == 0`) into root `S -> VP` clauses while leaving unpunctuated or `JJ`/`NN`-initial noun fragments untouched. |
| `primary_stratum` | `"body"` | Choose `"combined"` for body plus lists or `"body_or_list"` for a warned fallback when only list text is available. |
| `min_prose_words` | `30` | Flag shorter nonempty bodies. |
| `max_fragment_rate` | `0.30` | Flag higher rates in the primary layer, using combined if the primary is missing. |
| `min_prose_share` | `0.25` | Flag lower body shares when content is present. |
| `simpson_mlt_warn_diff` | `1.5` | Warn when lists contribute words and the absolute MLT shift reaches this threshold. |

**Results.** `MarkdownAnalysisResult` inherits `AnalysisResult`. Its top-level fields mirror `primary`, selected by `primary_stratum_used`. A missing body yields `no_body_prose` when other text is analyzable and `no_analyzable_words` when none remains. `strata` contains `body`, `list`, `combined` and optionally `table_prose`. The engine deduplicates units by route and SHA-256 within each batch. It concatenates body and list sentence records, renumbers them, sums subcounts and recomputes indices and dispersion without parsing again. Tables stay separate. The serialized result includes `markdown_config`, `strata`, `diagnostics` and both mode and primary selections. Serialization flags apply to every layer.

Each layer exposes `fragment_count`, `frag_rate` and `placeholder_count` on the Python object. A fragment has `C1 == 0` before any optional count floor, even if a root FRAG contributes a T-unit. When `repair_imperatives=True` (the default), Markdown mode repairs `VB`-initial subjectless imperatives that Stanza brackets under `NP`/`FRAG` (`C1 == 0`) into `S -> VP` before counting; affected sentence records carry `imperative_repaired=True`. Sentence text and spans display `<CodeExpr>`, `<MathExpr>` and `<WebLink>`. Trees retain parser tokens.

**Diagnostics.** `MarkdownDiagnostics.coverage` uses parsed body and list word counts, estimated excluded words, and their sum as `total_content_words`. The body share divides body words by this total with a denominator floor of one. Coverage also includes table words, placeholder hits, lengths with placeholders and total analyzed body plus list words. The first applicable flag determines reliability in order of `no_prose`, `low_prose`, `fragment_heavy`, `low_prose_share`, then `ok`. All applicable flags and readable warnings remain available. `simpson_shift` reports combined minus body for MLS, MLT and C/T, with undefined differences set to `None`. `simpson_shift_warning` indicates sensitivity to mixing.

Both inspection and diagnostics expose 13 integer features. Prefix any of `headings`, `list_items`, `tables`, `code_blocks`, `math_blocks`, `blockquotes`, `hr`, `thinking_blocks`, `inline_code`, `inline_math`, `links`, `leadins`, `placeholders` with `md_` for use in `debias_scores`. Other covariates include `md_body_share`, `md_excluded_words`, `md_total_content_words`, `md_frag_rate_body`, `md_frag_rate_list`, `md_frag_rate_combined` and `md_list_density` (items per 100 content words). Diagnostics-only fits include list-only samples. The `stratum` argument selects `primary` (default), `body`, `list` or `combined` for syntactic features on both sides of paired comparisons.

```python
from flash_l2sca import MarkdownConfig, debias_scores, results_to_dataframe

cfg = MarkdownConfig(extract_table_prose=True)
rows = sca.analyze_batch(texts, mode="auto", md_config=cfg)
frame = results_to_dataframe(rows, include_markdown_diagnostics=True)
fit = debias_scores(scores, rows, stratum="combined", confounders=("W", "md_list_items", "CP/T"))
```

`iter_corpus`, `stream_jsonl` and `make_hf_map_fn` accept `mode` and `md_config`. JSONL preserves the nested result. Set `include_markdown_diagnostics=True` on `results_to_records`, `results_to_dataframe` or `make_hf_map_fn` to add the same columns as CSV with `--md-diagnostics`. These are `mode_used`, `reliability`, `body_share`, `frag_rate_body`, `frag_rate_list`, `simpson_mlt_shift`, `md_headings`, `md_list_items`, `md_tables`, `md_code_blocks`, `md_math_blocks` and `md_leadins`.

---

## 4. Command-Line Interface (`flash-l2sca`)

```bash
flash-l2sca --text "Although it rained heavily, the students arrived on time."
flash-l2sca ./essays_dir/ --format csv --subcounts --progress -o l2sca_scores.csv
flash-l2sca rollouts.jsonl --format jsonl --subcounts --sentences --progress -o annotated.jsonl
```

Flags: `--text/-t`, `--output/-o`, `--format {json,csv,jsonl}`, `--device {mps,cuda,cpu}`, `--batch-size`, `--chunk-size`, `--subcounts`, `--spans`, `--sentences`, `--trees`, `--progress`, `--profile {fast,accurate}`, `--hyphen-policy {auto,split,merge,ptb_native}`, `--mode {classic,markdown,auto}`, `--primary-stratum {body,combined,body_or_list}`, `--md-diagnostics`.

---

## 5. Methodological Notes & Integration Best Practices

1. **Do Not Mix Parser Generations**: `flash-l2sca` uses Stanford Stanza's neural constituency parser (`ptb3-revised_charlm`) rather than the 2003 Java PCFG parser. Keep a single parser fixed across all conditions in an experiment. Note that preset profiles `lu2011_weccl_level1..3` report historical Lu (2011) PCFG statistics as pedagogical anchors; for controlled Stanza-based alignment, use `"hc3_human_qa"` or fit custom targets via `SyntacticProfile.from_results()`.
2. **In-Sample Linear Orthogonalization in `debias_scores()`**: `debias_scores()` performs in-sample ridge/OLS residualization (`mean(y) + e`), which guarantees near-zero in-sample linear correlation with specified confounders while preserving the exact mean score. On bounded `[0, 1]` probabilities, unconstrained linear residuals for extreme outliers may occasionally step slightly outside `[0, 1]`.
3. **Reuse One `FlashL2SCA` Instance**: Instantiate `FlashL2SCA()` once outside loops and pass batches of 128–512 passages to maximize cross-document length-bucketing throughput.
4. **Filter Non-Prose & Single-Sentence Items When Studying Rhythm**: Code-only or punctuation-only inputs safely return `status="missing"`. Single-sentence passages (`S == 1`) deterministically have `W_cv == 0.0`; filter to multi-sentence English prose (`S >= 2`) when analyzing sentence-length dispersion.
