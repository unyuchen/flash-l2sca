# flash-l2sca

**Zero-Java, GPU/MPS-Batched Python Implementation of Lu (2010)'s Syntactic Complexity Analyzer Powered by Stanford Stanza**

[![Tests](https://github.com/unyuchen/flash-l2sca/actions/workflows/ci.yml/badge.svg)](https://github.com/unyuchen/flash-l2sca/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/flash-l2sca.svg)](https://pypi.org/project/flash-l2sca/)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](https://github.com/unyuchen/flash-l2sca/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://github.com/unyuchen/flash-l2sca/blob/main/pyproject.toml)
[![Backend: PyTorch + Stanza](https://img.shields.io/badge/Backend-PyTorch%20%2B%20Stanza-orange.svg)](https://stanfordnlp.github.io/stanza/)

> **Documentation**: [Full API & CLI Reference](docs/API_REFERENCE.md) · [13-Model AlpacaEval 2.0 Report](docs/alpacaeval2_13models_report.md) · [JOSS Manuscript](paper/paper.md) · [Contributing](CONTRIBUTING.md)

`flash-l2sca` is a clean-room **MIT-licensed** pure-Python toolkit that computes all **9 foundational structural counts**, **14 syntactic complexity indices**, **13 Tregex sub-rule diagnostics**, and **sentence-rhythm dispersion metrics** based on **Xiaofei Lu's (2010) L2 Syntactic Complexity Analyzer (L2SCA)**—without Java, `JPype`, subprocess spawning, or temporary disk files.

Designed for **high-throughput corpus linguistics, LLM stylistic alignment, Best-of-N reranking, and RLHF / GRPO verifiable rewards**, `flash-l2sca` in the default fast profile keeps a single neural constituency pipeline resident on the accelerator (~390 MB of model weights; **1.13 GB peak on CUDA** during 200-document batches) and processes **200 multi-sentence passages in 4.00 s on an NVIDIA L4, 4.61 s on an Apple M5 laptop, and 4.75 s on a free Colab Tesla T4 (184×–519× faster than per-document subprocess invocation)**.

![From 41 Minutes to 4 Seconds: 200-Document Parsing Throughput](https://raw.githubusercontent.com/unyuchen/flash-l2sca/main/benchmarks/results/fig1_ablation_speedup.png)

---

## Key Features

- **100% Zero-Java & Minimal Dependencies**: Uses `torch`, `stanza` and `markdown-it-py` 3.x. No JVM installation, no legacy `.jar` classpaths, and no desktop GUI dependencies (`PyQt5` / `PyInstaller`) that break headless Linux servers.
- **Exact Lu (2010) Tree-Pattern Parity (`r = 1.0000`, `MAE = 0`)**: Translates all 12 original Penn Treebank Tregex sub-patterns and **Collins (1999)** head-percolation rules (`<#`) into composable `O(N)` Python tree predicates (`~23,700 trees/sec`, `42 µs/tree`)—verified with **0 discrepancies across 164 sentences (840 index pairs)** on identical Stanza constituency trees.
- **Hybrid CPU-GPU Length-Bucketed Batching**: Pairs fast CPU `bulk_process` tokenization (`14.2×` faster than GPU character tokenization) with cross-document sentence flattening and word-length-sorted GPU/MPS micro-batching (`pos_batch_size=1000`, `batch_size=128`), cutting rectangular `<PAD>` token waste by **84.3%** (`8,223 -> 1,291` pad tokens) with **zero parse-tree drift**.
- **Modest Accelerator Footprint**: ~390 MB of resident model weights, with a **1.13 GB CUDA peak** on 200-document batches (7.6% of a free 15 GB Colab T4 and 5.0% of a 22 GB L4), co-residing effortlessly alongside an LLM or reward model.
- **Fine-Grained Interpretability & Sentence Rhythm (`W_cv`)**: Optionally extracts all 13 Tregex sub-rule breakdowns (`include_subcounts=True`), detokenized surface spans for qualitative inspection (`include_spans=True`), and per-sentence complexity trajectories with length-burstiness dispersion (`include_sentences=True`).
- **LLM Syntactic Alignment, Best-of-N Reranking & RLHF/GRPO Rewards**: Ships a zero-API-dependency `SyntacticAlignmentScorer` (with bidirectional rhythm matching, drop-in HuggingFace `trl.GRPOTrainer` reward hooks, and preset literature/human Q&A profiles) plus `debias_scores()` to strip nominal-complexity bluffing bias from judge scores.
- **Constant-Memory Corpus Streaming & Ecosystem Bridges**: Streams million-document `.jsonl` corpora with automatic checkpoint resume (`stream_jsonl`), visual CLI progress reporting (`--progress`), Pandas/Polars conversion (`results_to_dataframe`), and HuggingFace `Dataset.map(batched=True)` integration (`make_hf_map_fn`).
- **Pre-Segmented Sentence Lock**: Supports both raw prose strings and pre-segmented sentence lists (`analyze_sentences_batch`) when strict external sentence boundary preservation (e.g., `pysbd`) is required.

![Why Sentence Length != Syntactic Complexity: 2D Genre Fingerprint](https://raw.githubusercontent.com/unyuchen/flash-l2sca/main/benchmarks/results/fig2_accuracy_and_fingerprint.png)

---

## State-of-the-Field Comparison

| Toolkit | License | Runtime Dependencies | Headless Linux Ready? | GPU / MPS Batched? | 200-Passage Latency |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Original L2SCA** *(Lu, 2010)* | GPL | Java JVM + 2003 Stanford Parser + Tregex + `/tmp` I/O | Yes *(requires Java)* | No *(CPU single-doc)* | ~14–41 min *(cold subprocess)* |
| **`neosca` on PyPI** *(`0.0.55`)* | GPLv3 | Python + `JPype1` + Java JVM | Fails without JDK | No *(JVM single-doc)* | ~1.5–7.5 min *(CPU serial)* |
| **`neosca` on GitHub** *(`v0.1+`)* | GPLv3 | Stanza + `PyQt5` desktop GUI modules | Fails without X11/Qt libs | Single-doc only | ~31–84 s *(single-doc GPU)* |
| **`flash-l2sca` (Ours)** | **MIT** | **Pure Python (`torch` + `stanza` + `markdown-it-py`)** | **Yes (Zero Java / Zero GUI)** | **Yes (Hybrid + Bucketed)** | **4.00–4.75 s (`42–50 docs/s`)** |

---

## Installation

```bash
pip install flash-l2sca
```

Or install from source in editable mode (with optional test, benchmark, and Gradio demo extras):

```bash
git clone https://github.com/unyuchen/flash-l2sca.git
cd flash-l2sca
pip install -e ".[dev,bench,demo]"
```

*(On first run, `FlashL2SCA(auto_download=True)` automatically downloads Stanza's English `tokenize`, `pos`, and `constituency` models if not already cached.)*

---

## Quickstart

### Parser profiles and hyphenated words in v0.3.2

The default `profile="fast"` keeps the v0.3.0 CharLM models and tokenization. To count a compound such as *state-of-the-art* once while keeping the same parse tree, select `hyphen_policy="merge"`.

```python
from flash_l2sca import FlashL2SCA, analyze_text

text = "The team signed a long-term contract."
result = analyze_text(text, profile="fast", hyphen_policy="merge")
print(result["counts"]["W"])  # 6

# Optional ELECTRA-Large profile, after installing the accurate extra
engine = FlashL2SCA(profile="accurate")
print(engine.analyze_text(text).counts)
```

```bash
pip install "flash-l2sca[accurate]"
flash-l2sca --profile fast --hyphen-policy merge --text "The team signed a long-term contract."
```

With `hyphen_policy="auto"`, fast uses `split` and accurate uses `ptb_native`. The latter rejoins adjacent parts before parsing. Lu's word rule excludes leaves containing a hyphen, so *long-term* contributes **two** words under split, **one** under merge and **zero** under ptb_native when the tokenizer splits it. Choose the same policy for both sides of a comparison. On 150 unseen WSJ Penn Treebank passages (Sections 00–01; 50/180/450 words) on Apple Silicon MPS, `profile="accurate"` (`ptb3_electra-large` + `combined_electra-large`) reduces 6-index MAPE from **6.34% -> 2.57%** (`2.92%` under 1-word-per-hyphen `merge`), slashes `DC/C` MAPE from **4.59% -> 1.59%**, raises `CN/T` Spearman `ρ` from **0.9145 -> 0.9405**, and maintains **0.00%** median Markdown drift at `0.66 s/doc` (vs. `0.17–0.20 s/doc` for `fast`). See the [model and policy reference](docs/API_REFERENCE.md#14-parser-profiles-and-hyphen-policies).

### Markdown-aware analysis

Use `mode="markdown"` for formatted responses or `mode="auto"` for a mixed corpus. The default `classic` mode preserves the original raw-text pipeline.

```python
from flash_l2sca import inspect_markdown

text = "The change reduces latency.\n\n- **Speed:** It runs twice as fast.\n- Less memory"
preview = inspect_markdown(text)  # No Torch or Stanza imports
print(preview.list_units)  # ['It runs twice as fast.', 'Less memory']

from flash_l2sca import FlashL2SCA

result = FlashL2SCA().analyze(text, mode="markdown", include_sentences=True)
print(result.counts)                     # Body prose
print(result.strata["list"].counts)      # List items
print(result.diagnostics.simpson_shift)  # Combined minus body
print(result.diagnostics.warnings)
```

The engine isolates list items before tokenization and reuses their parses for `combined`. It excludes headings, tables, code blocks, display math and thinking blocks by default. Inline expressions retain their grammatical position through placeholders, which contribute no words to `W` by default.

A list-only response returns `status="missing"` and `reason="no_body_prose"`. To allow an explicit fallback, pass `md_config=MarkdownConfig(primary_stratum="body_or_list")` from `flash_l2sca`. See the [configuration and diagnostics reference](docs/API_REFERENCE.md#37-markdown-aware-analysis) for coverage thresholds and table extraction.

```bash
flash-l2sca answers.jsonl --mode auto --primary-stratum body --format csv --md-diagnostics -o scores.csv
```

### 1. In-Memory Batch Scoring (Python API)

```python
from flash_l2sca import FlashL2SCA

# Automatically selects CUDA -> Apple Metal (MPS) -> CPU
sca = FlashL2SCA(auto_download=True)

texts = [
    "I went home, and I slept.",                # Coordinated independent clauses -> T=2, C=2, C/T=1.0
    "I went home because I was tired.",         # Subordinate dependent clause    -> T=1, C=2, C/T=2.0
]

results = sca.analyze_batch(texts)
for res in results:
    print("Counts :", res.counts)
    print("C/T    :", res.indices["C/T"], "| MLT:", res.indices["MLT"], "| CN/T:", res.indices["CN/T"])
```

For fast inner-loop reward or feature scoring of **Clauses per T-unit (`C/T`)**:

```python
ct_scores = sca.score_batch_ct(texts)  # -> [1.0, 2.0]
```

### 2. Preserving External Sentence Segmentation

If your preprocessing pipeline already strips Markdown and segments sentences (e.g., via `pysbd`):

```python
docs_sentences = [
    ["I went home.", "I slept because I was tired."],
    ["Syntactic complexity relies on phrase-structure representations."],
]
results = sca.analyze_sentences_batch(docs_sentences)
```

### 3. Fine-Grained Spans, Sub-Rules & Sentence Rhythm (`W_cv`)

```python
res = sca.analyze_text(
    "Short hook. When fuel prices jump sharply, supermarkets pass higher logistics costs to families.",
    include_subcounts=True,
    include_spans=True,
    include_sentences=True,
)
print("Extracted DC spans :", res.spans["DC"])                 # ['When fuel prices jump sharply']
print("CN sub-rules       :", res.subcounts["CN1"], res.subcounts["CN2"], res.subcounts["CN3"])
print("Rhythm burstiness  :", res.sentence_dispersion["W_cv"]) # Sentence-length CV
```

### 4. LLM Syntactic Alignment, RLHF/GRPO Rewards & Judge Debiasing

```python
from flash_l2sca import SyntacticAlignmentScorer, debias_scores

# Score & rank candidate generations toward an empirical human Q&A or L2 proficiency profile
scorer = SyntacticAlignmentScorer("hc3_human_qa", engine=sca, include_rhythm=True)
ranked = scorer.rank_candidates([
    "Thermal elevation systematically induces macromolecular denaturation across microbial populations.",
    "Boiling water kills bacteria quickly because high heat denatures essential cellular proteins.",
])
print("Best candidate:", ranked[0]["text"], "| Reward:", round(ranked[0]["reward"], 3))

# Drop-in verifiable reward callable for HuggingFace `trl.GRPOTrainer(reward_funcs=[scorer.trl_reward_func])`
rewards = scorer.trl_reward_func([[{"role": "assistant", "content": "Clear explanation."}]] )

# Strip word-count and nominal-stuffing bias from external LLM-as-a-Judge / reward scores
debiased = debias_scores(raw_judge_scores, results, confounders=("W", "CN/T", "MLC", "DC/C"))
clean_scores = debiased["debiased_scores"]
```

### 5. Million-Document Streaming, HuggingFace `Datasets` & CLI

```python
from flash_l2sca import iter_corpus, make_hf_map_fn, stream_jsonl

# Constant-memory streaming with automatic checkpoint resume on interrupted `.jsonl` runs
stream_jsonl("huge_rollouts.jsonl", "annotated_rollouts.jsonl", engine=sca, chunk_size=512, progress=True)

# Batched Arrow transform for HuggingFace `datasets.Dataset.map(..., batched=True)`
hf_dataset = hf_dataset.map(make_hf_map_fn(engine=sca, prefix="l2sca_"), batched=True, batch_size=512)
```

```bash
# Single string -> JSON
flash-l2sca --text "Although it rained heavily, the students arrived on time."

# Directory or large `.jsonl` -> streaming CSV / JSONL with sub-rules and visual progress bar
flash-l2sca ./essays_folder/ --format csv --subcounts --progress -o scores.csv
flash-l2sca benchmarks/data/hc3_length_matched_2000.jsonl --format jsonl --progress -o annotated.jsonl
```

### 6. Interactive Web App (Gradio / Hugging Face Spaces)

```bash
python app.py
```

---

## Supported Counts & Indices (Lu, 2010)

### 9 Foundational Structural Counts (`COUNTS`)

| Code | Structure | Operationalization over Penn Treebank Trees |
| :--- | :--- | :--- |
| **`W`** | Words | Non-punctuation preterminal POS tokens (`^[A-Z]+\$?$`, excluding hyphens/dashes/parens) |
| **`S`** | Sentences | Root sentence trees (`ROOT !> __`) |
| **`VP`** | Verb Phrases | Clause-parented verb phrases (`VP > S\|SINV\|SQ`) + copula/modal inverted questions (`VP2`) |
| **`C`** | Clauses | Finite clauses (`S\|SINV\|SQ` headed by or dominating finite `MD/VBD/VBP/VBZ` VPs, imperatives, or root fragments) |
| **`T`** | T-units | Root main clauses + unembedded coordinated independent clauses (`!>> SBAR\|VP`), plus clause-free root `FRAG`s |
| **`DC`** | Dependent Clauses | Finite clauses directly dominated by a subordinate `SBAR` (`SBAR < C1`) |
| **`CT`** | Complex T-units | T-units dominating at least one dependent clause (`T1 << DC`) |
| **`CP`** | Coordinate Phrases | Phrases directly dominating a coordinating conjunction (`ADJP\|ADVP\|NP\|VP < CC`) |
| **`CN`** | Complex Nominals | Sum of modified/appositive top-level `NP`s (`CN1`), nominal `SBAR`s (`CN2`), and gerund/infinitival subjects (`CN3`) |

### 14 Syntactic Complexity Indices (`INDICES`, 5 Dimensions)

| Dimension (`SYNTAX_GROUPS`) | Index | Name | Formula | Zero Denominator |
| :--- | :--- | :--- | :---: | :---: |
| **1. Length of Production Unit** (`unit_length`) | `MLS` | Mean Length of Sentence | `W / S` | `None` |
| | `MLT` | Mean Length of T-unit | `W / T` | `None` |
| | `MLC` | Mean Length of Clause | `W / C` | `None` |
| **2. Sentence Complexity & Overall** (`sentence_structure`) | `C/S` | Clauses per Sentence | `C / S` | `None` |
| | `T/S` | T-units per Sentence | `T / S` | `None` |
| | `C/T` | Clauses per T-unit | `C / T` | `None` |
| | `VP/T` | Verb Phrases per T-unit | `VP / T` | `None` |
| **3. Subordination** (`subordination`) | `DC/C` | Dependent Clauses per Clause | `DC / C` | `None` |
| | `DC/T` | Dependent Clauses per T-unit | `DC / T` | `None` |
| | `CT/T` | Complex T-units per T-unit | `CT / T` | `None` |
| **4. Coordination** (`coordination`) | `CP/T` | Coordinate Phrases per T-unit | `CP / T` | `None` |
| | `CP/C` | Coordinate Phrases per Clause | `CP / C` | `None` |
| **5. Phrasal Sophistication** (`complex_nominals`) | `CN/T` | Complex Nominals per T-unit | `CN / T` | `None` |
| | `CN/C` | Complex Nominals per Clause | `CN / C` | `None` |

---

## Benchmarks & Empirical Ablations

All benchmark scripts and the 60-passage multi-genre evaluation corpus (`benchmarks/data/public_eval_corpus.jsonl`) are included in [`benchmarks/`](https://github.com/unyuchen/flash-l2sca/tree/main/benchmarks), along with a **self-contained 1-click Google Colab notebook** ([`benchmarks/colab_t4_a100_benchmark.ipynb`](https://github.com/unyuchen/flash-l2sca/blob/main/benchmarks/colab_t4_a100_benchmark.ipynb)).

### 1. Linguistic Rule Ablation (`164` Sentences, `840` Index Pairs)

Why translate every **Collins (1999)** head-child rule (`<#`) and structural dominance guard faithfully rather than counting surface PTB tags? Ablating individual linguistic constraints across our 60-passage multi-genre benchmark (`164` sentences, `2,428` words) reveals substantial systematic distortion whenever any guard is omitted:

| Rule Implementation Variant | Miscounted Sentences (`/ 164`) | Error Rate | Primary Distorted Index | Mean Bias (Pred vs. Gold) | Index MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full `flash-l2sca` (`23,693 trees/s`, `42 µs/tree`)** | **`0 / 164`** | **`0.00%`** | **None (`r = 1.0000`)** | **`0.0000` (Exact match)** | **`0.0000`** |
| *w/o* Collins (1999) `<#` Head-Child Priority (`C1`) | `33 / 164` | `20.12%` | `C/T` *(infinitives `to V` leaked)* | `1.8747` vs. `1.6150` *(+16.1%)* | `0.2597` |
| *w/o* Clause-Parented Guard `VP > S\|SINV\|SQ` (`VP1`) | `44 / 164` | `26.83%` | `VP/T` *(stacked auxiliaries `3×`)* | `2.2842` vs. `1.8914` *(+20.8%)* | `0.3928` |
| *w/o* Maximal-NP Guard `NP !> NP` (`CN1`) | `49 / 164` | `29.88%` | `CN/T` *(nested NPs double-counted)* | `2.5175` vs. `2.0636` *(+22.0%)* | `0.4650` |

### 2. Cross-Platform 4-Tier Throughput (`N = 200` Passages, Unified Config)

All three representative platforms—personal laptop (`Apple M5`), zero-cost cloud GPU (`Colab Free Tesla T4`), and modern cloud inference GPU (`NVIDIA L4`)—are evaluated under the exact unified default (`pos_batch_size=1000`, `batch_size=128`):

| Execution Tier (`N = 200` Passages) | Apple M5 (Local MPS) | NVIDIA Tesla T4 (Colab Free) | NVIDIA L4 (Cloud GPU) |
| :--- | :---: | :---: | :---: |
| **Tier 1: Subprocess Cold-Start** | 849.31 s · `0.24/s` (1.0×) | 2,468.32 s · `0.08/s` (1.0×) | 1,852.82 s · `0.11/s` (1.0×) |
| **Tier 2: CPU Resident (Single-Doc)** | 86.26 s · `2.32/s` (9.8×) | 449.82 s · `0.45/s` (5.5×) | 100.48 s · `1.99/s` (18.4×) |
| **Tier 3: GPU/MPS Resident (Single-Doc)** | 83.97 s · `2.38/s` (10.1×) | 43.64 s · `4.58/s` (56.6×) | 31.35 s · `6.38/s` (59.1×) |
| **Tier 4: Hybrid + Batch-128 (Ours)** | **4.61 s · `43.37/s` (184.2×)** | **4.75 s · `42.07/s` (519.2×)** | **4.00 s · `50.02/s` (463.4×)** |
| **Accelerator Memory Footprint** | 379 MB tensors · 2.31 GB pool | **1,132 MB peak** *(7.6% of 14.6 GB)* | **1,132 MB peak** *(5.0% of 22.0 GB)* |

### 3. Step-by-Step Component Ablation, `<PAD>` Reduction & Batch-Size Knee

![Where Does the Speedup Come From? Step-by-Step Systems Ablation](https://raw.githubusercontent.com/unyuchen/flash-l2sca/main/benchmarks/results/fig4_component_ablation.png)

- **CPU `bulk_process` Tokenization Offload (`14.2×` faster tokenization)**: Offloading Stanza's `1.1 MB` character-level `tokenize + mwt` model from a per-document GPU loop (`5.68 s`) to CPU `bulk_process` (`0.40 s`) cuts end-to-end 200-document latency from `12.99 s` down to `6.95 s` even at `batch_size=32`.
- **Global Word-Length Bucketing (`84.3%` `<PAD>` elimination, `0` parse-tree drift)**: Across the 548 sentences in `N = 200` passages (`9,205` real tokens), unsorted batching at `bs = 128` wastes **`47.2%` of tensor slots on `<PAD>` zeros (`8,223` pad tokens)**; global length sorting reduces `<PAD>` slots to **`12.3%` (`1,291` pad tokens)**—and on mixed 5-word/50-word workloads at `bs = 64`, drops `<PAD>` waste from **`44.1%` to `3.1%` (`96%` pad reduction)** while producing **100% character-identical parse trees (`0 / 548` diffs)**.
- **Why `batch_size = 128` is the Pareto Knee**: Sweeping `bs = 16 -> 32 -> 64 -> 128 -> 256 -> 512` on `N = 200` shows throughput climbing steeply up to `bs = 128` (`22.0 -> 31.6 -> 40.3 -> 44.5 docs/s` on M5; `33.9 -> 43.2 docs/s` on T4; `48.6 -> 51.3 docs/s` on L4), whereas pushing to `bs = 512` inflates M5 driver memory by **`+46%` (`2.31 GB -> 3.37 GB`)** and actually *degrades* throughput (`43.1 docs/s` on M5, `39.3 docs/s` on T4, `49.0 docs/s` on L4).

> **Methodological Note (Tree-Query Equivalence vs. Parser Generation)**:  
> Given identical Penn Treebank constituency trees, `flash-l2sca` produces mathematically identical counts to Stanford Tregex. End-to-end on raw text, `flash-l2sca` parses sentences with **Stanford Stanza's modern neural constituency parser** (`ptb3-revised_charlm`; Qi et al., 2020) rather than the 2003 Java PCFG parser (Klein & Manning, 2003) bundled in legacy L2SCA. Researchers should keep a **single parser implementation fixed across all experimental conditions** within a study rather than mixing legacy Java PCFG scores with Stanza neural scores.

### 4. Human vs. LLM Syntactic Alignment Case Study (`1,000` Length-Matched HC3 Pairs)

![Length-Matched Human vs. LLM Syntactic Divergence and Judge Complexity-Bias Removal](https://raw.githubusercontent.com/unyuchen/flash-l2sca/main/benchmarks/results/fig5_human_llm_alignment.png)

To demonstrate research utility beyond raw speed, `benchmarks/run_alignment_case_study.py` evaluates **1,000 length-matched question-answering pairs comprising 2,000 passages** from the English **HC3** corpus by Guo et al. in 2023, strictly controlling total lexical word count (`Human = 148.7` vs. `LLM = 147.4` words; Cohen's $d = -0.04$):

- **Sentence Rhythm Collapse ($d = -1.05$, $p = 6.7 \times 10^{-97}$)**: Even at equal passage length, LLM responses exhibit sharply lower sentence-length dispersion (`W_cv = 0.345` vs. `0.519`), reflecting uniform, metronomic sentence pacing.
- **Phrase-Coordination & Subordination Inflation**: LLM answers rely heavily on intra-clause phrase coordination (`CP/T`: `0.727` vs. `0.414`, $d = +0.79$, $p = 6.0 \times 10^{-75}$), complex T-units (`CT/T`: $d = +0.55$), subordination (`DC/C`: $d = +0.36$), T-unit length (`MLT`: $d = +0.33$), and modified complex nominals (`CN/T`: $d = +0.19$, $p = 8.3 \times 10^{-7}$).
- **Real AlpacaEval 2.0 Judge Debiasing (`13` Models, `8,808` Clean Prose Pairs)**: Parsing `11,270` public AlpacaEval 2.0 responses (~25 min total on Apple Silicon MPS, zero failures) and applying pairwise `debias_scores(..., baseline_results=...)` compresses raw `5.3×` GPT-4-Turbo win-rate inflation (`8.4% -> 44.7%`, within-model `r = +0.36`) to zero linear confounder correlation (`r = 0.00`) while preserving the exact `22.8%` pooled mean win rate. Even after controlling for model fixed effects, word count `W`, and Markdown formatting (lists, headings, bold spans, newlines), syntactic features remain highly significant ($F = 5.23$, $p = 8.5 \times 10^{-5}$; `CN/T` +, `CP/T` −, `W_cv` +).

### 5. 13-Model AlpacaEval 2.0 Syntactic DNA & Per-Model Judge Debiasing

![Syntactic DNA of 14 LLMs and Per-Model Judge Confounder Removal](https://raw.githubusercontent.com/unyuchen/flash-l2sca/main/benchmarks/results/fig6_alpacaeval2_13models_showcase.png)

See the full per-model syntactic breakdown and statistical report in [docs/alpacaeval2_13models_report.md](https://github.com/unyuchen/flash-l2sca/blob/main/docs/alpacaeval2_13models_report.md) (machine-readable summary in `benchmarks/results/alpacaeval2_13models_summary.json`).

---

## Automated Testing & Contributing

`flash-l2sca` ships with **92 automated `pytest` tests**. The PTB accuracy test skips when the local benchmark data is absent. GitHub Actions runs the suite on Linux (Python 3.10–3.12), macOS and Windows.

```bash
pip install -e ".[dev]"
pytest --cov=flash_l2sca --cov-report=term-missing
```

Bug reports, linguistic edge cases, and pull requests are welcome—please see [CONTRIBUTING.md](https://github.com/unyuchen/flash-l2sca/blob/main/CONTRIBUTING.md) for development guidelines.

---

## Academic Attribution & Citation

If you use `flash-l2sca` in academic research, **please cite both Xiaofei Lu's (2010) original L2SCA paper and Qi et al.'s (2020) Stanza paper**, alongside this software package:

```bibtex
@article{lu2010automatic,
  title={Automatic analysis of syntactic complexity in second language writing},
  author={Lu, Xiaofei},
  journal={International Journal of Corpus Linguistics},
  volume={15},
  number={4},
  pages={474--496},
  year={2010}
}

@inproceedings{qi2020stanza,
  title={Stanza: A Python Natural Language Processing Toolkit for Many Human Languages},
  author={Qi, Peng and Zhang, Yuhao and Zhang, Yuhui and Bolton, Jason and Manning, Christopher D.},
  booktitle={Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics: System Demonstrations},
  pages={101--108},
  year={2020}
}
```

## License

Released under the [MIT License](https://github.com/unyuchen/flash-l2sca/blob/main/LICENSE).
