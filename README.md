# flash-l2sca

**Zero-Java, GPU/MPS-Batched Python Implementation of Lu (2010)'s Syntactic Complexity Analyzer Powered by Stanford Stanza**

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](https://github.com/unyuchen/flash-l2sca/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://github.com/unyuchen/flash-l2sca/blob/main/pyproject.toml)
[![Backend: PyTorch + Stanza](https://img.shields.io/badge/Backend-PyTorch%20%2B%20Stanza-orange.svg)](https://stanfordnlp.github.io/stanza/)

`flash-l2sca` is a lightweight (~500-line), clean-room **MIT-licensed** Python micro-kernel that computes all **9 foundational structural counts** and **14 syntactic complexity indices** defined in **Xiaofei Lu's (2010) L2 Syntactic Complexity Analyzer (L2SCA)**—without Java, `JPype`, subprocess spawning, or temporary disk files.

Designed for **in-memory batch evaluation** in LLM style analysis, RLHF / preference reward loops, and large-scale corpus linguistics, `flash-l2sca` keeps a single neural constituency pipeline resident on the accelerator (~390 MB of model weights; ~0.65–1.13 GB peak on CUDA during 200-document batches) and processes **200 multi-sentence passages in 3.95 s on an NVIDIA A100-80GB, 4.00 s on an NVIDIA L4, 4.61 s on an Apple M5 laptop, and 4.75 s on a free Colab Tesla T4 (184×–519× faster than per-document subprocess invocation)**.

![From 41 Minutes to 4 Seconds: 200-Document Parsing Throughput](https://raw.githubusercontent.com/unyuchen/flash-l2sca/main/benchmarks/results/fig1_ablation_speedup.png)

---

## Key Features

- **100% Zero-Java & Minimal Dependencies**: Depends *only* on `torch` and `stanza`. No JVM installation, no legacy `.jar` classpaths, and no desktop GUI dependencies (`PyQt5` / `PyInstaller`) that break headless Linux servers.
- **Exact Lu (2010) Tree-Pattern Parity (`r = 1.0000`, `MAE = 0`)**: Translates all 12 original Penn Treebank Tregex sub-patterns and **Collins (1999)** head-percolation rules (`<#`) into composable $O(N)$ Python tree predicates—verified with **0 discrepancies across 164 sentences (840 index pairs)** on identical Stanza constituency trees.
- **Hybrid CPU-GPU Length-Bucketed Batching**: Pairs fast CPU `bulk_process` tokenization (`1.1 MB` weights) with cross-document sentence flattening and word-length-sorted GPU/MPS micro-batching (`pos_batch_size=1000`, `batch_size=128` across GPU/MPS accelerators) to eliminate padding waste without changing any output tree.
- **Modest Accelerator Footprint**: ~390 MB of resident model weights, with a ~1.1 GB CUDA peak on 200-document batches (about 8% of a free 15 GB Colab T4 and 5% of a 22 GB L4), so it can stay co-resident alongside an LLM or reward model.
- **Pre-Segmented Sentence Lock**: Supports both raw prose strings and pre-segmented sentence lists (`analyze_sentences_batch`) when strict external sentence boundary preservation (e.g., `pysbd`) is required.

![Why Sentence Length != Syntactic Complexity: 2D Genre Fingerprint](https://raw.githubusercontent.com/unyuchen/flash-l2sca/main/benchmarks/results/fig2_accuracy_and_fingerprint.png)

---

## Installation

```bash
pip install flash-l2sca
```

Or install from source in editable mode (with optional benchmark & Gradio demo extras):

```bash
git clone https://github.com/unyuchen/flash-l2sca.git
cd flash-l2sca
pip install -e ".[dev,demo]"
```

*(On first run, `FlashL2SCA(auto_download=True)` automatically downloads Stanza's English `tokenize`, `pos`, and `constituency` models if not already cached.)*

---

## Quickstart

### 1. In-Memory Batch Scoring (Python API)

```python
from flash_l2sca import FlashL2SCA

# Automatically selects CUDA -> Apple Metal (MPS) -> CPU
sca = FlashL2SCA(auto_download=True)  # per-device tuned batch sizes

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

### 3. Command-Line Interface (`flash-l2sca`)

```bash
# Single string -> JSON
flash-l2sca --text "Although it rained heavily, the students arrived on time."

# Batch JSONL / TXT files -> CSV table
flash-l2sca benchmarks/data/public_eval_corpus.jsonl --format csv -o scores.csv
```

### 4. Interactive Web App (Gradio / Hugging Face Spaces)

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

## Benchmarks: Accuracy Alignment & Cross-Platform Speed

All benchmark scripts and the 60-passage multi-genre evaluation corpus (`benchmarks/data/public_eval_corpus.jsonl`) are included in [`benchmarks/`](https://github.com/unyuchen/flash-l2sca/tree/main/benchmarks), along with a **self-contained 1-click Google Colab notebook** ([`benchmarks/colab_t4_a100_benchmark.ipynb`](https://github.com/unyuchen/flash-l2sca/blob/main/benchmarks/colab_t4_a100_benchmark.ipynb)).

### 1. Tree-Level Structural Parity
Evaluated across **60 multi-genre passages (164 sentences, 2,428 words, 840 index pairs)** covering simple narratives, coordinated compound prose, deep subordination, dense academic nominalizations, LLM explanations, and inversions/fragments:
- **Sub-pattern count discrepancies** (`W, S, VP1, VP2, C1, C2, T1, T2, DC, CT, CP, CN1, CN2, CN3`): **`0 / 164` sentences (`0` errors)**.
- **All 14 Lu (2010) indices**: **Pearson $r = 1.0000$**, **Spearman $\rho = 1.0000$**, **$\text{MAE} = 0.000000$**.

### 2. Cross-Platform 4-Tier Throughput (`N = 200` Documents)

| Execution Tier | Apple M5 (Local MPS) | NVIDIA Tesla T4 (Colab Free) | NVIDIA L4 (Colab) | NVIDIA A100-80GB* (Colab Pro) |
| :--- | :---: | :---: | :---: | :---: |
| **Tier 1: Subprocess Cold-Start** | 849.31 s · `0.24/s` (1.0×) | 2,468.32 s · `0.08/s` (1.0×) | 1,852.82 s · `0.11/s` (1.0×) | 1,827.33 s · `0.11/s` (1.0×) |
| **Tier 2: CPU Resident (Single)** | 86.26 s · `2.32/s` (9.8×) | 449.82 s · `0.45/s` (5.5×) | 100.48 s · `1.99/s` (18.4×) | 109.02 s · `1.83/s` (16.8×) |
| **Tier 3: GPU/MPS Resident (Single)** | 83.97 s · `2.38/s` (10.1×) | 43.64 s · `4.58/s` (56.6×) | 31.35 s · `6.38/s` (59.1×) | 31.45 s · `6.36/s` (58.1×) |
| **Tier 4: Hybrid + Batch-128 (Ours)** | **4.61 s · `43.37/s` (184.2×)** | **4.75 s · `42.07/s` (519.2×)** | **4.00 s · `50.02/s` (463.4×)** | **3.95 s · `50.63/s` (462.6×)** |
| **Accelerator Memory** | 379 MB tensors · 2,313 MB pool | 1,132 MB peak *(7.6% of 14.6 GB)* | 1,132 MB peak *(5.0% of 22.0 GB)* | 645 MB* *(recorded @ `bs=64`, 0.8%)* |

> **Reading the table**: M5, T4, and L4 use the unified default (`pos_batch_size=1000`, `batch_size=128`); `*A100-80GB` `N=200` latency (`3.95 s`, `50.63 docs/s`) is the directly measured `batch_size=128` sweep entry (`pos_batch_size=128`, with `645 MB` peak VRAM recorded on the preceding `bs=64` pass). Memory metrics differ by backend (CUDA: peak allocated tensors; Apple MPS: driver-allocated pool). Run-to-run variation on shared Colab GPUs is several percent.

> **Methodological Note (Tree-Query Equivalence vs. Parser Generation)**:  
> Given identical Penn Treebank constituency trees, `flash-l2sca` produces mathematically identical counts to Stanford Tregex. End-to-end on raw text, `flash-l2sca` parses sentences with **Stanford Stanza's modern neural constituency parser** (`ptb3-revised_charlm`; Qi et al., 2020) rather than the 2003 Java PCFG parser (Klein & Manning, 2003) bundled in legacy L2SCA. Because neural parsing resolves long-range phrase attachments more accurately, researchers should keep a **single parser implementation fixed across all experimental conditions** within a study rather than mixing legacy Java PCFG scores with Stanza neural scores.

---

## Academic Attribution & Positioning

To ensure accurate scholarly attribution, please note the distinct roles of prior foundational works:

| Work | Authors & Venue | Role & Relationship to `flash-l2sca` |
| :--- | :--- | :--- |
| **L2SCA Framework** | **Xiaofei Lu (2010)**, Penn State (*IJCL*) | Defined the 9 structural counts, 14 syntactic complexity indices, and original Penn Treebank Tregex specifications implemented here. |
| **Head Percolation & Tregex** | **Collins (1999)**; **Levy & Andrew (2006)** | Defined Penn Treebank phrase head-finding priorities (`<#`) and tree-relation operators, re-implemented here in clean-room native Python. |
| **Stanford Stanza** | **Qi et al. (2020)**, Stanford NLP (*ACL Demo*) | Provides the modern PyTorch neural tokenization, POS, and constituency parsing models driving `flash-l2sca`. |
| **NeoSCA** | **Long Tan** (`tanloong/neosca`) | Community cross-platform desktop/CLI fork of L2SCA & LCA (`GPLv3`). Whereas `neosca` on PyPI (`0.0.55`) requires `JPype1`/JVM and newer GitHub builds target `PyQt5` desktop applications, `flash-l2sca` is an **MIT-licensed**, headless, GPU-batched micro-kernel built for ML/NLP pipelines. |

---

## Citation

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
