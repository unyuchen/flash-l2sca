# From 41 Minutes to 4 Seconds: Rebuilding Lu (2010)'s Syntactic Complexity Analyzer in Pure GPU-Batched Python

## 1. Running a 2010 Java Subprocess on 2026 GPU Rails

Whenever we evaluate LLM generation style, train controllable text rewriting models, or run large-scale corpus studies, surface word count is too blunt an instrument. A third-grader chaining ten short clauses together with `and` can easily produce a forty-word sentence without adding an ounce of structural depth. To measure genuine phrase- and clause-level architecture, **Xiaofei Lu's (2010) L2 Syntactic Complexity Analyzer (L2SCA)**—spanning **9 structural counts** and **14 syntactic complexity indices**—remains the gold standard in computational and applied linguistics.

The linguistic design of L2SCA has aged remarkably well. Its execution model has not.

Drop the classic L2SCA pipeline into a modern Python or PyTorch evaluation loop, and every single passage spawns a fresh subprocess, boots a legacy 2003 Java **Stanford Parser** and 2006 **Stanford Tregex** JVM, and round-trips intermediate trees through `/tmp` files on disk. It feels like putting a coal-fired steam locomotive onto high-speed GPU rails: the hardware underneath can comfortably cruise at 50 passages per second, yet the pipeline pulls the emergency brake at every station to cold-boot a JVM. Scoring 200 short multi-sentence passages can take anywhere from **14 to 41 minutes**.

Of course, the community noticed this pain point years ago—most notably **`NeoSCA`**, an impressive modernization effort. Yet when wiring syntactic scoring into headless Linux GPU clusters and clean Mac environments, two practical friction points remain:

1. **PyPI still requires a JVM.** Running `pip install neosca` today installs `0.0.55`, which still relies on `JPype1` to spin up a Java Virtual Machine—failing immediately on Java-free containers or fresh laptops.
2. **GitHub pivoted to a GPLv3 desktop GUI.** Newer repository builds replace Java with Stanford Stanza, but adopt a copyleft `GPLv3` license and couple `PyQt5` into core utility modules—meaning a plain `import` on a headless Linux GPU node crashes looking for display libraries.

To close that gap cleanly, I built **`flash-l2sca`**: a clean-room, **MIT-licensed** pure-Python micro-kernel (~500 lines of core code) powered solely by `torch` and **Stanford Stanza**. With **zero Java, zero temporary files, and ~390 MB of resident model weights**, it compresses 200-passage scoring from tens of minutes down to **~4 seconds** (**3.95 s** on an NVIDIA A100-80GB, **4.00 s** on an L4, **4.61 s** on an Apple M5 laptop, and **4.75 s** on a free Google Colab T4).

Before diving into the tree predicates and GPU profiling surprises, here is the entire batch API:

```python
from flash_l2sca import FlashL2SCA

sca = FlashL2SCA()  # auto-selects CUDA -> Apple Metal (MPS) -> CPU
results = sca.analyze_batch(["I went home, and I slept.", "I went home because I was tired."])
print([r.indices["C/T"] for r in results])  # [1.0, 2.0]
```

---

## 2. Why Sentence Length != Syntactic Complexity: The "Syntactic Scissors" Test

The laziest proxy for syntactic sophistication is **Mean Length of Sentence (`MLS = Words / Sentences`)**. Unfortunately, `MLS` is trivially gamed by anyone who remembers padding elementary-school diary entries:

> *"I woke up, and I ate breakfast, and I went to school, and I had class, and I played with my friends..."*

Refuse to type a period, keep splicing independent clauses with `and`, and `MLS` climbs indefinitely while grammatical hierarchy stays completely flat.

To separate genuine structural embedding from run-on coordination, linguist **Kellogg Hunt (1965)** introduced the **`T-unit` (*Minimal Terminable Unit*)**: **one independent main clause plus all subordinate clauses attached to it**.

The easiest way to picture a T-unit is to take a pair of **syntactic scissors** to conjunctions:

- **Example A (Coordinated Prose):** `"I went home, and I slept."`  
  Snip right at `and`, replace it with a period, and both halves survive on their own as grammatical sentences. You have **2 independent backbones (`T = 2`)** and 2 finite clauses (`C = 2`), yielding **`C/T = 2 / 2 = 1.0`**.
- **Example B (Subordinated Prose):** `"I went home because I was tired."`  
  Try snipping at `because`. The fragment `"because I was tired"` is a bound dependent clause (`DC = 1`) that cannot stand on its own. The entire sentence forms **1 T-unit (`T = 1`)** housing 2 clauses (`C = 2`), doubling subordination density to **`C/T = 2.0`**.

To see how sharply Lu's 14 indices separate writing styles in practice, we benchmarked **60 English passages across 6 genres** and hit a striking empirical paradox:

- Judged purely by surface sentence length (`MLS`), **`and/but/so` Coordinated Run-On prose (`17.7` words/sentence)** looks *longer*—and naively "more complex"—than **Dense Academic Prose (`15.3` words/sentence)**.
- Mapped onto `flash-l2sca`'s 2D structural plane (**Clauses per T-unit `C/T`** on the x-axis vs. **Complex Nominals per T-unit `CN/T`** on the y-axis), every genre separates cleanly:
  1. **Coordinated Run-Ons** fall apart under the syntactic scissors and hug the bottom-left corner (`C/T = 1.09`, `CN/T = 0.25`).
  2. **Subordinate Complex Prose** (`because / although / whereas`) races rightward along the clausal axis (`C/T = 3.75`).
  3. **Dense Academic Prose** rarely chains adverbial clauses (`C/T = 1.00`); instead, it packs information vertically into prepositional modifiers, participial phrases, and nominalizations—reaching **`CN/T = 3.07`, more than 12× the nominal density of run-on prose**.

![Why Sentence Length != Syntactic Complexity: 2D Genre Fingerprint](../benchmarks/results/fig2_accuracy_and_fingerprint.png)

---

## 3. Under the Hood: Turning Cryptic Tregex into Composable Python Predicates

Legacy L2SCA shells out to Java because Lu (2010) specified all structural definitions as **Penn Treebank Tregex** patterns—compact tree regular expressions such as:

```text
T1 : S|SBARQ|SINV|SQ > ROOT | [$-- S|SBARQ|SINV|SQ !>> SBAR|VP]
C1 : S|SINV|SQ [> ROOT <, (VP <# VB) | <# MD|VBZ|VBP|VBD | < (VP [<# MD|VBP|VBZ|VBD | < CC < (VP <# MD|VBP|VBZ|VBD)])]
```

Re-implementing these rules in zero-dependency Python does not require writing a heavyweight Tregex parser-compiler. Stripped of notation, every operator is simply asking a structural question about **parentage, sibling order, or phrase headship** over a constituency tree. Three lightweight building blocks handle all 12 sub-patterns cleanly:

### Step 1: `O(N)` Parent & Left-Sister Indexing (`tree_ops.py`)

Stanza's raw `ParseTree` nodes are strictly top-down: a node knows its `.children`, but has no idea who its parent is or where it sits among its siblings. In `wrap_stanza_tree()`, a single linear pass wraps each node into a `RichNode` carrying `.parent`, `.child_idx`, and stripped Penn Treebank `.base_label` (`NP-TMP` -> `NP`). Cryptic Tregex symbols immediately become three-line predicates:

- **Immediate parent (`>`)**: inspect `node.parent.base_label`.
- **Left sister (`$--`)**: slice `node.parent.children[:node.child_idx]` to spot coordinated sibling clauses (`S`) to the left.
- **Ancestor chain (`>>` and `!>>`)**: walk `cur = cur.parent` up to `ROOT`.

Why does the negated ancestor check `!>> SBAR|VP` in `T1` matter so much? Consider embedded clause coordination:

> `"She said that [I went home, and I slept]."`

Looking only sideways, `"I slept"` has a left-sister `S` (`"I went home"`), tempting a naive rule to count a second independent T-unit (`T = 2`). Walking two levels up `.parent` reveals an enclosing `SBAR` (`that ...`): both conjoined clauses live inside the matrix verb `said`, so `!>> SBAR|VP` cleanly rejects the embedded conjunct and preserves `T = 1`.

### Step 2: Collins (1999) Head Percolation for `<#` (`head_rules.py`)

The subtlest operator in Lu's specification is **`<#`** (*immediate head child*), used in `VP <# MD|VBD|VBP|VBZ` to distinguish **finite clauses** from **non-finite infinitives and participles**. Checking *"does this VP contain a verb anywhere?"* fails immediately—compare these two trees:

![Collins (1999) Head-Child Percolation: Infinitive 'to' vs. Modal 'would'](../benchmarks/results/fig3_head_child_trees.png)

Following **Michael Collins's (1999)** Penn Treebank head-finding priority table for `VP`:

> **`TO` > `VBD` > `VBN` > `MD` > `VBZ` > `VB` > `VBG` > `VBP` > `VP` > ...**

A six-line priority scan in `head_rules.py` resolves every case deterministically:

1. In `"to leave"`, **`TO`** holds Priority #1 and becomes the immediate head child—blocking infinitival phrases from inflating finite clause counts (`C`).
2. In `"inevitably would leave"`, the leading `ADVP` is not in the head priority list and is skipped; modal **`MD` (`would`)** wins headship and registers a finite clause (`C`).

### Step 3: Composable Rules & Exact Structural Parity (`rules_lu2010.py`)

With `tree_ops.py` and `head_rules.py` in place, the daunting `T1` Tregex expression translates almost word-for-word into 7 lines of readable Python:

```python
def match_T1(node: RichNode) -> bool:
    """Tregex: S|SBARQ|SINV|SQ > ROOT | [$-- S|SBARQ|SINV|SQ !>> SBAR|VP]"""
    if node.base_label not in _TUNIT_SET:
        return False
    if parent_has_label(node, _ROOT_SET):
        return True
    return has_left_sister_label(node, _TUNIT_SET) and not has_ancestor_label(node, _SBAR_VP_SET)
```

Auditing every rule character-by-character also preserves non-obvious linguistic details from Lu (2010)—for instance, stacked auxiliaries like `"She has been studying"` nest three `VP` layers deep, yet `VP1` specifies `VP > S|SINV|SQ` (parent must be a clause, not another `VP`), counting **1 `VP`** rather than 3.

Across all **60 multi-genre benchmark passages (164 sentences, 2,428 words, 840 index pairs)**—including subject-auxiliary inversions, imperatives, root fragments, and gerund subjects—`flash-l2sca` matches the reference Stanford Tregex searcher with **`0` sub-pattern discrepancies**, achieving **`Pearson r = 1.0000`**, **`Spearman ρ = 1.0000`**, and **`MAE = 0.000000`** across all 14 indices.

---

## 4. Systems Profiling: Getting from 41 Minutes to 4 Seconds

Once tree matching is in native Python, all 12 rules combined take just **0.038 seconds** across 200 passages—less than **0.8%** of total runtime. Over **93%** of the compute lives inside Stanza's neural POS and constituency parsers.

To make GPU acceleration genuinely fast rather than performative, we ran a **4-tier systems ablation** (`N = 200` passages, 552 sentences) and uncovered two counter-intuitive bottlenecks:

### Bottleneck 1: Naive Single-Document `.to("mps")` / `.to("cuda")` Barely Moves the Needle

A common PyTorch habit is moving a pipeline onto the GPU and iterating `for text in texts:` one document at a time. On an **Apple M5**, single-document CPU execution (Tier 2) takes **86.26 s (`2.32 docs/s`)**, while single-document M5 GPU execution (Tier 3) takes **83.97 s (`2.38 docs/s`)**—virtually zero speedup (and on small `N = 10` batches, GPU is actually *slower* than CPU). Two or three sentences per call starve the accelerator in kernel-launch overhead.

### Bottleneck 2: A `1.1 MB` Character Tokenizer Was Quietly Burning `8.29 s` on GPU

Our first cross-document GPU batch pass on M5 plateaued at **18.4 s**. Stage-level profiling exposed the culprit: Stanza's character-level `tokenize + mwt` network weighs just **`1.1 MB`**, yet running it sequentially on GPU burned **`8.29 s`**—nearly half the entire runtime!

That profile led directly to the three-stage hybrid scheduler in `engine.py`:

1. **CPU `bulk_process` Tokenization (`8.29 s -> 0.70 s`)**: Keep the tiny `1.1 MB` tokenizer on CPU and segment all 200 documents in one `bulk_process(texts)` call—cutting tokenization latency by nearly **12×**.
2. **Cross-Document Flattening + Global Length Bucketing**: Flatten all ~552 sentences across the 200 passages into a single pool tagged with `(doc_idx, sent_idx)` handles, **sort globally by token count**, and reassemble in original order afterward. Grouping 5-word sentences with 5-word sentences and 50-word sentences with 50-word sentences eliminates padding waste while producing **100% character-identical parse trees** to single-document execution.
3. **Decoupled Pareto Batch Sizes (`pos_batch_size=1000`, `batch_size=128`)**: Feed POS tagging in wide batches and constituency parsing at `batch_size=128`, saturating tensor cores while keeping peak VRAM compact.

Evaluated across **Apple M5**, **Colab Free Tesla T4**, **Colab NVIDIA L4**, and **Colab Pro NVIDIA A100-80GB**, all four accelerators converge into the **4-second regime**:

| Execution Tier (`N = 200` Passages) | Apple M5 (Local MPS) | NVIDIA Tesla T4 (Colab Free) | NVIDIA L4 (Colab) | NVIDIA A100-80GB* (Colab Pro) |
| :--- | :---: | :---: | :---: | :---: |
| **Tier 1: Subprocess Cold-Start** | 849.31 s *(14.2 min)* | 2,468.32 s *(41.1 min)* | 1,852.82 s *(30.9 min)* | 1,827.33 s *(30.5 min)* |
| **Tier 2: CPU Resident (Single-Doc)** | 86.26 s · `2.32/s` (9.8×) | 449.82 s · `0.45/s` (5.5×) | 100.48 s · `1.99/s` (18.4×) | 109.02 s · `1.83/s` (16.8×) |
| **Tier 3: GPU/MPS Resident (Single-Doc)** | 83.97 s · `2.38/s` (10.1×) | 43.64 s · `4.58/s` (56.6×) | 31.35 s · `6.38/s` (59.1×) | 31.45 s · `6.36/s` (58.1×) |
| **Tier 4: Hybrid + Batch-128 (Ours)** | **4.61 s · `43.4/s` (184×)** | **4.75 s · `42.1/s` (519×)** | **4.00 s · `50.0/s` (463×)** | **3.95 s · `50.6/s` (463×)** |
| **Accelerator Memory Footprint** | 379 MB tensors *(2.3 GB pool)* | **1,132 MB peak** *(7.6% of T4)* | **1,132 MB peak** *(5.0% of L4)* | **645 MB*** *(recorded @ `bs=64`, 0.8%)* |

![From 41 Minutes to 4 Seconds: 200-Document Parsing Throughput](../benchmarks/results/fig1_ablation_speedup.png)

> **Two Candid Engineering & Methodological Notes**
> 1. **Why does Colab Free T4 show a `519×` relative speedup while Apple M5 shows `184×`?**  
>    Colab's free tier pairs a T4 GPU with a modest 2-core cloud Xeon vCPU (`0.45 docs/s` in Tier 2) and slower container disk I/O (`12.3 s/doc` cold start), whereas the Apple M5 has blistering local single-core CPU performance (`2.32 docs/s`). Even stripped of subprocess overhead and measured strictly against resident CPU (Tier 2), length-bucketed batching is **`18.7×` faster on M5** and **`94.7×` faster on T4**—while peaking at **`~1.1 GB` of CUDA memory**, small enough to co-reside alongside a 7B/8B LLM on a single free 15 GB T4 as an online RL or style-control reward scorer.
> 2. **Tree-Query Equivalence vs. Parser Generation:**  
>    Given identical Penn Treebank constituency trees, `flash-l2sca` is **100% mathematically equivalent** to Stanford Tregex. End-to-end on raw prose, `flash-l2sca` uses Stanza's neural constituency parser (`ptb3-revised_charlm`; Qi et al., 2020) rather than the 2003 Java PCFG parser (Klein & Manning, 2003) bundled in legacy L2SCA. Because neural parsing resolves long-range prepositional and clausal attachments more accurately, studies should hold **one parser version fixed across all experimental conditions** rather than comparing legacy Java PCFG scores directly against neural Stanza scores.

---

## 5. Try It Out & Citation

All source code, 11 golden-tree unit tests, the 60-passage multi-genre evaluation corpus, a **self-contained 1-click Google Colab benchmark notebook**, and an interactive **Gradio Web App** are open-sourced under the MIT License:

- **GitHub Repository**: `https://github.com/unyuchen/flash-l2sca`
- **Zero-Code CLI to CSV** (ideal for corpus & SLA workflows):
  ```bash
  pip install flash-l2sca
  flash-l2sca your_essays.jsonl --format csv -o l2sca_14_indices.csv
  ```
- **Interactive Gradio Demo** (inspect all 9 counts, 14 indices, and bracketed PTB trees live):
  ```bash
  python app.py
  ```

### Scholarly Attribution

`flash-l2sca` builds directly upon foundational work in corpus linguistics and neural syntactic parsing. If you use this toolkit in academic research, **please cite Xiaofei Lu's (2010) original L2SCA paper and Qi et al.'s (2020) Stanza paper**:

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
