# Contributing to `flash-l2sca`

Thank you for your interest in contributing to **`flash-l2sca`**! Contributions from researchers and engineers in computational linguistics, second language acquisition (SLA), corpus linguistics, and NLP systems are warmly welcome.

---

## 1. Ways to Contribute

- **Report a Bug or Linguistic Edge Case**: Open an [Issue](https://github.com/unyuchen/flash-l2sca/issues) if you encounter a crash, unexpected CLI output, or a Penn Treebank constituency tree where counts diverge from Lu (2010)'s specification.
- **Improve Documentation or Tutorials**: Clarify installation notes, docstring examples, benchmark reproducibility docs, or Colab workflows.
- **Propose Performance or Packaging Enhancements**: Suggest batching optimizations, memory reductions, or CLI ergonomics while keeping the core runtime lightweight (`torch` + `stanza` only, zero Java, zero desktop GUI dependencies).

---

## 2. Local Development Setup

Clone the repository and install `flash-l2sca` in editable mode inside a virtual environment (Python 3.10+):

```bash
git clone https://github.com/unyuchen/flash-l2sca.git
cd flash-l2sca

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Optional extras for benchmark plotting and the local Gradio web demo:

```bash
python -m pip install -e ".[bench,demo]"
```

*(On the first test run, Stanza's English `tokenize`, `pos`, and `constituency` models—~390 MB—are automatically downloaded once and cached locally.)*

---

## 3. Running the Test Suite & Coverage

`flash-l2sca` is guarded by **71 automated `pytest` unit and regression tests** covering tree-pointer primitives (`tree_ops.py`), Collins (1999) head percolation (`head_rules.py`), all 12 Lu (2010) Tregex sub-patterns (`rules_lu2010.py`), 60-passage golden parity (`r = 1.0000`), length-sorted batch equivalence and Stanza cache discovery (`engine.py`), corpus streaming (`corpus.py`), syntactic alignment and pointwise/pairwise judge debiasing (`alignment.py`), messy real-world inputs, and CLI CSV/JSON/JSONL export (`cli.py`).

Run the full suite locally before opening a pull request:

```bash
pytest -v
```

To inspect statement-level test coverage across `src/flash_l2sca/`:

```bash
pytest --cov=flash_l2sca --cov-report=term-missing
```

---

## 4. Reporting Issues Effectively

When filing a bug report on [GitHub Issues](https://github.com/unyuchen/flash-l2sca/issues), please include:

1. **Environment**: OS (`Linux` / `macOS` / `Windows`), Python version, `torch` & `stanza` versions, and accelerator (`cpu`, `cuda`, or `mps`).
2. **Minimal Reproducer**: A short Python snippet, CLI command, input sentence, or bracketed Penn Treebank tree string `(ROOT (S ...))`.
3. **Expected vs. Observed Behavior**: For linguistic rule questions, please note which Lu (2010) count (`W`, `S`, `VP`, `C`, `T`, `DC`, `CT`, `CP`, `CN`) or index is affected.

---

## 5. Pull Request Guidelines

1. **Preserve Minimal Runtime Dependencies**: Do not introduce Java/JVM bridges, subprocess wrappers, or GUI toolkits into `src/flash_l2sca/`.
2. **Maintain Exact Lu (2010) Parity**: Any change touching `tree_ops.py`, `head_rules.py`, or `rules_lu2010.py` must pass all golden tree regression checks (`tests/test_lu2010_golden_trees.py`) with zero discrepancies and include a dedicated unit test for the new case.
3. **Keep Batch Determinism Intact**: Changes to `engine.py` must preserve exact parse-tree and index equivalence between `analyze_text()` and `analyze_batch()`.
4. **Ensure Green CI**: All pull requests are automatically tested via GitHub Actions across Linux (Python 3.10–3.12), macOS, and Windows.

---

## 6. Community Conduct

Please keep discussions constructive, respectful, and grounded in reproducible evidence. By contributing to `flash-l2sca`, you agree that your contributions will be licensed under the repository's [MIT License](LICENSE).
