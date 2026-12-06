"""Generate a self-contained 1-click Google Colab benchmark notebook (`colab_t4_a100_benchmark.ipynb`).

Embeds the lightweight `flash_l2sca` source files and `public_eval_corpus.jsonl` directly into
Setup Cell 1 so the user can drag-and-drop this single `.ipynb` file into Google Colab
(T4 or A100 runtime) and click `Run all` BEFORE publishing the repository to GitHub/PyPI!
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import zipfile

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_NB = ROOT_DIR / "benchmarks" / "colab_t4_a100_benchmark.ipynb"


def build_embedded_zip_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(ROOT_DIR / "pyproject.toml", "pyproject.toml")
        zf.write(ROOT_DIR / "LICENSE", "LICENSE")
        zf.write(ROOT_DIR / "README.md", "README.md")
        for py in sorted((ROOT_DIR / "src" / "flash_l2sca").glob("*.py")):
            zf.write(py, f"src/flash_l2sca/{py.name}")
        zf.write(
            ROOT_DIR / "benchmarks" / "data" / "public_eval_corpus.jsonl",
            "benchmarks/data/public_eval_corpus.jsonl",
        )
        zf.write(
            ROOT_DIR / "benchmarks" / "run_speed_benchmark.py",
            "benchmarks/run_speed_benchmark.py",
        )
        zf.write(
            ROOT_DIR / "benchmarks" / "plot_figures.py",
            "benchmarks/plot_figures.py",
        )
        # Ship previously measured Tier 1-3 CUDA baselines so Colab only re-measures Tier 4 + batch sweep
        for prev in sorted((ROOT_DIR / "benchmarks" / "results").glob("speed_cuda_*.json")):
            zf.write(prev, f"benchmarks/results/{prev.name}")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_cell(cell_type: str, source_lines: list[str]) -> dict:
    cell: dict[str, object] = {
        "cell_type": cell_type,
        "metadata": {},
        "source": [line if line.endswith("\n") else line + "\n" for line in source_lines],
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def main() -> int:
    payload_b64 = build_embedded_zip_b64()

    cells = [
        make_cell(
            "markdown",
            [
                "# `flash-l2sca` Google Colab GPU Benchmark (NVIDIA T4 / L4 / A100)",
                "",
                "**Zero-Setup Self-Contained Benchmark Notebook** (`https://github.com/unyuchen/flash-l2sca`):",
                "1. Select **`Runtime` -> `Change runtime type`** and choose **`T4 GPU`** (Free) or **`L4` / `A100 GPU`** (Colab Pro).",
                "2. Click **`Runtime` -> `Run all`** (~2 minutes).",
                "3. The final cell prints and auto-downloads `speed_cuda_<gpu>.json`.",
            ],
        ),
        make_cell(
            "code",
            [
                "# Step 1: Check GPU & unpack self-contained flash-l2sca workspace",
                "import base64, io, os, subprocess, sys, zipfile",
                "from pathlib import Path",
                "",
                "import torch",
                "print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())",
                "if torch.cuda.is_available():",
                "    print('Detected GPU:', torch.cuda.get_device_name(0))",
                "    print('Total VRAM  :', round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2), 'GB')",
                "else:",
                "    print('⚠️ WARNING: CUDA GPU not enabled! Go to Runtime -> Change runtime type -> T4 / A100 GPU.')",
                "",
                f"PAYLOAD_B64 = '{payload_b64}'",
                "WORK_DIR = Path('/content/flash-l2sca')",
                "WORK_DIR.mkdir(parents=True, exist_ok=True)",
                "with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD_B64))) as zf:",
                "    zf.extractall(WORK_DIR)",
                "print('Extracted self-contained workspace to:', WORK_DIR)",
            ],
        ),
        make_cell(
            "code",
            [
                "# Step 2: Install Stanza & flash-l2sca and download English constituency models (~200 MB)",
                "!pip install -q stanza scipy matplotlib",
                "!pip install -q --no-deps -e /content/flash-l2sca",
                "",
                "import stanza",
                "MODEL_DIR = '/content/flash-l2sca/.stanza_resources'",
                "stanza.download('en', model_dir=MODEL_DIR, processors='tokenize,pos,constituency', verbose=True)",
            ],
        ),
        make_cell(
            "code",
            [
                "# Step 3: Re-measure Tier 4 (tuned batch sizes) + batch-size sweep. Tier 1-3 baselines are reused",
                "!python /content/flash-l2sca/benchmarks/run_speed_benchmark.py --sizes 10 50 200 --fast-update-tier4",
            ],
        ),
        make_cell(
            "code",
            [
                "# Step 4: Inspect JSON summary & auto-download result file to bring back to your Mac!",
                "import glob, json",
                "from pathlib import Path",
                "",
                "result_files = sorted(glob.glob('/content/flash-l2sca/benchmarks/results/speed_*.json'))",
                "assert result_files, 'No benchmark output found!'",
                "latest = Path(max(result_files, key=lambda p: Path(p).stat().st_mtime))",
                "print('=== COPY THIS JSON OR USE THE AUTO-DOWNLOADED FILE ===\\n')",
                "print(latest.read_text(encoding='utf-8'))",
                "",
                "try:",
                "    from google.colab import files",
                "    files.download(str(latest))",
                "except Exception as e:",
                "    print('Auto-download skipped (not in browser Colab):', e)",
            ],
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built self-contained Colab notebook: {OUT_NB} ({OUT_NB.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
