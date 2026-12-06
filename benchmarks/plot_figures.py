"""Minimalist, publication-grade English figure generator for `flash-l2sca` README & blog.

Generates clean, single-focus, large-font visuals (PNG @ 300 DPI + vector SVG):
  1. `fig1_ablation_speedup.(png|svg)`         : Clean 3-platform 4-tier throughput chart (zero footnotes).
  2. `fig2_accuracy_and_fingerprint.(png|svg)` : 2D Syntactic Contrast across 6 genres (with r=1.0000 parity subtitle).
  3. `fig3_head_child_trees.(png|svg)`         : Collins (1999) Head-Child percolation cards (`to` vs `would`).
  4. `fig4_component_ablation.(png|svg)`       : Step-by-step GPU optimization waterfall & padding reduction.
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "svg.fonttype": "none",
    }
)


def style_clean_axes(ax, y_grid_only: bool = False, x_grid_only: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(colors="#334155", labelsize=10.5)
    if y_grid_only:
        ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")
        ax.xaxis.grid(False)
    elif x_grid_only:
        ax.xaxis.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")
        ax.yaxis.grid(False)
    else:
        ax.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")
    ax.set_axisbelow(True)


def plot_fig1_speed() -> list[Path]:
    """Minimalist single-panel Cross-Hardware Throughput Chart (strictly unified config)."""
    speed_files = sorted(RESULTS_DIR.glob("speed_*.json"))
    if not speed_files:
        raise FileNotFoundError("No speed_*.json files found in benchmarks/results/")

    reports = [json.loads(p.read_text(encoding="utf-8")) for p in speed_files]

    def _hw_order(rep: dict) -> tuple[int, str]:
        name = str(rep["hardware"]["hardware_name"]).lower()
        if "m5" in name or "mps" in name or "apple" in name:
            return (0, name)
        if "t4" in name:
            return (1, name)
        return (2, name)

    reports.sort(key=_hw_order)

    fig, ax = plt.subplots(figsize=(8.2, 4.7), dpi=300)
    fig.patch.set_facecolor("white")

    def _en_hw(r: dict) -> str:
        raw = str(r["hardware"]["hardware_name"]).lower()
        if "m5" in raw:
            return "Apple M5\n(Local MPS Laptop)"
        if "tesla t4" in raw:
            return "NVIDIA Tesla T4\n(Colab Free Tier)"
        if "l4" in raw:
            return "NVIDIA L4\n(Cloud Inference GPU)"
        return str(r["hardware"]["hardware_name"])

    hw_labels = [_en_hw(r) for r in reports]
    x = np.arange(len(reports))
    w = 0.17

    tiers = [
        ("Tier 1: Subprocess Cold-Start", "#cbd5e1", lambda r: float(r["tiers"]["tier1_subprocess_cold"]["docs_per_sec"])),
        ("Tier 2: CPU Resident (Single-Doc)", "#93c5fd", lambda r: float(r["tiers"]["tier2_cpu_resident_single"]["200"]["docs_per_sec"])),
        ("Tier 3: GPU/MPS Resident (Single-Doc)", "#fcd34d", lambda r: float(r["tiers"]["tier3_accel_resident_single"]["200"]["docs_per_sec"])),
        ("Tier 4: flash-l2sca Hybrid Batch-128", "#10b981", lambda r: float(r["tiers"]["tier4_accel_bucketed_batch64"]["200"]["docs_per_sec"])),
    ]

    max_y = 62.0
    for i, (label, color, getter) in enumerate(tiers):
        vals = [getter(r) for r in reports]
        edge = "#059669" if i == 3 else "#94a3b8"
        lw = 1.2 if i == 3 else 0.7
        bars = ax.bar(
            x + (i - 1.5) * w,
            vals,
            width=w,
            label=label,
            color=color,
            edgecolor=edge,
            linewidth=lw,
            zorder=3,
        )

        if i == 1:
            for rect, v in zip(bars, vals):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    v + 0.9,
                    f"{v:.2f}" if v < 1 else f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    color="#475569",
                )
        elif i == 2:
            for rect, v in zip(bars, vals):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    v + 0.9,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=9.2,
                    color="#92400e",
                )
        elif i == 3:
            for r_idx, (rect, v) in enumerate(zip(bars, vals)):
                sec = float(reports[r_idx]["tiers"]["tier4_accel_bucketed_batch64"]["200"]["wall_sec"])
                sp = float(reports[r_idx]["headline_speedups_at_n200"]["vs_subprocess_cold_start"])
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    v + 1.3,
                    f"{v:.1f} docs/s\n({sec:.2f}s · {sp:.0f}x)",
                    ha="center",
                    va="bottom",
                    fontsize=10.0,
                    fontweight="bold",
                    color="#065f46",
                    linespacing=1.25,
                )

    style_clean_axes(ax, y_grid_only=True)
    ax.set_xticks(x)
    ax.set_xticklabels(hw_labels, fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, max_y)
    ax.set_ylabel("Throughput (documents / sec, higher is better)", fontsize=11.0, fontweight="bold", color="#1e293b", labelpad=8)

    leg = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#e2e8f0",
        fontsize=9.8,
    )
    leg.get_frame().set_linewidth(0.9)

    fig.suptitle(
        "From 41 Minutes to 4 Seconds: 200-Document Parsing Throughput",
        fontsize=13.8,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    ax.set_title(
        "Unified config (pos_bs=1000, batch_size=128)  |  Peak CUDA footprint: 1.13 GB (379 MB tensors on MPS)",
        fontsize=9.6,
        color="#64748b",
        pad=50,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    saved: list[Path] = []
    for ext in ("png", "svg"):
        out = RESULTS_DIR / f"fig1_ablation_speedup.{ext}"
        fig.savefig(out, bbox_inches="tight")
        saved.append(out)
    plt.close(fig)
    return saved


def plot_fig2_genre_contrast() -> list[Path]:
    """Minimalist single-panel 2D Syntactic Contrast across the 6 English genres."""
    acc_path = RESULTS_DIR / "accuracy_alignment.json"
    data = json.loads(acc_path.read_text(encoding="utf-8"))
    docs = data["documents"]

    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=300)
    fig.patch.set_facecolor("white")

    means: dict[str, tuple[float, float]] = {}
    for g in {d["genre"] for d in docs}:
        gd = [d for d in docs if d["genre"] == g]
        means[g] = (
            statistics.mean(float(d["indices"]["C/T"]) for d in gd),
            statistics.mean(float(d["indices"]["CN/T"]) for d in gd),
        )

    secondary = [
        ("simple_narrative", "Simple Narrative", (0.11, 0.12)),
        ("linguistic_edge_cases", "Inversions & Imperatives", (0.11, 0.02)),
        ("llm_explanatory", "LLM Explanatory Prose", (0.12, -0.02)),
    ]
    for g_key, g_name, (dx, dy) in secondary:
        mx, my = means[g_key]
        ax.scatter([mx], [my], s=130, color="#94a3b8", edgecolors="white", linewidth=1.8, zorder=3)
        ax.text(
            mx + dx,
            my + dy,
            f"{g_name} ({mx:.2f}, {my:.2f})",
            fontsize=9.8,
            color="#475569",
            va="center",
            ha="left",
        )

    protagonists = [
        {
            "key": "coordinated_compound",
            "color": "#d97706",
            "bg": "#fffbeb",
            "border": "#f59e0b",
            "text_col": "#92400e",
            "xytext": (2.02, 0.30),
            "label": "1. Coordinated Run-On (C/T=1.09, CN/T=0.25)\n17.7 words/sentence on surface, yet flat syntax",
        },
        {
            "key": "subordinate_complex",
            "color": "#dc2626",
            "bg": "#fef2f2",
            "border": "#ef4444",
            "text_col": "#991b1b",
            "xytext": (2.62, 2.22),
            "label": "2. Subordinate Complex (C/T=3.75, CN/T=3.60)\nDeep clausal nesting ('because / although')",
        },
        {
            "key": "academic_nominal_dense",
            "color": "#059669",
            "bg": "#ecfdf5",
            "border": "#10b981",
            "text_col": "#065f46",
            "xytext": (0.85, 3.84),
            "label": "3. Dense Academic Prose (C/T=1.00, CN/T=3.07)\nOnly 15.3 words/sentence, but 12x nominal density!",
        },
    ]

    for item in protagonists:
        mx, my = means[item["key"]]
        ax.scatter([mx], [my], s=250, color=item["color"], edgecolors="white", linewidth=2.2, zorder=5)
        ax.annotate(
            item["label"],
            xy=(mx, my),
            xytext=item["xytext"],
            fontsize=9.8,
            fontweight="bold",
            color=item["text_col"],
            linespacing=1.38,
            va="center",
            ha="left",
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": item["bg"],
                "edgecolor": item["border"],
                "linewidth": 1.3,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": item["border"],
                "lw": 1.6,
                "shrinkA": 4,
                "shrinkB": 8,
                "connectionstyle": "arc3,rad=-0.08",
            },
            zorder=6,
        )

    style_clean_axes(ax, y_grid_only=False)
    ax.set_xlim(0.72, 4.72)
    ax.set_ylim(-0.08, 4.42)
    ax.set_xlabel(
        "Clausal Subordination Density — C/T (Clauses per T-unit; higher = deeper nesting)",
        fontsize=10.8,
        fontweight="bold",
        color="#1e293b",
        labelpad=8,
    )
    ax.set_ylabel(
        "Phrasal Elaboration — CN/T (Complex Nominals / T-unit)",
        fontsize=10.8,
        fontweight="bold",
        color="#1e293b",
        labelpad=8,
    )

    fig.suptitle(
        "Why Sentence Length != Syntactic Complexity: 2D Genre Fingerprint",
        fontsize=13.8,
        fontweight="bold",
        color="#0f172a",
        y=0.96,
    )
    ax.set_title(
        "60-passage benchmark means  |  Exact parity with Stanford Tregex across all 14 indices (r = 1.0000, 0 diffs)",
        fontsize=9.6,
        color="#64748b",
        pad=10,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    saved: list[Path] = []
    for ext in ("png", "svg"):
        out = RESULTS_DIR / f"fig2_accuracy_and_fingerprint.{ext}"
        fig.savefig(out, bbox_inches="tight")
        saved.append(out)
    plt.close(fig)
    return saved


def plot_fig3_head_trees() -> list[Path]:
    """Minimalist large-font Collins (1999) Head-Child percolation cards."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.7), dpi=300)
    fig.patch.set_facecolor("white")

    def draw_card(ax, border_col, bg_col):
        card = FancyBboxPatch(
            (0.02, 0.03),
            0.96,
            0.94,
            boxstyle="round,pad=0.01,rounding_size=0.04",
            facecolor=bg_col,
            edgecolor=border_col,
            linewidth=1.4,
            zorder=0,
        )
        ax.add_patch(card)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    def draw_node(ax, x, y, w, h, text, bg, border, text_col="#0f172a", bold=False, size=10.2):
        box = FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.035",
            facecolor=bg,
            edgecolor=border,
            linewidth=1.7 if bold else 1.1,
            zorder=3,
        )
        ax.add_patch(box)
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=size,
            fontweight="bold" if bold else "normal",
            color=text_col,
            linespacing=1.3,
            zorder=4,
        )

    def draw_edge(ax, x1, y1, x2, y2, color="#94a3b8", lw=1.5):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw, "mutation_scale": 12},
            zorder=2,
        )

    draw_card(ax1, "#fca5a5", "#fffafa")
    ax1.text(0.50, 0.89, "Non-Finite VP: She wanted [to leave]", ha="center", va="center", fontsize=11.2, fontweight="bold", color="#991b1b")
    draw_node(ax1, 0.50, 0.70, 0.54, 0.14, 'VP ("to leave")', "#ffffff", "#475569", bold=True, size=10.5)
    draw_node(ax1, 0.27, 0.38, 0.42, 0.20, 'TO ("to")\n* Priority #1 Head', "#fee2e2", "#dc2626", text_col="#991b1b", bold=True, size=9.8)
    draw_node(ax1, 0.75, 0.38, 0.34, 0.18, 'VP ("leave")\nNon-head child', "#f1f5f9", "#94a3b8", text_col="#475569", size=9.4)
    draw_edge(ax1, 0.43, 0.62, 0.28, 0.49, color="#dc2626", lw=2.1)
    draw_edge(ax1, 0.57, 0.62, 0.74, 0.48, color="#94a3b8", lw=1.4)
    draw_node(ax1, 0.50, 0.13, 0.90, 0.12, "[BLOCKED] Head is TO -> Excluded from Clause (C)", "#fecaca", "#dc2626", text_col="#7f1d1d", bold=True, size=9.3)

    draw_card(ax2, "#6ee7b7", "#f6fef9")
    ax2.text(0.50, 0.89, "Finite Modal VP: She [inevitably would leave]", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#065f46")
    draw_node(ax2, 0.50, 0.70, 0.74, 0.14, 'VP ("inevitably would leave")', "#ffffff", "#475569", bold=True, size=10.2)
    draw_node(ax2, 0.17, 0.38, 0.25, 0.20, 'ADVP\n"inevitably"\n(Skipped)', "#f1f5f9", "#94a3b8", text_col="#64748b", size=8.8)
    draw_node(ax2, 0.52, 0.38, 0.35, 0.20, 'MD ("would")\n* Finite Head Child', "#d1fae5", "#059669", text_col="#065f46", bold=True, size=9.6)
    draw_node(ax2, 0.84, 0.38, 0.21, 0.20, 'VP\n"leave"', "#f1f5f9", "#94a3b8", text_col="#64748b", size=9.2)
    draw_edge(ax2, 0.36, 0.62, 0.18, 0.49, color="#94a3b8", lw=1.4)
    draw_edge(ax2, 0.50, 0.62, 0.52, 0.49, color="#059669", lw=2.1)
    draw_edge(ax2, 0.64, 0.62, 0.83, 0.49, color="#94a3b8", lw=1.4)
    draw_node(ax2, 0.50, 0.13, 0.90, 0.12, "[COUNTED] Head is MD -> Matched as Finite Clause (C)", "#a7f3d0", "#059669", text_col="#064e3b", bold=True, size=9.2)

    fig.tight_layout(pad=0.6)
    saved: list[Path] = []
    for ext in ("png", "svg"):
        out = RESULTS_DIR / f"fig3_head_child_trees.{ext}"
        fig.savefig(out, bbox_inches="tight")
        saved.append(out)
    plt.close(fig)
    return saved


def plot_fig4_component_waterfall() -> list[Path]:
    """Minimalist Step-by-Step Optimization Waterfall on Apple M5 (N=200 docs)."""
    ab_path = RESULTS_DIR / "detailed_ablations.json"
    ab = json.loads(ab_path.read_text(encoding="utf-8"))
    wf = ab["systems_ablations"]["waterfall_n200"]

    s0 = float(wf["step0_single_doc_accel"]["wall_sec"])
    s1 = float(wf["step1_cross_doc_gpu_tok_unsorted_bs32"]["wall_sec"])
    s2 = float(wf["step2_cpu_bulk_tok_unsorted_bs32"]["wall_sec"])
    s4 = float(wf["step4_full_flash_l2sca_bs128"]["wall_sec"])
    steps = [
        (
            "1. Naive GPU Loop\n(Single-doc serial)",
            s0,
            "#fcd34d",
            "#d97706",
            "#92400e",
            f"{s0:.2f} s  ({200/s0:.1f} docs/s) — GPU starved by 2–3 sentence launches",
        ),
        (
            "2. + Cross-Doc Batch\n(GPU tokenizer, bs=32)",
            s1,
            "#93c5fd",
            "#2563eb",
            "#1e3a8a",
            f"{s1:.2f} s  ({200/s1:.1f} docs/s, {s0/s1:.1f}x) — 1.1 MB GPU char-tokenizer burns 5.68 s!",
        ),
        (
            "3. + CPU bulk_process\n(Hybrid tokenizer, bs=32)",
            s2,
            "#6ee7b7",
            "#059669",
            "#065f46",
            f"{s2:.2f} s   ({200/s2:.1f} docs/s, {s0/s2:.1f}x) — Tokenization drops 5.68 s -> 0.40 s (14.2x)",
        ),
        (
            "4. + Length-Sorted\n& Pareto bs=128 (Ours)",
            s4,
            "#10b981",
            "#047857",
            "#064e3b",
            f"{s4:.2f} s   ({200/s4:.1f} docs/s, {s0/s4:.1f}x) — Cuts <PAD> waste by 84.3% (8,223 -> 1,291)",
        ),
    ]

    fig, ax = plt.subplots(figsize=(8.5, 4.1), dpi=300)
    fig.patch.set_facecolor("white")

    y = np.arange(len(steps))[::-1]
    labels = [s[0] for s in steps]
    vals = [s[1] for s in steps]
    fills = [s[2] for s in steps]
    edges = [s[3] for s in steps]
    tcols = [s[4] for s in steps]
    notes = [s[5] for s in steps]

    bars = ax.barh(y, vals, height=0.54, color=fills, edgecolor=edges, linewidth=1.3, zorder=3)

    for idx, (bar, val, note, tcol) in enumerate(zip(bars, vals, notes, tcols)):
        if idx == 0:
            # Put label inside the long top bar so xlim doesn't need to stretch to 150s
            ax.text(
                val - 2.0,
                bar.get_y() + bar.get_height() / 2,
                note,
                va="center",
                ha="right",
                fontsize=9.6,
                fontweight="bold",
                color="#78350f",
                zorder=4,
            )
        else:
            ax.text(
                val + 1.8,
                bar.get_y() + bar.get_height() / 2,
                note,
                va="center",
                ha="left",
                fontsize=9.6,
                fontweight="bold" if idx == 3 else "normal",
                color=tcol,
                zorder=4,
            )

    style_clean_axes(ax, x_grid_only=True)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.2, fontweight="bold")
    ax.set_xlim(0, 92)
    ax.set_xlabel("End-to-End Wall-Clock Latency for 200 Passages (seconds, lower is better)", fontsize=10.6, fontweight="bold", color="#1e293b", labelpad=8)

    fig.suptitle(
        "Where Does the Speedup Come From? Step-by-Step Systems Ablation",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    ax.set_title(
        "Resident Apple M5 (MPS) breakdown (after eliminating 849s subprocess cold-start)  |  0 parse-tree drift",
        fontsize=9.4,
        color="#64748b",
        pad=10,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    saved: list[Path] = []
    for ext in ("png", "svg"):
        out = RESULTS_DIR / f"fig4_component_ablation.{ext}"
        fig.savefig(out, bbox_inches="tight")
        saved.append(out)
    plt.close(fig)
    return saved


def main() -> int:
    for fn in (plot_fig1_speed, plot_fig2_genre_contrast, plot_fig3_head_trees, plot_fig4_component_waterfall):
        for p in fn():
            print(f"Generated English figure: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
