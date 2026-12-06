"""Minimalist, publication-grade English figure generator for `flash-l2sca` README & blog.

Generates clean, single-focus, large-font visuals (PNG @ 300 DPI + vector SVG):
  1. `fig1_ablation_speedup.(png|svg)`         : Cross-hardware 4-tier throughput & latency callouts.
  2. `fig2_accuracy_and_fingerprint.(png|svg)` : 2D Syntactic Contrast across 6 genres (with r=1.0000 parity subtitle).
  3. `fig3_head_child_trees.(png|svg)`         : Collins (1999) Head-Child percolation cards (`to` vs `would`).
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


def style_clean_axes(ax, y_grid_only: bool = False) -> None:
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
    else:
        ax.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")
    ax.set_axisbelow(True)


def plot_fig1_speed() -> list[Path]:
    """Minimalist single-panel Cross-Hardware Throughput Chart."""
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
        if "a100" in name:
            return (3, name)
        return (2, name)

    reports.sort(key=_hw_order)

    fig, ax = plt.subplots(figsize=(8.4, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    def _en_hw(r: dict) -> str:
        raw = str(r["hardware"]["hardware_name"]).lower()
        if "m5" in raw:
            return "Apple M5\n(Local MPS)"
        if "tesla t4" in raw:
            return "Tesla T4\n(Colab Free)"
        if "l4" in raw:
            return "NVIDIA L4\n(Colab)"
        if "a100" in raw:
            return "A100-80GB*\n(Colab Pro)"
        return str(r["hardware"]["hardware_name"])

    hw_labels = [_en_hw(r) for r in reports]
    x = np.arange(len(reports))
    w = 0.18

    tiers = [
        ("Tier 1: Subprocess Cold-Start", "#cbd5e1", lambda r: float(r["tiers"]["tier1_subprocess_cold"]["docs_per_sec"])),
        ("Tier 2: CPU Resident (Single-Doc)", "#93c5fd", lambda r: float(r["tiers"]["tier2_cpu_resident_single"]["200"]["docs_per_sec"])),
        ("Tier 3: GPU/MPS Resident (Single-Doc)", "#fcd34d", lambda r: float(r["tiers"]["tier3_accel_resident_single"]["200"]["docs_per_sec"])),
        ("Tier 4: flash-l2sca Hybrid Batch-128", "#10b981", lambda r: float(r["tiers"]["tier4_accel_bucketed_batch64"]["200"]["docs_per_sec"])),
    ]

    max_y = 63.0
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

        if i == 2:
            for rect, v in zip(bars, vals):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    v + 1.0,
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
                    fontsize=9.6,
                    fontweight="bold",
                    color="#065f46",
                    linespacing=1.25,
                )

    style_clean_axes(ax, y_grid_only=True)
    ax.set_xticks(x)
    ax.set_xticklabels(hw_labels, fontsize=10.5, fontweight="bold")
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
        "Cold-start baseline: 0.08–0.24 docs/s (14–41 min)  |  Peak accelerator footprint: ~0.4–1.1 GB",
        fontsize=9.8,
        color="#64748b",
        pad=52,
    )
    fig.text(
        0.98,
        0.005,
        "*A100-80GB measured at pos_bs=128, batch_size=128; M5/T4/L4 use default pos_bs=1000, batch_size=128.",
        ha="right",
        fontsize=8.5,
        color="#64748b",
    )

    fig.tight_layout(rect=(0, 0.025, 1, 0.93))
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

    # Left Card: Non-finite infinitive
    draw_card(ax1, "#fca5a5", "#fffafa")
    ax1.text(0.50, 0.89, "Non-Finite VP: She wanted [to leave]", ha="center", va="center", fontsize=11.2, fontweight="bold", color="#991b1b")
    draw_node(ax1, 0.50, 0.70, 0.54, 0.14, 'VP ("to leave")', "#ffffff", "#475569", bold=True, size=10.5)
    draw_node(ax1, 0.27, 0.38, 0.42, 0.20, 'TO ("to")\n* Priority #1 Head', "#fee2e2", "#dc2626", text_col="#991b1b", bold=True, size=9.8)
    draw_node(ax1, 0.75, 0.38, 0.34, 0.18, 'VP ("leave")\nNon-head child', "#f1f5f9", "#94a3b8", text_col="#475569", size=9.4)
    draw_edge(ax1, 0.43, 0.62, 0.28, 0.49, color="#dc2626", lw=2.1)
    draw_edge(ax1, 0.57, 0.62, 0.74, 0.48, color="#94a3b8", lw=1.4)
    draw_node(ax1, 0.50, 0.13, 0.90, 0.12, "[BLOCKED] Head is TO -> Excluded from Clause (C)", "#fecaca", "#dc2626", text_col="#7f1d1d", bold=True, size=9.3)

    # Right Card: Finite modal VP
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


def main() -> int:
    for fn in (plot_fig1_speed, plot_fig2_genre_contrast, plot_fig3_head_trees):
        for p in fn():
            print(f"Generated English figure: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
