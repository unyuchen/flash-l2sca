"""Hugging Face Spaces / Gradio interactive web demo for `flash-l2sca`."""

from __future__ import annotations

import time
import gradio as gr

from flash_l2sca import (
    COUNT_DESCRIPTIONS,
    COUNTS,
    FlashL2SCA,
    INDEX_DESCRIPTIONS,
    SYNTAX_GROUPS,
    explain_tree_matches,
    parse_bracketed_tree,
)

ANALYZER = FlashL2SCA(auto_download=True)

EXAMPLES = [
    ["I went home, and I slept."],
    ["I went home because I was tired."],
    [
        "Although initial benchmarks suggested that smaller models could match larger systems on routine tasks, "
        "subsequent evaluations revealed that performance degraded sharply whenever multi-step reasoning was required."
    ],
    [
        "Syntactic complexity measurement in corpus linguistics relies on hierarchical phrase-structure representations "
        "of written production across developmental stages. Phrasal elaboration through prepositional post-modification "
        "characterizes advanced academic register far more reliably than clausal subordination alone."
    ],
]


def inspect_english_text(text: str) -> tuple[str, list[list[object]], list[list[object]], str]:
    if not text or not text.strip():
        return "Please enter at least one English sentence.", [], [], ""

    t0 = time.perf_counter()
    res = ANALYZER.analyze_text(text, include_trees=True, include_subcounts=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if res.status != "ok" or res.counts is None or res.indices is None:
        return f"Unable to analyze input (`reason={res.reason}`).", [], [], ""

    ct = res.indices["C/T"]
    mlt = res.indices["MLT"]
    cnt = res.indices["CN/T"]
    summary_md = (
        f"### ⚡ Parsed in **{elapsed_ms:.1f} ms** on `{ANALYZER.device.upper()}`\n"
        f"- **Sentences (`S`)**: `{res.counts['S']}` | **Words (`W`)**: `{res.counts['W']}` | "
        f"**T-units (`T`)**: `{res.counts['T']}` | **Clauses (`C`)**: `{res.counts['C']}`\n"
        f"- **Clauses per T-unit (`C/T`)**: **`{ct:.4f}`** *(subordination depth)* | "
        f"**Mean Length of T-unit (`MLT`)**: **`{mlt:.2f}`** | "
        f"**Complex Nominals per T-unit (`CN/T`)**: **`{cnt:.4f}`** *(academic phrasal density)*"
        if (ct is not None and mlt is not None and cnt is not None)
        else f"### ⚡ Parsed in **{elapsed_ms:.1f} ms** (`T=0`, fragment/non-clausal input)"
    )

    index_rows: list[list[object]] = []
    for group_name, keys in SYNTAX_GROUPS.items():
        for k in keys:
            val = res.indices[k]
            index_rows.append(
                [
                    group_name,
                    k,
                    INDEX_DESCRIPTIONS[k],
                    round(val, 4) if val is not None else "None (zero denom)",
                ]
            )

    count_rows: list[list[object]] = [
        [k, COUNT_DESCRIPTIONS[k], res.counts[k]] for k in COUNTS
    ]

    tree_blocks: list[str] = []
    for idx, t_str in enumerate(res.trees or [], start=1):
        tree_blocks.append(f"=== Sentence {idx} Constituency Tree ===\n{t_str}")
        matches = explain_tree_matches(parse_bracketed_tree(t_str))
        hit_lines = [f"  [{sub_k}] ({len(v)}): " + " | ".join(x.split(" :: ")[0] for x in v) for sub_k, v in matches.items() if v]
        if hit_lines:
            tree_blocks.append("\n".join(hit_lines))

    return summary_md, index_rows, count_rows, "\n\n".join(tree_blocks)


with gr.Blocks(title="flash-l2sca: Zero-Java Syntactic Complexity Analyzer") as demo:
    gr.Markdown(
        "# 🌲 `flash-l2sca` — Zero-Java Syntactic Complexity Analyzer (Lu, 2010)\n"
        "Powered by **Stanford Stanza** neural constituency parsing and native Python tree predicates. "
        "Computes all **9 foundational structural counts** and **14 syntactic complexity indices** in milliseconds without Java."
    )
    inp = gr.Textbox(
        label="Input English Passage",
        lines=5,
        value=EXAMPLES[1][0],
        placeholder="Paste an English sentence, essay, or LLM response...",
    )
    btn = gr.Button("Analyze Syntactic Complexity", variant="primary")
    gr.Examples(examples=EXAMPLES, inputs=inp, label="Click a Linguistic Contrast Example")

    summary_out = gr.Markdown()
    with gr.Row():
        indices_tbl = gr.Dataframe(
            headers=["Dimension", "Index", "Definition", "Value"],
            label="14 Syntactic Complexity Indices (Lu, 2010)",
            interactive=False,
        )
        counts_tbl = gr.Dataframe(
            headers=["Code", "Syntactic Unit", "Count"],
            label="9 Foundational Structure Counts",
            interactive=False,
        )
    trees_out = gr.Code(label="Penn Treebank Constituency Trees & Matched Substructures", language=None)

    btn.click(inspect_english_text, inputs=inp, outputs=[summary_out, indices_tbl, counts_tbl, trees_out])
    demo.load(inspect_english_text, inputs=inp, outputs=[summary_out, indices_tbl, counts_tbl, trees_out])


if __name__ == "__main__":
    demo.launch()
