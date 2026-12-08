# AlpacaEval 2.0 13-Model Syntactic Fingerprint & Judge Debiasing Study (`flash-l2sca v0.2.2`)

Using `flash-l2sca v0.2.2`, we parsed **11,270 real AlpacaEval 2.0 responses** (13 frontier/open-weights models paired against the `gpt4_1106_preview` baseline across 805 prompts, judged by `weighted_alpaca_eval_gpt4_turbo`, yielding **8,808 clean multi-sentence English prose pairs**) on a single Apple Silicon MPS laptop in ~25 minutes total (100% zero-crash parsing).

![13-Model Syntactic DNA and Judge Debiasing](https://raw.githubusercontent.com/unyuchen/flash-l2sca/main/benchmarks/results/fig6_alpacaeval2_13models_showcase.png)

## Key Cross-Model Findings (Pooled Fixed-Effect OLS, `N = 8,808`)

After absorbing model fixed effects (controlling for each model's baseline capability), word-count delta (`d_W`), **and** all four Markdown formatting deltas (bullet lists, headings, bold spans, newlines), syntactic features remain **highly significant** (`F = 5.23`, `p = 8.48e-5`):

- **Complex Nominals (`CN/T`)**: **Positive** judge preference (`beta = +0.0519`, `t = +3.56`, `p = 3.73e-4`, positive in 10/13 models) — notably strengthens once Markdown list fragmentation is controlled.
- **Coordinate Phrases (`CP/T`)**: **Negative** judge preference (`beta = -0.0448`, `t = -3.20`, `p = 1.38e-3`, negative in 12/13 models) — mechanical phrase-level coordination lists hurt win probability at equal length.
- **Inter-Sentence Rhythm (`W_cv`)**: **Positive** judge preference (`beta = +0.0295`, `t = +2.90`, `p = 3.71e-3`) — varied sentence rhythm survives full Markdown formatting control.

## Per-Model Syntactic Profiles & Debiasing Table (Clean Prose Pairs)

| Model | N | Raw Win% | Words (`W`) | `MLT` | `MLC` | `C/T` | `CN/T` | `CP/T` | `W_cv` | Raw Bias `r` | After `debias_scores` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GPT-4-1106 (Baseline)** | 688+ | — | 350.7 | 20.15 | 14.69 | 1.45 | 2.33 | 0.74 | 0.502 | — | — |
| GPT-4o (2024-05) | 681 | 51.2% | 316.2 | 17.75 | 15.15 | 1.24 | 1.95 | 0.62 | 0.517 | `+0.36` | `0.00` |
| Llama-3-70B-Instruct | 688 | 32.7% | 339.5 | 17.99 | 14.99 | 1.27 | 1.93 | 0.68 | 0.559 | `+0.31` | `0.00` |
| Qwen2-72B-Instruct | 689 | 28.8% | 284.6 | 19.91 | 15.19 | 1.43 | 2.19 | 0.73 | 0.482 | `+0.34` | `0.00` |
| Claude-3-Opus | 700 | 25.8% | 219.2 | 21.84 | 19.07 | 1.34 | 2.54 | 0.86 | 0.474 | `+0.47` | `0.00` |
| Qwen1.5-72B-Chat | 668 | 25.5% | 272.3 | 20.22 | 16.89 | 1.35 | 2.32 | 0.80 | 0.479 | `+0.33` | `0.00` |
| Claude-3-Sonnet | 696 | 22.7% | 227.2 | 21.12 | 17.97 | 1.31 | 2.47 | 0.82 | 0.481 | `+0.43` | `0.00` |
| Llama-3-8B-Instruct | 696 | 21.3% | 335.5 | 18.50 | 14.60 | 1.33 | 2.01 | 0.72 | 0.550 | `+0.32` | `0.00` |
| Mistral-Large | 698 | 19.4% | 236.1 | 18.86 | 14.83 | 1.40 | 2.11 | 0.69 | 0.460 | `+0.37` | `0.00` |
| Mixtral-8x7B | 692 | 17.1% | 256.8 | 21.22 | 15.42 | 1.47 | 2.41 | 0.83 | 0.468 | `+0.28` | `0.00` |
| Gemini-Pro | 581 | 16.3% | 289.1 | 17.46 | 16.73 | 1.23 | 1.91 | 0.70 | 0.480 | `+0.36` | `0.00` |
| Tulu-2-DPO-70B | 694 | 14.1% | 239.6 | 21.01 | 15.71 | 1.47 | 2.30 | 0.83 | 0.472 | `+0.39` | `0.00` |
| Starling-LM-7B (RLAIF) | 678 | 13.6% | 329.6 | 21.15 | 16.45 | 1.41 | 2.45 | 0.88 | 0.473 | `+0.21` | `0.00` |
| GPT-3.5-Turbo-1106 | 647 | 5.7% | 142.3 | 20.26 | 17.82 | 1.30 | 2.35 | 0.88 | 0.429 | `+0.31` | `0.00` |

## Notable Model Personalities Revealed by `flash-l2sca`

- **Claude-3-Opus vs. GPT-4-1106**: Shortest flagship (`219` words vs `346`), yet highest clause compression (`MLC = 19.1` vs `14.7`) and highest complex nominal density (`CN/T = 2.54`) — heavily penalized by raw judge length bias (`r = +0.47`).
- **GPT-4o vs. GPT-4-1106**: Cuts phrase-coordination stacking sharply (`CP/T`: `0.62` vs `0.74`) and reduces complex nominal density (`CN/T`: `1.95` vs `2.33`) while maintaining slightly higher sentence-length variety (`W_cv`: `0.517` vs `0.502`).
- **Llama-3-70B-Instruct & Llama-3-8B-Instruct**: Stand out across all 14 models with the highest inter-sentence length dispersion (`W_cv = 0.559` and `0.550`) and shorter T-units (`MLT = 18.0`).
- **Starling-LM-7B-alpha (RLAIF)**: Exhibits the strongest residual syntactic sensitivity (`+2.56%` incremental `R²` beyond word count, `p = 3.2e-3`, exceeding word count's own `2.06%`).
