# Measuring the Syntactic DNA and Judge Debiasing of 13 Major LLMs with flash-l2sca

> **TL;DR**: In the previous [flash-l2sca technical blog post](https://unyuchen.github.io/blog/flash-l2sca/), we sped up L2SCA syntactic complexity analysis by 184–519× and implemented a judge-debiasing interface `debias_scores()`. Back then, however, we only demonstrated it on simulated scores, which amounted to writing our own exam and grading it ourselves. With the **`v0.2.2`** update, we ran a stress test pulling Stanford **AlpacaEval 2.0**'s publicly released evaluation logs across **13 major LLMs spanning OpenAI, Anthropic, Meta, Mistral, Qwen, Google, and RLAIF/DPO families—11,270 real responses and real GPT-4-Turbo judge logs in total**—and parsed every single one on a MacBook Air in 25 minutes with zero errors. Across **8,808 clean multi-sentence English prose pairs**, a consistent cross-model pattern emerged: **even after stripping out both word-count differences and Markdown formatting (bullet lists, bolding, headings, and newlines), the GPT-4-Turbo judge still exhibits significant syntactic preferences—favoring denser complex nominals (`CN/T` +) and varied sentence-length rhythm (`W_cv` +), while penalizing rigid phrase-level coordination (`CP/T` −)**.

---

## 1. Moving Beyond Paper Exercises

After finishing `flash-l2sca v0.2.0`, lingering doubts remained in my mind.

In the earlier case study, to demonstrate that `debias_scores()` could strip away a judge's preference for "pseudo-academic prose," we constructed a synthetic judge score biased toward complex nominals (`CN/T`) on the HC3 corpus, then regressed `CN/T` back out with linear regression—watching the correlation `r` drop neatly from `+0.52` to `0.00`.

Yet there is a fatal flaw here: **"If you synthesize a score linearly correlated with `CN/T` and then use linear regression to subtract `CN/T`, isn't `r` returning to `0.00` a mathematical tautology? Put into a real-world LLM-as-a-Judge pipeline, can this toolkit actually survive contact with reality?"**

To be clear upfront: under in-sample OLS residualization, **having `r = 0.00` *after* debiasing is indeed an algebraic identity**; what requires real-world empirical testing is **whether production LLM judges actually exhibit significant syntactic bias *before* debiasing (`r_before != 0`)**, rather than inventing a synthetic illness just to cure it.

So I decided to drop the simulated scores and turn to the classic real-world open-source benchmark: **Stanford AlpacaEval 2.0** (Dubois et al., 2024).

Fortunately, Stanford has already open-sourced the full per-example evaluation logs graded by the **GPT-4-Turbo judge (`weighted_alpaca_eval_gpt4_turbo`)** on GitHub. Every single prompt records:
- The baseline response (`output_1`: `gpt4_1106_preview`)
- The challenger response (`output_2`: each open- or closed-weights LLM)
- The real continuous judge win probability (`preference ∈ [1.0, 2.0]`, computed from GPT-4-Turbo's real token `logprobs`; subtracting `1.0` directly gives the challenger's real `0%` to `100%` win probability on that prompt)

---

## 2. Plot Twists in Practice: Real Findings Across 13 Models

Once the environment was ready, we pulled **13 mainstream models spanning 7 major model families** locally and ran an end-to-end stress test on an ordinary MacBook Air:
- **Total parsed**: `13 × 805` (challengers) + `805` (the `gpt4_1106_preview` baseline parsed once and cached) = **11,270 real long responses**, averaging ~280–350 words and ~18–23 sentences each.
- **Runtime & stability**: ~**25 minutes** total, with **zero crashes and zero parse failures**.
- **Data filtering**: After filtering out responses containing code blocks/math formulas or single-sentence outputs (`S < 2`), **8,808 clean multi-sentence English prose pairs** remained (~85%).

The investigation unfolded through **three unexpected plot twists**.

### Twist 1: Probing Llama-3-70B First—Pairwise Deltas Are What Actually Matter
At first, looking solely at the candidate model `Meta-Llama-3-70B-Instruct`'s own word count `W2`, its correlation with judge win probability was practically zero (`r = -0.02`). Why? Because prompts themselves vary wildly in expected length: on a prompt asking for a 500-word explainer, both GPT-4 and Llama-3 write ~500 words, so absolute word count mostly reflects the *prompt type*.

The moment we switched to **pairwise deltas—challenger minus baseline (`d_W = W2 - W1`)**—the judge's bias jumped right off the screen: `r(win, d_W)` shot up to **`+0.283` ($p = 4.1 \times 10^{-14}$)**.

Even more counterintuitively, I had originally guessed the judge loved complex nominals (`CN/T`) most, yet in the univariate Llama-3 check `d_CN/T` sat right around `0`. Instead, the newly added **inter-sentence rhythm dispersion (`d_W_cv`)** surged to **`r = +0.184` (`p = 0.0025`)** even on **strictly length-matched pairs** (`N = 269`, mean word difference just `-0.02` words).

### Twist 2: Could High `W_cv` Be Driven by Markdown Lists and Short Headings?
Popping champagne at halftime is a cardinal sin—text may also carry a "formatting effect" that distracts from the syntactic structure we want to focus on. Therefore, I immediately spot-checked several length-matched, high-`W_cv` winning responses, and sure enough, a clue surfaced:
- Take the prompt *"How many black holes are known to exist?"*: the baseline GPT-4 wrote 344 words as unbroken prose paragraphs (`bullets = 0`, `W_cv = 0.263`), while Llama-3 wrote 303 words opening with an exclamation, a bold subheading, and 14 bullet points (`W_cv = 0.743`)—winning with a `99.8%` probability.
- Statistically, Markdown bullet counts (`d_md_bullets`, `r = +0.179`) and bold spans (`d_md_bolds`, `r = +0.128`) indeed strongly boost judge win probability while incidentally raising `W_cv`.

So **after controlling for BOTH word count AND all four Markdown formatting features (bullets, headings, bold spans, and newlines)**, does any syntactic signal survive?

### Twist 3: Pooling All 13 Models in a Model-Fixed-Effect Regression
A single model yields fewer than 700 prose pairs, making subtle signals easy to drown out under model-specific quirks and large length gaps. For instance, **Claude-3-Opus** averages 127 fewer words than GPT-4, so word-count difference alone absorbs `21.8%` of win-rate variance. (As a side note, on Claude-3-Opus, `flash-l2sca`'s exact lexical word count `d_W` explains `21.8%` of variance—far outperforming the coarse character count `13.9%` used by official Length-Controlled AlpacaEval.)

When we pooled all **13 models from diverse labs**, demeaned each model's own average win rate (**model fixed effects**, preventing genuine model capability from being mistaken for syntactic bias), and **simultaneously controlled for word-count delta `d_W` plus all 4 Markdown formatting deltas**, the picture snapped into sharp focus:

- **Joint incremental significance of syntax**: **$F = 5.23, p = 8.48 \times 10^{-5}$**—less than a 1-in-10,000 chance of coincidence. (Controlling for lexical word count `d_W` alone gives $p = 1.39 \times 10^{-5}$; controlling for official character length `d_char_len` alone gives $p = 9.79 \times 10^{-6}$.)
- **Three remarkably consistent cross-model judge preferences**:
  1. **Favors denser complex nominals (`CN/T` positive: `beta = +0.0519, p = 3.73e-4 ***`)**: Positive in **10 out of 13 models**. Interestingly, **stripping away Markdown list formatting actually made `CN/T` significantly stronger**—in the earlier univariate Llama-3 look, `CN/T` and `CP/T` pulled in opposite directions and cancelled each other out while short bullet lists diluted nominal density; once formatting was controlled, the bias surfaced cleanly.
  2. **Penalizes rigid phrase-level coordination (`CP/T` negative: `beta = -0.0448, p = 1.38e-3 **`)**: Negative in **12 out of 13 models**. At equal length, answers stuffed with mechanical `A and B and C` phrase lists consistently lose points.
  3. **Favors varied sentence-length rhythm (`W_cv` positive: `beta = +0.0295, p = 3.71e-3 **`)**: Even after locking down bullets, headings, bold spans, and newlines, our inter-sentence rhythm metric stays statistically significant.

> **To be completely candid**, in absolute effect size, **word count (`+0.276`) > Markdown bullets & bolding (`+0.100 / +0.072`) > pure syntactic structure (`+0.052 / -0.045 / +0.030`)**. Precisely because length and formatting speak louder, syntactic bias is easily buried in a few hundred samples. **It takes a 100× faster engine like `flash-l2sca` to parse ten thousand real responses in one sitting and bring this hidden third layer of syntactic preference ($p < 10^{-4}$) cleanly into view.**

---

## 3. Reading the "Syntactic DNA" of 14 Major LLMs at a Glance

Placing all 13 challengers alongside the `GPT-4-1106` baseline on the exact same 805 AlpacaEval 2.0 prompts and plotting a 7-dimensional syntactic heatmap reveals each model family's writing "DNA fingerprint" at a single glance:

![Syntactic DNA of 14 Major LLMs and Per-Model Judge Debiasing Across 13 Models](https://raw.githubusercontent.com/unyuchen/flash-l2sca/main/benchmarks/results/fig6_alpacaeval2_13models_showcase.png)

Here is the full side-by-side breakdown across all 14 models:

| Model | Clean Pairs `N` | Raw Win% | Words `W` | `MLT` | `MLC` | `C/T` | `CN/T` | `CP/T` | Rhythm `W_cv` | Bias `r` Before | `r` After |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GPT-4-1106 (Baseline)** | 688+ | — | 350.7 | 20.15 | 14.69 | 1.45 | 2.33 | 0.74 | 0.502 | — | — |
| **GPT-4o (2024-05)** | 681 | 51.2% | 316.2 | 17.75 | 15.15 | 1.24 | **1.95** | **0.62** | 0.517 | `+0.36` | `0.00` |
| **Llama-3-70B-Instruct** | 688 | 32.7% | 339.5 | 17.99 | 14.99 | 1.27 | **1.93** | 0.68 | **0.559** | `+0.31` | `0.00` |
| **Qwen2-72B-Instruct** | 689 | 28.8% | 284.6 | 19.91 | 15.19 | 1.43 | 2.19 | 0.73 | 0.482 | `+0.34` | `0.00` |
| **Claude-3-Opus** | 700 | 25.8% | **219.2** | **21.84** | **19.07** | 1.34 | **2.54** | 0.86 | 0.474 | **`+0.47`** | `0.00` |
| **Qwen1.5-72B-Chat** | 668 | 25.5% | 272.3 | 20.22 | 16.89 | 1.35 | 2.32 | 0.80 | 0.479 | `+0.33` | `0.00` |
| **Claude-3-Sonnet** | 696 | 22.7% | 227.2 | 21.12 | 17.97 | 1.31 | 2.47 | 0.82 | 0.481 | `+0.43` | `0.00` |
| **Llama-3-8B-Instruct** | 696 | 21.3% | 335.5 | 18.50 | 14.60 | 1.33 | 2.01 | 0.72 | **0.550** | `+0.32` | `0.00` |
| **Mistral-Large** | 698 | 19.4% | 236.1 | 18.86 | 14.83 | 1.40 | 2.11 | 0.69 | 0.460 | `+0.37` | `0.00` |
| **Mixtral-8x7B** | 692 | 17.1% | 256.8 | 21.22 | 15.42 | 1.47 | 2.41 | 0.83 | 0.468 | `+0.28` | `0.00` |
| **Gemini-Pro** | 581 | 16.3% | 289.1 | 17.46 | 16.73 | 1.23 | 1.91 | 0.70 | 0.480 | `+0.36` | `0.00` |
| **Tulu-2-DPO-70B** | 694 | 14.1% | 239.6 | 21.01 | 15.71 | 1.47 | 2.30 | 0.83 | 0.472 | `+0.39` | `0.00` |
| **Starling-LM-7B (RLAIF)** | 678 | 13.6% | 329.6 | 21.15 | 16.45 | 1.41 | 2.45 | **0.88** | 0.473 | `+0.21` | `0.00` |
| **GPT-3.5-Turbo-1106** | 647 | 5.7% | **142.3** | 20.26 | 17.82 | 1.30 | 2.35 | **0.88** | **0.429** | `+0.31` | `0.00` |

- **Claude-3-Opus, the minimalist academic**: The shortest flagship (`219` words vs. GPT-4's `351`), yet the double champion in single-clause compression (`MLC = 19.1`) and complex nominal density (`CN/T = 2.54`)—making it the single biggest casualty of raw judge length bias (`r = +0.47`).
- **GPT-4o vs. GPT-4-1106—a visible *"Detroit: Become Human"* shift**: Moving from GPT-4-1106 to GPT-4o, OpenAI visibly pruned rigid phrase-coordination lists (`CP/T` plunged from `0.74` to a field-low **`0.62`**) and heavy nominal stacking (`CN/T` fell from `2.33` to `1.95`), while nudging sentence-length rhythm variety upward (`W_cv`: `0.502 -> 0.517`).
- **The Llama-3 family turned into a rapper**: Both 70B and 8B sit atop all 14 models in sentence-length rhythm dispersion (`W_cv = 0.559` and `0.550`)—punchy T-units, varied cadence, light on bloated nouns.
- **Starling-LM-7B, the RLAIF stylistic outlier**: Uniquely on this RLAIF-trained 7B model, incremental variance explained by syntax (`+2.56%`, `p = 0.0032`) actually surpasses word count itself (`2.06%`).

---

## 4. How `debias_scores()` Works—and Its Real-World Effect

![HC3 Human vs. ChatGPT Syntactic Divergence and Real AlpacaEval 2.0 Judge Debiasing Across 13 Models](https://raw.githubusercontent.com/unyuchen/flash-l2sca/main/benchmarks/results/fig5_human_llm_alignment.png)

When looking at Panel `(b)` for the first time, two natural questions usually come up:

**Question 1: We didn't re-call GPT-4—so where does the debiased blue win-rate curve come from?**
Think of it like post-race **calibration** in Formula 1: all 8,808 races have already been run and the official lap sheets (the red curve) are already in hand, so the drivers don't need to race again. We use `flash-l2sca` as a telemetry recorder to log the word-count delta and syntactic deltas of every matchup, fit a linear regression to estimate the judge's "bias exchange rate," and subtract out the bonus or penalty earned purely from length and syntactic style. That gives the debiased blue curve—at zero API cost and in milliseconds.

**Question 2: What exactly is `r`, and why does it drop to an exact `0.00` after debiasing?**
`r` is the **Pearson linear correlation coefficient**, bounded between `-1` and `+1`. On the red curve, `r = +0.36` means the judge clearly favors longer/more structurally skewed matchups, inflating win probability **5.3×** across quintiles from **`8.4%` up to `44.7%`**.

Picture the raw judge score as a bamboo pole planted at an angle in the ground, where the ground represents the direction of confounder bias; `r = +0.36` is the shadow the pole casts along the ground. Geometrically, `debias_scores()` (ordinary-least-squares residualization) **cleanly cuts away the entire shadow along the ground, leaving only the component strictly perpendicular (90°) to it**. Because it is strictly perpendicular, its new shadow along the ground is mathematically guaranteed to be **`0.00`**. Meanwhile, because positive and negative adjustments cancel out symmetrically, the overall mean win rate of **`22.8%`** is preserved down to the last decimal. *(Notice the blue curve isn't a ruler-straight line but has a gentle U-shape: because real win probabilities are bounded between `0%` and `100%`, mild natural nonlinearity exists at the extremes, and linear debiasing honestly strips only the linear tilt.)* Thus, `r_after = 0.00` confirms that the linear projection works cleanly as designed, whereas our genuine empirical finding is the steep `r = +0.36` real-world tilt *before* debiasing—and the pure syntactic preference ($p = 8.5 \times 10^{-5}$) that survives both word-count and Markdown controls.

In `flash-l2sca v0.2.2`, debiasing pairwise judge logs takes just a few lines of Python:

```python
from flash_l2sca import FlashL2SCA, debias_scores

sca = FlashL2SCA()  # v0.2.2 auto-downloads on demand and natively supports Stanza 1.15+ cache dirs
cand_res = sca.analyze_batch(candidate_outputs, include_sentences=True)
base_res = sca.analyze_batch(baseline_outputs, include_sentences=True)

report = debias_scores(
    raw_win_probs,
    cand_res,
    baseline_results=base_res,  # New in v0.2.2: native pairwise debiasing for AlpacaEval / Arena
    confounders=("W", "CN/T", "CP/T", "DC/C", "MLC", "W_cv"),
)
print("Before:", report["correlations_before"])
print("After :", report["correlations_after"])  # Zero linear bias across all confounders; exact mean preserved
```

---

## 5. Closing Thoughts: Tooling vs. Downstream Research

Here are the takeaways from this empirical validation:
- **Open-source toolkit (`flash-l2sca v0.2.2`)**: Backed by 71 automated tests, a 11,270-passage real-world stress test, and real pairwise judge-debiasing validation, it moves decisively past simulated demos and plugs straight into any LLM evaluation or alignment pipeline.
- **Serious research questions ahead**: Under a strong judge like GPT-4-Turbo, length and formatting still dominate natural observational data, while pure syntax acts as a highly significant yet moderate third layer. What gets even more compelling next is asking: **when we switch to open-source Reward Models or lighter/weaker judges, do complex nominals (`CN1`) and coordination stacking fool them far more dramatically? And if we strictly lock word count and meaning while rewriting only syntactic structure, do judge preferences flip outright?**

The full 13-model statistical tables and reproducible scripts are all open-sourced in the GitHub repository:
- Code & documentation: [https://github.com/unyuchen/flash-l2sca](https://github.com/unyuchen/flash-l2sca)
- Detailed 13-model report: `docs/alpacaeval2_13models_report.md`
- Install / upgrade: `pip install -U flash-l2sca` (`v0.2.2`)
