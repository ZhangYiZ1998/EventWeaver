# Experiment 2: True Long-Text test20 Generation + Eval (living document · results continuously updated)

*[中文版 / Chinese version: EXP2_longtext_generation_zh.md](EXP2_longtext_generation_zh.md)*

## 1. Experiment description
Generate a whole long sequence on the **test split (test20, 20 random long-text samples) of the
true long-text sequences**, evaluating the ability to **generate long text with multiple events
holistically**. This is the core battleground of the main experiment (fullseq holistic generation
vs. event chunking).
- Test-set GT: `datasets/thesis/longseq_eval_20260613/gt_test20_official_v1.json`

## 2. Generation method for both models
- **① Event Baseline**: **chain generation** — event by event, event0 is pure generation, then
  subsequent events use tail-prefix inpainting to connect. Script:
  `motionlab/infer_custom138_freetext_chain_batch.py`, **standard job =
  `chain_baseline_runs_array.sh` (baseline ep=194)**, produces
  `custom138_text_baseline_2gpu/freetext_chain_test/test_chain_run*.npz` (10 runs).
  - **Test-set filtering (1378 canonical)**: full test set of 2053 → excluding ① `no_events` and
    ② `unknown_verb` (verb ∉ TRAIN_VERBS) → 1378, shared across all models/runs → fair comparison.
  - ⚠️ **parser under-detection**: of the 675 excluded, 529 are unknown_verb (correct), 146 are
    no_events (of which ~72 are under-detections, e.g. "walks in an arc / walks forward slowly"
    incorrectly judged as having no event). Coverage is slightly reduced but fairness is
    unaffected; expanding coverage would require fixing the parser and regenerating for all models.
- **③ FullSeq Baseline (pure 844)**: **whole-sequence native generation** (pure text2motion).
  Already run as `fullseq/test_epoch=844_rootv3_run*` (the 844 result is valid).

### 2.1 Maximum window and text–motion correspondence (EXP2's core comparison point)

EXP2 should not be framed as "the FullSeq model cannot in principle generate long sequences."
More precisely: both FullSeq and event models can, as an engineering matter, be configured with
different maximum generation windows; what this paper's current comparison exposes is that when
the training/inference protocol fixes a maximum window, **whole long-text samples** are more
likely to exceed that window, triggering random cropping or temporal compression. Because the
text caption cannot be cropped in sync, the cropped motion window may lose the motion content
corresponding to some verb in the text, breaking the text–motion correspondence.

The Event Baseline Chain's advantage is that it first decomposes the long caption into events,
then decides the generation window length event by event. When the long sequence exceeds the
maximum window, the individual event segments after decomposition are usually significantly
shorter, so the probability of exceeding the window drops substantially; even if some event still
exceeds the window, the content within the window still revolves around the same verb's local
text, so the degree of text–motion mismatch is smaller than random cropping of a whole caption.
Length statistics from the earlier exports `test_chain_run1.npz` and `fs_freetext_run00.npz` are
shown below as an example (values should be updated after regenerating with GT total length):

| Method | n | min | median | mean | max | Notes |
|---|---:|---:|---:|---:|---:|---|
| Event Baseline Chain | 1934 | 53 | 207 | 217.94 | 905 | Can scale with event count and duration allocation |
| FullSeq Baseline | 1934 | 31 | 187 | 160.93 | 196 | 936 samples hit the 196-frame ceiling |

Therefore, the coverage, `A_fail0`, `PM_zero`, etc. metrics in the long-text table simultaneously
reflect two factors: local motion quality, and the structural risk that whole long-text samples
are more prone to text–motion mismatch under a fixed-window protocol. The paper should emphasize
that event decomposition lowers the probability of any single generation unit exceeding the
window, and keeps cropping (when it does exceed the window) within the same verb-related semantic
range.

## 3. Evaluation method
- **judge + part-match (local)**: `common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py`
  (shared). Job: `eval_longseq_persample_1gpu.sh`.
- **Legacy metrics** (FID/MMDist/R@, non-local): `eval_longpair138_from_npz.py`,
  job: `eval_exp2_bl_array.sh`.

> ⚠️ **canonical scope difference**: the older official eval (`longseq_eval_20260613`,
> 2026-06-16) uses **1378** canonical (excluding no_events + unknown_verb); the newer eval
> (`exp2_eval_v1`, 2026-06-26) evaluates directly on all **1934** samples in the NPZ. Both sets of
> numbers are listed for reference.

## 4. Results summary (decimals, 0-1 scale)

### 4.1 judge + part-match (local, primary metric)

#### Metric definitions
- **coverage**: the fraction of event motion windows successfully extracted from the generated
  long sequence (found/total)
- **A_fail0**: `sum(scores of successful events) / total number of events`, failed events counted
  implicitly as 0 (= `action_mean`, the script's raw output)
- **A_found**: mean over only the successfully extracted events (= A_fail0 / coverage)
- **A_whole**: the whole sequence scored without cropping (unaffected by coverage; for reference)
- **PM_found**: mean over only the parts whose PM window was found (= `part_mean_found_windows`)
- **PM_zero**: parts whose PM window was not found are explicitly counted as 0
  (= `part_mean_missing_as_zero`)

#### Full results table

| Model | coverage | A_fail0 | A_found | A_whole | PM_found | PM_zero | runs | canonical | status |
|---|---|---|---|---|---|---|---|---|---|
| GT | 0.7740 ± 0.0050 | 0.5577 ± 0.0041 | 0.7205 ± 0.0020 | 0.6261 ± 0.0028 | 0.8611 ± 0.0181 | 0.7469 ± 0.0209 | 20 | 1378 | — |
| ① Event Baseline (chain) | 0.8592 ± 0.0057 | 0.6013 ± 0.0046 | 0.6998 ± 0.0019 | 0.6609 ± 0.0022 | 0.8091 ± 0.0169 | 0.7247 ± 0.0195 | 10 | 1934 | ✅ |
| ③ FullSeq (844) | 0.7181 ± 0.0061 | 0.5105 ± 0.0053 | 0.7108 ± 0.0025 | 0.5846 ± 0.0034 | 0.8680 ± 0.0175 | 0.6939 ± 0.0305 | 10 | 1934 | ✅ |

> ¹ Average events per run: GT/fullseq ~2945 (1378 canonical), chain old official ~2218 (1378),
> chain new eval ~3140 (1934).

### 4.2 Legacy metrics FID / MMDist / R@ (non-local)

> Script: `eval138_bundle/scripts/eval_longpair138_from_npz.py`.
> GT metrics come in two versions because the canonical sets differ: the old official 1378
> (non-local historical data) and the local new eval 1934 (extracted from the local eval's
> `gt_summary`, GT fixed, std=0).

| Model | FID (↓) | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) | runs | canonical | status |
|---|---|---|---|---|---|---|---|---|
| GT (new eval) | — | 0.9773 | 0.5011 | 0.6791 | 0.7669 | — | 1934 | ✅ (extracted from local eval gt_summary) |
| ① chain (old batch, text not corrected, R@ spuriously low — previously mislabeled "corrected text," now corrected) | 10.8274 ± 0.1013 | 1.1809 ± 0.0021 | 0.2625 ± — | 0.3887 ± — | 0.4674 ± — | 10 | 1934 | ⚠️ kept only for historical reference |
| **① chain (GT-duration version, text corrected, current protocol)** | **10.5162 ± 0.0708** | **1.1347 ± 0.0028** | **0.3491 ± 0.0094** | **0.4914 ± 0.0050** | **0.5746 ± 0.0053** | 10 | 1934 | ✅ same protocol as ③, official comparison group |
| ③ FullSeq (844) | 13.5102 ± 0.0765 | 1.0817 ± 0.0020 | 0.4733 ± 0.0042 | 0.6485 ± 0.0063 | 0.7394 ± 0.0033 | 10 | 1934 | ✅ |

## 5. MARDM model results (independent model migration, 1934-canonical, 10 runs, genuinely same-protocol ①③ comparison)

> MARDM ① uses chaining scheme A (zero model-code changes, purely geometric stitching: each event
> is generated independently, then stitched using root predictor v3 + rigid-body transform, with
> no native prefix-continuation capability — see the `project_mardm_migration_status` memory note
> for details); ③ generates the whole sequence directly. Both sides have been extended to the
> official 1934-canonical, 10 runs; GT is extracted from each respective generation pipeline's
> test set (①③ GT are nearly identical, the same 1934-sample batch).

| Model | FID (↓) | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) | A score (judge) | PM | A×PM | coverage | runs | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GT (① protocol) | — | 0.976 ± 0.001 | 0.508 ± 0.005 | 0.687 ± 0.005 | 0.773 ± 0.004 | — | — | — | — | 10 | ✅ |
| GT (③ protocol) | — | 0.977 ± 0.002 | 0.510 ± 0.007 | 0.690 ± 0.005 | 0.772 ± 0.004 | — | — | — | — | 10 | ✅ |
| ① Event Baseline (chain, scheme A) | 12.26 ± 0.14 | 1.139 ± 0.004 | 0.332 ± 0.007 | 0.481 ± 0.006 | 0.573 ± 0.006 | 0.584 ± 0.004 | 0.699 ± 0.029 | 0.430 ± 0.022 | 0.842 ± 0.007 | 10 | ✅ |
| ③ FullSeq (whole-sequence direct generation) | 11.32 ± 0.07 | 1.090 ± 0.002 | 0.411 ± 0.008 | 0.575 ± 0.008 | 0.666 ± 0.011 | 0.548 ± 0.004 | 0.716 ± 0.035 | 0.431 ± 0.027 | 0.767 ± 0.006 | 10 | ✅ |

**Conclusion (consistent in direction with ①③ rfmotion, but a new dimension of disagreement was
found)**: on the retrieval-style legacy metrics (FID/MMDist/R@), ③ leads ① broadly and
significantly (R@1 ahead by about 8 percentage points, both FID/MMDist better) — ③'s end-to-end
training on holistic long-text semantic-to-motion alignment is naturally favored by a retrieval
model; but the judge metrics flip, with ① leading ③ (A score 0.584 > 0.548,
event_window_coverage 0.842 > 0.767) — ①'s chain generation has clear event boundaries (it
follows the plan), so the judge's per-event-window scoring achieves higher coverage, while ③'s
continuous generation makes dynamic window detection more susceptible to interference from
temporal coherence. **This is the one exception among MARDM's EXP1/3/4, which all show "①
broadly leads ③" — only EXP2 shows a dimension disagreement, which needs to be explained
separately in the paper rather than making a blanket statement about "which of ①③ is better on
MARDM."**
