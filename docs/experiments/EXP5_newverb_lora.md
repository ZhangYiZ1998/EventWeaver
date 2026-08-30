# Experiment 5: New-Verb LoRA Learning (living document · continuously updated)

*[中文版 / Chinese version: EXP5_newverb_lora_zh.md](EXP5_newverb_lora_zh.md)*

> **Progress at a glance (verified 2026-07-08, all checked against real artifacts on disk)**:
> - ✅ Stage1 S1 excl10 backbone training complete (epoch=259)
> - ✅ Stage2 LoRA training complete for all 10 new verbs
> - ✅ judge+PM evaluation on the new 10 verbs complete (§5.2): LoRA raises A score 0.446→0.573,
>   PM 0.706→0.890, confirming effective injection
> - ✅ MMDist/R@ evaluation on the new 10 verbs complete (§5.4, evaluator checkpoint issue fixed
>   2026-07-08): R@1 0.073→0.183, R@3 0.266→0.460
> - ❌ **Old-64-verb forgetting check not done** (§5.3, the only unfinished piece — no
>   corresponding artifact on disk, nothing queued)
> - **This experiment covers only ① Event Baseline** (③ FullSeq does not participate — see §2)

## 1. Experiment description
Verify whether LoRA can effectively inject knowledge of new verbs. Ten verbs are isolated from
the training database, comparing generation quality between the S1 backbone (which has never
seen these 10 verbs) vs. S1+LoRA. It also checks whether LoRA training causes forgetting of
already-learned verbs.

- **The 10 isolated new verbs**: kick, hop, jump, throw, push, catch, squat, crouch, spin, wave
- **The remaining 64 verbs**: S1 trains on them normally, used for the LoRA forgetting check

## 2. Which models participate

**This experiment covers only ① Event Baseline** (current state, confirmed 2026-07-08).

### ① Event Baseline — the only model in the LoRA experiment

The **event-level, one-event-at-a-time generation** model; the LoRA bank is routed per verb (each
generation activates the LoRA for the corresponding verb), which naturally matches event-by-event
generation. The S1 excl10 backbone is trained on ①'s architecture.

### ③ FullSeq Baseline — **does not participate in the LoRA experiment (architecturally incompatible)**

Reasons:
1. **Generation granularity mismatch**: fullseq generates a whole text passage in one pass, and a
   passage may contain multiple verbs, so it cannot be mapped unambiguously to a single verb's
   LoRA weights
2. **The LoRA bank design does not apply**: the per-verb LoRA bank's routing mechanism requires
   each generation to correspond to exactly one verb; fullseq's text has no event-level verb label
3. **High cost, low value to adapt**: forcibly adding a LoRA bank to fullseq would require
   redesigning the architecture and routing logic, and it would still be impossible to determine
   which verb should be activated at generation time

> **Handling**: fullseq(844) does **zero-shot direct generation** on the 10 new verbs (it was
> never subject to the excl10 isolation, so it has seen every verb), serving as a reference
> comparison — it does not participate in the LoRA-vs-no-LoRA main comparison.

## 3. Training pipeline

### Stage 1: S1 excl10 backbone
Trained from scratch on the remaining 64-verb database (baseline architecture).
- config: `configs/config_rfmotion_custom138_s1_excl10_2gpu.yaml`
- entry: `motionlab/train.py` (cluster job submission is site-specific and not shipped with this repository)
- **✅ Complete → `experiments/rfmotion_seperate/debug--custom138_s1_excl10_2gpu/checkpoints/epoch=259.ckpt`**
  (plateau confirms optimum; the run was then stopped)

### Stage 2: sequential per-verb LoRA training
Freeze the S1 backbone, train an independent LoRA for each of the 10 verbs, one at a time.
- config: `configs/config_rfmotion_custom138_s2_excl10_lora.yaml` (`condition_type: 'text'`
  matches S1)
- Script: `train_stage2_verb_lora.py`
- Key arguments:
  `--verbs "kick,hop,jump,throw,push,catch,squat,crouch,spin,wave" --claim_one --claim_loop --lora_rank 16 --stage2_epochs 1000 --stage2_lr 5e-5`
- entry: `motionlab/train_stage2_verb_lora.py`
- **✅ All 10 verbs trained to completion** (jobs 4113919-4113923, 2026-06-27)
  | Verb | Stop reason | best val | Note |
  |---|---|---|---|
  | jump | EarlyStopping | 0.157 | best_epoch≈519 |
  | kick | EarlyStopping | 0.202 | best_epoch≈379 |
  | push | EarlyStopping | 0.069 | best_epoch≈9 |
  | spin | EarlyStopping | 0.216 | best_epoch≈249 |
  | squat | EarlyStopping | 0.097 | best_epoch≈49 |
  | crouch | ✅ EarlyStopping | 0.163 | stopped at epoch 750/999 |
  | hop | ✅ EarlyStopping | 0.156 | stopped at epoch 890/999 |
  | catch | max epochs (1000) | 0.199 | only 14 epochs after best, gap negligible (0.0017) |
  | throw | max epochs (1000) | 0.158 | only 22 epochs after best, gap negligible (0.0003) |
  | wave | max epochs (1000) | 0.126 | only 24 epochs after best, gap negligible (0.0019) |
- Output: `experiments/rfmotion_seperate/custom138_s2_excl10_lora/merged_last.ckpt`, per-verb
  independent weights: `verb_{name}_last.ckpt`

## 4. Evaluation design

### 4.1 Evaluation groups

| Group | Comparison | Purpose |
|---|---|---|
| **New 10 verbs (core)** | S1 backbone (no LoRA) vs. S1+LoRA | Verify whether LoRA successfully injects new-verb knowledge |
| **Old 64 verbs (forgetting check)** | S1 backbone vs. S1+LoRA | Verify LoRA training does not cause forgetting of already-learned verbs |

> fullseq(844) zero-shot comparison: appears only within the new-10-verb group as a reference; it
> does not participate in the LoRA-vs-no-LoRA main comparison.

### 4.2 Metric matrix

| Metric | New 10 verbs | Old 64 verbs | Note |
|---|---|---|---|
| **judge A score** | ✅ | ✅ lightweight | Core metric, runs locally |
| **PM (part-match)** | ✅ | ✅ lightweight | Core metric, runs locally |
| **MMDist** | ✅ | ❌ | Per-sample distance, usable at small scale; requires non-local eval network |
| **R@1/2/3** | ✅ | ❌ | Mixed-GT-pool scheme (below), requires non-local eval network |
| FID | ❌ | ❌ | Distribution distance, unreliable at small sample size (<200/verb), skipped |

> **Old-64-verb forgetting check**: judge+PM is sufficient; a single pair of numbers (S1 vs.
> S1+LoRA) is enough to make the point, MMDist/R@ are not needed.

### 4.3 R@ mixed-GT-pool scheme

**Design**: for each new-verb test text, build a 32-sample candidate pool = generated motion
(1) + random GT (31, randomly sampled from **all verbs**, not restricted to the new 10),
retrieve the nearest K candidates, and check whether the generated motion is in the top-K.

**Note**: the GT in the pool must be randomly sampled from all verbs, otherwise the pool difficulty
is artificially low (same-class verbs are too easy to filter out), inflating R@.

This scheme is consistent with the standard HumanML3D evaluation protocol, is non-local, and uses
the same evaluation network as EXP1/EXP2's legacy metrics — it can be submitted together with them.

### 4.4 Eval script
- Main script: `motionlab/eval_stage2_newverbs_multirun.py`
- Output: judge+PM per-verb breakdown + overall mean comparison table

## 5. Results summary

### 5.1 Training progress
| Stage | Status | Note |
|---|---|---|
| S1 excl10 backbone (64 verbs) | ✅ epoch=259 | plateau confirms optimum |
| Stage2 LoRA — all 10 verbs | ✅ all complete (2026-06-27) | 7 EarlyStopping, catch/throw/wave ran the full 1000 epochs (remaining epochs after best fall short of patience=50, val gap negligible) |

### 5.2 judge+PM evaluation results (new 10 verbs, decimals, 0-1 scale)

> Data source: `datasets/thesis/exp5_eval_v1/new10_compare_full_judge_pm.json` (unified
> four-way eval, `--supported_verbs_json` covers only the 10 new verbs, 474 events, coverage=1.0)

| Comparison group | A score | PM-found | runs | Note |
|---|---|---|---|---|
| GT (new 10 verbs) | 0.6909 | 0.8538 | — | upper-bound reference |
| S1 excl10 backbone (zero-shot, no LoRA) | 0.4463 | 0.7058 | 4 | trained on 64 verbs, never seen the new 10, direct inference |
| S1 excl10 + LoRA | 0.5727 ± 0.0085 | 0.8904 ± 0.0239 | 8 | same backbone, LoRA injects new-verb knowledge |
| Event Baseline (74 verbs, full parameters, has seen the new verbs, reference) | 0.7088 ± 0.0097 | 0.8573 ± 0.0139 | 9 | 74-verb full-parameter training (including the new 10), reference comparison |

> **Core comparison (case 1)**: excl10 backbone zero-shot → A 0.4463 / PM 0.7058; after adding
> LoRA → A 0.5727 / PM 0.8904, A up +0.127, PM up +0.185, confirming LoRA effectively injects new-
> verb knowledge.
>
> **Reference comparison (case 2)**: full-parameter 74-verb baseline A 0.7088, excl10+LoRA A
> 0.5727, gap 0.131 — LoRA has some cost (fewer trained parameters, backbone never saw the new
> verbs).
>
> **Eval method**: generation results are event-level sequences; the judge scores each NPZ key
> directly, no window-extraction step (consistent with EXP1).
>
> ✅ **Independence confirmed (2026-07-08)**: this section's judge+PM uses
> `checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt` (the globally unified discriminative
> judge model), a completely independent system from the retrieval evaluator used in §5.4 R@/
> MMDist (`event138_singleevent`/`longpair138_norm`). The "fell back to the wrong evaluator" issue
> later found in §5.4 **does not affect this section's judge+PM results** — this section's data
> has been trustworthy from the start and does not need re-evaluation. All four groups
> (GT/backbone/LoRA/baseline_new10) use the same batch of 474 events and the same gen_roots,
> fully consistent with the corrected R@ evaluation sample set.

### 5.3 Old-verb forgetting check (judge+PM) — pending
| Comparison group | A score | PM | status |
|---|---|---|---|
| S1 backbone (64 old verbs) | TBD | TBD | ⏳ pending |
| S1 + LoRA (64 old verbs) | TBD | TBD | ⏳ pending |

### 5.4 New-verb per-sample retrieval: MMDist + R@ (local)

> Data source: `datasets/thesis/exp5_eval_v1_fixed/exp5_retrieval_full_fixed.json`
> Script: `datasets/eval138_bundle/scripts/eval_exp5_newverb_retrieval.py`
> Evaluation method: for each generated sample, build a pool (1 generated + 63 random GT), rank
> the pool against the text query. pool_size=64, seed=42.
>
> ⚠️ **Methodological fix (2026-07-08)**: the script's default evaluator checkpoint path,
> `eval138_bundle/checkpoints/event138_singleevent/eventpair_eval.ckpt`, did not actually exist at the time
> of the first evaluation (2026-06-28) — that checkpoint was not migrated into place via
> `event138_eval_pkg` until 2026-07-01. Per the script's logic, it **silently fell back to
> `longpair138_norm`** (an evaluator trained on whole sequences, not suited to short event
> fragments — the same root cause behind an earlier abandoned local EXP1 evaluation). The
> evaluation was rerun on 2026-07-08 against the correct evaluator.
> **The table below is the corrected result; the earlier numbers are superseded.** See
> the "methodological-fix comparison" below for old-vs-new numbers.
>
> **Reproduction command** (three generation-result sources + the correct checkpoint):
> ```bash
> python datasets/eval138_bundle/scripts/eval_exp5_newverb_retrieval.py \
>   --gen_roots \
>     motionlab/experiments/rfmotion_seperate/debug--custom138_s1_excl10_2gpu/exports/excl10_backbone_new10 \
>     motionlab/experiments/rfmotion_seperate/custom138_s2_excl10_lora/exports/lora_gen \
>     motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/exports/mb_s1 \
>   --gt_embed_npz datasets/checkpoints/newproj/analysis/event138_cache/motion_event_cache_raw30_v3_test/gt_test_embed.npz \
>   --ckpt datasets/event138_eval_pkg/checkpoints/event138_singleevent/eventpair_eval.ckpt \
>   --cfg  datasets/event138_eval_pkg/configs/flexible_eval_singleevent138_norm_flat_textdedup.yaml \
>   --pool_size 64 --seed 42 --device cuda
> ```
> All three groups reuse existing generation results (no regeneration needed): backbone
> `run_{01-04}` (4), LoRA `run_{01-08}` (8), baseline directly reuses EXP1's `mb_s1/run_{01-09}`
> (9 — the script internally filters by the keys of the 474 new-verb events; the remaining
> 4461-474 samples do not participate). Entry: `datasets/eval138_bundle/scripts/eval_exp5_newverb_retrieval.py`.
> Results: `datasets/thesis/exp5_eval_v1_fixed/exp5_retrieval_full_fixed.{json,md}`.

| Comparison group | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) | runs |
|---|---|---|---|---|---|
| GT (new 10 verbs) | 1.0508 | 0.4916 | 0.6962 | 0.7975 | — |
| S1 excl10 backbone (zero-shot, no LoRA) | 1.2551 ± 0.0045 | 0.0733 ± 0.0127 | 0.1719 ± 0.0137 | 0.2664 ± 0.0255 | 4 |
| S1 excl10 + LoRA | 1.1852 ± 0.0037 | 0.1830 ± 0.0139 | 0.3383 ± 0.0125 | 0.4599 ± 0.0211 | 8 |
| Event Baseline (74 verbs, full parameters, has seen the new verbs, reference) | 1.0972 ± 0.0023 | 0.3737 ± 0.0180 | 0.5954 ± 0.0143 | 0.7335 ± 0.0172 | 9 |

#### Methodological-fix comparison (new vs. old, same batch of generation results, evaluator swapped only)

| Comparison group | MMDist old→new | R@1 old→new | R@3 old→new |
|---|---|---|---|
| GT | 1.0655 → 1.0508 | 0.4135 → 0.4916 | 0.6646 → 0.7975 |
| backbone (no LoRA) | 1.1763 → 1.2551 | 0.2094 → 0.0733 | 0.3887 → 0.2664 |
| +LoRA | 1.0995 → 1.1852 | 0.3244 → 0.1830 | 0.5680 → 0.4599 |
| baseline (74 verbs) | 1.0043 → 1.0972 | 0.5427 → 0.3737 | 0.7525 → 0.7335 |

**A systematic numeric shift, but the core conclusion's direction is unchanged**: after switching
to the correct evaluator, every R@ drops noticeably and MMDist rises noticeably (the old
evaluator's distribution mismatch with short event fragments inflated the numbers). But **LoRA's
relative improvement remains significant**: backbone→+LoRA, R@1 goes from 0.073→0.183 (1.5x),
R@3 from 0.266→0.460 (+73%), with MMDist dropping in tandem — the core conclusion that **LoRA
effectively injects new-verb knowledge** is unaffected. The gap between LoRA and the 74-verb
full-parameter baseline still exists (R@3: 0.460 vs. 0.734), consistent with the expected
"parameter-efficiency cost."

> **Core comparison**: excl10 backbone zero-shot → after LoRA, MMDist 1.1763→1.0995 (↓0.077),
> R@1 0.2094→0.3244 (↑0.115), R@3 0.3887→0.5680 (↑0.179) — LoRA effectively improves new-verb
> retrieval performance.
> **Reference comparison**: Event Baseline (74 verbs, full parameters, has seen these 10 new verbs
> during training) MMDist 1.0043 / R@1 0.5427; excl10+LoRA still trails (R@1 gap 0.218),
> consistent with the expected parameter-efficiency cost of LoRA.

## 6. Paper-writing discussion

The current LoRA experiment design is relatively simple, positioned as a **quick feasibility
check for LoRA learning new verbs** rather than a pursuit of optimal performance. The main design
limitations and directions for improvement are as follows.

### 6.1 Limitations of the current design

1. **Overlapping task nature between the two stages**: the Stage-1 backbone directly reuses the
   original Event Baseline's training objective (text→motion generation), which is fundamentally
   the same task as Stage-2 LoRA learning; the backbone was not specially designed to "cooperate
   with LoRA in learning new knowledge," so the fit between the two stages is imperfect.

2. **Coarse verb partitioning**: the split into old (64) / new (10) is based purely on verb
   identity, without considering verb semantic similarity, training data distribution, or other
   factors — the knowledge boundary between old and new verbs is not sharply defined.

3. **Very small LoRA parameter count**: rank=16, adjusting only a small number of parameters,
   limiting expressive capacity and making it hard to fully compensate for the backbone's inherent
   lack of exposure to the new verbs.

### 6.2 Interpreting the results

- **Significant training-efficiency advantage**: LoRA training is very fast (~1000 epochs per
  verb, adjusting only a small number of parameters), and can incrementally extend to new verbs
  without retraining the whole model.
- **The performance gap is explainable**: the gap between excl10+LoRA (R@1=0.32) and the
  full-parameter baseline (R@1=0.54) is essentially the inherent gap between "a backbone that has
  never seen the new verb" and "joint learning with the full parameter set," rather than an upper
  bound of the LoRA mechanism itself.

### 6.3 Directions for future improvement

Stage 1 could be explicitly designed as a backbone that "does not learn any specific new verb, but
leaves room for LoRA to adapt," for example:
- introducing LoRA slot placeholders in Stage 1, freezing LoRA and optimizing only the backbone
  during training, so the backbone learns "how to invoke a LoRA";
- designing a better verb knowledge-isolation strategy, so the backbone's feature space reserves
  better generalization room for new verbs;
- introducing contrastive learning or knowledge distillation during Stage-2 LoRA training, to
  reduce forgetting of old verbs.

These improvements could let the Stage-1 backbone focus more on cooperating with LoRA to achieve
higher-quality new-verb knowledge extraction in Stage 2, rather than the current design where the
two stages' tasks heavily overlap.
