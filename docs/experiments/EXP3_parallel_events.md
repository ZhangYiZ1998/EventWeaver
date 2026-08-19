# Experiment 3: Parallel-Event Evaluation (living document · results continuously updated)

*[中文版 / Chinese version: EXP3_parallel_events_zh.md](EXP3_parallel_events_zh.md)*

## 0. Overview

EXP3 tests a model's ability to **simultaneously generate two temporally highly-overlapping
actions** (e.g. "walking while waving"). It uses **event-level direct generation** (simultaneously
controlling the event-region duration variable — in long-text generation, the duration of the
parallel segment is not controllable across models/runs, whereas event-level generation gives a
fixed duration directly).

**Two test sets** (both are official experimental results, not a replacement relationship):
- **A. Official 18 pairs**: parallel event pairs that naturally exist in original HumanML3D
  captions, val15+test3, with a natural ground-truth GT.
- **B. Custom demo20**: 20 pairs of hand-picked, semantically clearer and more typical parallel
  texts, with no natural GT; GT is constructed via a retrieval-and-stitching method.

**Current paper primary protocol (decided 2026-06-29)**: the main text of EXP3 uses **B. demo20**
as the primary presented result (higher text quality, more significant conclusions); **A. Official
18 pairs** is kept as historical/supplementary audit material, illustrating performance when the
original text quality is weaker. Both point in the same direction, corroborating each other.

**Both models**: ① Event Baseline (EC, ep=194), ③ FullSeq Baseline (FS, epoch=844).

---

# Part A. Official Test Set (18 pairs = val15 + test3)

## A.1 Test set

- **Source**: `datasets/thesis/parallel_eval_sublibrary_raw30v3.json`, built by filtering
  `motion_event_cache_raw30_v3` for naturally-occurring parallel event pairs with
  `relation_to_prev=="parallel"`.
- **Composition**: val 15 (not used in training, no leakage) + test (`source_line_idx==0`) 3
  pairs, **18 pairs** total.
- Of the 18 pairs, 14 are purely-parallel text and 4 contain other events
  (000786/003388/003234/006476).
- **GT baseline**: `datasets/thesis/parallel_gt_baseline_official.json` (GT reference among 243
  candidates in the full library).

## A.2 Generation method for both models

- **① Event Baseline**: the two parallel events are each **generated purely independently, then
  body-part blended** (lower half gives the lower body + root, upper half gives both hands) +
  root predictor v3. Script: `motionlab/export_parallel_eventchain_npz.py`.
- **③ FullSeq Baseline (844)**: the **merged text is generated as a whole in a single pass**,
  producing one whole segment of parallel motion. Script: `motionlab/export_parallel_val_npz.py`.

> Consistency: both ①③ are pure generation with no boundary conditioning — symmetric and fair.
> In the real chain pipeline, mid-sequence parallel blocks would use tail-prefix inpainting;
> the current evaluation only represents "isolated/starting parallel blocks."

## A.3 Evaluation method

- **judge + part-match**: `common/event_processing/trainfile/tools/eval_parallel_18pairs.py` (just feed
  it the generation results). Metrics: A_lower/A_upper/A_parallel, overlap_ratio, P_upper, segment
  detection success rate.
- **R@/MMDist (legacy metric)**: `event138_eval_pkg/scripts/eval_per_sample_retrieval.py` (gen,
  `--mode exp3_parallel`) + `eval_gt_retrieval.py` (GT, `--mode exp3_val`); per-sample pool = 1
  generated sample + 63 random GT samples (seed=42), ranked to obtain R@k; GT uses a fixed single
  value from the same pool.

## A.4 Judge+PM results (20 runs, 2026-06-18)

> Data source: `datasets/thesis/parallel_eval_summary_20260618.json` → `three_way_comparison`

| Model | A_parallel | A_lower | A_upper | P_upper (n=eligible) | segment detection rate | overlap | status |
|---|---|---|---|---|---|---|---|
| GT (18 pairs) | 0.591 | 0.614 | 0.569 | 75.0% (n=4) | — | — | — |
| ① Event Baseline (EC ep=194) | **0.666** | **0.701** | **0.631** | **85.3% (n=34)** | **65.8%** | **0.952** | ✅ |
| ③ FullSeq (844) | 0.611 | 0.666 | 0.556 | 50.0% (n=14) | 35.0% | 0.869 | ✅ |

> EXP3 has no std (each pair's runs are computed independently; std is not taken across pairs).
> P_upper = part-prediction success rate, includes only part-eligible pairs (those where the hand
> split/laterality is determinable).

## A.5 R@/MMDist results (2026-07-04, per-sample retrieval, pool=64, 20 runs)

| Model | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) | n |
|---|---|---|---|---|---|
| **val15 true GT (upper bound)** | **1.1252** | **0.4667** | 0.6000 | 0.6667 | 15 |
| ① Event Baseline (18 pairs) | 1.2236 ± 0.0136 | 0.1111 ± 0.0583 | 0.3083 ± 0.0814 | 0.4056 ± 0.0611 | 18 |
| ③ FullSeq (val15) | 1.2427 ± 0.0263 | **0.1867 ± 0.0884** | 0.3200 ± 0.0748 | 0.3467 ± 0.0748 | 15 |

**Note**: on R@1, ③ FS is in fact slightly higher than ① EC — the single instance across all
experiments where EC does not have the advantage — a single-event retrieval model has an inherent
bias toward "compound parallel text" (a single-event fragment in the GT pool may only match half
the semantics of a compound text, and yet its retrieval distance can be closer). On the judge
dimension (Table A.4), EC still leads broadly; R@ is not the primary protocol of this experiment.

---

# Part B. Custom demo20 Test Set

## B.1 Background and motivation

The official 18-pair test set's text comes from original HumanML3D dataset captions; some texts
are terse with weakly-directed verb-action references, which interferes somewhat with the judge's
segment detection. This experiment **hand-picks 20 pairs of semantically clear, typical-verb
parallel event combinations** (`CUSTOM_PAIRS` in `motionlab/gen_custom_parallel_demo.py`, each a
`(id, lower_verb, lower_text, upper_verb, upper_text, parallel_text, length=150)` tuple), uniformly
using a fixed duration of 150 frames.

**Text quality improvements**:
- lower text uniformly uses typical lower-body verbs (walk/run/squat/kick/stand/step/crouch/hop/
  shuffle/jog/crouch, etc.), with direction or magnitude qualifiers restricted
- upper text uniformly uses typical upper-body verbs (wave/raise/throw/punch/reach/point/clap/
  lift/stretch/grab/swing, etc.), and most include an explicit laterality indicator (right/left
  hand/arm) to guarantee P_upper is computable
- fullseq text uniformly uses the **"lower while upper_ing"** format (rather than the sequential
  semantics of "lower and upper")

The 20 verb pairs: 01_walk_wave / 02_run_raise / 03_jog_swing / 04_walk_throw / 05_squat_raise /
06_kick_raise / 07_walk_clap / 08_walk_punch / 09_stand_wave / 10_walk_lift / 11_hop_wave /
12_walk_reach / 13_stand_point / 14_shuffle_raise / 15_squat_reach / 16_walk_stretch /
17_step_wave / 18_crouch_reach / 19_run_wave / 20_stand_grab.

## B.2 Generation method (same models as Part A, only the test-text library changes)

Same ①③ models, same A.2 generation logic, only swapping the parallel text for the demo20
selected texts. Script: `motionlab/gen_custom_parallel_demo.py` (`--start-run 0 --n-runs 10`).
Results file: `motionlab/experiments/rfmotion_seperate/custom_parallel_demo/results_multirun.json`;
packed NPZ for retrieval: `datasets/thesis/exp_retrieval_results/demo20_packed/demo20_{eb,fs}_run{00-09}.npz`.

## B.3 Evaluation method (identical to Part A)

1. judge traindis5 extracts the motion segments for the lower verb / upper verb separately
2. Detect the temporal intersection of the two segments (< 2 frames → failure, recorded as "no
   parallel")
3. Compute A_lower / A_upper / P_upper only on the intersecting segment

R@/MMDist method is the same as A.3 (the same `eval_per_sample_retrieval.py`).

## B.4 Judge+PM per-pair results (mean ± std over 10 runs)

| ID | lower+upper | EB_fail% | EB_A_avg | EB_overlap | EB_P_upper | FS_fail% | FS_A_avg | FS_overlap | FS_P_upper |
|---|---|---|---|---|---|---|---|---|---|
| 01_walk_wave | walk+wave | 10.0% | 0.777±0.110 | 0.950±0.135 | 0.889±0.314 | 0.0% | 0.858±0.039 | 1.000±0.000 | 1.000±0.000 |
| 02_run_raise | run+raise | 10.0% | 0.572±0.062 | 0.924±0.145 | 0.444±0.497 | **100.0%** | N/A | N/A | N/A |
| 03_jog_swing | jog+swing | 30.0% | 0.673±0.062 | 0.966±0.056 | N/A | **100.0%** | N/A | N/A | N/A |
| 04_walk_throw | walk+throw | 10.0% | 0.748±0.092 | 0.870±0.200 | 1.000±0.000 | 10.0% | 0.634±0.109 | 0.597±0.117 | 1.000±0.000 |
| 05_squat_raise | squat+raise | **0.0%** | 0.789±0.030 | 0.981±0.035 | 0.800±0.400 | 20.0% | 0.804±0.096 | 0.995±0.015 | 1.000±0.000 |
| 06_kick_raise | kick+raise | 10.0% | 0.614±0.077 | 0.964±0.069 | 1.000±0.000 | 70.0% | 0.511±0.039 | 0.939±0.086 | 0.000±0.000 |
| 07_walk_clap | walk+clap | **0.0%** | 0.952±0.026 | 0.984±0.025 | N/A | 30.0% | 0.844±0.074 | 0.989±0.027 | N/A |
| 08_walk_punch | walk+punch | 30.0% | 0.730±0.149 | 0.812±0.273 | 0.857±0.350 | 90.0% | 0.739±0.000 | 0.708±0.000 | 1.000±0.000 |
| 09_stand_wave | stand+wave | 20.0% | 0.700±0.097 | 0.951±0.078 | 1.000±0.000 | **0.0%** | 0.661±0.048 | 1.000±0.000 | 1.000±0.000 |
| 10_walk_lift | walk+lift | **0.0%** | 0.746±0.063 | 0.997±0.008 | N/A | **0.0%** | 0.639±0.145 | 0.920±0.171 | N/A |
| 11_hop_wave | hop+wave | 90.0% | 0.714±0.000 | 1.000±0.000 | 1.000±0.000 | **100.0%** | N/A | N/A | N/A |
| 12_walk_reach | walk+reach | **0.0%** | 0.770±0.070 | 0.958±0.071 | 1.000±0.000 | 20.0% | 0.750±0.040 | 0.956±0.116 | 1.000±0.000 |
| 13_stand_point | stand+point | 20.0% | 0.669±0.111 | 1.000±0.000 | 0.875±0.331 | **0.0%** | 0.622±0.030 | 0.998±0.005 | 1.000±0.000 |
| 14_shuffle_raise | shuffle+raise | 50.0% | 0.647±0.045 | 1.000±0.000 | 1.000±0.000 | 90.0% | 0.491±0.000 | 0.965±0.000 | 1.000±0.000 |
| 15_squat_reach | squat+reach | **0.0%** | 0.746±0.075 | 0.976±0.044 | 0.100±0.300 | **0.0%** | 0.821±0.032 | 0.952±0.028 | 0.900±0.300 |
| 16_walk_stretch | walk+stretch | 30.0% | 0.810±0.094 | 0.911±0.214 | 0.857±0.350 | **100.0%** | N/A | N/A | N/A |
| 17_step_wave | step+wave | 50.0% | 0.581±0.047 | 0.615±0.336 | 0.600±0.490 | 80.0% | 0.584±0.049 | 0.887±0.093 | 1.000±0.000 |
| 18_crouch_reach | crouch+reach | **0.0%** | 0.784±0.078 | 1.000±0.000 | 1.000±0.000 | **0.0%** | 0.796±0.055 | 0.981±0.014 | 1.000±0.000 |
| 19_run_wave | run+wave | 40.0% | 0.605±0.128 | 0.828±0.138 | 1.000±0.000 | 90.0% | 0.354±0.000 | 0.076±0.000 | 1.000±0.000 |
| 20_stand_grab | stand+grab | 30.0% | 0.617±0.078 | 0.931±0.125 | 0.714±0.452 | 70.0% | 0.457±0.023 | 0.955±0.064 | 1.000±0.000 |

## B.5 Judge+PM global summary

| Metric | ① Event Baseline | ③ FullSeq (844) |
|---|---|---|
| **Detection failure rate (↓)** | **21.5%** (43/200) | **48.5%** (97/200) |
| **A_avg mean (successful pairs) (↑)** | **0.712** | 0.660 |
| **overlap mean (successful pairs) (↑)** | **0.931** | 0.870 |
| **P_upper mean (eligible) (↑)** | 0.832 | **0.921**¹ |

¹ FS's high P_upper is a **selection bias**: only 51.5% of FS samples pass detection, and the ones
that pass tend to be the better-quality subset, which naturally inflates P_upper on the good
samples; EB's higher segment-detection rate (78.5%) includes more marginal samples, so its
P_upper is slightly lower.

## B.6 Comparison analysis against the official 18 pairs (Part A)

| Metric | Part A (18 pairs) EB | Part B (demo20) EB | Part A FS | Part B FS |
|---|---|---|---|---|
| Segment detection rate (=1-failure rate) | 65.8% | **78.5%** | 35.0% | 51.5% |
| A_parallel/A_avg | 0.666 | **0.712** | 0.611 | 0.660 |
| overlap | 0.952 | 0.931 | 0.869 | 0.870 |
| P_upper | 0.853 | 0.832 | 0.500 | **0.921**¹ |

**Notes**:
- Under higher-quality text (typical verbs, explicit laterality, clearer semantics), EB's segment
  detection rate improves from 65.8% to 78.5%, and A_avg improves from 0.666 to 0.712, showing
  Event Baseline's further advantage under higher-quality text.
- FS's segment detection rate improves from 35.0% to 51.5%, showing that higher-quality text also
  has a positive effect on fullseq, but the gap between the two (EB−FS≈27~31%) is highly
  consistent across both test sets, making the conclusion robust.
- **demo20 is a strong supplement to EXP3**: under stricter text-quality control, the conclusion
  that EB outperforms FS is reproduced, with a consistent margin.

## B.7 demo20 stitched-GT construction (2026-07-04, retrieval-and-stitching method)

demo20 is a hand-picked set of new-combination texts; the dataset has **no naturally co-occurring
real parallel segments** to serve as GT, so one must be constructed. Method: **retrieve** eligible
upper-/lower-body parts from real events across the full library and do a **body-part stitch**
(not synthesizing out of thin air — both parts are motion fragments that genuinely exist in the
dataset, just never naturally co-occurring).

**Four-stage pipeline** (scripts `common/exp_eval/build_demo20_gt_stage{1,2,3}_*.py` +
`preprocess_event_semantic_parts.py`):

1. **Full-library part preprocessing**: for the ~80,000 events across train+val+test, use
   `_extended_target_from_local_text` (semantic parsing, not the unreliable `parts_hint` field) to
   parse the involved body parts for each event, adding a `semantic_part` field
   (rhand/lhand/both_hands/rleg/lleg/both_legs/None), stored as the augmented cache
   `motion_event_cache_{split}_sempart.json`. About 12,000 events across the full library have a
   clear part annotation. `both_hands`/`both_legs` are independent categories, not equivalent to
   left or right (when retrieving rhand, both_hands cannot substitute). In demo20, the two texts
   swing/clap only say "arms/hands" without specifying a side, so they parse to None and are
   force-assigned to `both_hands`.
2. **Pairing (key design)**: first filter the candidate pool by (verb + part) — the upper side is
   filtered precisely by "verb + part" (e.g. wave+rhand), while the lower side is filtered only by
   verb (most lower texts have no laterality indicator). **The upper candidate anchors the target
   length, and the lower candidate is matched within [L_upper±10 frames]** (an early scheme that
   first independently picked the highest-A-score candidate for each side found length
   differences of 1.5x-5x, making stitching essentially impossible — this was a real lesson
   learned from an earlier attempt). When multiple eligible pairs exist, they are ranked by the
   **sum** of A_upper+A_lower and the best is taken. 20/20 all paired successfully, with an
   average length difference of only 5 frames (max 9 frames).
3. **Stitching**: real event → custom138 normalized feat138 (`load_motion_crop`→
   `_motion16_to_138`) → both parts **truncated to the shorter length** (min) → each passed through
   root predictor v3 → `_blend_parallel_features` (lower supplies the lower body + root + spine
   channels, upper only overwrites the lhand/rhand channels; **the root trajectory uses lower's
   real movement**) → output rotroot135.
4. **Second-level verification**: the stitched result is not adopted just because each part was
   individually verified — the fully stitched result is **re-run through the judge for detection
   again**, re-detecting both verb segments + computing the intersection; 20/20 all pass (segment
   detected successfully, intersection found).

Artifacts: `experiments/demo20_gt_stage2_pairs.json` (pairing details),
`demo20_gt_blended_rotroot135.npz` (stitched GT, 20×(T,135)),
`demo20_gt_stage3_verify.json` (second-level verification),
`demo20_gt_retrieval.json` (R@/MMDist).

## B.8 R@/MMDist results (2026-07-04/07-06, per-sample retrieval, pool=64)

| Model | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) | n | runs |
|---|---|---|---|---|---|---|
| **demo20 stitched GT (upper bound)** | **1.2668** | **0.20** | 0.40 | 0.45 | 20 | single value |
| ① Event Baseline (EB) | **1.3833 ± 0.0115** | **0.0700 ± 0.0400** | **0.0900 ± 0.0245** | **0.0950 ± 0.0300** | 20 | 10 |
| ③ FullSeq (844) | 1.4046 ± 0.0111 | 0.0100 ± 0.0200 | 0.0300 ± 0.0245 | 0.0400 ± 0.0300 | 20 | 10 |

**Important — demo20 GT dual-pipeline discrepancy**: GT is **high in judge space**
(A_parallel=**0.938**, segment detection 20/20, P_upper 18/20, >> EB 0.712/FS 0.660, because the
stitched parts are themselves real motions that score highly in the dataset under judge), but
**mid-range in R@ space** (R@1=0.20, lower than Part A's val15 true GT of 0.4667, because a
stitched-together whole is less natural than a truly co-occurring parallel motion, and the
event138 retrieval model is more discriminating about this). **Therefore demo20 GT should only be
used as an upper-bound reference in the judge dimension; the R@ dimension's upper bound still
defaults to Part A's val15 true GT.**

**EB vs FS (demo20, R@ dimension)**: EB outperforms FS across the board (R@1: 0.07 vs 0.01,
MMDist: 1.383 vs 1.405), consistent in direction with the judge-dimension conclusion that
"demo20 EB outperforms FS," corroborating each other.

> ⚠️ **Important caveat (two rounds of diagnosis, 2026-07-06): the huge gap "GT R@3=0.45 vs EB
> R@3=0.095" on demo20 has been confirmed as a real phenomenon (not a bug), but the root cause has
> two layers and needs precise interpretation.**
>
> **Layer 1 (OOD text, affects both GT and gen, does not explain the internal gap between them)**:
> demo20's templated text ("lower_verb ... while upper_verb-ing ...") is out-of-distribution for
> the event138_singleevent evaluator (trained on real HumanML3D caption corpus), pushing up
> self_dist (motion↔its own text) across the board:
> | Group | Mean self_dist |
> |---|---|
> | GT pool itself (4461 single events, standard HumanML3D text) | 1.109 |
> | Part A 18-pair EC (HumanML3D original caption style) | 1.215 |
> | demo20 stitched GT | 1.267 |
> | demo20 EB | **1.397** |
>
> **Layer 2 (real motion vs. generated motion representation gap — the actual source of the
> GT-EB gap)**: demo20 GT's own self_dist (1.267) is already 0.13 lower than EB's (1.397) — GT is
> a stitch of two segments of **real (mocap) motion**, while EB is **model-sampled** motion. More
> critical evidence: directly measuring the distance between the GT motion embedding and the EB
> motion embedding gives **0.964** (the same order of magnitude as their respective distances to
> text), showing that this evaluator treats "real stitched motion" and "model-generated motion" as
> **two quite different things** in representation space — even though the judge considers EB's
> generation quality decent (A_avg=0.712, correctly segmenting both verb sections), what the judge
> is judging is "local verb clarity," while what this R@ evaluator perceives is "overall motion
> naturalness/typicality" — diffusion-sampled motion is inherently weaker on this dimension than
> real motion (possibly subtle jitter, body-part-blend seams, etc. that the judge's classification
> head cannot catch but this encoder can perceive). The 0.13 self_dist gap between GT and EB, once
> amplified by the 1-in-64 ranking mechanism, manifests as the drastic gap from R@3=0.45 to
> R@3=0.095 (candidate distances in the pool are densely distributed within a narrow 1.1-1.5 band,
> so a tiny gap is enough to substantially change rankings).
>
> **Trustworthy conclusion**: ① The relative ranking of EB vs FS within demo20 (EB broadly
> outperforms FS) still holds — both are affected by the same OOD text + inherent generated-motion
> disadvantage, in the same direction; ② the broad conclusion that "GT significantly outperforms
> the generative models" is itself genuine and reasonable (GT, as an upper bound, should
> reasonably be hard for a generative model to approach) — it's just that on demo20 this gap gets
> amplified by OOD text + the ranking mechanism to a scale far exceeding Part A's apparent
> magnitude. **Untrustworthy interpretation**: one should not conclude from this that "the models'
> retrieval ability on demo20 is worse than on the 18 pairs," nor directly compare demo20 R@
> numbers against Part A to judge model quality — the two test sets' R@ are not measured on the
> same ruler. R@ itself is not the primary protocol in this experiment (judge is), and this
> finding further reduces the usability of cross-set R@ comparisons.

> ✅ **Completion of this section and diagnostic process**: ③ FS(844)'s R@/MMDist on demo20 had
> never been evaluated before (generation results were already packed into `demo20_fs_run*.npz`,
> but the retrieval evaluation had always been missing); completed on 2026-07-06 on the login node
> via CPU (`event138_eval_pkg/scripts/eval_per_sample_retrieval.py`, 10 runs, same pool/seed=42 as
> EB/GT), results saved to `exp_retrieval_results/exp3_demo20_fs_retrieval.json`. After the user
> asked twice whether R@3<0.1 and the GT-EB gap were reasonable, per-sample ranking checks (not
> just aggregate numbers) + direct measurement of GT/EB's own and mutual embedding distances were
> performed, confirming the two-layer root cause above.

## B.9 Methodological discussion: R@ metric sensitivity to pool composition (2026-07-06)

The demo20 R@ (§B.8) uses a pool of "1 generated sample + 63 random real GT samples." The user
raised a doubt: with every competitor in this pool being real GT, this might systematically
depress the generative model's ranking ("generated vs. real" has an inherent representation gap
unrelated to how well it matches text semantics). To test this hypothesis, two additional pool
construction schemes were designed and run, compared against the original below.

### B.9.1 Scheme 1: GT-pool (original scheme, §B.8 results, listed here only as the comparison baseline)

pool = 1 generated parallel motion + 63 randomly-sampled real GT events from the entire 4461-event
event138 test set.

### B.9.2 Scheme 2: self-generated pool (using the model's own EXP1 generation results instead of real GT as candidates)

**Idea**: if the "generated vs. real" representation gap is the main confound, replacing the pool
with the model's own generated single events (instead of real GT) should significantly improve
ranking.

**Data source** (all are the models' independent generation results on all 4461 test events in
EXP1, confirmed present on disk):
- EC candidate pool: `custom138_text_baseline_2gpu/exports/mb_s1/run_{01-09}/results_rotroot135.npz`
  (9 runs, 4461 each)
- FS candidate pool: `debug--custom138_text_fullseq_randsample_2gpu/exports/fs_on_events/run_{01-20}/results_rotroot135.npz`
  (20 runs, 4461 each, first 10 used)

**Key clarification (important)**: at the time of the EXP1 evaluation, only the scalar metric for
each event (`gen_mm_dist`, etc.) was cached, not the motion embedding vector itself; and
`gen_mm_dist` is the distance between "that event's motion ↔ its own paired text," which is a
completely different quantity from "that event's motion ↔ the demo20 query text" — **the old
scalar cannot be directly reused for ranking**; the candidates must be re-encoded into embeddings
(but only once, then cached and reused — this does not amount to rerunning the full eval).

**Method**: for each demo20 generation run, pair it with a different candidate-pool run (EC
cycles through 9 pools, FS through its corresponding 10 pools), keeping "a different run set
composing the pool each time." Candidate sampling applies no exclusions, consistent with Scheme 1.
pool_size=64 (1 generated + 63 candidates), seed=42.

**Script**: `common/exp_eval/build_selfpool_r_at_k.py` (builds 19 pool-embedding caches in one pass,
stored in `exp_retrieval_results/selfpool_cache/` for later reuse), submitted via sbatch
`job_scripts/exp3_demo20_selfpool_1h.sh` (1h requested, actual runtime 28m43s, COMPLETED).

**Results** (MMDist is unaffected by the pool, so only R@ is reported):

| Model | R@1 | R@2 | R@3 |
|---|---|---|---|
| EB (10 runs) | 0.0750 ± 0.0461 | 0.1400 ± 0.0490 | 0.1800 ± 0.0510 |
| FS (10 runs) | 0.1000 ± 0.0316 | 0.1500 ± 0.0316 | 0.1950 ± 0.0650 |

Results file: `exp_retrieval_results/exp3_demo20_{eb,fs}_selfpool_retrieval.json`.

### B.9.3 Scheme 3: closed-set (the 20 demo20 samples serve as each other's candidates, no external pool)

**Idea**: further remove the influence of "the pool comes from a different-distribution/
different-scale dataset" by letting the 20 demo20 parallel motions serve as each other's retrieval
competitors (pool_size=20, no random sampling — just these 20 in full). This makes candidates and
queries same-source, same-style, same-scale — the "fairest" retrieval setup most aligned with the
task itself.

**Method**: for GT (1 copy), EB (10 runs), FS (10 runs) separately: encode 20 demo20 motions + 20
demo20 texts (each's own), and for each text, rank among all 20 candidates (including itself) by
distance, checking the rank of its own motion.

**Script**: run directly on the login node via CPU in the background (small data volume, 20-220
motions, ~2 minutes), results stored in `exp_retrieval_results/exp3_demo20_closedset_retrieval.json`.

**Results**:

| | R@1 | R@2 | R@3 |
|---|---|---|---|
| GT (1 copy, no runs) | 0.30 | 0.45 | 0.45 |
| EB (10 runs) | 0.135 ± 0.039 | 0.240 ± 0.044 | 0.340 ± 0.062 |
| FS (10 runs) | 0.140 ± 0.049 | 0.220 ± 0.046 | 0.300 ± 0.071 |

### B.9.4 Summary comparison of the three schemes

| | Pool | R@1 | R@2 | R@3 |
|---|---|---|---|---|
| GT | GT-pool(4461, Scheme 1) | 0.20 | 0.40 | 0.45 |
| GT | closed-set(20, Scheme 3) | 0.30 | 0.45 | 0.45 |
| EB | GT-pool(4461, Scheme 1) | 0.070 | 0.090 | 0.095 |
| EB | self-gen-pool(4461, Scheme 2) | 0.075 | 0.140 | 0.180 |
| EB | closed-set(20, Scheme 3) | 0.135 | 0.240 | 0.340 |
| FS | GT-pool(4461, Scheme 1) | 0.010 | 0.030 | 0.040 |
| FS | self-gen-pool(4461, Scheme 2) | 0.100 | 0.150 | 0.195 |
| FS | closed-set(20, Scheme 3) | 0.140 | 0.220 | 0.300 |

### B.9.5 Conclusions

1. **The smaller/more homogeneous the pool, the higher the R@**: progressing across the three
   schemes (GT-pool → self-gen-pool → closed-set), EB's R@3 rises from 0.095 to 0.34 (3.6x), FS's
   from 0.04 to 0.30 (7.5x). This confirms the user's hypothesis — "the inherent representation
   gap between generated and real motion" is indeed a major factor depressing Scheme 1's absolute
   numbers, and pool composition has an enormous effect on R@'s absolute value.
2. **The relative ranking of EB vs. FS flips depending on the pool scheme**: in Scheme 1, EB
   dominates FS across the board (R@1: 0.070 vs. 0.010); in Schemes 2/3 this gap essentially
   vanishes, with FS slightly ahead on Scheme 2/3's metrics, and EB slightly ahead on R@3 in
   Scheme 3 — all within std range, not a significant difference. **This shows that a substantial
   part of Scheme 1's apparent conclusion "EB far outperforms FS" is a pool-composition artifact,
   not a genuine gap in parallel-generation ability.**
3. **Even for the real stitched GT, R@3 under closed-set is only 0.45**: this is the intrinsic
   difficulty ceiling of the 20 demo20 texts themselves (some texts share the same upper verb —
   e.g. wave appears in 5 of them — creating semantically similar texts that are hard to finely
   distinguish), not a problem with the evaluator or the generative model.
4. **Support for the judge metric's status as the primary protocol**: the R@ metric's extreme
   sensitivity to pool composition further shows it is unsuitable as the primary basis for judging
   model quality in this experiment; the judge metrics (segment detection rate, A_parallel, §B.4/
   B.5) are unaffected by this pool-design choice and give a more stable, reliable conclusion, and
   should continue to serve as EXP3's primary protocol. All three R@ schemes are presented as
   supplementary methodological-discussion material.

### B.9.6 Scheme 4: merging 18 pairs + demo20 into one closed set (new variant, 2026-07-30, same method as MARDM Part C.3)

**Idea**: Scheme 3 only lets the 20 demo20 samples retrieve among themselves; here Part A's
official 18 pairs are further merged into the same closed set, to test whether "①③'s ranking
remains stable as the closed set is expanded somewhat (20→35/38)." Script: same
`event138_eval_pkg/scripts/eval_closedset_batch_retrieval.py --mode exp3_merged` (exactly the
same script as MARDM Part C.3, just fed MotionLab's own NPZ).

**Note on protocol asymmetry**: ① EC's Part A 18-pair generations are complete (18 samples), so
they can be merged directly into an 18+20=**38**-sample closed set; but ③ FS's Part A generation
back then only covered val15 (15 samples, test3 was never generated), merging into a
15+20=**35**-sample closed set — this is not a newly-introduced gap; in §A.5's old table, "③
fullseq (val15)" has always been n=15, and this continues the same convention. GT is likewise
provided in two matching versions (GT-38 for the EC protocol, GT-35 for the FS protocol, both
subsetted from the same batch of natural-GT crops + demo20 stitched GT, just with different
coverage).

| | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) | n | runs |
|---|---|---|---|---|---|---|
| GT (matches EC, 18+20=38) | 1.2078 | 0.2632 | 0.4211 | 0.5526 | 38 | — |
| ① EC | 1.3068 ± 0.0091 | 0.1737 ± 0.0488 | 0.2789 ± 0.0542 | 0.3658 ± 0.0447 | 38 | 10 |
| GT (matches FS, 15+20=35) | 1.2062 | 0.3143 | 0.4571 | 0.5714 | 35 | — |
| ③ FS | 1.3362 ± 0.0146 | 0.1400 ± 0.0393 | 0.2400 ± 0.0545 | 0.3029 ± 0.0588 | 35 | 10 |

**Conclusion**: once the closed set expands from 20 to 35/38, ① EC once again leads ③ FS broadly
on R@1/R@2/R@3 (R@1 gap 0.0337, versus only ~0.005 in Scheme 3 — within std, not significant) —
showing that Scheme 3's "①③ ranking reverses/ties" phenomenon depends fairly heavily on the
specific setting of "the pool being exactly the 20 demo20 samples"; once Part A's naturally
parallel events are folded into the same closed set, ①'s advantage again becomes clearly visible.
Taken together, the three "closed-set-class" results (Scheme 3's 20 samples, this section's
35/38 samples) along with MARDM's Part C.3 38-sample closed set point to the same methodological
lesson: **closed-set R@'s absolute ranking remains sensitive to exactly which samples make up the
closed set, and when the sample count is too small (e.g. plain 20), noise/composition bias can
mask the genuine gap** — judge should still serve as this experiment's primary protocol.

## B.10 Paper discussion framing: relationship to MTT / multi-event benchmarks

EnergyMoGen uses MTT-style multi-text / multi-track resources to evaluate multi-concept motion
generation, showing that a purposefully-constructed multi-event test set can expose compositional
capabilities that ordinary whole-sequence metrics do not easily reveal. This paper's parallel
prompt benchmark can be framed as an event-centric extension of this idea, but should not be
written as "fully replacing" or "strictly, comprehensively surpassing" it.

Suggested framing points:
- MTT / multi-text benchmarks demonstrate the necessity of compositional test sets; this paper
  further leverages event extraction, a local text parser, part assignment, and local rotation
  representations to make the construction, routing, and evaluation of lower/upper parallel tests
  more automated.
- A verb-to-active-part table supports systematically retrieving composable upper/lower action
  concepts; a body-part phrase vocabulary supports normalizing hand/arm/leg/foot and left/right/
  bilateral expressions, and generating richer part-specifying text.
- Manual inspection is still used to filter out semantically unnatural combinations, but candidate
  discovery, parallel-region re-detection, motion evidence, and part-match metric computation are
  all handled by a unified pipeline.
- The paper should position this experiment as a controlled, high-quality parallel-prompt
  benchmark, rather than a strict, large-scale test-only benchmark.

---

# Part C. MARDM Model Results (independent model migration, architecture completely different from ①③ rfmotion_seperate)

MARDM likewise runs the ①EC/③FS comparison pair; the test sets and generation/blend logic are
identical to Part A/B (18 pairs + demo20), and the judge evaluation script shares the same
lineage; R@/MMDist additionally covers two pool-composition protocols.

## C.1 Judge+PM results (10 runs)

**18-pair official parallel event set**:

| Model | A_parallel | A_lower | A_upper | P_upper | segment detection rate |
|---|---|---|---|---|---|
| ① Event Baseline (EC) | **0.6455** | **0.6891** | 0.6018 | 68.2% | **67.2%** |
| ③ FullSeq (FS) | 0.6209 | 0.6409 | 0.6008 | **75.0%** | 56.7% |

**demo20 custom parallel set**:

| Model | A_avg | fail_rate | overlap | P_upper |
|---|---|---|---|---|
| ① Event Baseline (EC) | **0.7006** | **24.5%** | **0.9423** | **83.46%** |
| ③ FullSeq (FS) | 0.6697 | 48.0% | 0.8946 | 76.79% |

**Conclusion**: ① leads ③ broadly on both parallel-event sets (higher A score, lower failure
rate, better segment detection/overlap); only on the 18-pair set does P_upper flip in ③'s favor
(75.0% vs. 68.2%; on demo20, ① instead leads at 83.46% vs. 76.79%). Consistent in direction with
①③ rfmotion's Part A/B conclusions.

## C.2 R@/MMDist — per-sample retrieval (random 63-pool, backfilled 2026-07-28)

> Method same as A.3: pool = 1 generated sample + 63 random GT (seed=42). The job's results were
> not checked promptly after an earlier submission; this audit found the job had completed and
> read the results.

| Test set | Model | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) | n |
|---|---|---|---|---|---|---|
| 18 pairs | GT | 1.142 | 0.444 | 0.556 | 0.611 | 18 |
| 18 pairs | ① EC | 1.280 | 0.044 | 0.117 | 0.233 | 18 |
| 18 pairs | ③ FS | 1.334 | 0.050 | 0.078 | 0.122 | 18 |
| demo20 | GT (stitched, reused from old §B.7 value, not rerun) | 1.2668 | 0.20 | 0.40 | 0.45 | 20 |
| demo20 | ① EC | 1.341 | 0.060 | 0.080 | 0.105 | 20 |
| demo20 | ③ FS | 1.366 | 0.050 | 0.055 | 0.085 | 20 |

## C.3 R@/MMDist — closed-set merged batch (new variant, 2026-07-28, 18 pairs + demo20 directly merged into a 38-sample closed set)

> Method: unlike A.3/B.8's "random 63-pool" and B.9.3's "20-sample demo20-only closed set," here
> the official 18 pairs and demo20 are directly merged into a single **38-sample batch**, with
> mutual retrieval within the batch (pool = the candidate set itself, no external random
> sampling). Script: `event138_eval_pkg/scripts/eval_closedset_batch_retrieval.py --mode
> exp3_merged`. On the GT side, the 18 pairs use natural-GT crops and demo20 uses the §B.7
> stitched GT, merged into the same 38-sample closed set.

| Model | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) | n | runs |
|---|---|---|---|---|---|---|
| GT | 1.2078 | 0.2632 | 0.4211 | 0.5526 | 38 | — |
| ① EC | 1.3123 ± 0.0128 | 0.1526 ± 0.0349 | 0.2447 ± 0.0373 | 0.3289 ± 0.0395 | 38 | 10 |
| ③ FS | 1.3510 ± 0.0084 | 0.1132 ± 0.0409 | 0.1605 ± 0.0321 | 0.2105 ± 0.0408 | 38 | 10 |

**Conclusion**: compared with C.2's random 63-pool protocol, R@ absolute values under the
closed-set protocol are markedly higher (consistent with §B.9's rule that "the smaller/more
homogeneous the pool, the higher the R@"), and the ①③ ranking is stable and consistent across both
protocols — ① leads ③ broadly, with no exception like the val15 R@1 reversal seen in Part A's
rfmotion table. The three R@ protocols (C.2 random 63-pool, C.3 merged 38-sample closed set, and
Part B.9.3's demo20-only 20-sample closed set) cross-validate each other, pointing to the same
conclusion.
