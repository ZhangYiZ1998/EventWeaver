# Judge / Part-Match Evaluation System — Final Handoff Notes — 2026-06-18

*[中文版 / Chinese version: judge_event_longtext_eval_system_final_20260618_zh.md](judge_event_longtext_eval_system_final_20260618_zh.md)*

This document is the handoff-level description of the judge action-scoring, event-level part
match, and long-text event decomposition evaluation used in this project. If another maintainer
needs to reproduce, modify, or hook into this metric system in the future, read this document
first.

This document records only the currently-settled official protocol. Historical attempts, old
checkpoints, old rules, and dry-run results are background only and should not be used directly
in official reporting.

> Update 2026-06-21: the official single-leg rule has been unified to a continuous laterality
> regression head, covering `kick/hop/jump`. Event-level and long-text part-match numbers
> obtained earlier under the mixed rule (`kick` binary head + `hop/jump` regression head) must be
> rerun before they can continue to serve as official reporting.

## 1. Current official objective

The evaluation system currently has two layers:

1. `event-level eval`: given an already-segmented single-event motion clip, directly evaluate
   whether that event's motion resembles the target verb, and whether the event's target body
   part matches.
2. `long-text eval`: given a full long text and a full long motion sequence, first parse the long
   text into multiple supported events, then use the judge to extract the corresponding event
   motion windows from the full motion sequence, then invoke the same event-level metrics and
   aggregate at the sequence level.

Both layers share the same judge checkpoint, the same supported-verb list, and the same
part-match rules. The only difference is:

- event-level input is already an event clip, no window re-search is needed.
- long-text input is a full motion sequence, so event window extraction must be done first,
  which additionally produces metrics like coverage and missing-as-zero.

## 2. Fixed resources and checkpoints

| Item | Path / value | Note |
|---|---|---|
| Working directory | `<repo_root>` | Commands below assume this as the default cwd. |
| Python environment | `python` | Environment used for current script testing. |
| judge config | `datasets/configs/dis.yaml` | judge network config. |
| judge checkpoint | `datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt` | Current official judge; used for both pure event and long-text eval. |
| supported verbs | `common/event_processing/configs/longtext_event_normalizer/supported_verbs_v1.json` | Currently 74 officially-supported verbs. |
| clean event cache | `datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json` | Source of event-level test GT. |
| regression leg head | `datasets/checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey/single_leg_head.pt` | Unified left/right-leg/bilateral disambiguation for `kick` / `hop` / `jump`. |
| extraction defaults | `common/event_processing/data/traindis_utils.py::TRAINDIS5_EXTRACTION_DEFAULTS` | Default parameters for extracting event windows from full motion in long-text eval. |

The current judge checkpoint is primarily intended for the 74 supported verbs. Even if the
checkpoint may contain more heads, official eval must still be governed by
`supported_verbs_v1.json` — the evaluated verb set must not be expanded simply by reading
`judge.heads.keys()`.

## 3. Basic representation

### 3.1 Motion12

The judge evaluation uniformly uses the `Motion12` representation. Many generated `.npz` files
store `rotroot135`, which must first be converted to `Motion12`.

Main conversion function:

- `common/event_processing/trainfile/tools/build_judge_user_study_blockBC_candidate_scores.py::_rotroot135_to_motion12`

Note: generation results may lack full displacement/velocity besides root; when constructing
`Motion12`, the first 6 dimensions may be placeholder values — the current judge internally uses
mainly angle-related features, so this does not affect the current judge scoring protocol.

### 3.2 Action score A

For an event clip `x_i` and target verb `v_i`, the action-presence score is defined as:

```text
A_i = JudgeTopK010Prob(x_i, v_i)
```

Corresponding field in code:

```text
topk_010_prob
```

This is the current official action score. Other fields such as `topk_005_prob`,
`focused_mean_prob` may be kept for diagnostics but are not the official primary metric.

## 4. Text part-target extraction

part-match is only computed when a clear target body part can be parsed out of an event's
`local_text`.

### 4.1 Entry functions

| Purpose | Function / file |
|---|---|
| Extract single-side/bilateral target from local text | `common/event_processing/trainfile/tools/export_judge_partmatch_fulltest_events.py::_extended_target_from_local_text` |
| Phrase search | `common/event_processing/trainfile/tools/build_judge_user_study_blockBC_source_events_v2.py::_collect_phrase_matches_from_local_text` |
| phrase2part source | `datasets/common/part_assign.py` |
| target vs. verb-family compatibility | `common/event_processing/trainfile/tools/export_judge_partmatch_fulltest_events.py::_target_part_compatible_with_verb` |
| hand/leg verb whitelist filter | `common/event_processing/trainfile/tools/export_judge_partmatch_fulltest_events.py::_passes_limb_verb_filter` |

### 4.2 Target types

The following targets are currently officially supported:

| target | group | Note |
|---|---|---|
| `lhand` | `single_hand` | Left hand/left arm single-side target. |
| `rhand` | `single_hand` | Right hand/right arm single-side target. |
| `both_hands` | `both_hands` | Both hands/both arms target, e.g. `both hands`, `left and right hand`. |
| `lleg` | `single_leg` | Left leg/left foot single-side target. |
| `rleg` | `single_leg` | Right leg/right foot single-side target. |
| `both_legs` | `both_legs` | Both legs/both feet target, e.g. `both legs`, `left and right foot`. |

### 4.3 Whitelist and filtering

The current official single-leg part-match only covers:

```text
kick, hop, jump
```

The historical `LEG_VERB_WHITELIST` in the code still contains `stretch`, `twist`, but the
official single-leg judgment is restricted by `OfficialLegLateralityStandard` to `kick/hop/jump`.
Official reporting should therefore follow the verbs supported by the official laterality
standard.

The current hand-related whitelist/blacklist is located in:

```text
common/event_processing/trainfile/tools/export_judge_partmatch_fulltest_events.py
```

where the hand blacklist includes:

```text
lower, cross, balance, use, open, dance, climb
```

## 5. Official definition of part-match P

For an event clip with a part target, a binary part-match is defined:

```text
P_i ∈ {0, 1}
```

Different part groups use different rules. This is the current final protocol.

### 5.1 single_hand

Applies to target: `lhand`, `rhand`.

Official rule: `loose_mean`.

Code entry:

- `common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py::_part_match_binary`
- Internally calls `_part6_checks(...)`, using `checks["part6_match_by_mean"]`.

Intuitive meaning: use the judge's `part6_mean_prob` to determine whether the target hand is the
best-matching part in the mean-probability sense. We chose `loose_mean` because it performs more
stably than an overly-strict peak rule after merging GT manual annotations with C-block hand-only
annotations.

### 5.2 both_hands

Applies to target: `both_hands`.

Official rule: `bilateral_strict_peak`.

Formula:

```text
P_i = 1 iff min(peak(lhand), peak(rhand)) >= 0.30
          and min(peak(lhand), peak(rhand)) > max_peak(non_hand_parts)
```

where `non_hand_parts = {spine, lleg, rleg, root}`.

Code entry:

- `common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py::_bilateral_part_match`

### 5.3 single_leg

Applies to target: `lleg`, `rleg`.

Official rule: `OfficialLegLateralityStandard`, only supports `kick/hop/jump`.

Code entry:

- `common/event_processing/trainfile/tools/leg_laterality_official_standard.py::OfficialLegLateralityStandard`
- `common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py::_part_match_for_event_clip`
- `common/event_processing/trainfile/tools/eval_event_level_judge_partmatch_current.py::EvalCounter.add_part`

Specific rule:

| verb | Model | Decision |
|---|---|---|
| `kick` / `hop` / `jump` | regression laterality head | Outputs `score ∈ [0,1]`; a fixed decision interval — the two ends correspond to left leg and right leg, and the middle is `both_legs` / ambiguous. |

For a single-leg target, the regression head's middle interval is judged as mismatch. This is
intentional: the middle represents both legs or an unclear signal, and should not count as a
definite left-leg/right-leg match.

The historical `single_leg_hybrid_peak` rule may still appear in the script's diagnostic output,
but is not the official single-leg P.

### 5.4 both_legs

Applies to target: `both_legs`.

Official rule: `bilateral_strict_peak`.

Formula:

```text
P_i = 1 iff min(peak(lleg), peak(rleg)) >= 0.30
          and min(peak(lleg), peak(rleg)) > max_peak(non_leg_parts)
```

where `non_leg_parts = {spine, lhand, rhand, root}`.

### 5.5 Joint score

For an event with a part target, the combined score is defined as:

```text
J_i = A_i * P_i
```

This score preserves two conditions: the motion itself must resemble the target verb, and the
part must match. If `P_i = 0`, then `J_i = 0`.

When aggregating, it must be computed per event first, then averaged:

```text
J = mean_i(A_i * P_i)
```

It is not equal to `mean(A) * mean(P)`. In particular, `A` may currently be reported over all
events, while `P/J` is only reported over part-eligible events — the three may have different
denominators. J is a strict joint action-part satisfaction score, and should be explained
alongside A, P, and coverage — it should not stand alone as an overall generation-quality ranking.

## 6. Event-level eval

### 6.1 Input and scope

The event-level eval takes as input an already-segmented event clip, e.g. from the GT event cache
or a model's per-event generated `.npz`.

The official event-level test uses:

```text
datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json
```

and:

- Only evaluates the 74 supported verbs in `supported_verbs_v1.json`.
- Skips mirror items.
- Loads the corresponding motion clip directly for GT event clips.
- For generation results, searches all `run_xx` / `.npz` under each model's directory for the
  generation result matching the same event key.
- For a model with multiple runs, each run is evaluated separately first, then mean/std is taken.

### 6.2 Event-level metrics

Over all evaluated events:

```text
A = mean_i A_i
```

Over all part-eligible events:

```text
P = mean_i P_i
J = mean_i A_i * P_i
```

Since the event-level input is already an event clip, there is no long-text window search, and no
window coverage or missing-window protocol. If a generated `.npz` is missing some event keys, the
script records coverage, but the current official event-level table's primary result uses the
fixed-event-clips direct-evaluation protocol.

### 6.3 Main script

```text
common/event_processing/trainfile/tools/eval_event_level_judge_partmatch_current.py
```

Key functions:

| Function | Role |
|---|---|
| `_load_supported_verbs(...)` | Loads the 74 supported verbs. |
| `_load_cache_events(...)` | Loads the test event cache, skipping mirror and unsupported verbs. |
| `_prepare_events(...)` | Generates the part-target list and event metadata. |
| `_evaluate_gt(...)` | Evaluates a GT event clip. |
| `_evaluate_npz_run(...)` | Evaluates the `.npz` of one generation run. |
| `_flush_chunk(...)` | Batch-computes action score and part body score. |
| `EvalCounter.add_action(...)` | Accumulates A. |
| `EvalCounter.add_part(...)` | Accumulates P and A*P. |
| `run_eval(...)` | Main entry point. |

The script internally reuses:

- The part-target and part-match helpers from `eval_judge_longseq_randomtext_test20.py`.
- `leg_laterality_official_standard.py::OfficialLegLateralityStandard`.

### 6.4 Recommended run command

```bash
cd <repo_root>
python \
  common/event_processing/trainfile/tools/eval_event_level_judge_partmatch_current.py \
  --cache_json datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json \
  --supported_verbs_json common/event_processing/configs/longtext_event_normalizer/supported_verbs_v1.json \
  --judge_cfg datasets/configs/dis.yaml \
  --judge_ckpt datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt \
  --gen_roots \
    motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/exports/mb_s1 \
    motionlab/experiments/rfmotion_seperate/custom138_text_stage1_integrated_lora_fromtextbaseline_2gpu/exports/mb_i1 \
    motionlab/experiments/rfmotion_seperate/custom138_text_stage2_separated_froms1integratedbest_epoch24_20260602_233720/exports/mb_i2 \
    motionlab/experiments/rfmotion_seperate/custom138_text_stage2_separated_fromtb2best_epoch194_20260530_134403/exports/mb_s2 \
  --batch_size 96 \
  --output_json datasets/thesis/event_level_eval_20260615/event_level_judge_partmatch_official_leg_20260616.json \
  --output_csv datasets/thesis/event_level_eval_20260615/event_level_judge_partmatch_official_leg_20260616.csv \
  --output_md datasets/thesis/event_level_eval_20260615/event_level_judge_partmatch_official_leg_20260616.md
```

An existing convenience script:

```text
datasets/thesis/event_level_eval_20260615/run_event_level_current_dev.sh
```

Note: this script has already been synced to output to the `official_leg_20260616` result files;
if an old copied command shows a `current_v1` filename, it should be changed to the official
output path above.

### 6.5 Current official event-level results

Result files:

- `datasets/thesis/event_level_eval_20260615/event_level_judge_partmatch_official_leg_20260616.json`
- `datasets/thesis/event_level_eval_20260615/event_level_judge_partmatch_official_leg_20260616.csv`
- `datasets/thesis/event_level_eval_20260615/event_level_judge_partmatch_official_leg_20260616.md`

Main metrics:

| source | runs | A_mean | P_match | A*P |
|---|---:|---:|---:|---:|
| gt | 1 | 0.6229 | 0.8372 | 0.4802 |
| mb_s1 | 9 | 0.6504 | 0.8494 | 0.5308 |
| mb_i1 | 9 | 0.6518 | 0.8464 | 0.5281 |
| mb_i2 | 20 | 0.6203 | 0.8253 | 0.4727 |
| mb_s2 | 20 | 0.6161 | 0.8366 | 0.4767 |

Part group:

| source | single_hand | both_hands | single_leg | both_legs |
|---|---:|---:|---:|---:|
| gt | 0.7922 | 0.9375 | 0.8611 | 1.0000 |
| mb_s1 | 0.8492 | 0.9019 | 0.6605 | 1.0000 |
| mb_i1 | 0.8301 | 0.9227 | 0.7099 | 1.0000 |
| mb_i2 | 0.8119 | 0.8941 | 0.6903 | 1.0000 |
| mb_s2 | 0.8370 | 0.8742 | 0.6958 | 0.9500 |

## 7. Long-text eval

### 7.1 Input and scope

Long-text eval takes as input a full long text and a full long motion sequence.

The current official long-text eval uses the `clean supported` protocol:

- The text side only parses the 74 supported verbs.
- The OOV alias/merge/drop mechanism is not used.
- Unsupported verbs are not merged into supported events.
- On the motion side, for each supported event, the judge re-extracts the window on the motion
  sequence being evaluated.

This point is very important: long-text eval should not directly reuse the event positions used
at generation time, nor the old event segments stored in the GT cache. The object being evaluated
is the full motion sequence, so judge segment extraction must be re-executed on that motion
sequence.

### 7.2 Long-text event parsing and window extraction

Steps:

1. Parse supported events from the long text.
2. Preserve event order, allowing the same verb to occur multiple times.
3. For each verb occurrence, call the judge segmenter on the full motion sequence to extract that
   verb's motion segment.
4. If the same verb occurs multiple times, align the 0th, 1st, 2nd, ... extracted segments (in
   time order) with the text's verb occurrences.
5. Expand 20 frames before and after the core extracted segment to form the event clip.
6. If a window cannot be found for some event, that event's `A_i = 0`; if it has a part target,
   that event's joint is also 0.

Core functions:

| Function | File | Role |
|---|---|---|
| `_parse_clean_supported_events(...)` | `eval_judge_longseq_randomtext_test20.py` | Parses supported events on the text side. |
| `_extract_segments_for_verb(...)` | `eval_judge_longseq_randomtext_test20.py` | Calls the judge segmenter for one verb. |
| `_attach_dynamic_motion_windows(...)` | `eval_judge_longseq_randomtext_test20.py` | Binds windows in verb-occurrence order. |
| `_clip_from_event_window(...)` | `eval_judge_longseq_randomtext_test20.py` | Crops the clip by expanding 20 frames around the segment. |
| `extract_action_segments_from_motion(...)` | `datasets/common/action_segment_extract.py` | Low-level judge motion-segment extraction function. |
| `seg_to_crop_bounds(...)` | `common/event_processing/data/traindis_utils.py` | Computes the crop range after 20-frame expansion. |

### 7.3 Segment-extraction default configuration

The current default configuration is at:

```text
common/event_processing/data/traindis_utils.py::TRAINDIS5_EXTRACTION_DEFAULTS
```

Official key parameters:

```text
judge_ckpt = checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt
thr_part = 0.4
gap_merge = 10
min_len = 10
macro_merge = True
```

The script passes these defaults through `_segment_decode_kwargs()` to:

```text
common.action_segment_extract.extract_action_segments_from_motion(...)
```

### 7.4 Long-text metrics

For a long-sequence sample, `N` supported events are parsed.

For the `i`-th event:

- If a window is found: compute `A_i` on the cropped event clip.
- If no window is found: `A_i = 0`.

Primary motion metric:

```text
action_mean = (1 / N) * sum_i A_i
```

Diagnostic motion metric:

```text
action_whole_ref_mean = mean_i JudgeTopK010Prob(full_motion, v_i)
```

`action_whole_ref_mean` is a reference, not the current primary motion metric. It answers "does
the whole motion sequence contain this verb," not "what is the quality of the corresponding event
clip."

Window coverage:

```text
event_window_coverage_rate = found_event_windows / N
```

For part-eligible events, defined as:

```text
part_window_coverage_rate = found_part_windows / num_part_eligible
part_mean_found_windows = mean(P_i over found part windows)
part_mean_missing_as_zero = mean(P_i over all part-eligible events, missing=0)
joint_part_mean = mean(A_i * P_i over all part-eligible events, missing=0)
```

Here `part_mean_found_windows` is closer to "was the part correct on the successfully extracted
event clip," while `part_mean_missing_as_zero` also penalizes event-window extraction failures.
For official reporting it is recommended to report both, and use `joint_part_mean` as the combined
metric of motion quality and part control.

### 7.5 Long-text main scripts

Generation-result long-text eval:

```text
common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py
```

GT long-text eval:

```text
common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_gt_test20.py
```

Aggregation script:

```text
common/event_processing/trainfile/tools/summarize_longseq_eval_results.py
```

Key functions:

| Function | Note |
|---|---|
| `_load_runtime_helpers()` | Lazily loads the judge, parser, part helpers, and leg standard. |
| `_target_for_event(...)` | Parses and filters the target from an event's local text. |
| `_part_match_for_event_clip(...)` | The current unified official part-match entry point. |
| `_new_run_counter(...)` | Initializes the long-text counter. |
| `_finalize_run(...)` | Outputs the metrics for a single run. |
| `_summarize_runs(...)` | Aggregates mean/std across multiple runs. |
| `evaluate_npz_run(...)` | Evaluates one generated `.npz`. |
| `evaluate_all(...)` | Evaluates a group of generation runs. |
| `evaluate_gt_repeats(...)` | GT random-text-repeat evaluation entry, in the GT script. |

### 7.6 Recommended run command

The official script is currently recommended:

```bash
cd <repo_root>
bash datasets/thesis/longseq_eval_20260613/run_longseq_official_v1_dev.sh
```

This script runs, in order:

1. The GT test split, with random text repeated 20 times.
2. 10 chain-baseline `.npz` files.
3. 10 fullseq-randsample `.npz` files.
4. Aggregates the compare CSV/Markdown.

### 7.7 Current official long-text results

Result files:

- `datasets/thesis/longseq_eval_20260613/gt_test20_official_v1.json`
- `datasets/thesis/longseq_eval_20260613/chain_baseline_10runs_official_v1.json`
- `datasets/thesis/longseq_eval_20260613/fullseq_randsample_10runs_official_v1.json`
- `datasets/thesis/longseq_eval_20260613/longseq_eval_compare_official_v1.md`
- `datasets/thesis/longseq_eval_20260613/longseq_eval_compare_official_v1.csv`

Main metrics:

| metric | GT | Chain baseline | Fullseq randsample |
|---|---:|---:|---:|
| event_window_coverage_rate | 0.7740 ± 0.0051 | 0.7767 ± 0.0273 | 0.7181 ± 0.0065 |
| action_mean | 0.5577 ± 0.0041 | 0.5418 ± 0.0221 | 0.5105 ± 0.0056 |
| action_whole_ref_mean | 0.6261 ± 0.0029 | 0.6147 ± 0.0174 | 0.5846 ± 0.0036 |
| part_window_coverage_rate | 0.8673 ± 0.0159 | 0.8194 ± 0.0393 | 0.7993 ± 0.0289 |
| part_mean_found_windows | 0.8611 ± 0.0186 | 0.7363 ± 0.0379 | 0.8680 ± 0.0184 |
| part_mean_missing_as_zero | 0.7469 ± 0.0215 | 0.6040 ± 0.0539 | 0.6939 ± 0.0321 |
| joint_part_mean | 0.5063 ± 0.0175 | 0.4020 ± 0.0388 | 0.4689 ± 0.0211 |

Part group:

| group | GT | Chain baseline | Fullseq randsample |
|---|---:|---:|---:|
| single_hand.part_match_rate_found_windows | 0.8364 ± 0.0281 | 0.7116 ± 0.0371 | 0.8564 ± 0.0229 |
| both_hands.part_match_rate_found_windows | 0.9403 ± 0.0219 | 0.9501 ± 0.0552 | 0.9454 ± 0.0301 |
| single_leg.part_match_rate_found_windows | 0.8203 ± 0.0516 | 0.5617 ± 0.0785 | 0.7688 ± 0.0687 |
| both_legs.part_match_rate_found_windows | 0.9500 ± 0.2236 | 0.8000 ± 0.4216 | 1.0000 ± 0.0000 |

## 8. Clean event extraction vs. enhanced semantic extraction

There are two event-extraction concepts in this project that must be clearly distinguished.

### 8.1 Clean supported extraction

Purpose: the current official eval.

Characteristics:

- Only parses the 74 supported verbs.
- Ignores verbs outside the 74.
- Does not do OOV alias or merge.
- long-text eval re-extracts the motion windows for these supported events on the full motion
  sequence.

Related functions:

- `common/event_processing/data/motion_event_parser.py::parse_motion_text_events(..., allowed_verbs=...)`
- `common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py::_parse_clean_supported_events`

### 8.2 Enhanced / semantic extraction

Purpose: future long-text generation training or enriching the event database — not the current
official eval.

Characteristics:

- The text side detects full raw events.
- Applies alias / merge / drop / unsupported rules for verbs outside the 74.
- Supports merging an OOV event's text and motion window into a neighboring supported anchor.

Related files:

- `common/event_processing/data/longtext_event_normalizer.py`
- `common/event_processing/data/longtext_event_windows.py::build_semantic_event_windows`
- `common/event_processing/trainfile/tools/build_semantic_motion_event_cache.py`
- `common/event_processing/configs/longtext_event_normalizer/oov_rules_v1.json`
- `datasets/animation/newproj/motion_event_cache_semantic_v1`

Note: the current `motion_event_cache_semantic_v1` is built from windows based on the existing
`traindis5_dic.pkl`, not extracted live with a full OOV-capable judge checkpoint. If a judge
supporting all verbs is trained in the future, the enhanced motion-window merging pipeline can be
revisited.

## 9. Manual-annotation alignment and validation results

These results demonstrate the consistency between the current P rule and human judgment.

### 9.1 GT manual part-match alignment

| group | n | acc | precision | recall | specificity | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 305 | 0.8721 | 0.9920 | 0.8702 | 0.9000 | 0.9271 | 248 | 18 | 2 | 37 |
| single_hand | 257 | 0.8755 | 0.9905 | 0.8745 | 0.8889 | 0.9289 | 209 | 16 | 2 | 30 |
| both_hands | 9 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 9 | 0 | 0 | 0 |
| single_leg | 39 | 0.8205 | 1.0000 | 0.8108 | 1.0000 | 0.8955 | 30 | 2 | 0 | 7 |

### 9.2 C block hand-only alignment

The leg samples in C block were transferred to laterality calibration / GT review and are no
longer part of the C block's main statistics. Consequently, C block currently only reports
hand-only.

Result files:

- `datasets/thesis/user_study/userresult_BC_C_hand_only_corrected_v1.json`
- `datasets/thesis/user_study/userresult_BC_C_hand_only_corrected_v1.md`

| group | n | acc | precision | recall | specificity | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hand-only overall | 167 | 0.6707 | 0.7876 | 0.7417 | 0.4894 | 0.7639 | 89 | 23 | 24 | 31 |

### 9.3 Hand GT + C block combined

Result files:

- `datasets/thesis/user_study/hand_partmatch_gt_plus_cblock_alignment_v1.json`
- `datasets/thesis/user_study/hand_partmatch_gt_plus_cblock_alignment_v1.md`

| split/group | n | acc | precision | recall | specificity | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| combined | 433 | 0.7991 | 0.9219 | 0.8342 | 0.6000 | 0.8759 | 307 | 39 | 26 | 61 |
| GT hand | 266 | 0.8797 | 0.9909 | 0.8790 | 0.8889 | 0.9316 | 218 | 16 | 2 | 30 |
| C block hand | 167 | 0.6707 | 0.7876 | 0.7417 | 0.4894 | 0.7639 | 89 | 23 | 24 | 31 |

### 9.4 B block user study

B block is the consistency validation of motion-candidate ranking. In these statistics, `unsure`
is excluded from the agree/disagree denominator and reported as a separate ratio.

Result files:

- `datasets/thesis/user_study/userresult_BC_corrected_by_candidate_id_v1.json`
- `datasets/thesis/user_study/userresult_BC_corrected_by_candidate_id_v1.md`

| item | value |
|---|---:|
| total trials | 287 |
| answered A/B | 209 |
| unsure | 78 |
| unsure rate | 0.2718 |
| agree / answered | 160 / 209 |
| disagree / answered | 49 / 209 |
| agree rate among answered | 0.7656 |

## 10. Common misuses and things to check

### 10.1 Do not put long-text coverage metrics into the event-level table

Event-level eval directly evaluates event clips, no window extraction is needed. If a table
contains `P_found`, `P_zero`, `coverage`, that is usually the long-text protocol and should not be
mixed with event-level primary metrics.

### 10.2 Do not treat `action_whole_ref_mean` as the primary A

In long-text, `action_whole_ref_mean` is a reference for whether the whole motion sequence
contains a given verb. The current primary A is `action_mean`, computed by first extracting the
event clip, then scoring on that clip.

### 10.3 Do not use `judge.heads.keys()` directly as the eval verb set

The official eval verb set comes from:

```text
common/event_processing/configs/longtext_event_normalizer/supported_verbs_v1.json
```

This guarantees that event-level, long-text, and the model's supported scope stay consistent.

### 10.4 Do not use the old hybrid leg rule as the official single-leg metric

`hybrid_peak` may still appear in diagnostic output, but the current official single-leg P is:

```text
OfficialLegLateralityStandard(kick/hop/jump regression, fixed decision interval)
```

### 10.5 Long-text eval must re-extract windows on the motion being evaluated

One must not directly reuse the event-splicing positions from generation time, nor directly reuse
the segments from the GT event cache. Otherwise fullseq and chain cannot be fairly compared, and
the result would not reflect the actual event-recognizability of the motion sequence after
generation.

## 11. Minimal interface to hand off to future maintainers

If you only want to reuse the current metrics, it is recommended to hook into just these two entry
points.

### 11.1 Event-level

Script:

```text
common/event_processing/trainfile/tools/eval_event_level_judge_partmatch_current.py
```

Required arguments:

```text
--cache_json
--supported_verbs_json
--judge_cfg
--judge_ckpt
--gen_roots
--binary_leg_laterality_head_ckpt
--regression_leg_laterality_head_ckpt
--output_json
--output_csv
--output_md
```

Most important output fields:

```text
topk_010_prob_mean
part_match_rate_found
joint_part_mean_found
groups.single_hand.match_rate
groups.both_hands.match_rate
groups.single_leg.match_rate
groups.both_legs.match_rate
```

### 11.2 Long-text

Generation-result script:

```text
common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py
```

GT script:

```text
common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_gt_test20.py
```

Aggregation script:

```text
common/event_processing/trainfile/tools/summarize_longseq_eval_results.py
```

Most important output fields:

```text
event_window_coverage_rate
action_mean
action_whole_ref_mean
part_window_coverage_rate
part_mean_found_windows
part_mean_missing_as_zero
joint_part_mean
groups.<group>.part_match_rate_found_windows
groups.<group>.joint_part_mean
```

## 12. Related documentation index

| Document | Purpose |
|---|---|
| [`leg_laterality_regression_head_v1_report_20260616.md`](leg_laterality_regression_head_v1_report_20260616.md) | hop/jump regression head training record. |

## 13. Current conclusion summary

1. The current official judge checkpoint is `stage2_consolidated.ckpt`, and the official eval
   scope is the 74 supported verbs.
2. Event-level eval: compute `A=topk_010_prob`, `P`, `A*P` directly on the event clip.
3. Long-text eval: first do clean supported event parsing, then re-extract event windows on the
   full motion sequence being evaluated, then invoke the same event-level metrics.
4. single hand uses `loose_mean`; both hands / both legs use bilateral strict peak; single leg
   uses the unified official regression laterality standard, covering `kick/hop/jump`.
5. Enhanced semantic extraction is a future training/database-building direction, not the current
   official long-text eval protocol.
