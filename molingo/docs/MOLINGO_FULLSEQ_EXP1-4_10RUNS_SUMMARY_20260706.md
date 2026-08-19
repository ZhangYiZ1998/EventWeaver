# MoLingo Fullseq Experiments 1-4, 10-Run Unified Results Summary (2026-07-06)

*[中文版 / Chinese version: MOLINGO_FULLSEQ_EXP1-4_10RUNS_SUMMARY_20260706_zh.md](MOLINGO_FULLSEQ_EXP1-4_10RUNS_SUMMARY_20260706_zh.md)*

Model: MoLingo Fullseq (`~/MoLingo_repo`, two-stage SAE+latentflow, see
`MOLINGO_INTERFACE_AND_MIGRATION.md`).
**Do not confuse this with MotionLab's two models (event baseline①/fullseq844③,
`rfmotion_seperate` architecture)** — the two codebases and model architectures are entirely
different; they just happen to both be called "fullseq."

This file summarizes only the final 10-run results of the **MoLingo Fullseq** model across the
four experiments, as a single lookup point. The full process record, protocol notes, and lessons
learned are in the corresponding rows of `EXPERIMENT_STATUS_20260624.md` and the memory note
`project_molingo_exp3_exp4_old_metrics.md`.

---

## Status overview

| Experiment | Generation | judge+PM | Legacy metrics (FID/R@/MMDist) |
|---|---|---|---|
| Exp1 pure generation on the event test set | ✅ 10/10 runs | ✅ complete | ✅ complete |
| Exp2 long-text whole-sequence generation | ✅ 10/10 runs | ✅ complete | ✅ complete |
| Exp3 parallel events (18 pairs + demo20) | ✅ 10/10 runs | ✅ complete | ✅ complete |
| Exp4 long-text editing | ✅ 10/10 runs | ✅ complete | ✅ complete |

---

## Exp1: pure generation on the event test set (generated with "a person" subject prepended, as an event)

**10/10 runs complete (2026-07-07)**

judge+PM: A(topk_010_prob)=**0.4365±0.0018** / PM(part_match_rate_found)=**0.7863±0.0085**

Legacy metrics:
| MMDist↓ | R@1 | R@2 | R@3 | FID↓ |
|---|---|---|---|---|
| 1.2232±0.0010 | 0.2489±0.0039 | 0.3760±0.0051 | 0.4634±0.0050 | 20.04±0.07 |
| GT (no variance) | 1.1085 | 0.3681 | — | — |

Highly consistent with the earlier 3-run version (A=0.4370/PM=0.7794/FID=19.99), no anomalies.

Evaluation scripts: judge+PM uses `eval_event_level_judge_partmatch_current.py` (`--gen_roots`
auto-globs run_*); legacy metrics use `event138_eval_pkg/scripts/eval_runs.py` (the local FID
evaluator; under `run_root`, each `run_XX/` needs `results_rotroot135.npz` + `summary.json`;
`infer_molingo_exp1_batch.py` has been updated to auto-write summary.json).

⚠️ The GT numbers (MM=1.1085/R@1=0.3681) do not fully match the GT recorded on the MotionLab side
(MM=1.0999/R@1=0.3932) — the two evaluation implementations differ in detail and cannot be
directly compared across scripts.

**NPZ**: `motionlab/vis/molingo_exp1/fullseq_exp1_seed42/run_{00-09}/results_rotroot135.npz`
**JSON**: `event_level_eval_molingo_fullseq_exp1_10runs.json` (judge+PM);
`motionlab/vis/molingo_exp1/fullseq_exp1_seed42/event138_eval/run_metric_stats_20runs.json`
(legacy metrics — the filename containing "20runs" is a fixed naming convention of the script,
it's actually 10 runs)

---

## Exp2: long-text whole-sequence generation (generated directly as a whole, 2053 samples/run)

**10/10 runs complete (2026-07-06)**

judge+PM:
| action_mean (A) | part_mean_found_windows (PM) | joint_part_mean |
|---|---|---|
| 0.3241±0.0060 | 0.8112±0.0335 | 0.2784±0.0104 |

Legacy metrics:
| MMDist↓ | R@1 | R@2 | R@3 | FID↓ |
|---|---|---|---|---|
| 1.1623±0.0008 | 0.3055±0.0024 | 0.4461±0.0041 | 0.5314±0.0032 | 13.9661±0.0526 |

Highly consistent with the earlier 3-run version (A=0.3206/PM=0.7911/FID=13.99), no anomalies.

**NPZ**: `motionlab/vis/molingo_exp2/mol_fullseq_exp2_seed42_run{00-09}.npz`
**JSON**: `eval_molingo_fullseq_exp2_new_metrics.json` (judge+PM) +
`eval_molingo_fullseq_exp2_old_bundle_10runs/aggregate_10runs.json` (legacy metrics)

⚠️ The legacy-metric aggregation script once had a bug (the final aggregation code assumed the
fields were at the top level / under the `generated` key, but they were actually nested inside
`gen_summary`, causing the 10-run aggregation to produce an empty dict); the script has been fixed
and the aggregation file has been manually recomputed from the real 10 runs and overwritten —
current numbers are trustworthy.

---

## Exp3: parallel events (18 pairs + demo20 custom parallel text)

**10/10 runs complete (2026-07-06)**

### 18 pairs (val15 + test3)

judge: segment detection success rate **22.2%** (40/180), A_parallel=**0.5811**, overlap=0.9222,
P_upper=20.0% (n=5)

Legacy metrics:
| MMDist↓ | R@1 | R@2 | R@3 |
|---|---|---|---|
| 1.2640±0.0107 | 0.0389±0.0500 | 0.1333±0.0793 | 0.2778±0.0703 |

### demo20 (20 custom parallel texts, no naturally-occurring real parallel segments)

judge: segment detection success rate **15.0%**, A_avg=**0.5798**, overlap=0.8936,
P_upper=0.8254

Legacy metrics:
| MMDist↓ | R@1 | R@2 | R@3 |
|---|---|---|---|
| 1.3468±0.0092 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0050±0.0150 |

Compared against the demo20 stitched GT (constructed by retrieving real parts + body-part
stitching, see `project_custom20_composite_gt_plan`): MM=1.2668, R@1/2/3=0.20/0.40/0.45

**Both groups are highly consistent with the earlier 5-run version, no anomalies.** On demo20
(more typical text, clearer laterality), R@1=0 across the board — even worse than the official
18-pair set — ruling out "text ambiguity causing weaker generation" as the explanation; the
model's own generation quality is genuinely weaker on this kind of sample.

**NPZ**: `motionlab/vis/molingo_exp3/mol_fs_exp3_18pairs_seed300_run{00-09}.npz` +
`_demo20_seed300_run{00-09}.npz`
**JSON**: `eval_molingo_exp3_18pairs_10runs.json` + `eval_molingo_exp3_demo20_10runs.json`
(judge); `exp_retrieval_results/exp3_molingo_fs_retrieval_10runs.json` +
`exp3_molingo_fs_demo20_retrieval_10runs.json` (legacy metrics)

---

## Exp4: long-text editing (token-space clamping inpainting, 97 pairs)

**10/10 runs complete (2026-07-06)**

judge+PM: A(EC)=**0.402**, PM=**0.558**
(for comparison: GT A=0.798/PM=0.837; MotionLab EventChain A=0.691/PM=0.637)

Legacy metrics:
| MMDist↓ | R@1 | R@2 | R@3 |
|---|---|---|---|
| 1.2588±0.0063 | 0.0629±0.0126 | 0.1804±0.0227 | 0.2505±0.0288 |

Highly consistent with the earlier 5-run version (A=0.399/PM=0.549/MM=1.2608), no anomalies.

**NPZ**: `edit_workspace/edit_results/molingo_fullseq/edit_fs_run{00-09}.npz`
**JSON**: `edit_workspace/eval_edit_molingo_fs_exp4_judge_pm_10runs.json` (judge+PM);
`exp_retrieval_results/exp4_molingo_fs_retrieval_10runs.json` (legacy metrics)

---

## Overall impression (Exp1-4, all 10-run complete)

MoLingo Fullseq's legacy-metric R@1 is generally on the low side (exp1: 0.25; exp3: 0.03-0.04;
exp4: 0.06; exp2: 0.31 — the large scale difference is because different experiments have
different sample sizes/retrieval pools, so R@1 absolute values should not be compared directly
across experiments). The judge+PM system and the legacy-metric system agree in direction on
"MoLingo performs relatively weakly."

**All four experiments are complete, with full 10-run statistics; this file can serve as the
final reference.**

## To do

- [ ] Compare against the MoLingo event baseline model (still training, has repeatedly run into
  training-instability issues — see `project_molingo_event_train_config.md` for details), to form
  a complete two-model MoLingo comparison.
