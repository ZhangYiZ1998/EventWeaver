# Experiment 1: Pure Generation on the Event Test Set (living document · results continuously updated)

*[中文版 / Chinese version: EXP1_event_generation_zh.md](EXP1_event_generation_zh.md)*

## 1. Experiment description
On the **test split** of the event database, perform **pure text-to-motion generation**,
event by event, evaluating generation quality at the single-event level. This is the most
basic capability comparison.

## 2. Generation method for both models
- **① Event Baseline**: native event generation, taking the event's local text as input directly.
- **③ FullSeq Baseline (pure 844)**: treats the event as a short sequence to generate; **if the
  text has no "a person"-type subject, one is prepended** (the fs_on_events approach); otherwise
  identical to ① (same export script, only the checkpoint differs: ckpt=844).

Generation script (shared): `motionlab/export_custom138_testset_eval_npz.py`
`--experiment-dir <event-config-dir> --checkpoint <ckpt> --prepend-subject "a person" --seed N --run-id N`
Job template: `export_fullseq_on_events_ft_5runs_1gpu.sh`

## 3. Evaluation method
- **Legacy metrics** (FID/R@/MMDist): **not local**; only requires guaranteeing **20 generation runs**.
- **judge + part-match** (local): `common/event_processing/trainfile/tools/eval_event_level_judge_partmatch_current.py`,
  fed `--gen_roots` for multi-model comparison. Metrics: A score (judge topk_010_prob), PM.
- Job: `eval_fullseq_on_events_judge_pm_1gpu.sh`

## 4. Results summary (decimals, 0-1 scale)

### 4.1 judge + part-match (local, primary metric)
| Model | A score (mean ± std) | PM-found (mean ± std) | runs | status |
|---|---|---|---|---|
| GT upper bound | 0.623 | 0.835 | 1 | — |
| ① Event Baseline | 0.6504 ± 0.0019 | 0.8790 ± 0.0137 | 9 | ✅ |
| ③ FullSeq (844) | 0.5767 ± 0.0020 | 0.8409 ± 0.0110 | 20 | ✅ |

### 4.2 Legacy metrics FID / MMDist / R@ (non-local)

> Script: `eval138_bundle/scripts/eval_ab_chain_event138.py` (event-level eval, text comes from
> the event cache's local_text, so the input.jsonl issue does not apply).
> GT metrics are extracted from the FS eval's `gt_summary` (GT is fixed, identical across runs, std=0).

| Model | FID (↓) | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) | runs | status |
|---|---|---|---|---|---|---|---|
| GT upper bound | — | 1.0999 (std=0) | 0.3932 (std=0) | 0.5472 (std=0) | 0.6364 (std=0) | — | ✅ |
| ① Event Baseline | **4.4131 ± 0.0362** | **1.1222 ± 0.0010** | **0.3781 ± 0.0057** | **0.5331 ± 0.0047** | **0.6227 ± 0.0042** | 9 | ✅ |
| ③ FullSeq (844) | 19.4787 ± 0.0963 | 1.2363 ± 0.0010 | 0.2320 ± 0.0046 | 0.3466 ± 0.0058 | 0.4267 ± 0.0058 | 20 | ✅ |

## 5. MARDM model results (independent model migration, architecture completely different from ①③ rfmotion_seperate — see the onboarding guide)

> MARDM (Meng et al., CVPR2025) was migrated into the same custom138 feature space and run
> through the same ① event-baseline-native EXP1 + ③ fullseq-on-events (cross-domain application)
> comparison. The evaluation scripts share the same lineage as ①③ rfmotion (`eval_ab_chain_event138.py`
> + `eval_event_level_judge_partmatch_current.py`), but MARDM's own GT numbers differ from the
> rfmotion table's GT above (R@1=0.3932) by roughly 1-2 percentage points — this has been
> confirmed to be a systematic difference in retrieval-batch construction details between two
> independent evaluation runs (not a bug; GT should in principle be identical across models but
> is affected by the tooling — see the "cross-model GT cross-validation" section of the
> `project_mardm_migration_status` memory note). **Only compare MARDM against its own GT row —
> do not directly compare MARDM numbers against the rfmotion table across tables.**

| Model | FID (↓) | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) | A score (judge) | PM | runs | status |
|---|---|---|---|---|---|---|---|---|---|
| GT upper bound (MARDM protocol) | — | 1.109 | 0.349 | 0.510 | 0.602 | 0.623 | 0.835 | — | ✅ |
| ① Event Baseline (native) | 11.87 ± 0.04 | 1.177 ± 0.001 | 0.284 ± 0.007 | 0.432 ± 0.006 | 0.528 ± 0.007 | 0.620 ± 0.002 | 0.769 ± 0.025 | 10 | ✅ |
| ③ FullSeq-on-events (cross-domain) | 17.53 ± 0.06 | 1.249 ± 0.001 | 0.190 ± 0.005 | 0.299 ± 0.005 | 0.378 ± 0.006 | 0.602 ± 0.002 | 0.782 ± 0.020 | 10 | ✅ |

**Conclusion**: ① native leads ③ cross-domain by a large and significant margin on every legacy
metric plus the judge A score (R@1 leads by nearly 10 percentage points, FID lower by about 5.7);
PM is close between the two (① 0.769 vs ③ 0.782, difference within 1 std, not significant). This
is fully consistent in direction with both the ①③ rfmotion table and MoLingo's results on the same
experimental design (event A=0.581/FID=17.49 vs fullseq A=0.437/FID=20.04) — three independent
models cross-validate the same conclusion on "event-baseline-native doing the event task beats
fullseq cross-domain doing the event task," which is not a coincidence.
