# Experiment 4: Long-Text Edit (living document · results continuously updated)

*[中文版 / Chinese version: EXP4_longtext_edit_zh.md](EXP4_longtext_edit_zh.md)*

## 1. Experiment description
The ability to edit long text containing multiple events by **changing one event while keeping
the rest unchanged**. The original sample being edited is drawn from GT; the selection rule +
region to be replaced + replacement content have already been built.
- Edit pairs: `datasets/custom138/edit_pairs_v5.json` (97 pairs, 43 pairs
  PM-eligible)

## 2. Generation method for both models
- **① Event Baseline**: **two-sided boundary inpainting** — takes the constraint from the last
  GT frame before the replaced region + the first GT frame after it, and generates the eventB
  region. Script: `motionlab/infer_edit_eventchain.py`. Job: `edit_infer_eventchain.sh`.
- **③ FullSeq Baseline (pure epoch=844)**: **inpainting (clamping/RePaint)** — at each step,
  clamps the given region (prefix+suffix) back to "GT plus noise," while the edit region B is
  freely generated. Script: `motionlab/infer_edit_fullseq.py` (clamping version). Job:
  `edit_infer_fullseq.sh`.
  > MotionLab has no task adapted to this edit (its source_text is "fine-tuning on top of an
  > original motion base" ≠ a wholesale replacement), so inpainting is the only compliant
  > approach. See §9 of EDIT_EXPERIMENT_writeup for details. A previously-attempted 194-ft
  > source-cond fine-tuned version has been abandoned and deleted.

## 3. Evaluation method
- **judge + part-match only**: `common/exp_eval/eval_edit_results.py` (**identical pipeline for both
  models**, extract the edited region → score). `--pairs-json --fs-dir --ec-dir`. Job:
  `eval_edit_results_1gpu.sh`.
- Metrics: A score (edit consistency, judge topk_010_prob on verb_b), PM.

## 4. Results summary (decimals, 0-1 scale)

> Data source: `datasets/thesis/edit_workspace/eval_edit_results_v5.json` → `aggregate`
> 97 pairs × 20 runs; PM is only computed over the 43 part-eligible pairs (`n_pm_pairs=43`).

| Model | A score¹ | PM² | runs | status |
|---|---|---|---|---|
| GT B upper bound | 0.7979 | 0.8372 | — | — |
| ① Event Baseline (EC) | 0.6911 | 0.6372 | 20 | ✅ |
| ③ FullSeq (844, clamping inpaint) | 0.4499 | 0.5198 | 20 | ✅ |

¹ A score = judge topk_010_prob on verb_b (the edit target verb), a consistency score under GT
context boundary constraints.
² PM = part-prediction success rate, computed only over the 43 pairs with body-part annotations.
> EXP4 has no cross-run std (each pair is averaged across 20 runs, then averaged again across the
> 97 pairs — not the "std of per-run means").

## 5. Legacy metrics R@/MMDist (2026-07-04, per-sample retrieval, 97 pairs × 20 runs, pool=64)

> Method: the event138_singleevent evaluator encodes the generated edit-region motion and
> local_text_b, pool = 1 generated sample + 63 random GT, ranked to obtain R@k; GT uses a fixed
> single value from the same pool. Scripts:
> `event138_eval_pkg/scripts/eval_per_sample_retrieval.py` (gen) + `eval_gt_retrieval.py` (GT).

| Model | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) |
|---|---|---|---|---|
| **GT edit (upper bound)** | **1.0434** | **0.5361** | 0.7113 | 0.7835 |
| ① Event Baseline (EC) | 1.1734 ± 0.0082 | 0.1526 ± 0.0272 | 0.3356 ± 0.0335 | 0.4351 ± 0.0330 |
| ③ FullSeq (844) | 1.2885 ± 0.0079 | 0.0557 ± 0.0188 | 0.1485 ± 0.0255 | 0.2407 ± 0.0277 |

**Conclusion**: R@/MMDist are fully consistent with the judge+PM conclusion — ① EC outperforms
③ FS broadly (R@1 gap 0.097, R@3 gap 0.194, MMDist gap 0.115), the two independent metric
families corroborate each other. FS's clamping-inpainting edit region is still guided by the
whole-sequence text rather than the local text of the target verb, pushing it farther from the
target verb in retrieval space.

Full methodology: `datasets/thesis/EDIT_EXPERIMENT_writeup_20260624.md`.

## 5.1 R@/MMDist — closed-set split batches (new variant, 2026-07-30, the 97 pairs split by key into two 48-sample closed sets)

> Method same as MARDM §6.3: the 97 pairs are sorted lexicographically by key and split into two
> 48-sample batches (the 97th pair, `014610|0|walk|run`, is dropped), each closed set retrieving
> internally (pool = the candidate set itself, no external random sampling); the table below is
> the mean of the two batches. Script:
> `event138_eval_pkg/scripts/eval_closedset_batch_retrieval.py --mode exp4_split48`, fed
> MotionLab's own EC (`edit_workspace/edit_results/eventchain`) / FS
> (`edit_workspace/edit_results/fullseq`) generation results, 20 runs (reusing the existing
> 20-run generation from §5, not newly generated).

| Model | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) | runs |
|---|---|---|---|---|---|
| GT | 1.0444 | 0.3542 | 0.5521 | 0.6771 | — |
| ① EC | 1.1751 ± 0.0083 | 0.2495 ± 0.0349 | 0.4146 ± 0.0372 | 0.5495 ± 0.0474 | 20 |
| ③ FS | 1.2899 ± 0.0081 | 0.1484 ± 0.0216 | 0.2370 ± 0.0355 | 0.3021 ± 0.0276 | 20 |

**Conclusion**: compared with §5's random 63-pool protocol, R@ absolute values are markedly
higher under the closed-set protocol (R@1 rises from 0.153/0.056 to 0.250/0.148), but the ranking
of ① EC leading ③ FS is completely unchanged, and the margin is also basically preserved (R@1 gap
0.097→0.101, R@3 gap 0.194→0.247) — this experiment's ①③ ranking is insensitive to pool
composition, in contrast to EXP3 where the R@ ranking could be affected or even reversed by pool
composition, showing that EXP4's edit-consistency advantage is robust and does not depend on
retrieval-protocol details. GT itself (1.0444/0.354/0.552/0.677) matches MARDM §6.3's GT numbers
digit-for-digit — the same batch of GT motion, the same evaluator, the same 97→48+48 split logic,
shared by both models — a deterministic cross-validation.

## 6. MARDM model results (independent model migration, architecture completely different from ①③ rfmotion_seperate)

MARDM likewise runs the ①ec (short-boundary token clamp, MAR masked clamping) / ③fs (whole-window
clamp) comparison, full 97 pairs, 10 runs.

### 6.1 Judge+PM

| Model | A score | PM (n=43) | runs | status |
|---|---|---|---|---|
| GT B upper bound | 0.7979 | 0.8372 | — | — |
| ① Event Baseline (ec, short-boundary token clamp) | **0.6490** | **0.5465** | 10 | ✅ |
| ③ FullSeq (fs, whole-window clamp) | 0.3675 | 0.4209 | 10 | ✅ |

**GT cross-validation**: `ec_gt_mean=0.7979067582445046`, `pm_gt_rate=0.8372093023255814`, exactly
matching the rfmotion table above (§4) digit-for-digit — the two independent model evaluations
share the same batch of real GT motion + the same judge, a fully deterministic cross-validation,
not a coincidence.

**Conclusion**: ①ec broadly and substantially leads ③fs (A score ahead by nearly 28 percentage
points, PM ahead by about 13 percentage points), a gap far larger than the ①③ gaps seen in MARDM
EXP1/2/3, and also far larger than the ①③ gap in the same experiment on rfmotion (§4: 0.6911 vs.
0.4499). Two completely different architectures (rfmotion's genuine diffusion clamping + MARDM's
MAR masked clamping) fully agree in direction on "short-boundary token-clamp strategy >
whole-window clamp strategy," cross-model validation confirming this is not an anomaly specific
to MARDM.

### 6.2 R@/MMDist — per-sample retrieval (random 63-pool, backfilled 2026-07-28)

> Method same as §5: pool = 1 generated sample + 63 random GT (seed=42). The job's results were
> not checked promptly after an earlier submission; this audit found the job had completed and
> read the results.

| Model | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) |
|---|---|---|---|---|
| GT edit (upper bound) | 1.043 | 0.536 | 0.711 | 0.784 |
| ① ec | 1.241 | 0.073 | 0.180 | 0.287 |
| ③ fs | 1.348 | 0.022 | 0.059 | 0.100 |

### 6.3 R@/MMDist — closed-set split batches (new variant, 2026-07-28, the 97 pairs split by key into two 48-sample closed sets)

> Method: the 97 pairs are sorted lexicographically by key and split into two 48-sample batches
> (the 97th pair, `014610|0|walk|run`, is dropped), each closed set retrieving internally
> (pool = the candidate set itself); the table below is the mean of the two batches. Script:
> `event138_eval_pkg/scripts/eval_closedset_batch_retrieval.py --mode exp4_split48`.

| Model | MMDist (↓) | R@1 (↑) | R@2 (↑) | R@3 (↑) | runs |
|---|---|---|---|---|---|
| GT | 1.0444 | 0.3542 | 0.5521 | 0.6771 | — |
| ① ec | 1.2415 ± 0.0091 | 0.1760 ± 0.0391 | 0.2917 ± 0.0367 | 0.3958 ± 0.0268 | 10 |
| ③ fs | 1.3491 ± 0.0057 | 0.0760 ± 0.0181 | 0.1313 ± 0.0284 | 0.1958 ± 0.0259 | 10 |

**Conclusion**: all three protocols (6.1 judge, 6.2 random 63-pool, 6.3 split 2×48 closed sets)
consistently point to ①ec broadly leading ③fs, without exception. R@ absolute values under the
closed-set protocol are markedly higher than under the random 63-pool protocol (the same
pool-composition-sensitivity pattern observed in EXP3), but the ranking conclusion remains stable.

## 7. Where the edit pairs come from

`datasets/custom138/edit_pairs_v5.json` **ships with this repository** — the 97 pairs the table
in §4 is computed over. Nothing below needs to be run to reproduce EXP4; this section documents
how the file was assembled, and how to build a comparable set of your own.

### 7.1 The assembly chain

| Step | Entry point | Reads | Writes |
|---|---|---|---|
| 1 | `common/event_processing/trainfile/tools/build_semantic_motion_event_cache.py` | the raw30_v3 event cache + `traindis` dictionaries | `datasets/animation/newproj/motion_event_cache_semantic_v1/motion_event_cache_{train,val,test}.json` |
| 2 | `common/event_processing/trainfile/tools/build_edit_event_doc.py` | the semantic_v1 test cache + `HumanML3D/single_motion/` | `datasets/thesis/edit_workspace/edit_experiment_event_doc.json` — the multi-event test samples that supply the A slots |
| 3 | `motionlab/build_edit_pairs.py` | that document + the semantic_v1 cache directory | a pair set: A slot to replace, B event to replace it with, part-match eligibility |
| 4 | `motionlab/score_edit_pairs_b.py` | a pair set | per-pair judge action score and part-match diagnostics for the B events |

Every step takes its inputs and outputs as arguments, so none of them requires recreating the
authors' directory layout: step 1 has `--out_dir`, step 2 `--cache` / `--motion-dir` / `--out`,
step 3 `--doc` / `--cache-dir` / `--out`, step 4 `--pairs` / `--out`. The defaults reproduce the
authors' paths, several of which are symlinks a clone does not have.

### 7.2 What a rerun gives you, and what it does not

Step 3 with its defaults produces **120 pairs**; the published set is **97**. The 97 are a strict
subset of the 120 — every one of them appears there — and carry four extra fields
(`b_ec_score`, `b_pm_method`, `b_pm_pass`, `b_pm_target_key`) that step 4 computes. So the
published set was cut from the larger one by merging step 4's scores back in and filtering.

**That merge-and-filter step is not part of this release**, and its threshold cannot be inferred
from what is here: the lowest `b_ec_score` surviving in the published file is 0.503, which
matches neither `--judge-ec-threshold` (0.40) nor any other default. A rerun therefore gives a
comparable pair set built by the same rules, not this one. Use the shipped file for any number
meant to be compared against §4, §5 or §6.

### 7.3 Building your own pair set

```bash
# 2. build the A-slot document
python common/event_processing/trainfile/tools/build_edit_event_doc.py \
  --cache      datasets/animation/newproj/motion_event_cache_semantic_v1/motion_event_cache_test.json \
  --motion-dir datasets/HumanML3D/single_motion \
  --out        <WORK>/edit_experiment_event_doc.json

# 3. assemble pairs (seeded; the same arguments give the same set)
python motionlab/build_edit_pairs.py \
  --doc       <WORK>/edit_experiment_event_doc.json \
  --cache-dir datasets/animation/newproj/motion_event_cache_semantic_v1 \
  --out       <WORK>/edit_pairs.json \
  --n-target 120 --seed 42

# 4. score the B events of that set (needs the judge checkpoint)
python motionlab/score_edit_pairs_b.py \
  --pairs <WORK>/edit_pairs.json \
  --out   <WORK>/edit_pairs_b_scores.json
```

Both steps are deterministic under a fixed `--seed`. Every downstream entry point takes the pair
file as an argument (`--pairs-json`, `--pairs_json` or `--edit_json` depending on the script), so
a set of your own can be run end to end without touching the shipped one.
