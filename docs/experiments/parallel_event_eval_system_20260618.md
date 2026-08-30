# Parallel Event Pair Evaluation System Notes - 2026-06-18

*[中文版 / Chinese version: parallel_event_eval_system_20260618_zh.md](parallel_event_eval_system_20260618_zh.md)*

This document records the complete evaluation system for **Parallel Event Pairs**, including the
test standard, metric definitions, dataset construction, inference export, evaluation pipeline,
script interfaces, and current official results. If you need to reproduce or hook into this
metric system later, read this document first.

---

## 1. Background and objective

### 1.1 What is a parallel event pair

In HumanML3D data, some motions naturally contain "two verbs happening at the same time," e.g.:

- `walk + hold`: walking forward while holding something (lower-body walk + upper-body hold)
- `squat + lower`: squatting while lowering the hands (lower body + upper body in sync)
- `walk + clap`: clapping while walking (lower body + both hands in sync)

The characteristic of such motions is that the two verbs' actions **overlap heavily in time**
(a parallel relation), rather than being sequential events.

### 1.2 Evaluation objective

The core question parallel-event evaluation answers:
> **In the model's generated motion sequence, are the lower verb and the upper verb both
> simultaneously recognizable, and is their quality up to expectations?**

This differs from event-level eval (input is an already-segmented single event clip) and
long-text eval (evaluates a long sequence with multiple events) — it is a dedicated evaluation of
"two parallel actions within a single motion."

### 1.3 The trigger at generation time, the eval-set filtering, and post-generation detection are three different things

The parallel module involves three kinds of temporal/relational information, and the paper and
code documentation must strictly keep them separate:

| Stage | Input | Decision | Purpose | Information that must NOT be used |
|---|---|---|---|---|
| Long-text generation trigger | Input caption | The parser detects `while` / `simultaneously` between adjacent verbs, recorded as `relation_to_prev=parallel` | Decides whether to create a parallel pair | GT's motion time segments. |
| Routing check | The pair's `parts_hint` | One side is the lower/locomotion owner, the other is the upper-body owner | Decides whether to take the dual-branch generation path; conflicting pairs fall back to sequential chain | The post-generation judge result. |
| Stress-suite construction | The event cache's GT core segments | Lower/upper segments have substantial temporal overlap | Selects genuinely synchronous held-out benchmark pairs | The generation result. |
| Post-generation evaluation | The generated full motion | The judge relocates the two verb segments independently and computes their intersection | Evaluates whether synchronous events were actually generated | The cache's GT segment as the scoring window. |

Therefore, GT overlap is only used to construct and validate the benchmark; model inference
depends only on the text relation and body-part routing; the final score depends only on the
re-detection result on the generated motion.

---

## 2. Fixed resources

| Item | Path | Note |
|---|---|---|
| Working directory | `<repo_root>` | Commands below assume this as the default cwd |
| Python environment | see `motionlab/requirements.txt` | All scripts run under this environment |
| judge config | `datasets/configs/dis.yaml` | Fully consistent with event-level / long-text eval |
| judge checkpoint | `datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt` | Current official judge, unchanged |
| 18-pair sublibrary | `datasets/thesis/parallel_eval_sublibrary_raw30v3.json` | Current official test set (15 val + 3 test) |
| GT baseline | `datasets/thesis/parallel_gt_baseline_official.json` | Metrics for the GT motion of each pair |
| event cache (val) | `datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_val.json` | val event cache, used when inferring event chains |
| event cache (test) | `datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json` | test event cache |
| extraction defaults | `common/event_processing/data/traindis_utils.py::TRAINDIS5_EXTRACTION_DEFAULTS` | Default segment-extraction parameters, shared with long-text eval |

---

## 3. Test set: 18-pair parallel-event sublibrary

### 3.1 Source

Filter `motion_event_cache_raw30_v3` for event pairs with `relation_to_prev == "parallel"`, to
build the sublibrary:

```
datasets/thesis/parallel_eval_sublibrary_raw30v3.json
```

### 3.2 Composition

| split | count | Note |
|---|---|---|
| val | 15 | Not used in gradient updates, no leakage |
| test (source_line_idx==0) | 3 | txt_parallel=True, has a corresponding parallel text description |
| **Total** | **18** | **Current official evaluation set** |

> **Important**: the test split contains other parallel pairs too, but the current official 18
> pairs only takes the 3 with `source_line_idx==0` (i.e. samples with a complete parallel text
> description). This should not be arbitrarily expanded.

### 3.3 Field structure of each pair

```json
{
  "id":          "014059|1|walk+hold",
  "motion_id":   "014059",
  "split":       "val",
  "source_line_idx": 1,
  "lower": {
    "act":        "walk",
    "seg":        [1, 182],
    "local_text": "walk forward quickly",
    "cache_key":  "walk|014059|1|182"
  },
  "upper": {
    "act":        "hold",
    "seg":        [0, 192],
    "local_text": "hold something that they seem to",
    "cache_key":  "hold|014059|0|192"
  },
  "intersection": [1, 182],
  "intersection_len": 181,
  "overlap_ratio": 1.0,
  "parallel_caption": "a person's walking forward quickly while holding ..."
}
```

- `lower.act`: the lower-body-dominant verb (usually locomotion: walk/squat/sit/lean, etc.)
- `upper.act`: the upper-body-dominant verb (usually an arm action: hold/clap/use, etc.)
- `lower.cache_key` / `upper.cache_key`: the corresponding key in the event cache, from which
  `parts_hint` can be looked up

---

## 4. Metric definitions

### 4.1 Prerequisite: successful segment detection

For one generated full motion sequence (rotroot135 format), the judge segmenter must detect
motion segments for both the lower verb and the upper verb, and the two segments must have a
temporal intersection (intersection ≥ 2 frames), for this run to count as successful (`ok`).

```
segment detection success rate = n_ok_runs / total_runs
```

This is a prerequisite before evaluation, and also an important first-level metric reflecting
generation quality.

The complete post-generation evaluation pipeline is:

```text
generated full motion
  -> judge lower-verb segmenter -> S_lower = [s_l, e_l]
  -> judge upper-verb segmenter -> S_upper = [s_u, e_u]
  -> I = S_lower intersect S_upper
  -> segment success / overlap / A_lower, A_upper, A_parallel / P_upper
```

All segments are re-decoded from the current motion, and the core segment is then expanded per a
unified rule for context; the evaluation does not score the generated result using the GT event
window from database construction.

### 4.2 A_lower / A_upper

On the **temporal intersection** of the two detected segments, compute the judge action score for
the lower verb and the upper verb separately:

```
A_lower = JudgeTopK010Prob(intersection_clip, lower_verb)
A_upper = JudgeTopK010Prob(intersection_clip, upper_verb)
```

> **Why use the intersection instead of each verb's own segment?** What is being evaluated is
> "how clear each action is while both are happening at the same time," so using the
> intersecting clip is fairer; if each verb's own segment were used, upper's independent segment
> might include frames where lower has not started moving, introducing error.

### 4.3 A_parallel

The combined mean of the two motion quality scores:

```
A_parallel = 0.5 * (A_lower + A_upper)
```

### 4.4 overlap_ratio

```
overlap_ratio = intersection_len / min(lower_seg_len, upper_seg_len)
```

with the **shorter of the two segments** as the denominator. Closer to 1.0 means the two verbs'
motions are more aligned in time (better parallelism).

### 4.5 P_upper (optional, computed only when upper-eligible)

If the upper event's `local_text` yields a clear part target when parsed (e.g. "left hand" →
`lhand`), part-match is computed:

```
P_upper ∈ {0, 1}
  lhand/rhand   : argmax(part6_mean_prob) == target_key → 1
  both_hands    : min(p_lhand, p_rhand) >= 0.30 and > max(non_hand) → 1
```

Fully consistent with the part-match definition used in event-level eval and long-text eval (the
loose_mean rule).

**Upper-eligible filtering conditions**:
1. `_extended_target_from_local_text(upper.local_text)` can parse out a target
2. `_target_part_compatible_with_verb(upper_verb, target_key)` is compatible
3. `_passes_limb_verb_filter(row)` is not in the hand blacklist (lower/cross/balance/use/open/
   dance/climb)

### 4.6 Aggregation protocol

Over all N runs of a model:

```
A_lower / A_upper / A_parallel / overlap = mean over all ok_runs
P_upper = mean over ok_runs that are also eligible
```

Failed runs are not treated as missing-as-zero (unlike long-text). Reason: this evaluates
generation quality, not coverage — failed runs are already separately counted by the segment
detection success rate.

---

## 5. Inference side: generating the rotroot135 NPZ

### 5.1 NPZ format specification

All generation results are saved as `.npz` files, in the format:

```
key   : "{motion_id}::txt00"   (fixed suffix ::txt00)
value : float32 array (T, 135)
  0:132   = rot6d (22 joints × 6)
  132:135 = root_pos (XYZ displacement relative to the first frame)
```

Each inference run produces one NPZ file; multiple runs (multiple seeds) produce multiple NPZ
files: `run00, run01, ..., run19`.

### 5.2 Frame count used for evaluation

Uniformly uses the GT frame count corresponding to the fullseq model (not exceeding
MAX_MOTION_LENGTH=196). This guarantees the two model types are directly comparable.

Getting the reference frame count:
```python
d = np.load("val_parallel_epoch=844_rootv3_run00.npz")
length = d[f"{motion_id}::txt00"].shape[0]
```

### 5.3 Fullseq model inference

Model: `rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu`, checkpoint `epoch=844`

```bash
# on a GPU dev node (srun --overlap or direct interactive)
cd <repo_root>/motionlab

# val set (15 pairs)
python export_parallel_val_npz.py \
  --config configs/config_rfmotion_custom138_text_fullseq_randsample_2gpu.yaml
# Output: fullseq/val_parallel_epoch=844_rootv3_run{00..19}.npz

# test set (uses the existing test NPZ, generated earlier by export_custom138_testset_eval_npz.py)
# Output: fullseq/test_epoch=844_rootv3_run{00..19}.npz
```

Key design points:
- **`EVAL.SPLIT=test` bug**: this experiment's config maps `val_dataset` to the test split too.
  One must directly use `Custom138TextDataset(split="val")`, bypassing the datamodule, instead of
  `datamodule.val_dataset`.
- `FULL_TEXT_RANDOM_SAMPLE=True`: each run randomly selects a different text description for each
  motion, stacked with a different diffusion seed, producing 20 effectively different generations.
- Seed range: seed=200..219 (does not overlap with the test set's 42+n range).

```python
# export_parallel_val_npz.py key excerpt
val_dataset = Custom138TextDataset(
    cfg=cfg, dataset_name="custom138",
    split_file="",  # ignored by the constructor
    split="val",    # directly specify the val split
)
target_indices = [i for i, item in enumerate(val_dataset.items)
                  if item.get("name", "") in val_ids]
filtered_dataset = Subset(val_dataset, target_indices)
```

### 5.4 Event Chain model inference

Model: `rfmotion_seperate/custom138_text_baseline_2gpu`, checkpoint `epoch=194`

```bash
cd <repo_root>/motionlab
python export_parallel_eventchain_npz.py \
  --config configs/config_rfmotion_custom138_text_baseline_2gpu.yaml
# Output: custom138_text_baseline_2gpu/fullseq/event_parallel_epoch=194_rootv3_run{00..19}.npz
```

Generation strategy (parallel chunk blending, corresponding to the parallel-event handling in
freetext_chain):

```
For each (lower_event, upper_event) pair:
  1. Independently generate the lower event (pure text-to-motion, using lower.local_text)
  2. Independently generate the upper event (pure text-to-motion, using upper.local_text)
  3. body-part blending:
       - the lower event owns the 'lower' part → supplies lower body + root + spine
       - the upper event owns 'lhand'/'rhand' → overwrites the corresponding upper-limb channels
  4. Apply root predictor v3 to the blended features
  5. Output rotroot135
```

The blending rule depends on `parts_hint` in the event cache:

| Example lower verb | parts_hint | Channels supplied |
|---|---|---|
| walk, step | ['lower'] | lower body + root |
| squat, lean, sit | ['spine', 'lower'] | lower + spine + root |
| move (whole body) | ['lhand', 'rhand', 'lower'] | lower + arms + root |

The upper verb usually has `parts_hint=['lhand', 'rhand']`, overwriting the upper-limb channels.

---

## 6. Evaluation pipeline (end-to-end)

### 6.1 Overall flow

```
Model inference (export NPZ)
    ↓
eval_parallel_18pairs.py  ←  sublib + GT json + judge
    ↓
1. Load the judge (once)
2. For each model × 18 pairs × N runs:
   a. Load the NPZ, get (T,135) rotroot135
   b. Convert to (T,22,12) Motion12
   c. judge segmenter detects the lower_verb segment
   d. judge segmenter detects the upper_verb segment
   e. Compute the intersection [inter_s, inter_e]
   f. Compute A_lower, A_upper on the intersection
   g. (If eligible) compute P_upper
3. Aggregate: per-run → per-pair mean → aggregate
    ↓
Output JSON + print comparison table
```

### 6.2 Unified evaluation script

```bash
cd <repo_root>

python common/event_processing/trainfile/tools/eval_parallel_18pairs.py \
  --models \
    "EventChain:custom138_text_baseline_2gpu/fullseq:event_parallel_epoch=194_rootv3_run*.npz" \
    "Fullseq:debug--custom138_text_fullseq_randsample_2gpu/fullseq:val_parallel_epoch=844_rootv3_run*.npz:test_epoch=844_rootv3_run*.npz" \
  --motionlab-root motionlab/experiments/rfmotion_seperate \
  --out datasets/thesis/parallel_eval_latest.json \
  --device cpu
```

`--models` argument format:

| Format | When to use | Example |
|---|---|---|
| `label:subdir:glob` | val/test share the same batch of NPZ (e.g. event chain) | `"EC:baseline/fullseq:event_parallel_*_run*.npz"` |
| `label:subdir:val_glob:test_glob` | val/test NPZ are separate (e.g. fullseq) | `"FS:fullseq_exp/fullseq:val_parallel_*:test_epoch_*"` |

`subdir` is relative to `--motionlab-root`.

### 6.3 Calling the core functions directly (Python API)

```python
from datasets.newproj.trainfile.tools.eval_parallel_core import (
    ModelSpec,
    load_judge, load_official_18pairs, load_gt_map,
    score_model_on_pairs, aggregate_results,
    rotroot135_to_motion12,
)
import torch, os

os.chdir("<repo_root>/datasets")

# 1. Load resources
judge  = load_judge(device=torch.device("cpu"))
all_18 = load_official_18pairs()
gt_map = load_gt_map()

# 2. Define the model spec
spec = ModelSpec(
    label="MyModel",
    npz_dir=Path("motionlab/experiments/rfmotion_seperate/my_exp/outputs"),
    npz_glob="parallel_run*.npz",    # unified layout
)

# 3. Evaluate
results = score_model_on_pairs(judge, all_18, spec, device=torch.device("cpu"))
agg     = aggregate_results(results)
print(agg)
# {'A_lower': 0.xxxx, 'A_upper': 0.xxxx, 'seg_success_rate': 0.xx, ...}
```

---

## 7. Core module interface

### 7.1 Files

| File | Role |
|---|---|
| `eval_parallel_core.py` | Shared core function library (no `__main__`) |
| `eval_parallel_18pairs.py` | Unified main script (multi-model comparison) |
| `export_parallel_val_npz.py` | fullseq model val-set inference export |
| `export_parallel_eventchain_npz.py` | event chain model 18-pair inference export |

All files are located at:
- Evaluation scripts: `common/event_processing/trainfile/tools/`
- Inference scripts: `motionlab/` (run from inside that directory)

### 7.2 `eval_parallel_core.py` function table

| Function/Class | Signature | Note |
|---|---|---|
| `rotroot135_to_motion12` | `(arr: np.ndarray) → np.ndarray` | (T,135) → (T,22,12), used for judge evaluation |
| `segment_decode_kwargs` | `() → dict` | Reads segment-extraction parameters from TRAINDIS5_EXTRACTION_DEFAULTS |
| `find_first_segment` | `(judge, motion12, verb) → [s,e] or None` | Detects the first segment for a verb in the full motion (including the 20-frame context_frames expansion) |
| `compute_P_upper` | `(p6_mean, target_key) → int{0,1}` | Computes the part-match score for the upper event |
| `eval_pair_on_generated` | `(judge, pair, motion12, device) → dict` | Full-metric evaluation for one generation |
| `score_model_on_pairs` | `(judge, pairs, model_spec, device) → list` | Runs all N pairs for all NPZs of one model |
| `aggregate_results` | `(results: list) → dict` | Aggregate statistics (A/P/overlap/success rate, etc.) |
| `load_judge` | `(cfg, ckpt, device) → judge` | Judge loading entry point |
| `load_official_18pairs` | `(sublib_path) → list` | Loads the current official 18 pairs |
| `load_gt_map` | `(gt_json_path) → dict` | Loads the GT baseline, returns motion_id → record |
| `ModelSpec` | `class` | Describes where a model's NPZ files come from (see 7.3) |

### 7.3 The `ModelSpec` class

```python
class ModelSpec:
    label:          str      # model label (for printing)
    npz_dir:        Path     # directory containing the NPZ files
    npz_glob:       str      # unified layout: val/test share this glob
    val_npz_glob:   str      # separate layout: glob used for val pairs
    test_npz_glob:  str      # separate layout: glob used for test pairs

    def get_npz_files(split: str) -> list[Path]
    # split: "val" | "test"
    # returns a sorted list of Path
```

### 7.4 `eval_pair_on_generated` return fields

On success:

| Field | Type | Note |
|---|---|---|
| `lower_seg` | `[int, int]` | The lower verb's segment in the full motion (including context expansion) |
| `upper_seg` | `[int, int]` | The upper verb's segment |
| `intersection` | `[int, int]` | The temporal intersection of the two segments |
| `intersection_len` | `int` | Number of frames in the intersection |
| `overlap_ratio` | `float` | intersection / min(lower length, upper length) |
| `A_lower` | `float` | topk_010_prob on the intersection clip |
| `A_upper` | `float` | topk_010_prob on the intersection clip |
| `upper_eligible` | `bool` | Whether the upper event has a part target |
| `upper_target_key` | `str\|None` | The target part key (lhand/rhand/both_hands) |
| `P_upper` | `int{0,1}\|None` | part-match (only when eligible) |
| `pred_upper` | `str\|None` | argmax part (only when eligible) |

On failure:
```json
{"error": "no segment: lower=walk", "lower_seg": null, "upper_seg": null}
```

### 7.5 `aggregate_results` return fields

| Field | Note |
|---|---|
| `total_runs` | Total number of runs (including failures) |
| `n_ok_runs` | Number of successful runs |
| `seg_success_rate` | n_ok_runs / total_runs |
| `n_ok_pairs` | Number of pairs with at least 1 successful run |
| `A_lower` | Mean A_lower over ok runs |
| `A_upper` | Mean A_upper over ok runs |
| `A_parallel` | 0.5 * (A_lower + A_upper) |
| `overlap` | Mean overlap_ratio over ok runs |
| `n_eligible` | Number of ok runs with a P_upper |
| `P_upper_pct` | P_upper percentage over eligible runs (0-100) |

---

## 8. Configuration details

### 8.1 Loading the judge requires `os.chdir("datasets/")`

The judge's relative-path resolution depends on the current working directory being `datasets/`.
Both `eval_parallel_core.py::load_judge()` and the main script perform this automatically, but if
called directly from a notebook or another script, ensure this manually:

```python
import os
os.chdir("<repo_root>/datasets")
judge = load_judge(...)
```

### 8.2 Segment-detection parameters

All segment detection uses `TRAINDIS5_EXTRACTION_DEFAULTS` (same as long-text eval), key
parameters:

```
thr_part   = 0.4     # part activation threshold
gap_merge  = 10      # maximum gap (frames) for merging adjacent segments
min_len    = 10      # minimum valid segment length
macro_merge = True   # macro merge (prevents excessive fragmentation)
```

Do not modify these parameters arbitrarily, or results become incomparable with other
evaluations.

### 8.3 context_frames = 20

After a core segment is detected, 20 frames are expanded on each side to form the evaluation
clip. Consistent with long-text eval, implemented by `seg_to_crop_bounds(..., context_frames=20)`.

### 8.4 GPU vs. CPU

- **Inference** (export NPZ): must run on a GPU node (A100 ~11s/run for 15 samples, CPU ~16min/run)
- **Evaluation** (eval NPZ): CPU is sufficient, but running the judge over 18 pairs × 20 runs × 2
  models (EC+FS) takes ~524s

GPU node request:
```bash
# request an interactive GPU node using your cluster's own command, e.g.
salloc --gres=gpu:1 --time=02:00:00
# or reuse an existing job:
srun --overlap --jobid=<jobid> bash -c "..."
```

### 8.5 NPZ seed convention

| Model | Seed range | Note |
|---|---|---|
| fullseq val | seed 200..219 | Does not overlap with fullseq test's (42+n) range |
| fullseq test | seed 42..61 | Original test-set inference seeds |
| event chain | seed 200..219 | Aligned with fullseq val, for easy comparison |

### 8.6 UNIT_LEN alignment

The model config has `UNIT_LEN=4`, and the generated frame count must be a multiple of 4. In
practice, the frame count is read directly from the fullseq NPZ run00, which already satisfies
this constraint automatically.

---

## 9. Legacy metric (R@/MMDist) per-sample retrieval results (2026-07-01)

### 9.1 Evaluation flow

EXP3's sample size is small (18 pairs / 15 pairs), which does not satisfy the "large batch of GT
keys covered within the same batch" requirement of batch R@k (`eval_runs.py` requires the NPZ to
contain all 4461 test-set keys), so a **per-sample constructed pool** approach is used to evaluate
MMDist and R@k separately:

```
For each generated sample i (18 or 15 total):
  1. Use the event138_singleevent eval model (eventpair_eval.ckpt)
     to extract motion_embedding_i from generated motion_i
  2. Extract text_embedding_i from the corresponding local_text (the parallel event combination text)
  3. Build the retrieval pool:
       pool = [motion_embedding_i]  ← the generated sample at index 0
            + random_sample(gt_motion_embeddings, 63)  ← randomly sample 63 from the 4461 test GT
       (64 total)
  4. Compute the L2 distance from all 64 embeddings in the pool to text_embedding_i
  5. rank_i = number of samples with a smaller distance than dist(motion_i, text_i)
       R@1 hit ← rank_i == 0 (the generated sample ranks first)
       R@2 hit ← rank_i <= 1
       R@3 hit ← rank_i <= 2
  6. MM_i = L2(motion_embedding_i, text_embedding_i)
```

Aggregation: average across all samples in one NPZ to get that run's metrics; take mean ± std
across 20 runs.

Key design points:
- **The eval model uses event138_singleevent** (trained on single event clips + event-level
  text), consistent with EXP3's event-level generation semantics; longpair138_norm is not used
  (that model's training distribution is whole sequences)
- **The GT pool uses a fixed seed=42**, so the 63 GT samples drawn are identical across runs and
  samples, keeping runs comparable
- **A limitation of the per-sample pool approach**: EXP3's key is `{motion_id}::txt00`, whose
  corresponding text is a compound parallel text ("a person walks forward while clapping"), while
  the GT pool consists entirely of single-event clips ("a person walks forward"). A single-event
  GT corresponds to only half the semantics of the compound text, and may sometimes be beaten by
  a higher retrieval similarity during retrieval, pulling R@1 down; R@3 is more lenient and more
  representative

```bash
# Run command (verified on dev node 4239211)
ROOT=<repo_root>
PY=python
GT_NPZ=${ROOT}/datasets/checkpoints/newproj/analysis/event138_cache/motion_event_cache_raw30_v3_test/gt_test_embed.npz

# EC (event chain ep=194, 18 pairs)
${PY} datasets/event138_eval_pkg/scripts/eval_per_sample_retrieval.py \
  --mode exp3_parallel \
  --npz_files motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/fullseq/event_parallel_epoch=194_rootv3_run*.npz \
  --meta_json datasets/thesis/parallel_eval_sublibrary_raw30v3.json \
  --gt_embed_npz ${GT_NPZ} \
  --out_json datasets/thesis/exp_retrieval_results/exp3_ec_retrieval.json

# FS (fullseq ep=844, 15 pairs, val split)
${PY} datasets/event138_eval_pkg/scripts/eval_per_sample_retrieval.py \
  --mode exp3_parallel \
  --npz_files motionlab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/fullseq/val_parallel_epoch=844_rootv3_run*.npz \
  --meta_json datasets/thesis/parallel_eval_sublibrary_raw30v3.json \
  --gt_embed_npz ${GT_NPZ} \
  --out_json datasets/thesis/exp_retrieval_results/exp3_fs_retrieval.json
```

With `--mode exp3_parallel`, the script reads the `{motion_id}::txt00 → parallel_caption` mapping
from `parallel_eval_sublibrary_raw30v3.json` as the text-side input.

### 9.2 Legacy metric results (2026-07-01, 20 runs)

| Metric | GT upper bound (val15) | EC ep=194 (18 pairs) | FS ep=844 (15 pairs) |
|---|---:|---:|---:|
| MMDist ↓ | **1.1252** | **1.2236 ± 0.0136** | 1.2427 ± 0.0263 |
| R@1 ↑ | **0.4667** | 0.1111 ± 0.0583 | **0.1867 ± 0.0884** |
| R@2 ↑ | **0.6000** | 0.3083 ± 0.0814 | **0.3200 ± 0.0748** |
| R@3 ↑ | **0.6667** | **0.4056 ± 0.0611** | 0.3467 ± 0.0748 |

Result files:
- EC: `datasets/thesis/exp_retrieval_results/exp3_ec_retrieval.json`
- FS: `datasets/thesis/exp_retrieval_results/exp3_fs_retrieval.json`

### 9.3 Interpreting the legacy metric results

- **MMDist**: EC (1.224) < FS (1.243) — EC's generated parallel motion is, overall, closer to the
  compound text in the event semantic space
- **R@1 EC is actually lower than FS**: EC's 18 pairs include 3 test-split samples (FS uses only
  the 15 val samples), and test samples are overall slightly harder; the more fundamental reason
  is the inherent bias of the per-sample scheme — a parallel text is, to the single-event eval
  model, "a superposition of two event descriptions," and randomly drawing 63 from the 4461
  single-event GT has a fair chance of drawing a GT that only matches "half" of the compound text
  (e.g. an event with only "walk"), whose embedding distance may in fact be smaller, bumping the
  generated sample out of first place
- **R@3 EC > FS (0.406 vs. 0.347)**: once the R@3 threshold is more lenient, EC's body-part
  blending generation-quality advantage shows through — it only needs to rank in the top 3, not
  be surpassed by more than 3 single-event GTs simultaneously
- **Variance**: both EC(n=18) and FS(n=15) have small sample sizes, only a dozen or so samples
  per run, so high variance is expected and should be interpreted alongside the judge metric
  (A_parallel)

---

### 9.4 Custom demo20 stitched GT (2026-07-04)

demo20 (20 custom parallel texts, more explicit and typical motions than val15) has no naturally
co-occurring real parallel segments in the dataset, so GT is constructed via **retrieval and
stitching**: retrieving eligible upper-/lower-body parts from real events across the full library
and stitching them body-part-wise into a parallel motion.

**Construction pipeline (judge/PM-certified retrieval-and-stitch)**:
1. Preprocessing: parse the body parts for all 80,000 events across the full library, adding a
   `semantic_part` field (augmented cache `*_sempart.json`)
2. Pairing: filter the candidate pool by (verb + part); **upper anchors the target length →
   lower matches within ±10 frames**; when multiple pairs qualify, rank by the sum of A-scores and
   take the best → 20/20 paired successfully, average length difference 5 frames
3. Stitching: real event → custom138 feat138 → truncated to min → root predictor v3 →
   `_blend_parallel_features` (lower supplies lower body + root, upper supplies the lhand/rhand
   channels) → rotroot135
4. both_hands is an independent category; the two texts that parse to None (swing/clap) are
   treated as both_hands
5. Scripts: `build_demo20_gt_stage{1,2,3}_*.py`

**GT evaluation results across both pipelines**:

| Pipeline | Metric | demo20 stitched GT |
|---|---|---|
| judge+PM | detection + intersection | 20/20 |
| judge+PM | mean A_parallel | **0.938** (0.86-0.995) |
| judge+PM | P_upper | 18/20 |
| R@/MMDist | MMDist | 1.2668 |
| R@/MMDist | R@1 / R@2 / R@3 | 0.20 / 0.40 / 0.45 |

**Key discrepancy analysis**: the stitched GT behaves inconsistently across the two pipelines —
- **High in judge space** (A_parallel 0.938, significantly higher than EC 0.666 / FS 0.611): the
  stitched parts are themselves real motions that score highly under judge in the dataset, so the
  "does each part look right" score is naturally high — a valid upper bound
- **Mid-range in R@ space** (R@1=0.20, lower than val15's true GT 0.4667): event138 retrieval
  looks at "how well the whole motion semantically matches the parallel text," and a
  stitched-together whole is less natural than a genuinely co-occurring real parallel motion
- The discrepancy reflects the nature of the stitched GT: **the parts are real (judge approves),
  but the overall parallel naturalness is not as good as a naturally-occurring real GT (retrieval
  is more discriminating)**. So demo20 GT should serve as an upper-bound reference in the judge
  pipeline; the R@ upper bound should still default to val15's true GT.

Artifacts: `experiments/demo20_gt_stage2_pairs.json`, `demo20_gt_blended_rotroot135.npz`,
`demo20_gt_stage3_verify.json`, `demo20_gt_retrieval.json`.

## 10. Current official judge metric results (2026-06-18)

### 9.1 Three-way comparison summary

Test set: 18 pairs (val 15 + test_parallel 3), 20 runs per model, 360 generations total.

| Metric | GT same 18 pairs | EventChain (epoch=194) | Fullseq (epoch=844) |
|---|---:|---:|---:|
| A_lower | 0.6135 | **0.7005** | 0.6658 |
| A_upper | 0.5685 | **0.6313** | 0.5560 |
| A_parallel | 0.5910 | **0.6659** | 0.6109 |
| P_upper | 75.0% (n=4) | **85.3% (n=34)** | 50.0% (n=14) |
| segment detection success rate | — | **65.8%** | 35.0% |
| overlap | — | **0.9523** | 0.8687 |

### 9.2 Per-pair results (GT vs. EventChain vs. Fullseq, A_lower)

```
  motion   pair                    sp   GT A_l  EC A_l  FS A_l
  ---------------------------------------------------------------
  014059   walk+hold               val   0.999   0.911   0.737
  000786   cross+punch             val   0.171   0.490   0.325
  008456   crouch+raise            val   0.929   0.595    FAIL
  013855   move+extend             val   0.604   0.547   0.574
  009745   walk+flap               val   0.038   0.815   0.252
  000337   walk+hold               val   0.995   0.739   0.913
  001998   squat+lower             val   0.764   0.772   0.891
  008795   step+hold               val   0.504   0.468   0.523
  011029   move+hold               val   0.643   0.581   0.570
  011614   look+hold               val   0.456   0.493   0.531
  003388   lean+touch              val   0.527   0.526   0.709
  000926   move+lift               val   0.561   0.555   0.565
  003234   move+lift               val   0.785   0.558   0.563
  009698   sit+spread              val   0.498   0.756   0.580
  000242   walk+use                val   0.975   0.946   0.730
  006476   stand+bring             tes   0.223   0.639   0.560
  007433   walk+clap               tes   0.785   0.960   0.961
  006666   move+raise              tes   0.586   0.611   0.603
```

### 9.3 Per-pair segment detection success rate

```
  014059 walk+hold  : EC 14/20  FS 11/20
  000786 cross+punch: EC  1/20  FS  1/20  ← hard for both
  008456 crouch+raise: EC 4/20  FS  0/20  ← FS fails entirely, EC fixes it
  009745 walk+flap  : EC 17/20  FS  1/20  ← EC far ahead
  000337 walk+hold  : EC 18/20  FS  6/20
  001998 squat+lower: EC 20/20  FS  5/20
  000242 walk+use   : EC 20/20  FS 19/20  ← most stable for both
  007433 walk+clap  : EC 20/20  FS  8/20
```

### 9.4 Result files

| File | Content |
|---|---|
| `datasets/thesis/parallel_eval_sublibrary_raw30v3.json` | 18-pair sublibrary (including metadata) |
| `datasets/thesis/parallel_gt_baseline_official.json` | GT metrics for each pair |
| `datasets/thesis/parallel_eval_summary_20260618.json` | Full summary (GT full library 243 pairs + fullseq 18 pairs + three-way comparison) |
| `datasets/thesis/parallel_fullseq_combined_18pairs.json` | fullseq model 18-pair evaluation details |
| `datasets/thesis/parallel_three_way_comparison.json` | EventChain vs. Fullseq three-way comparison details |

---

## 11. Common misuses and things to watch out for

### 10.1 Segment detection success rate ≠ model generation coverage

A segment detection failure (0/20) does not mean the model failed to generate the corresponding
motion. Possible reasons:
- the verb itself is inherently hard for the judge to detect (e.g. `crouch` is 0/20 in fullseq
  generation)
- the duration or shape of the generated motion does not match the judge's segment parameters

`008456 crouch+raise`'s complete FS failure is a typical example — GT A_lower=0.929 (the GT
motion has a clear crouch), but the judge cannot find a crouch segment in fullseq's generated
motion.

### 10.2 P_upper sample sizes vary a lot

Different models' number of P_upper-eligible runs can differ by several times (EC n=34 vs. FS
n=14). This is because:
- the eligibility filter itself depends on parsing the part target from upper_text
- the two model types use different text per run (fullseq randomly selects full text, EC uses
  local_text)
- the difference in P_upper's n reflects the difference in available samples with an explicit
  hand target across models

**Do not compare P_upper directly without stating the sample size.**

### 10.3 val / test NPZ sources differ and must be managed separately

The fullseq model has two sets of NPZ:
- val: `val_parallel_epoch=844_rootv3_run*.npz` (generated by export_parallel_val_npz.py)
- test: `test_epoch=844_rootv3_run*.npz` (generated by export_custom138_testset_eval_npz.py)

`val_npz_glob` and `test_npz_glob` must be set separately in `ModelSpec`, and must not be mixed.

### 10.4 Using only 3 test pairs is not enough

An earlier evaluation using only 3 test pairs was not representative (too small a sample,
excessive random noise). The current official evaluation must use 18 pairs (val 15 + test 3).

### 10.5 A low GT A_lower does not mean FS/EC's results are bad

For example `009745 walk+flap`: GT A_lower=0.038 (flap has an extremely low judge recognition
rate on real motion), while EC's generated A_lower=0.815 (the judge can recognize flap in the
generated motion) — this shows EC's generation quality surpasses GT's own recognizability.

Interpretation should focus on **cross-model comparison**, not treat "GT as an absolute ceiling"
to constrain understanding.

---

## 12. Extension: adding a new model

If a new model needs to be hooked into this evaluation:

### Step 1: Export NPZ

Following `export_parallel_val_npz.py` or `export_parallel_eventchain_npz.py`, generate:
- Format: `{motion_id}::txt00 → (T, 135) float32`
- Count: 20 runs recommended (seeds 300+)
- Location: `<experiment_dir>/fullseq/new_model_run*.npz`

### Step 2: Add a ModelSpec and run

```bash
python common/event_processing/trainfile/tools/eval_parallel_18pairs.py \
  --models \
    "NewModel:<experiment_dir>/fullseq:new_model_run*.npz" \
    "EventChain:custom138_text_baseline_2gpu/fullseq:event_parallel_epoch=194_rootv3_run*.npz" \
    "Fullseq:debug--custom138_text_fullseq_randsample_2gpu/fullseq:val_parallel_epoch=844_rootv3_run*.npz:test_epoch=844_rootv3_run*.npz" \
  --motionlab-root motionlab/experiments/rfmotion_seperate \
  --out datasets/thesis/parallel_eval_new_model.json \
  --device cpu
```

### Step 3: Interpreting the results

Focus on:
1. **Segment detection success rate** (n_ok_runs / 360): reflects whether the model's generated
   motion has a clear segment structure
2. **A_lower and A_upper**: reflect the motion quality of each verb separately
3. **Per-pair comparison**: find especially good/bad pairs and analyze why

---

## 13. Related documentation index

| Document | Purpose |
|---|---|
| `datasets/thesis/judge_event_longtext_eval_system_final_20260618.md` | Full description of event-level eval + long-text eval (parallel eval shares the same judge) |
| `datasets/thesis/parallel_eval_summary_20260618.json` | Full numeric summary of parallel evaluation (GT full library + 18-pair fullseq + three-way comparison) |
| `datasets/thesis/parallel_three_way_comparison.json` | Raw per-run data for the three-way comparison |

---

## 14. Conclusion summary

1. Current official test set: **18 parallel-event pairs** (val 15 + test_parallel 3), 20 runs per
   model, 360 evaluations total.
2. Evaluation requires **detecting segments for both the lower and upper verbs, with a temporal
   intersection**, computing A_lower / A_upper on the intersecting clip; `P_upper` is computed
   only when upper has an explicit part target.
3. Segment detection success rate is a first-level metric: EventChain **65.8%** vs. Fullseq
   **35.0%** — EC's body-part blending makes each verb's own motion signal clearer.
4. A_upper: EC **0.631** >> FS **0.556** (separate generation + blend makes the upper-limb motion
   more distinct); A_lower: EC **0.700** > FS **0.666**.
5. The EventChain model overall outperforms the Fullseq model, with a clear advantage on the
   parallel-event evaluation dimension.
6. Core script interface: `eval_parallel_core.py` (shared functions) + `eval_parallel_18pairs.py`
   (main script).
