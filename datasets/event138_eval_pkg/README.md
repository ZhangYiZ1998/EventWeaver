# event138_eval_pkg — Event-Level Motion Evaluation Package

*[中文版 / Chinese version: README_zh.md](README_zh.md)*

This evaluation package is for assessing human motion generation quality at the **event level**.
Feature space: **138D** (22-joint rot6d + root_pos + root_vel, normalized, ALIGN_START).

---

## Directory structure

```
event138_eval_pkg/
├── checkpoints/
│   ├── event138_singleevent/       ← preferred eval model (trained on single event segments + event text)
│   │   └── eventpair_eval.ckpt
│   └── longpair138_norm/           ← backup eval model (trained on full motion pairs + full captions)
│       └── longpair_eval.ckpt
├── configs/
│   ├── flexible_eval_singleevent138_norm_flat_textdedup.yaml  ← event138_singleevent config
│   └── flexible_eval_longpair138_norm.yaml                    ← longpair config
├── lib/                            ← pure-Python utility library (self-contained)
│   ├── event_data_utils.py         ← data loading + feature conversion interface
│   ├── eval_event_metrics.py       ← R@k / mm_dist / FID computation
│   ├── extract_chain_embeddings.py ← eval model loading (build_model)
│   ├── flexible_clip_evaluator.py  ← CLIP-based eval model architecture
│   └── metrics.py                  ← low-level retrieval/FID metric implementation
└── scripts/
    ├── build_gt_cache.py           ← Step 1: build the GT embedding cache (one-time)
    └── eval_runs.py                ← Step 2: batch-evaluate generation results
```

---

## Quick start

**Prerequisite:** run from inside the `datasets/` root directory (containing `HumanML3D/`,
`animation/`, `models/`).
**Environment:** `pip install -r requirements.txt` (in this directory) is enough; this package
needs only clip, numpy, scipy, torch and transformers. An environment satisfying
`motionlab/requirements.txt` also works, since that file is a superset.

```bash
conda activate <your-env-name>
cd /path/to/datasets
```

### Step 1 — Build the GT embedding cache (only needs to be run once per split)

```bash
CUDA_VISIBLE_DEVICES=0 python event138_eval_pkg/scripts/build_gt_cache.py \
    --out_embed_npz checkpoints/newproj/analysis/event138_cache/gt_test_embed.npz
```

If the data is not under `datasets/`, specify `--datasets_root`:

```bash
python event138_eval_pkg/scripts/build_gt_cache.py \
    --datasets_root /abs/path/to/datasets \
    --out_embed_npz /abs/path/to/datasets/checkpoints/newproj/analysis/event138_cache/gt_test_embed.npz
```

Output: an NPZ of about 45 MB, containing text/motion embeddings for 4461 test events.
**The GT cache must be rebuilt after switching checkpoints.**

### Step 2 — Evaluate generation results

```bash
CUDA_VISIBLE_DEVICES=0 python event138_eval_pkg/scripts/eval_runs.py \
    animation/model_A animation/model_B \
    --npz_name results_rotroot135.npz \
    --skip_existing
```

Output (under each `run_root/event138_eval/`):
- `run_01/event_eval_event138_norm.json` — full metrics + per-verb breakdown
- `run_01/event_eval_event138_norm.csv`  — per-event details
- `run_metrics_20runs.csv`              — a summary row per run
- `per_verb_summary_20runs.csv`         — per-verb statistics across runs
- `run_metric_stats_20runs.json`        — full mean/std/min/max statistics

---

## External dependencies (brought into sys.path at runtime)

Before running, ensure the following code libraries are reachable on `sys.path` (the scripts
automatically add `datasets_root` and `datasets_root/evalutil`):

| Module | Source | Purpose |
|------|------|------|
| `common.datautil` | main codebase | `align_start`, `split_motion` |
| `common.rotation_conversions` | main codebase | `rotation_6d_to_matrix` |
| `data.datasetutil` | main codebase | `MotionNormalizer` |
| `models.smpl_joint` | main codebase | `SMPLJoint` (SMPL FK) |
| `newproj.data.motion_event_cache` | main codebase | `load_motion_event_cache` (used only by build_gt_cache) |

External data files (relative to `datasets_root`):

| File | Purpose |
|------|------|
| `HumanML3D/single_motion/<name>.npy` | GT motion16 files |
| `HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_mean.npy` | normalization mean |
| `HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_std.npy` | normalization std |
| `animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json` | event cache (default) |
| `models/SMPLX_NEUTRAL.npz` | SMPL model parameters (used when input is motion135) |

---

## Evaluation protocol

### Feature space (138D)

```
138D = cat([
    rot6d_normalized    : (T, 22, 6)  reshape→ (T, 132)   # 22-joint rot6d, normalized
    root_pos_normalized : (T, 3)                           # root joint XYZ position
    root_vel_normalized : (T, 3)                           # root joint XYZ velocity
])
```

Conversion pipeline (when the generation result is in rotroot135 format):

```
(T, 135) rotroot135
    → motion135_to_motion16()    # SMPL FK: (T, 22, 16)
    → apply_align_start()        # align the root joint of the first frame to the origin
    → motion16_to_feat138()      # normalize + concatenate → (T, 138)
```

Where the `motion16` layout is (16D per joint):
`[3 pos | 3 vel | 6 rot6d | 2 aligned_rel_xz | 2 aligned_rel_xz_vel]`

### In-batch deduplication constraints (important)

To ensure the fairness of retrieval evaluation, two deduplication rules are enforced within each
batch:
1. **verb+name uniqueness**: two events with the same verb + same motion name cannot appear
   within the same batch
2. **local_text uniqueness**: the same event text description cannot appear within the same batch

Deduplication is implemented via
`build_randomized_identity_batches(rows, batch_size=60, seed=3407)`, which shuffles randomly but
with a fixed seed, guaranteeing reproducibility.

### Metrics

| Metric | Description |
|------|------|
| `gen_weighted_mm_dist` | Average distance from the generated motion embedding to the nearest GT text embedding |
| `gen_weighted_R1/R2/R3` | Retrieval: fraction of correct motions ranked in top-1/2/3 |
| `gen_weighted_fid` | FID: generated distribution vs. GT distribution (over the full set of 4461 events) |
| `gt_weighted_*` | The reference value for GT motion under the same metrics |

**batch_size=60, retrieval_scope=batch (default).**

---

## Model notes

### event138_singleevent (preferred)

- Config: `flexible_eval_singleevent138_norm_flat_textdedup.yaml`
- Training data: single event clips + event-level text (`local_text`)
- Characteristics: optimized specifically for event-level retrieval, the text encoder is more
  sensitive to event text
- Checkpoint: `checkpoints/event138_singleevent/eventpair_eval.ckpt`

### longpair138_norm (backup)

- Config: `flexible_eval_longpair138_norm.yaml`
- Training data: full motion pairs + full captions (longer, full-body context)
- Characteristics: stronger generalization, better suited to long-form motion; slightly lower
  event-level precision
- Checkpoint: `checkpoints/longpair138_norm/longpair_eval.ckpt`

Auto-detected by the scripts: if the `event138_singleevent` checkpoint exists, it is used;
otherwise it falls back to `longpair138_norm`.

**Note: the GT cache is bound to the checkpoint. Switching models requires rebuilding the GT
cache.**

---

## `build_gt_cache.py` interface

```
usage: build_gt_cache.py [-h]
                         [--datasets_root DATASETS_ROOT]
                         [--event_cache EVENT_CACHE]
                         [--event_split EVENT_SPLIT]
                         [--motion_root MOTION_ROOT]
                         [--stats_mean STATS_MEAN]
                         [--stats_std STATS_STD]
                         [--ckpt CKPT]
                         [--config CONFIG]
                         [--device {auto,cpu,cuda}]
                         [--batch_size BATCH_SIZE]
                         --out_embed_npz OUT_EMBED_NPZ
```

| Argument | Default | Description |
|------|--------|------|
| `--datasets_root` | PKG_DIR's parent directory | datasets root directory |
| `--event_cache` | `animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json` | event cache JSON |
| `--event_split` | `test` | split name |
| `--motion_root` | `HumanML3D/single_motion` | motion .npy directory |
| `--stats_mean` | `HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_mean.npy` | normalization mean |
| `--stats_std` | `HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_std.npy` | normalization std |
| `--ckpt` | auto-selected | eval model checkpoint |
| `--config` | auto-selected | eval model YAML config |
| `--device` | `auto` | device to run on |
| `--batch_size` | `60` | encoding batch size |
| `--out_embed_npz` | **required** | output NPZ path |

The output NPZ contains: `text_emb (N,512)`, `motion_emb (N,512)`, `metadata_json`, `rows_json`

---

## `eval_runs.py` interface

```
usage: eval_runs.py [-h]
                    [--datasets_root DATASETS_ROOT]
                    [--npz_name NPZ_NAME]
                    [--out_subdir OUT_SUBDIR]
                    [--gt_embed_npz GT_EMBED_NPZ]
                    [--gt_cache_root GT_CACHE_ROOT]
                    [--event_cache_override EVENT_CACHE_OVERRIDE]
                    [--evaluator_ckpt EVALUATOR_CKPT]
                    [--evaluator_cfg EVALUATOR_CFG]
                    [--stats_mean STATS_MEAN]
                    [--stats_std STATS_STD]
                    [--device {auto,cpu,cuda}]
                    [--eval_batch_size EVAL_BATCH_SIZE]
                    [--eval_seed EVAL_SEED]
                    [--retrieval_scope {batch,global}]
                    [--skip_existing]
                    run_roots [run_roots ...]
```

| Argument | Default | Description |
|------|--------|------|
| `run_roots` | (positional) | One or more run_root directories (each containing run_01..run_N) |
| `--datasets_root` | PKG_DIR's parent directory | datasets root directory |
| `--npz_name` | `results_rotroot135.npz` | Filename of the generation-result NPZ inside each run_* |
| `--out_subdir` | `event138_eval` | Output subdirectory name (under run_root) |
| `--gt_embed_npz` | (auto-built) | Pre-built GT embedding NPZ; if given, skips auto-building |
| `--gt_cache_root` | `checkpoints/newproj/analysis/event138_cache/` | GT cache root directory (used when auto-building) |
| `--event_cache_override` | (read from summary.json) | Force a specific event cache JSON path |
| `--evaluator_ckpt` | auto-selected | eval model checkpoint |
| `--evaluator_cfg` | auto-selected | eval model YAML config |
| `--eval_batch_size` | `60` | Evaluation batch size (used for both encoding and R@k) |
| `--eval_seed` | `3407` | Batch random-shuffle seed (must match the GT cache) |
| `--retrieval_scope` | `batch` | `batch`: batch-local R@k (with dedup); `global`: full-set ranking |
| `--skip_existing` | False | Skip run directories that already have JSON+CSV |

### Input format (inside each run_dir)

**`results_rotroot135.npz`** — key is the event_key (string), value is a float32 array,
supporting:
- `(T, 135)`: rotroot135 format, converted via SMPL FK
- `(T, J>=22, D>=18)`: motion18 format, converted directly
- `(T, J>=22, D>=12)`: motion16 format, used directly

**`summary.json`** — must contain at least:
```json
{
    "split": "test",
    "event_cache": "animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json"
}
```
The `event_cache` field is optional (when missing, it auto-detects
`motion_event_cache_raw30_v3/motion_event_cache_{split}.json`).

### Output format

**`event_eval_event138_norm.json`** structure:
```json
{
    "eval_mode": "online_encode_138d",
    "evaluator_kind": "event138_singleevent",
    "feature_dim": 138,
    "align_start": true,
    "retrieval_scope": "batch",
    "eval_seed": 3407,
    "eval_batch_size": 60,
    "dedup_constraints": ["verb+name", "local_text"],
    "num_events_total": 4461,
    "gt_summary": {
        "num_events": 4461,
        "weighted_mm_dist": 1.0999,
        "weighted_R1": 0.3932,
        "weighted_R2": 0.5472,
        "weighted_R3": 0.6364
    },
    "gen_summary": {
        "num_events": 4461,
        "weighted_mm_dist": 1.1222,
        "weighted_R1": 0.3781,
        "weighted_R2": 0.5331,
        "weighted_R3": 0.6227,
        "weighted_fid": 4.4131
    },
    "per_verb": {
        "walk": { "gt_summary": {...}, "gen_summary": {...} },
        ...
    },
    "event_rows": [
        {
            "uid": "...", "verb": "walk", "key": "...",
            "gen_mm_dist": 1.12, "gen_r1_hit": 1.0, ...
        },
        ...
    ]
}
```

---

## Existing evaluation results (138D evaluator, event138_singleevent, epoch=03)

From `animation/ab_chain_eval_metrics_mean_compare_138d.csv`:

| Metric | mb_s1 (9 runs) | fs_on_events (20 runs) | GT reference |
|------|:-:|:-:|:-:|
| mm_dist | 1.1222 ± 0.0010 | 1.2363 ± 0.0010 | 1.0999 |
| R@1 | 0.3781 ± 0.0057 | 0.2320 ± 0.0046 | 0.3932 |
| R@2 | 0.5331 ± 0.0047 | 0.3466 ± 0.0058 | 0.5472 |
| R@3 | 0.6227 ± 0.0042 | 0.4267 ± 0.0058 | 0.6364 |
| FID | 4.4131 ± 0.0362 | 19.4787 ± 0.0963 | — |

**Note:** 138D evaluation results are not directly comparable with 75D evaluation
(`ab_chain_eval_metrics_mean_compare.csv`).

---

## lib/ interface reference

### `event_data_utils.py`

```python
event_seg_to_frame_bounds(seg, seg_scale=1) -> (start, end)
    # seg=[start_frame, end_frame], converts to frame indices (clipped to a valid range)

load_motion_crop(name, seg, motion_root, *, apply_align=False) -> np.ndarray (T,22,16)
    # loads from motion_root/<name>.npy and crops motion16 per seg

apply_align_start(motion16: np.ndarray) -> np.ndarray (T,22,16)
    # aligns the root joint of the first frame to the origin (ALIGN_START)

motion135_to_motion16(motion135, *, smpl_model=None, smpl_path=None) -> np.ndarray (T,22,16)
    # rotroot135 (T,135) → motion16 (T,22,16) via SMPL FK

motion18_to_motion16(motion18: torch.Tensor) -> torch.Tensor (T,J,16)
    # (T,J,18) → (T,J,16): drops absolute xz-pos, keeps aligned rel xz

motion16_to_feat138(motion16, normalizer) -> np.ndarray (T,138)
    # motion16 → 138D evaluation feature (normalized, rot6d+root_pos+root_vel)

build_normalizer(mean_path, std_path) -> MotionNormalizer
    # builds a normalizer from .npy files

save_embedding_dataset(out_path, *, metadata, rows, text_emb, motion_emb) -> Path
    # writes the GT/generated embedding NPZ

load_embedding_dataset(npz_path) -> (metadata, rows, text_emb, motion_emb)
    # reads the NPZ written by save_embedding_dataset
```

### `eval_event_metrics.py`

```python
build_randomized_identity_batches(rows, batch_size=60, seed=3407) -> List[List[int]]
    # builds batch indices satisfying the verb+name uniqueness + local_text uniqueness constraints

evaluate_split(rows, text_emb, motion_emb, *, batch_size=60, retrieval_scope="batch", batch_seed=3407)
    # computes mm_dist + R@1/2/3, returns {"mm_dist": (N,), "top_k_mat": (N,3)}

compute_fid(gen_motion_emb, gt_motion_emb) -> float
    # computes FID (generated distribution vs. GT distribution)

make_json_serializable(obj) -> obj
    # recursively converts numpy types to native Python types (for JSON serialization)
```

### `extract_chain_embeddings.py`

```python
build_model(cfg_path, ckpt_path, device) -> (model, load_report)
    # loads the eval model (FlexibleCLIPEvaluator) from a YAML config + checkpoint
    # model methods:
    #   model.encode_motion(padded, lengths) -> (N, 512) tensor
    #   model.encode_text(texts: List[str])  -> (N, 512) tensor
```
