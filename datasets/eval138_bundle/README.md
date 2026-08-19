# eval138_bundle — 138D Motion Evaluation Model Bundle

*[中文版 / Chinese version: README_zh.md](README_zh.md)*

This bundle contains two 138D evaluation models plus the corresponding evaluation scripts, for
quantitatively evaluating generated motion sequences.
Both models use the **same feature space** (138D = 22×6 rot6d + 3 root_pos + 3 root_vel), so
their metrics are directly comparable.

---

## Directory structure

```
eval138_bundle/
├── checkpoints/
│   ├── longpair138_norm/
│   │   └── longpair_eval.ckpt   ← long-text/full-sequence evaluation model
│   └── event138_singleevent/
│       └── best.ckpt                              ← Event-level evaluation model (placed here once trained)
├── configs/
│   ├── flexible_eval_longpair138_norm.yaml        ← longpair138 model config
│   └── flexible_eval_singleevent138_norm_flat_textdedup.yaml  ← event138 model config
├── lib/
│   ├── flexible_clip_evaluator.py                 ← model architecture (FlexibleTextMotionEvaluator)
│   ├── extract_chain_embeddings.py                ← build_model() utility function
│   └── metrics.py                                 ← FID / R@k / mm_dist computation
├── scripts/
│   ├── build_event138_gt_cache.py                 ← builds the event-level GT embedding cache (one-time)
│   ├── eval_ab_chain_event138.py                  ← Event-level ab-chain batch evaluation
│   └── eval_longpair138_from_npz.py               ← full-sequence (fullseq) evaluation
└── README.md                                      ← this file
```

---

## Placement requirement

**This bundle must be placed inside the `datasets/` directory** (or use the `--datasets_root`
argument to specify the datasets root path).

The scripts automatically treat the parent directory of `eval138_bundle/` as `DATASETS_ROOT` and
add it to the Python path.

```
/path/to/datasets/          ← DATASETS_ROOT (auto-detected)
    eval138_bundle/         ← this bundle goes here
    HumanML3D/
    animation/
    checkpoints/
    evalutil/
    ...
```

---

## External files required at runtime

The following files must exist in the target environment's `datasets/` directory (**not inside
the bundle**):

| Purpose | Path (relative to datasets_root) |
|---|---|
| Motion data | `HumanML3D/single_motion/*.npy` |
| Text annotations (for fullseq eval) | `HumanML3D/texts/*.txt` |
| Normalization stats (mean/std) | `HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_mean.npy` |
| Normalization stats (mean/std) | `HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_std.npy` |
| Event cache (test) | `animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json` |
| Python dependency modules | the `evalutil/`, `common/`, `data/`, `models/`, `newproj/` directories, complete |

---

## The two models

### Model 1: longpair138_norm (full-sequence evaluation)

- **Checkpoint**: `checkpoints/longpair138_norm/longpair_eval.ckpt`
- **Config**: `configs/flexible_eval_longpair138_norm.yaml`
- **Training method**: trained on complete motion sequences + their complete captions (longpair
  mode)
- **Use case**: evaluating text-motion alignment quality for a **complete motion sequence**
- **Input**: NPZ file, key = motion name (e.g. `"000001"`), value = `(T, 135)` or
  `(T, 22, 16/18)`
- **GT reference**: HumanML3D test split, whole sequences (from the set of motion names in the
  event cache)

### Model 2: event138_singleevent (event-level evaluation)

- **Checkpoint**: `checkpoints/event138_singleevent/eventpair_eval.ckpt` (added once training completes)
- **Config**: `configs/flexible_eval_singleevent138_norm_flat_textdedup.yaml`
- **Training method**: trained on individual event clips + event-level text (event mode,
  DEDUP_TEXT_IN_BATCH)
- **Use case**: evaluating the quality of **each individual event clip** within a generated
  sequence
- **Input**: NPZ file, key = event key (e.g. `"walk|000001|10|60"`), value = `(T, 135)` or
  `(T, 22, 16/18)`
- **GT reference**: `motion_event_cache_raw30_v3` test split, 4461 event clips

> **Note**: while training has not yet finished, `build_event138_gt_cache.py` and
> `eval_ab_chain_event138.py` will automatically fall back to using the longpair138 model. Once
> training is complete, name the checkpoint `best.ckpt` and place it under
> `checkpoints/event138_singleevent/`; the scripts will switch over automatically.

---

## Environment

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

The bundle needs only clip, numpy, scipy, torch and transformers; see `requirements.txt` in
this directory for the exact pins. An environment satisfying `motionlab/requirements.txt`
also works, since that file is a superset.

---

## Usage

All scripts run from `datasets_root`, or with `--datasets_root` explicitly specified.

### 1. Build the Event GT embedding cache (required for first use, only needed once)

```bash
cd <datasets_root>
CUDA_VISIBLE_DEVICES=0 python eval138_bundle/scripts/build_event138_gt_cache.py \
    --out_embed_npz checkpoints/newproj/analysis/standard138_cache/motion_event_cache_raw30_v3_test/gt_test_embed.npz

# If not running from inside the datasets directory:
python eval138_bundle/scripts/build_event138_gt_cache.py \
    --datasets_root /absolute/path/to/datasets \
    --out_embed_npz /absolute/path/to/datasets/checkpoints/newproj/analysis/standard138_cache/.../gt_test_embed.npz
```

The cache only needs to be built once; `eval_ab_chain_event138.py` will automatically find and
reuse it afterward.

---

### 2. Event-level batch evaluation (multiple models × multiple generations)

```bash
cd <datasets_root>
CUDA_VISIBLE_DEVICES=0 python eval138_bundle/scripts/eval_ab_chain_event138.py \
    animation/ab_chain/model_A animation/ab_chain/model_B \
    --npz_name results_b_rollout_rotroot135.npz \
    [--skip_existing]
```

Each `run_root` needs `run_01/`...`run_N/` subdirectories, each containing:
- `results_b_rollout_rotroot135.npz` (or the filename given via `--npz_name`)
- `summary.json` (containing the `event_cache`, `event_split` fields)

Output goes to each `run_root/longpair138_eval/`.

---

### 3. Full-sequence (fullseq) evaluation

```bash
cd <datasets_root>
CUDA_VISIBLE_DEVICES=0 python eval138_bundle/scripts/eval_longpair138_from_npz.py \
    --npz /path/to/generated_motions.npz \
    --out_dir checkpoints/newproj/analysis/my_model_fullseq_eval \
    [--datasets_root /absolute/path/to/datasets]
```

Generated NPZ format:
- key = motion name (e.g. `"000001"`)
- value = `(T, 135)` rotroot135 format, or `(T, 22, 16/18)` motion16/18 format

---

## Feature conversion pipeline (shared by both scripts)

```
Generated motion (T, 135) rotroot135
    ↓ SMPL FK (motion135_to_motion16)
Motion (T, 22, 16) motion16
    ↓ align_start (root joint aligned to the origin)
Aligned motion16
    ↓ MotionNormalizer (using event_alignstart_train_mean/std.npy)
Normalized motion16
    ↓ extract 22×6 rot6d + root_pos[0:3] + root_vel[3:6]
Feature vector (T, 138)
    ↓ FlexibleTextMotionEvaluator.encode_motion()
Embedding vector (512,)
```

---

## Important notes

1. **The GT cache is bound to the model**: the GT embedding cache is encoded with a specific
   checkpoint — switching checkpoints requires rebuilding the cache (delete the old NPZ file and
   rerun `build_event138_gt_cache.py`).

2. **The two models' caches must not be mixed**: longpair138 and event138 use the same feature
   space but different encoding weights — their GT caches cannot be interchanged.

3. **DATASETS_ROOT auto-derivation**: the scripts treat the parent directory of `eval138_bundle/`
   as datasets_root. If the bundle is moved elsewhere, always specify `--datasets_root`
   explicitly.

4. **Runtime sys.path**: the scripts automatically add `datasets_root` and
   `datasets_root/evalutil` to the Python path, so that the `evalutil/`, `common/`, `data/`,
   `models/`, `newproj/` modules can be imported.

5. **The event138 checkpoint is still pending**: `checkpoints/event138_singleevent/eventpair_eval.ckpt`
   must be manually placed once training completes. Training logs are on the original machine at
   `checkpoints/flexible_singleclip_event138_norm_flat_textdedup/`. Once training completes, copy
   the best checkpoint here and rename it to `best.ckpt`.

6. **Normalization statistics file**: both models use the same set of statistics files
   (`event_alignstart_train_mean/std.npy`), derived from the event cache's train split, shape
   `(J, 16)`, only the first 22 rows are used.

---

## Model architecture overview

`FlexibleTextMotionEvaluator` (see `lib/flexible_clip_evaluator.py`)

- **Text encoder**: CLIP ViT-L/14@336px, frozen, 8-layer transformer text encoder
- **Motion encoder**: 8-layer transformer (`flat` mode), 138D input, 512D output embedding
- **Loss**: contrastive learning (CLIP-style), learnable temperature parameter
- **INPUT_DIM**: 138 (same for both models)
- **EMBED_DIM**: 512

---

## Quick bundle-integrity check

```bash
python - <<'EOF'
from pathlib import Path
bundle = Path("eval138_bundle")
files = [
    "checkpoints/longpair138_norm/longpair_eval.ckpt",
    "configs/flexible_eval_longpair138_norm.yaml",
    "configs/flexible_eval_singleevent138_norm_flat_textdedup.yaml",
    "scripts/build_event138_gt_cache.py",
    "scripts/eval_ab_chain_event138.py",
    "scripts/eval_longpair138_from_npz.py",
    "lib/flexible_clip_evaluator.py",
]
for f in files:
    p = bundle / f
    print("OK " if p.exists() else "!! MISSING ", p)
event138 = bundle / "checkpoints/event138_singleevent/eventpair_eval.ckpt"
print(("OK " if event138.exists() else "-- pending"), event138, "(placed once training completes)")
EOF
```
