# MotionLab Custom138/242 Minimal Transfer Guide

This note is for moving the current MotionLab custom-event training setup to another machine without dragging along MotionLab's original HumanML data pipeline.

It now covers both training tracks:

- custom138 (138D feature training)
- custom242 (242D feature training)

The important fact is:

- we are not using MotionLab's original datasets as training data
- we are not using MotionLab's original text-motion evaluation stack for training
- we are using MotionLab mainly as a text-conditioned rectified-flow model skeleton
- our real data source is the new event bank plus precomputed motion files and 138D normalization stats

So the goal on the new machine is not "make full MotionLab work".
The goal is "make the custom138/custom242 text-to-motion training path work".

## One-line model summary

The current training path is:

`event.local_text -> CLIP text encoder -> 4-path denoiser -> flow matching loss on normalized 138D motion`

There is no active VAE bottleneck in the current training config.
The model learns directly in the normalized 138D feature space.

## What is actually being trained

Current config:

- `TRAIN.DATASETS: ['custom138']`
- `TRAIN.STAGE: diffusion`
- `TRAIN.ABLATION.VAE: False`
- `model.model_type: 'rfmotion_seperate'`
- `model.condition_type: 'text'`
- `METRIC.TYPE: []`

That means the active path is only:

1. load one event from the new event bank
2. take `event.local_text` as text condition
3. crop the event segment from the source motion
4. convert motion16 to custom 138D representation
5. normalize with `Mean.npy` and `Std.npy`
6. encode text with the MotionLab text encoder
7. add flow noise to the 138D motion
8. predict `v_pred` with the denoiser
9. train against `v_gt = noise - target_motion`

Everything outside this path is secondary.

## Minimum MotionLab code you need to carry over

If the new machine already has the event bank, motion files, and stats, then the minimum useful MotionLab subset is:

### Training entry and config loading

- [train.py](train.py)
- [rfmotion/config.py](rfmotion/config.py)

### Custom dataset integration

- [rfmotion/data/Custom138.py](rfmotion/data/Custom138.py)
- [rfmotion/data/get_data.py](rfmotion/data/get_data.py)
- [rfmotion/data/utils.py](rfmotion/data/utils.py)

### Model entry and training logic

- [rfmotion/models/get_model.py](rfmotion/models/get_model.py)
- [rfmotion/models/modeltype/base.py](rfmotion/models/modeltype/base.py)
- [rfmotion/models/modeltype/rfmotion_seperate.py](rfmotion/models/modeltype/rfmotion_seperate.py)
- [rfmotion/models/losses/rfmotion.py](rfmotion/models/losses/rfmotion.py)

### Core model modules used by this path

- [configs/modules/text_encoder.yaml](configs/modules/text_encoder.yaml)
- [configs/modules/denoiser.yaml](configs/modules/denoiser.yaml)
- [configs/modules/motion_vae.yaml](configs/modules/motion_vae.yaml)
- [configs/modules/scheduler.yaml](configs/modules/scheduler.yaml)
- [rfmotion/models/architectures/rfmotion_clip.py](rfmotion/models/architectures/rfmotion_clip.py)
- [rfmotion/models/architectures/rfmotion_denoiser_4path.py](rfmotion/models/architectures/rfmotion_denoiser_4path.py)
- [rfmotion/models/operator/scheduling_flow_match_euler_discrete.py](rfmotion/models/operator/scheduling_flow_match_euler_discrete.py)
- [rfmotion/utils/temos_utils.py](rfmotion/utils/temos_utils.py)

### Custom training config

- [configs/config_rfmotion_custom138_template.yaml](configs/config_rfmotion_custom138_template.yaml)
- [configs/assets.yaml](configs/assets.yaml)
- [configs/base.yaml](configs/base.yaml)

### Optional but practically useful

- [rfmotion/callback/progress.py](rfmotion/callback/progress.py) if you want the same progress logger behavior
- [rfmotion/utils/logger.py](rfmotion/utils/logger.py)

## What you do not need to prioritize

For the custom138 event-bank training path, these are not first-priority migration targets:

- MotionLab original HumanML3D text files
- MotionLab original `new_joint_vecs` datasets
- HumanML/T2M evaluator pipeline
- style branch
- hint branch
- inbetween branch
- paired source-edit datasets
- legacy rendering helpers inside MotionLab

If the new machine can train custom138 text-to-motion and resume from checkpoints, you already have the important part.

## External dependencies that are still required

Even after stripping MotionLab down, the current custom138 datamodule still depends on a few helpers from the sibling `datasets` codebase:

- `newproj.data.motion_event_cache.load_motion_event_cache`
- `newproj.data.motion_event_cache.event_seg_to_frame_bounds`
- `common.datautil.align_start`

These are referenced in [Custom138.py](rfmotion/data/Custom138.py).

### Exact datasets-side files MotionLab currently expects

If the other machine also has the `datasets` repo layout, then the important thing is not the whole repo, but these exact files and import paths:

- [common/event_processing/data/motion_event_cache.py](../common/event_processing/data/motion_event_cache.py)
- [datasets/common/datautil.py](../common/data_utils/common/datautil.py)

MotionLab currently imports them by module path, not by copying code:

```python
from common.datautil import align_start
from newproj.data.motion_event_cache import load_motion_event_cache
from newproj.data.motion_event_cache import event_seg_to_frame_bounds
```

So on the new machine, these module paths must remain importable from the `datasets` repo root.

### Exact interfaces MotionLab uses

MotionLab custom138 training only uses a very small slice of the `datasets` repo API.

#### 1. Event cache loader

File:

- [common/event_processing/data/motion_event_cache.py](../common/event_processing/data/motion_event_cache.py)

Function:

```python
load_motion_event_cache(path: str | Path, *, split: Optional[str] = None) -> Dict[str, Any]
```

What MotionLab needs from it:

- read one event-cache json file
- return a payload with an `items` field
- `items` must be a dict-like mapping from event key to item payload

For the current custom138 path, each item is expected to contain at least:

- `key`
- `name`
- `seg`
- `event.local_text`

MotionLab then filters out items without usable `local_text`, and uses `name + seg` to crop the motion segment.

#### 2. Event segment to frame bounds

File:

- [common/event_processing/data/motion_event_cache.py](../common/event_processing/data/motion_event_cache.py)

Function:

```python
event_seg_to_frame_bounds(seg: Sequence[int], seg_scale: int) -> Tuple[int, int]
```

Current implementation semantics:

```python
start = max(int(seg[0]) * int(seg_scale), 0)
end = max(int(seg[1]) * int(seg_scale), start + 1)
```

What MotionLab needs from it:

- convert an event segment `[start, end]` into valid frame bounds
- guarantee at least one frame by enforcing `end >= start + 1`

In practice, for current training, MotionLab calls it with `seg_scale=1`.

#### 3. Align-start helper

File:

- [datasets/common/datautil.py](../common/data_utils/common/datautil.py)

Function:

```python
align_start(data, trans)
```

What MotionLab passes in:

- `data`: root-inclusive `rot6d`, shape `(B, T, J, 6)`
- `trans`: root translation, shape `(B, T, 3)`

What MotionLab expects back:

- aligned `rot6d`
- aligned root translation

This is only used when `DATASET.CUSTOM138.ALIGN_START: True`.
In the current config it is `False`, so this dependency is present in code but inactive in the default training run.

### What this means for migration

Because the other machine already has the `datasets` directory structure, the simplest migration rule is:

1. keep the `datasets` repo next to MotionLab
2. keep the above three files in their current module paths
3. make sure the event cache jsons and motion files referenced by the config exist there

If those conditions hold, MotionLab custom138 training does not need the rest of the `datasets` training stack at runtime.

### If you want to sever the cross-repo dependency later

The cleanest next reduction would be to vendor these three behaviors into MotionLab itself:

1. json cache loading with the `items` contract
2. `seg -> (start, end)` frame conversion
3. optional start-frame alignment

That would make the custom138 training path standalone.
But for fast migration to another machine, keeping these three `datasets` interfaces is the lowest-risk option.

So on the new machine you need one of two options:

1. keep the existing `datasets` repo available next to MotionLab
2. vendor just these helper functions into MotionLab and remove the cross-repo imports

If your goal is fast migration, option 1 is cheaper.
If your goal is a clean standalone package, option 2 is better.

## Minimal data contract on the new machine

The new machine only needs these runtime assets for training:

- event cache jsons
- source motion `.npy` files referenced by the events
- custom 138D normalization stats
- model checkpoints you want to resume from

Concretely, current config expects:

- `EVENT_CACHE_TRAIN`
- `EVENT_CACHE_VAL`
- `EVENT_CACHE_TEST`
- `MOTION_ROOT`
- `MEAN_PATH`
- `STD_PATH`

from [config_rfmotion_custom138_template.yaml](configs/config_rfmotion_custom138_template.yaml).

## What the dataloader returns

The `custom138` collate contract is intentionally small.

From [rfmotion/data/utils.py](rfmotion/data/utils.py), the batch seen by the model is:

```python
{
    "text": List[str],
    "motion": FloatTensor[B, T, 138],
    "length": List[int],
    "key": List[str],
}
```

That is one major reason this setup is portable.
It avoids most of MotionLab's older HumanML-specific batch surface.

## Model structure you should explain to a new engineer

If someone else needs to understand the transferred code quickly, describe it in four blocks.

### 1. Text encoder

Defined by [configs/modules/text_encoder.yaml](configs/modules/text_encoder.yaml).

- class: `RFMotionTextEncoder`
- CLIP-based
- outputs token-level hidden states
- current training uses classifier-free style text dropout by replacing some captions with empty strings

### 2. Motion representation

Defined in [Custom138.py](rfmotion/data/Custom138.py).

Each frame is 138D:

- `22 * 6` joint `rot6d`
- `3` root position dims
- `3` root velocity dims

The model trains directly on normalized 138D sequences.

### 3. Denoiser / flow backbone

Defined by [configs/modules/denoiser.yaml](configs/modules/denoiser.yaml).

- class: `RFMotionDenoiser`
- transformer-style backbone
- 9 layers
- 8 heads
- feedforward size 1024
- feature dimension follows `cfg.DATASET.NFEATS`, so here it is 138

Although the denoiser is built as a multi-path architecture, the current task only uses the text-conditioned path.

### 4. Flow scheduler and loss

Defined in [configs/modules/scheduler.yaml](configs/modules/scheduler.yaml) and [rfmotion.py](rfmotion/models/losses/rfmotion.py).

- training scheduler: `FlowMatchEulerDiscreteScheduler`
- inference scheduler: same family
- current prediction target: `v_prediction`
- training target inside the model is `v_gt = noise - target_motion`

So this is not a classic epsilon DDPM training loop.
It is a rectified-flow / flow-matching style setup.

## Why VAE is currently irrelevant here

Current config sets:

- `TRAIN.ABLATION.VAE: False`

So in [rfmotion_seperate.py](rfmotion/models/modeltype/rfmotion_seperate.py), the VAE path is bypassed:

- `motion_z = motion`
- generated output is already the 138D sequence

This matters because it dramatically reduces what must be migrated.
You do not need to reason about a second latent space for the current training path.

## Resume and checkpoint behavior

Current training code now behaves like this:

- `TRAIN.RESUME` points to the experiment directory
- resume prefers `checkpoints/last.ckpt`
- if `last.ckpt` is missing, it falls back to the newest `epoch=...ckpt`
- checkpoint policy is `best + last`

That means on the new machine you only need to bring over the experiment directory if you want to continue training, especially:

- `experiments/rfmotion_seperate/custom138_text/checkpoints/last.ckpt`
- the matching config yaml inside that experiment folder

## Fast transfer checklist

If you want the shortest path to "start training on another machine", do this:

1. copy the MotionLab code files listed in the minimal subset above
2. keep the `datasets` repo available, or vendor the three helper imports used by `Custom138.py`
3. copy the custom138 config and experiment checkpoint directory
4. make sure the new machine has the event cache jsons, motion `.npy` files, and 138D `Mean.npy` / `Std.npy`
5. make sure the CLIP model path referenced by `assets.yaml` is valid on the new machine
6. run one single-GPU smoke resume before trying multi-GPU training

## Recommended smoke checks on the new machine

Before launching full training, verify these in order.

1. Config parse works

```bash
cd MotionLab
python train.py --cfg ./configs/config_rfmotion_custom138_template.yaml --cfg_assets ./configs/assets.yaml --device 0
```

If parsing fails immediately, fix paths first.

2. Resume checkpoint resolves to `last.ckpt`

```bash
cd MotionLab
python - <<'PY'
from train import resolve_resume_checkpoint
print(resolve_resume_checkpoint('experiments/rfmotion_seperate/custom138_text'))
PY
```

3. One validation pass reaches checkpoint saving

This confirms:

- the resume path works
- Lightning can restore optimizer state
- monitored metric names match checkpoint policy

## What to tell someone who only wants the essence

If you need to explain this codebase in 30 seconds, use this:

"We only kept MotionLab as a text-conditioned rectified-flow backbone. Our custom dataloader reads event segments from the new event bank, converts each segment into normalized 138D motion, and trains the text-conditioned denoiser directly in that feature space. We are not relying on MotionLab's original HumanML dataset stack or evaluator stack for this training path."

## 2026-05 update: what is fully covered in this guide

This guide now includes:

- code structure summary for both 138D and 242D paths
- training flow summary for both paths
- required external interfaces and minimal contracts
- directory adaptation rules when target machine paths differ
- concrete adaptation checklist and smoke commands

So if paths are different on another machine, this document is intended to be enough to adapt quickly.

## 138D and 242D side-by-side summary

Active configs:

- `configs/config_rfmotion_custom138_template.yaml`
- `configs/config_rfmotion_custom242_template.yaml`

Datamodules:

- `rfmotion/data/Custom138.py`
- `rfmotion/data/Custom242.py`

Feature definitions:

- 138D per frame: `22*6 rot6d + root_pos(3) + root_vel(3)`
- 242D per frame: `22*(global_xyz(3) + rot6d(6) + local_xz(2)) = 22*11`

Batch interface to model (both datasets, same shape contract except feature dim):

```python
{
        "text": List[str],
        "motion": FloatTensor[B, T, D],   # D=138 or 242
        "length": List[int],
        "key": List[str],
}
```

## Required interfaces for fast migration

For both custom138 and custom242, MotionLab expects these importable modules from the sibling datasets codebase:

- `common.datautil.align_start`
- `newproj.data.motion_event_cache.load_motion_event_cache`
- `newproj.data.motion_event_cache.event_seg_to_frame_bounds`

Minimal event item contract consumed by MotionLab:

- `item["key"]`: unique event key
- `item["name"]`: motion file stem under `MOTION_ROOT`
- `item["seg"]`: 2-int segment `[start, end]`
- `item["event"]["local_text"]`: text condition

Minimal motion file contract:

- file path: `{MOTION_ROOT}/{name}.npy`
- shape: `(T, >=22, >=16)`
- semantic slices used by custom242:
    - `0:3` global xyz
    - `6:12` rot6d
    - `12:14` local xz

## Path adaptation when directory layout is different

### 1) Datasets repo path discovery

`Custom138.py` and `Custom242.py` discover datasets path in this order:

1. `MOTIONLAB_DATASETS_ROOT` (if provided)
2. `../.. /datasets` relative to MotionLab workspace root
3. `../datasets`
4. `./datasets`

Recommended on a new machine with custom layout:

```bash
export MOTIONLAB_DATASETS_ROOT=/absolute/path/to/datasets
```

This avoids relying on implicit relative layout.

### 2) Model asset path adaptation

`assets.yaml` controls CLIP/T5/SMPL/glove paths.
If those are in different locations, update only this file first:

- `model.clip_path`
- `model.t5_path`
- `DATASET.WORD_VERTILIZER_PATH`
- `DATASET.SMPL_PATH` / `DATASET.SMPLH_PATH`

### 3) Data path adaptation

In both custom configs, adapt only these fields per environment:

- `EVENT_CACHE_TRAIN`
- `EVENT_CACHE_VAL`
- `EVENT_CACHE_TEST`
- `MOTION_ROOT`
- `MEAN_PATH`
- `STD_PATH`

Everything else can usually stay unchanged for first run.

## Cross-machine adaptation checklist (138 and 242)

1. Ensure MotionLab code contains both datamodules and registrations:
     - `rfmotion/data/Custom138.py`
     - `rfmotion/data/Custom242.py`
     - `rfmotion/data/get_data.py` includes both `custom138` and `custom242`

2. Ensure both config templates exist:
     - `configs/config_rfmotion_custom138_template.yaml`
     - `configs/config_rfmotion_custom242_template.yaml`

3. Ensure stats files exist:
     - `datasets/custom138/Mean.npy`, `datasets/custom138/Std.npy`
     - `datasets/custom242/Mean.npy`, `datasets/custom242/Std.npy`

4. Set datasets root explicitly if layout is different:

```bash
export MOTIONLAB_DATASETS_ROOT=/absolute/path/to/datasets
```

5. Run smoke (single GPU) for each config before multi-GPU:

```bash
python -u train.py --cfg ./configs/config_rfmotion_custom138_template.yaml --nodebug --device 0
python -u train.py --cfg ./configs/config_rfmotion_custom242_template.yaml --nodebug --device 0
```

6. Then run multi-GPU if needed:

```bash
python -u train.py --cfg ./configs/config_rfmotion_custom242_template.yaml --nodebug --device 0 1
```

## Quick troubleshooting map

- `ModuleNotFoundError: common`:
    - datasets repo root is not discovered; set `MOTIONLAB_DATASETS_ROOT`

- `ModuleNotFoundError: rotary_embedding_torch`:
    - ensure `.pyoverlay_min` is present and `train.py` loads it

- CLIP path errors (`clip-vit-large-patch14` not found):
    - fix `model.clip_path` in `configs/assets.yaml`

- shape mismatch with 242:
    - check `DATASET.NFEATS: 242`
    - check `datasets/custom242/Mean.npy` and `Std.npy` shapes are `(242,)`
