# Why CUSTOM138: Feature Layout and Model Scope

*[中文版 / Chinese version: CUSTOM138_RATIONALE_zh.md](CUSTOM138_RATIONALE_zh.md)*

This note explains the motion representation the MotionLab-derived model in this repository is
trained on, and why this paper does not use MotionLab's original data pipeline or its original
text-motion evaluation stack.

## In one line

`event text -> CLIP text encoder -> denoiser -> flow-matching loss on normalized 138D motion`

There is no active VAE bottleneck. The model learns directly in the normalized 138D feature space.

## What CUSTOM138 is

Each frame is a 138-dimensional vector laid out as:

| Slice | Size | Meaning |
| --- | --- | --- |
| `0:132` | `22 * 6` | per-joint `rot6d` for the first 22 joints (root-inclusive) |
| `132:135` | `3` | root position |
| `135:138` | `3` | root velocity |

The important point is that **this vector is not what sits on disk**. The on-disk cache is a
per-joint array of shape `[T, >=22, >=16]` ("motion16") on the raw 30-fps timeline, one `.npy`
file per motion at `{MOTION_ROOT}/{name}.npy`. The 138D vector is derived at load time by
`_motion16_to_138` in [`rfmotion/data/Custom138.py`](rfmotion/data/Custom138.py), which slices:

- columns `6:12` of each of the first 22 joints, flattened, as the `rot6d` block
- columns `0:3` of joint 0 as root position
- columns `3:6` of joint 0 as root velocity

and concatenates them into `float32 [T, 138]`. The result is then normalized with the configured
`Mean.npy` / `Std.npy` (`DATASET.CUSTOM138.MEAN_PATH` / `STD_PATH`; a copy of the 138D statistics
is shipped under [`norm_stats/custom138/`](norm_stats/custom138)) before it reaches the model. No
138D file is ever written; the representation exists only inside the dataloader and the model.

## Why not MotionLab's original pipeline

MotionLab is used here as a **text-conditioned rectified-flow model skeleton only**. Concretely:

- The training data is this paper's event bank (event caches plus the source motion files they
  reference), not MotionLab's HumanML3D data pipeline. Each training sample is one event segment
  cropped from a source motion, conditioned on that event's text.
- MotionLab's original text-motion evaluation stack is not used for any number reported in the
  paper. The training configs set `METRIC.TYPE: []`; evaluation is done by this repository's own
  evaluators on exported results.
- The other MotionLab task branches (style, hint, in-between, paired source-edit datasets) and the
  HumanML-specific batch surface are not part of this path.

The practical consequence is a very small interface between data and model: the dataloader emits a
four-key batch (below), and everything HumanML-specific in MotionLab is bypassed.

## What is actually trained

The text-to-motion training configs, e.g.
[`configs/config_rfmotion_custom138_text_baseline_2gpu.yaml`](configs/config_rfmotion_custom138_text_baseline_2gpu.yaml),
set:

- `TRAIN.DATASETS: ['custom138']`
- `TRAIN.STAGE: diffusion`
- `TRAIN.ABLATION.VAE: False`
- `model.model_type: 'rfmotion_seperate'`
- `model.condition_type: 'text'`
- `DATASET.NFEATS: 138`
- `METRIC.TYPE: []`

So the active path per training step is:

1. load one event from the event bank
2. take the event's text as the condition
3. crop the event segment from the source motion
4. convert the cropped motion16 to the 138D layout
5. normalize with `Mean.npy` and `Std.npy`
6. encode the text with the text encoder
7. add flow noise to the 138D motion
8. predict `v_pred` with the denoiser
9. regress against `v_gt = noise - target_motion`

Everything outside this path is inactive.

### 1. Text encoder

Defined by [`configs/modules/text_encoder.yaml`](configs/modules/text_encoder.yaml), implemented in
[`rfmotion/models/architectures/rfmotion_clip.py`](rfmotion/models/architectures/rfmotion_clip.py).

- class `RFMotionTextEncoder`, CLIP-based, frozen (`finetune: false`)
- outputs token-level hidden states (`last_hidden_state: true`, `max_length: 77`)
- training uses classifier-free style text dropout: with probability `model.none_guidance_prob` a
  caption is replaced by the empty string before encoding

### 2. Motion representation

The 138D layout above, produced in [`rfmotion/data/Custom138.py`](rfmotion/data/Custom138.py). The
model trains directly on normalized 138D sequences, with no intermediate latent space.

### 3. Denoiser / flow backbone

Defined by [`configs/modules/denoiser.yaml`](configs/modules/denoiser.yaml), implemented in
[`rfmotion/models/architectures/rfmotion_denoiser_4path.py`](rfmotion/models/architectures/rfmotion_denoiser_4path.py).

- class `RFMotionDenoiser`, transformer backbone (`arch: trans_enc`)
- 9 layers, 8 heads, feedforward size 1024, text embedding dim 768
- feature dimension follows `cfg.DATASET.NFEATS`, so 138 here

The denoiser is built as a multi-path architecture, but the text-to-motion task uses only the
text-conditioned path.

### 4. Flow scheduler and loss

Defined by [`configs/modules/scheduler.yaml`](configs/modules/scheduler.yaml) and
[`rfmotion/models/losses/rfmotion.py`](rfmotion/models/losses/rfmotion.py).

- training and inference scheduler: `FlowMatchEulerDiscreteScheduler`
- prediction target: `v_prediction`
- the target formed inside
  [`rfmotion/models/modeltype/rfmotion_seperate.py`](rfmotion/models/modeltype/rfmotion_seperate.py)
  is `v_gt = noise - target_motion`, and the loss is an MSE between `v_pred` and `v_gt` over the
  valid frames

This is therefore a rectified-flow / flow-matching setup, not a classic epsilon-prediction DDPM
loop.

## Why there is no VAE here

With `TRAIN.ABLATION.VAE: False`, `rfmotion_seperate.py` selects `vae_type = 'no'`, so the encode
step degenerates to `motion_z = motion` and the decode step is likewise a pass-through. The
diffusion states the model sees *are* the normalized 138D frames, and generated output is already a
138D sequence. There is no second latent space to reason about anywhere in this training or
inference path.

## Data contract

The `custom138` collate function in [`rfmotion/data/utils.py`](rfmotion/data/utils.py) produces a
deliberately small batch. Samples are sorted by descending length and `motion` is zero-padded to the
longest sequence in the batch:

```python
{
    "text":   List[str],                  # length B
    "motion": FloatTensor[B, Tmax, 138],  # normalized CUSTOM138, float32
    "length": List[int],                  # true frame count per sample
    "key":    List[str],                  # event key, for traceability
}
```

Variants of the dataset add optional keys on top of these four: `verb` for verb-conditioned
training, and `source_motion` / `length_source` / `target_motion` / `length_target` /
`target_core_mask` when boundary conditioning is enabled. The four keys above are the ones the
plain text-to-motion path relies on.

## The 30-second version

MotionLab is kept only as a text-conditioned rectified-flow backbone. The custom dataloader reads
event segments from this paper's event bank, converts each segment from the 16-channel per-joint
cache into normalized 138D motion, and trains the text-conditioned denoiser directly in that
feature space. MotionLab's original HumanML3D dataset stack and evaluator stack are not used.
