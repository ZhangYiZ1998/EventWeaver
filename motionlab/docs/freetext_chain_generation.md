# Long-Text Chain Motion Generation: Complete Pipeline Description

*[中文版 / Chinese version: freetext_chain_generation_zh.md](freetext_chain_generation_zh.md)*

Script entry point: `motionlab/infer_custom138_freetext_chain_batch.py`
Single-sample entry point: `motionlab/infer_custom138_freetext_chain.py`

---

## Overview

Given a piece of free text containing multiple action verbs (e.g. `"A person waves their right
hand, then walks forward, then sits down."`), the system automatically decomposes it into several
**motion events**, predicts a duration for each event, then uses a diffusion model to
**chain-generate chunk by chunk**, finally stitching the results into one continuous full-body
motion sequence.

```
Input text
   │
   ├─ [Step 1] Event Planning
   │        parse verbs → allocate durations → assemble into chunks
   │
   ├─ [Step 2] Round-based generation loop
   │       ┌── Round 0: pure generation (unconditional, the first segment)
   │       └── Round 1,2,… : inpainting (prefixed by the previous segment's tail frames)
   │
   ├─ [Step 3] Post-processing (run immediately after each round completes)
   │        boundary smoothing → temporal smoothing → root trajectory reconstruction
   │
   ├─ [Step 4] Parallel-chunk fusion (if a "while" clause is present)
   │        the generation results for different body parts are blended into one segment
   │
   └─ [Step 5] Global chain stitching
            rigid-body alignment → drop duplicate prefix frames → output chain_sequence.npz
```

---

## Step 1: Event Planning

**Script:** `common/event_processing/event_sequence_plan.py`
**Function:** `build_event_sequence_plan(text, ...)`

### 1.1 Text parsing

A rule-based parser (`parse_motion_text_events`) extracts a list of events from the text; each
event contains:
- `verb`: the action verb (e.g. `wave`, `walk`, `sit`)
- `local_text`: the descriptive clause for that event (e.g. `"wave their right hand"`)
- `modifier_text`: the modifier words beyond the verb (e.g. `"their right hand"`)
- `relation_to_prev`: the temporal relation to the previous event (`"then"`, `"while"`, etc.)

Multiple events with a `"while"` relation are grouped into the same **chunk** (a parallel chunk);
every other event occupies its own chunk (a serial chunk).

### 1.2 Duration allocation

Prediction happens in two layers:

| Layer | Model | Input | Output |
|------|------|------|------|
| Global | `TextTotalDuraPredictor` | The complete text | Total frame count `total_frames` (30fps) |
| Per event | `EventDuraV2Predictor` | `local_text` + global proportion | Frame count `num_frames` for that event |

The sum of each event's frame count is scaled proportionally to align with `total_frames`, and
each event is guaranteed at least 20 frames (0.67 seconds).

By default, **no transition frames are inserted** between chunks (`--min-gap-frames 0`); any gap
that does exist is folded into the preceding chunk.

### 1.3 Output structure (event_plan)

Each chunk looks like:
```json
{
  "chunk_id": 0,
  "mode": "serial",           // "serial" or "parallel"
  "chunk_dura": 68,           // total frames for this chunk (30fps)
  "events": [
    {
      "plan_index": 0,
      "verb": "wave",
      "local_text": "wave their right hand",
      "num_frames": 68
    }
  ]
}
```

A parallel chunk (from a `"while"` clause) has `mode` = `"parallel"`, and its `events` list
contains 2 or more events, but there is only a single `chunk_dura` (the events share the
duration).

---

## Step 2: Round-based generation loop

**Script:** `infer_custom138_freetext_chain_batch.py`
**Core function:** `_run_diffusion_round`

The whole generation process advances in units of **rounds**. Each round corresponds to one
chunk, processing that chunk's sub-event for every sample in the batch.

### Round 0: pure diffusion generation

The first chunk has no historical context, so it directly performs **unconditional
text-guided generation**:

```python
batch = {
    "text":   ["wave their right hand"],  # text condition
    "motion": zeros(1, N, 138),           # only provides the shape, content is ignored
    "length": [N],                        # target frame count
    "verb":   ["wave"]                    # used for Stage 2 LoRA routing (if any)
}
output = generate_text_features_batch(model, batch)
# → output["inpaint_features"]: (1, N, 138) normalized features
```

### Rounds 1, 2, …: inpainting continuation generation

Starting from Round 1, every generation is prefixed by **the last 8 frames of the previous
chunk** as a "boundary prefix," and motion continuity is enforced via the inpainting mechanism:

```python
batch = {
    "text":          ["walk forward slowly"],
    "source_motion": tail_features,    # (1, 8, 138) prefix frames, root position already zeroed
    "length_source": [8],
    "motion":        zeros(1, N, 138),
    "length":        [N],
    "verb":          ["walk"]
}
output = generate_text_inpaint_features_batch(model, batch)
# → output["inpaint_features"]: (1, 8+N, 138), the first 8 frames are the prefix
```

**The inpainting mechanism (inside the diffusion model):**
At every denoising step, the velocity of the (known) prefix frames is directly substituted into
the corresponding positions of the noise tensor (`_build_prefix_inpaint_velocity`), forcing the
first 8 frames of the generation result to match the prefix exactly. This is independent of
whether `USE_BOUNDARY_CONDITION` was enabled during training — it is implemented purely on the
inference side.

### Extraction and alignment of the tail-frame prefix

Once the previous chunk finishes generating, its last 8 frames are immediately extracted as the
prefix for the next chunk (`_extract_aligned_generated_tail_source`):

1. Slice the last 8 frames: `tail = edited_features[-8:]` (in normalized feature space)
2. **Zero out the root position**: set the tail's frame 0 as the origin for the root position,
   with subsequent frames expressed as relative displacement

This step ensures that different chunks are generated independently in their own local coordinate
systems, with global position unified in Step 5.

### Batched parallel processing (multiple samples)

During batch inference, the sub-events of all samples at the same round are merged into one large
batch and fed into the diffusion model (up to `--max-diffusion-batch 32`), calling the model only
once, greatly improving efficiency. Samples with fewer chunks than the maximum are padded with
dummy events (verb=`"walk"`, result discarded) to reach the same batch size.

---

## Step 3: Post-processing (run after each round)

Function: `_post_process_round`

Once each chunk finishes generating, its features go through three processing steps:

### 3.1 Boundary smoothing (`_smooth_inpaint_boundary`)

Inpainted generation results sometimes have a discontinuity at the junction of the prefix frames
and the newly generated frames (at frame 8). A **linear decay smoothing** (12-frame window) is
applied to the rot6d channels near that frame, eliminating the seam artifact.

### 3.2 Temporal smoothing (`smooth_temporal_features`)

**Moving-average smoothing** (9-frame window, 1 pass) is applied to the whole feature sequence,
eliminating high-frequency jitter and making the motion flow more smoothly.

### 3.3 Root trajectory reconstruction (Root Predictor V3)

The root position directly predicted by the diffusion model (`features[132:135]`) is sometimes
not physically plausible enough (e.g. drift, jitter). `root_predictor_v3` is an independent
lightweight network that takes the rot6d sequence as input and re-predicts a more accurate root
trajectory, replacing the root position channel in the original features.

After the replacement, the root position of the prefix frames (frames 0-7) is **forcibly
restored** to the original prefix value, guaranteeing exact matching at the boundary.

---

## Step 4: Parallel-chunk fusion (`_blend_parallel_features`)

Executed only when `chunk_mode == "parallel"` (a chunk containing "while").

For multiple events generated independently within the same chunk (e.g. "wave right hand while
walking forward"), the features are stitched together by body part:

| Body part | Joint indices (SMPL) | Feature channels (138D rot6d) |
|----------|-----------------|----------------------|
| `spine`  | 0,3,6,9,12,15   | 0-5, 18-23, 36-41, 54-59, 72-77, 90-95 |
| `lhand`  | 14,17,19,21     | 84-89, 102-107, 114-119, 126-131       |
| `rhand`  | 13,16,18,20     | 78-83, 96-101, 108-113, 120-125        |
| `lower`  | 1,2,4,5,7,8,10,11 | 6-17, 24-35, 42-53, 60-71            |
| root     | —               | 132-137 (root_pos + root_vel)         |

> **Note on naming convention:** `lhand`/`rhand` are from the viewer's perspective (viewer-left/
> right), not anatomical left/right.
> `lhand` corresponds to SMPL's r_collar/r_shoulder/r_elbow/r_wrist (joints 14,17,19,21).
> `rhand` corresponds to SMPL's l_collar/l_shoulder/l_elbow/l_wrist (joints 13,16,18,20).

**Fusion rule:**
1. The generation result of the event containing `lower` serves as the base (supplying spine,
   lower body, root).
2. Other events contribute only their `active_parts`-corresponding channels (e.g. "wave right
   hand" contributes only the 6 channels of `rhand`).
3. If there is no `lower` event, the first event serves as the base.
4. The fused result becomes this chunk's output, and its tail frames continue to serve as the
   prefix for the next chunk.

---

## Step 5: Global chain stitching (`_update_chain_state`)

Once each chunk has been generated and post-processed, it needs to be appended to the global-
coordinate motion chain.

### 5.1 Local coordinates → global coordinates (rigid-body transform)

The chunk's generation result is in a **local coordinate system** (root position with its own
frame 0 as origin). To connect it to the previous chunk, a rigid-body transform (rotation +
translation) must be computed to place the current chunk at its global position:

- **Translation `attach_trans`:** the global root position, in the previous chunk's global
  frame, at the location that overlaps the prefix (i.e. the global root position at the previous
  chunk's `−source_length`-th frame from the end).
- **Rotation `attach_rot`:** the previous chunk's global root orientation at its end, multiplied
  by the inverse of the current chunk's frame-0 root orientation, yielding the alignment matrix.

```
attach_rot   = prev_root_rot[anchor_frame] × current_root_rot[0]ᵀ
attach_trans = prev_global_joints[anchor_frame, joint_0, :]
```

This transform is applied to all of the current chunk's joint coordinates, yielding global joint
coordinates.

### 5.2 Chain stitching (deduplicating prefix frames)

The global joint sequence is appended to the overall chain as follows:

```
chain_combined_joints = [
    all N₀ frames of chunk_0,
    inpaint_features[8:] of chunk_1 (dropping the 8-frame prefix, keeping the N₁ newly-generated frames),
    inpaint_features[8:] of chunk_2 (keeping the N₂ newly-generated frames),
    …
]
```

**Total frame count = Σ(chunk_dura) = N₀ + N₁ + N₂ + …**

For chunk k (k>0), `inpaint_features` has shape **(8 + Nₖ, 138)**: the first 8 frames are the
copied prefix (skipped during assembly), and the last Nₖ frames are newly-generated content
(counted toward the total length). The prefix frames never reduce the total frame count.

The 138D feature sequence undergoes the same deduplication operation via
`_assemble_chain_features_138d`.

---

## Output: chain_sequence.npz

| Field | Shape | Description |
|------|------|------|
| `chain_features_138d` | (T, 138) float32 | Denormalized features: [0:132]=rot6d, [132:135]=root_pos (relative to frame 0), [135:138]=root_vel |
| `chain_joints` | (T, 22, 3) float32 | Global-coordinate joint positions (22 SMPL joints, XYZ) |
| `event_source_lengths` | int32 array | Number of prefix frames per chunk (0 for chunk 0, 8 for the rest) |

The eval npz used for batch evaluation (`test_chain_run{N}.npz`) has key format `{name}::txt00`,
with value `(T, 135)` float32 (root_vel removed, root_pos already relative to frame 0).

---

## Numeric example

Input text: `"A person first waves their right hand then walks forward slowly."`

| chunk | mode | verb | frames | generation method |
|-------|------|------|------|----------|
| 0 | serial | wave | 68 frames (2.3s) | pure generation |
| 1 | serial | walk | 71 frames (2.4s) | inpaint (8-frame prefix from chunk 0's tail) |

Output:
- `chain_features_138d`: (139, 138) ← 68 + 71 = 139
- `chain_joints`: (139, 22, 3)
- `event_source_lengths`: [0, 8]

> chunk 1's `inpaint_features` has shape (79, 138) (= 8 prefix frames + 71 newly-generated
> frames). During assembly, the 8 prefix frames are skipped and the 71 newly-generated frames are
> kept, so **total frame count = Σ chunk_dura = 68 + 71 = 139** — the prefix does not reduce the
> total frame count.

---

## Related file index

```
motionlab/
  infer_custom138_freetext_chain_batch.py   ← main batch chain-generation script
  infer_custom138_freetext_chain.py         ← single-sample version
  infer_custom138_examples.py               ← diffusion generation functions, tail extraction, root reconstruction
  infer_custom138_event_chain.py            ← chain assembly, boundary smoothing, parallel fusion

datasets/
  common/event_processing/event_sequence_plan.py            ← event planning (parsing + duration prediction)
  common/event_processing/data/motion_event_parser.py       ← parses text into an event list
  common/event_processing/models/text_total_dura_predictor.py
  common/event_processing/models/event_dura_v2_predictor.py
  common/datautil.py                        ← animation_multi (MP4 rendering)
```
