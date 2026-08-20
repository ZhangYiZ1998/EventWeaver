# Provenance and third-party notices for `motionlab/rfmotion/`

This directory is **not** original work of this paper's authors. It is a vendored, modified
snapshot of the **MotionLab** codebase, adapted here to the CUSTOM138 feature space and to this
paper's event-structured training/inference pipeline.

Because this directory is vendored third-party code, the MIT license in the repository root
[`LICENSE`](../../LICENSE) **does not apply to it**. See "Applicable terms" below.

## Upstream

| Item | Value |
|---|---|
| Upstream project | MotionLab |
| Upstream repository | `https://github.com/MotionLab-Anonymous/MotionLab` |
| Snapshot scope | 187 tracked files under `motionlab/rfmotion/` (188 counting this `PROVENANCE.md`, which is not itself part of the snapshot) |
| Upstream commit | Not recorded. The snapshot was taken around 2026-03-13, judging by the file timestamps; the working copy it came from no longer carries git metadata. |
| Upstream license | See `LICENSE` in the upstream repository and honour its terms. |

## Modifications made by this paper's authors

The snapshot is not verbatim. The substantive changes are:

- Added the CUSTOM138 (138-dim) feature track alongside the original representations, including
  the `Custom138` dataset class and its collate/sampler paths under `rfmotion/data/`.
  (A parallel 242-dim track was explored during development and has been removed from this
  release; nothing in the paper depends on it.)
- Added this paper's model variants under `rfmotion/models/modeltype/` (the Event Baseline ① and
  FullSeq Baseline ③ configurations of `rfmotion_seperate`) and the associated denoiser
  architectures under `rfmotion/models/architectures/`.
- Added per-verb LoRA support used by the EXP5 experiment.
- Removed code paths not exercised by this paper's experiments (see the "Not included" note at
  the top of `motionlab/requirements.txt`).

Files that carry no third-party notice and are not listed below are either upstream MotionLab
code or this paper's additions; in both cases they are governed by the upstream license, not by
the repository-root MIT license.

## Third-party components carried in from further upstream

MotionLab itself vendors code from other projects. Those files retain their original copyright
headers, which are preserved verbatim in this snapshot. Do not strip them.

### Meta / Facebook (9 files)

Derived from PyTorch3D and related Facebook research code.

```
rfmotion/data/humanml/common/quaternion.py
rfmotion/models/architectures/motionclip/cross_attention.py
rfmotion/models/architectures/motionclip/position_encoding.py
rfmotion/models/architectures/motionclip/quaternion.py
rfmotion/models/architectures/motionclip/rotation_conversions.py
rfmotion/models/operator/cross_attention.py
rfmotion/models/operator/position_encoding.py
rfmotion/tools/geometry.py
rfmotion/utils/rotation_conversions.py
```

### HuggingFace / Stability AI — Apache-2.0 (2 files)

```
rfmotion/models/operator/attention_processor.py
rfmotion/models/operator/scheduling_flow_match_euler_discrete.py
```

### Max-Planck-Gesellschaft (MPG) — proprietary, license required (1 file)

```
rfmotion/utils/geometry.py
```

⚠️ **This file is not open source.** Its header states that MPG holds all proprietary rights and
that use without a valid MPG license agreement is prohibited. It is retained here only because
`matrix_of_angles` is on the live evaluation path (`rfmotion/models/metrics/compute.py`,
`rfmotion/transforms/joints2jfeats/rifke.py`).

**Before using this repository you must obtain your own license for the MPG/SMPL body-model
software from https://smpl.is.tue.mpg.de/ (contact: `ps-license@tuebingen.mpg.de`).** This is the
same requirement that applies to essentially all SMPL-based motion research code; this repository
grants you no rights to it.

A second MPG-licensed file (`rfmotion/transforms/joints2rots/prior.py`, part of a SMPLify-X
fitting utility) was present in the upstream snapshot but was **removed from this release**: it
was unreachable from every experiment in this paper, so carrying proprietary code with no
functional purpose was not justified.

## Applicable terms, in short

| Path | Governing terms |
|---|---|
| Repository root, `common/`, `docs/`, `mardm/motionlab_adapters/`, `molingo/motionlab_adapters/` | Root `LICENSE` (MIT), authors' own work |
| `common/data_utils/common/rotation_conversions.py` | Meta Platforms, Inc., BSD-style (PyTorch3D rotation utilities); its own file header, **not** the root MIT license |
| `motionlab/rfmotion/` | Upstream MotionLab license, **plus** the per-file third-party notices above |
| `motionlab/` outside `rfmotion/` | Root `LICENSE` (MIT), authors' own work |
| `mardm/upstream/`, `molingo/upstream/` | Their own upstream licenses (see each directory) |
