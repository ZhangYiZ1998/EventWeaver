# EventWeaver: Event-Structured Condition and Verification for Composable Text-to-Motion Generation — Code Release

*[中文版 / Chinese version: README_zh.md](README_zh.md)*

This repository accompanies the paper *EventWeaver: Event-Structured Condition and Verification
for Composable Text-to-Motion Generation*. It provides the complete code for the two-model
comparison in the paper: **① event baseline** (the event-level decomposed generation method
proposed in this paper) and **③ fullseq baseline** (the whole-sequence, single-shot generation
control), plus the comparison-experiment code against two third-party methods, MARDM and
MoLingo. Shared infrastructure (motion representation/normalization, the part-aware judge,
event extraction/semantic parsing, cross-model evaluation scripts) lives in `common/`.

> **Anonymity notice.** This is an anonymized release accompanying a paper under double-blind
> review. Author names, affiliations, acknowledgements, funding information and the authors'
> own infrastructure paths have been removed from the code, the documentation and the released
> checkpoints alike. Please do not attempt to deanonymize it. The real author list, the citation
> entry and the acknowledgements will be restored once the review concludes.

> An early third model variant, the *event-context* branch, was explored in the paper but was
> **abandoned and does not participate in the formal conclusions**. It has been removed from
> this repository; the corresponding training/inference scripts are not published.

## Directory layout

```
paper_code_release/
├── motionlab/       This paper's method: ① event baseline / ③ fullseq baseline
│                    Model architecture, training, inference, export, and evaluation scripts
│                    (SLURM submission scripts are tied to the authors' own cluster and are not
│                    published; the python entry point behind each is documented below)
├── mardm/
│   ├── upstream/            Original MARDM repository code (third-party, see its own LICENSE)
│   └── motionlab_adapters/  Export/inference/eval scripts written for this paper to compare
│                            against MARDM
├── molingo/
│   ├── upstream/            Original MoLingo repository code (third-party, see its own LICENSE,
│   │                        including an already-integrated inference script)
│   ├── motionlab_adapters/  Scripts written for this paper to compare against MoLingo
│   └── docs/                MoLingo-specific experiment records
├── common/          Infrastructure shared by all three model tracks (authored for this paper)
│   ├── judge_model/         Judge discriminator architecture (action / part-match scoring)
│   ├── data_utils/          Motion data processing, normalization, SMPL-related utilities
│   ├── event_processing/    Long-text event extraction, semantic parsing, chain-generation
│   │                        core logic
│   ├── exp_eval/            Cross-model evaluation / GT-construction scripts (demo20 GT
│   │                        construction, edit-experiment evaluation, etc.); these operate on
│   │                        each model's exported outputs and are model-agnostic, hence kept
│   │                        separate from the model-specific generation scripts under
│   │                        motionlab/mardm/molingo
│   └── configs/             Configs for the judge and other evaluation models
├── datasets/        Dataset directory (layout matches the relative paths in
│                    motionlab/configs/assets.yaml)
│   ├── event138_eval_pkg/   Unified retrieval evaluation package (current version:
│   │                        judge/MMDist/R@ evaluators + scripts)
│   ├── eval138_bundle/      Legacy retrieval evaluation package (still depended on by some
│   │                        historical pipelines; overlaps with event138_eval_pkg in function
│   │                        but uses different scripts)
│   │                        Both must sit directly under datasets/ (each script locates
│   │                        DATASETS_ROOT from its own __file__'s parent directory);
│   │                        checkpoints are covered in the download instructions below
│   └── ...                  Small split/statistics files ship with the repo; large feature
│                            caches are placeholder symlinks — see datasets/README.md
└── docs/experiments/  Supplementary experiment material for the paper: full method/pipeline/
                       results for EXP1-5
```

## Reproducing from scratch: full walkthrough

The steps below are ordered by dependency; each one includes a way to verify you got it right
before moving on.

### Step 0: Clone the repository

```bash
git clone <this-repository-url> paper_code_release
cd paper_code_release
```

### Step 1: Environment setup (three independent environments)

The three model codebases are independent and have different dependencies — **do not** share
one environment across them.

| Model | Environment file | How to create it |
|---|---|---|
| motionlab (① ③, this paper's method) | [`motionlab/requirements.txt`](motionlab/requirements.txt) | Python 3.10, CUDA 12.1. `conda create -n motionlab python=3.10 -y && conda activate motionlab && pip install -r motionlab/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121` |
| mardm | [`mardm/upstream/environment.yml`](mardm/upstream/environment.yml) | `conda env create -f mardm/upstream/environment.yml` |
| molingo | [`molingo/upstream/environment.yml`](molingo/upstream/environment.yml) | `conda env create -f molingo/upstream/environment.yml` |

Shared code under `common/` (judge, event processing, etc.) is imported and run inside the
motionlab environment. The `motionlab_adapters/` scripts for mardm/molingo also run inside their
own respective environments; they reuse selected utility functions from `common/` and
`motionlab/rfmotion/` via `sys.path` injection (no extra install needed — see the path-handling
code at the top of each adapter script).

The two evaluation packages under `datasets/` are meant to be usable on their own, so each
carries its own short dependency list —
[`datasets/eval138_bundle/requirements.txt`](datasets/eval138_bundle/requirements.txt) and
[`datasets/event138_eval_pkg/requirements.txt`](datasets/event138_eval_pkg/requirements.txt).
Both are subsets of the motionlab environment, so if you already have that, you need nothing
extra.

**Sanity check**: `python -c "import torch, pytorch_lightning, smplx, clip; print('ok')"` (in
the motionlab environment) should run without error.

### Step 2: External data (must be obtained separately; not redistributed here)

1. **HumanML3D**: download from the [official repository](https://github.com/EricGuo5513/HumanML3D)
   and preprocess per its instructions (including extracting the original 263-dim features) to
   obtain `HumanML3D/{new_joint_vecs,texts,...}` and the other standard artifacts.
2. **SMPL-X**: register and download `SMPLX_NEUTRAL.npz` from the
   [official site](https://smpl-x.is.tue.mpg.de/), and place it under `common/judge_model/`
   (the judge's part-aware forward kinematics depends on it; it has its own license and cannot
   be redistributed).

### Step 3: This paper's data assets (CUSTOM138 features + event annotations + checkpoints)

This paper re-extracted HumanML3D into a 138-dim per-event feature representation (22-joint
local 6D rotation + root channels), and built an event-boundary annotation bank over 74
supported verbs with a fixed split. These are required inputs for training/reproduction, and
they split into two groups with different licensing:

- The **annotations this paper authored** — the event cache, the CLIP text bank, and the
  action/event dictionaries — are released alongside the checkpoints and should be downloaded,
  not rebuilt.
- The **motion feature caches** are AMASS-derived and cannot be redistributed by anyone, us
  included, so they have to be regenerated locally. Use the fixed annotation bank above with
  them: the reproduction protocol depends on that bank, not on re-deriving the segmentation.

1. Following the table in [`datasets/README.md`](datasets/README.md), download the event cache
   (`motion_event_cache_{train,val,test}.json`, etc.), the CLIP text-encoding bank and the
   annotation dictionaries, and place them at the locations currently occupied by placeholder
   symlinks. (Download folder:
   https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx) Then regenerate the
   motion caches per "Regenerating the motion caches" in the same file.
2. Download the official checkpoints (① ③ generators, judge, root predictor, the two legacy
   evaluators, the single-leg laterality head) and place them at the corresponding
   "repository-relative path" listed in [`CHECKPOINTS.md`](CHECKPOINTS.md).
   (Download folder: https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx)
3. **Hash verification is required**:

   ```bash
   sha256sum -c CHECKPOINTS.sha256
   ```

   A hash mismatch means the checkpoint you obtained does not match the one used for this
   paper's experiments — **do not** use it for reproducing the reported numbers.

### Step 4: Run a minimal sanity check (recommended before going further)

First set up `PYTHONPATH` per the "Environment setup" section of
[`TRAINING_COMMANDS.md`](TRAINING_COMMANDS.md) and `cd` into `motionlab/`, then:

```bash
python export_custom138_testset_eval_npz.py \
  --experiment-dir experiments/rfmotion_seperate/custom138_text_baseline_2gpu \
  --config configs/config_rfmotion_custom138_text_baseline_2gpu.yaml \
  --checkpoint event_epoch=194.ckpt --prepend-subject "a person" --seed 42 --run-id 0
python ../common/event_processing/trainfile/tools/eval_event_level_judge_partmatch_current.py \
  --gen_roots experiments/rfmotion_seperate/custom138_text_baseline_2gpu
```

`--config` names the experiment yaml this checkpoint was trained from. Training also writes a
merged `config_*.yaml` snapshot into the experiment directory, and the entry points fall back to
that when `--config` is omitted; a clone only has the downloaded checkpoints, so pass it
explicitly. Every generation and export entry point takes the same pair of options
(`--config`, and `--config-assets` if your `assets.yaml` is not the one in `motionlab/configs/`).

The resulting A-score / PM-found should be close to the ① event baseline row reported in
§4.1 of [`docs/experiments/EXP1_event_generation.md`](docs/experiments/EXP1_event_generation.md)
(a single run naturally has some random variation). If the numbers are clearly off, the most
likely cause is a checkpoint/data version mismatch — go back to Step 3 and re-check the hashes.

### Step 5: Reproduce all experiments (EXP1-5)

For each experiment's full method, python entry points, command-line arguments, and every
number actually produced for this paper (judge + part-match, FID/MMDist/R@, 10-run mean ± std),
see the corresponding document below; training commands are also listed in
[`TRAINING_COMMANDS.md`](TRAINING_COMMANDS.md).

| Experiment | Content | Document |
|---|---|---|
| EXP1 | Event-level pure generation (local text → event clip) | [EXP1_event_generation.md](docs/experiments/EXP1_event_generation.md) |
| EXP2 | Long-text chain generation (full long text → full sequence) | [EXP2_longtext_generation.md](docs/experiments/EXP2_longtext_generation.md) |
| EXP3 | Parallel event generation (controlled upper/lower-body parallel generation; 18-pair + demo20 test sets) | [EXP3_parallel_events.md](docs/experiments/EXP3_parallel_events.md) |
| EXP4 | Long-text local editing | [EXP4_longtext_edit.md](docs/experiments/EXP4_longtext_edit.md) |
| EXP5 | New-verb LoRA learning (not yet frozen in the paper's main text; reference only) | [EXP5_newverb_lora.md](docs/experiments/EXP5_newverb_lora.md) |

### Step 6: MARDM / MoLingo comparison experiments

`mardm/upstream/` and `molingo/upstream/` are core-code snapshots of the corresponding original
repositories. Obtain their checkpoints from the original repositories
([MARDM](https://github.com/neu-vi/MARDM), CVPR 2025 /
[MoLingo](https://github.com/hynann/molingo), CVPR 2026). The versions this paper retrained on
CUSTOM138 are **not** part of this release: the paper's current main text does not list MARDM or
MoLingo as empirically-evaluated comparison baselines, so no official checkpoint is frozen for
them — see the "Coverage note" in [`CHECKPOINTS.md`](CHECKPOINTS.md). Running Step 6 therefore
means retraining them yourself with the configs under `motionlab/configs/`. The scripts under
`motionlab_adapters/` (e.g. `export_mardm_testset_eval_npz.py`,
`infer_mardm_freetext_chain_batch.py`) convert each model's generated output into the same
rotroot135 NPZ format, after which everything goes through the same evaluation entry points as
motionlab (Step 7).

Each model has a short pipeline map listing its entry points per experiment:
[`mardm/docs/MARDM_PIPELINE.md`](mardm/docs/MARDM_PIPELINE.md) and
[`molingo/docs/MOLINGO_PIPELINE.md`](molingo/docs/MOLINGO_PIPELINE.md).

### Step 7: Evaluation protocol (read before reproducing any numbers)

All models' generated results are evaluated through a single unified path:
`datasets/event138_eval_pkg/scripts/` (or, for some historical pipelines,
`datasets/eval138_bundle/scripts/`) — judge + part-match go through `common/judge_model/`,
MMDist/R@ go through event138_eval_pkg/eval138_bundle — so results stay comparable across
models.

The paper's formal, main-text conclusions use the following fixed evaluation protocol (these
constants are hard-coded in the scripts; **do not change them when reproducing**, or the
resulting numbers will no longer be comparable to the paper's tables):

- **Motion representation**: 22-joint local 6D rotation carries the semantic content; the flow
  model is trained on the full 138-dim vector; the final root trajectory is recovered by
  RootMotionPredictorV3 and overwrites the root channels of the generated output.
- **Event scope**: only the 74 supported verbs, with a fixed train/val/test split; the training
  set allows mirror augmentation, validation/test do not.
- **Judge localization**: always the stage-2 consolidated judge checkpoint; part-activation
  threshold **0.4**, max gap merge **10 frames**, minimum segment **10 frames**, macro merge
  enabled; after locating the core segment, extend **20 frames** forward and backward.
- **Part match**: single-hand uses the six-part temporal-mean-max rule; both-hands/both-legs use
  a bilateral-peak-plus-non-target-competition rule; single-leg uses a fixed laterality head,
  only for `kick/hop/jump`.
- **Long text**: first parse clean, supported text events, then re-localize each event on the
  full generated motion; a missing window contributes 0 to A and is handled as
  missing-as-zero for P, with coverage reported separately.

See §5 of the paper for the exact formulas; each evaluation script's specific interface/
arguments are documented in the corresponding experiment doc.

## How to run each model (quick reference)

- **motionlab/**: training via `train.py` (① baseline / ③ fullseq, selected by config) /
  `train_stage2_verb_lora.py` (EXP5 LoRA); inference via `infer_custom138_*.py`; exporting
  generated results into evaluation format via `export_*.py`; evaluation via `eval_*.py`. Full
  method and per-experiment commands are in `docs/experiments/`.
- **mardm/**, **molingo/**: `upstream/` holds the original training/inference entry points
  (e.g. `train_MARDM.py`, `generate_molingo.py`); `motionlab_adapters/` holds the adapter
  scripts written for this paper to produce a comparable result format (rotroot135 NPZ).
- **Evaluation**: see Step 7 above.
- **Looking at motion rather than scoring it**: [`tools/README.md`](tools/README.md) documents the
  batch qualitative toolkit — motion rendering, mesh comparison bundles, clip composition and the
  figure scripts — behind one command-line contract (`--bank NAME=PATH`, a single `--out-dir`,
  `--dry-run`, `--json`, documented exit codes), with [`tools/TOOLS.json`](tools/TOOLS.json) as its
  machine-readable index. [`docs/qualitative_tools.md`](docs/qualitative_tools.md) additionally
  indexes the interactive browser viewers, which stay next to the code that produced them.
- **EXP2 chain-generation pipeline walkthrough**:
  [`motionlab/docs/freetext_chain_generation.md`](motionlab/docs/freetext_chain_generation.md)
  explains the full data flow from long text → event planning → per-chunk chain generation →
  stitching.
- **Why CUSTOM138 instead of MotionLab's original features**:
  [`motionlab/CUSTOM138_RATIONALE.md`](motionlab/CUSTOM138_RATIONALE.md) gives the exact 138D
  per-frame layout and where it is derived, explains why this paper does not use MotionLab's
  original data pipeline or evaluation stack, and describes what is actually trained end to end
  (text encoder, denoiser, flow scheduler and loss) plus the dataloader's batch contract.

## Experiment results

The complete two-model × five-experiment methods, pipelines, and result numbers are in
[`docs/experiments/`](docs/experiments/README.md).

## Known limitations

- The motion feature caches (`single_motion/`, `single_motionnew/`, ~122GB together) are not
  distributed with this release and cannot be: they are SMPL motion derived from AMASS, whose
  distribution policy is also why HumanML3D itself ships no motion data. They have to be
  regenerated locally, and only the second of the two conversion stages ships as a runnable
  script -- the first depends on the AMASS download and on SMPL model files we cannot
  redistribute. See "Regenerating the motion caches" in
  [`datasets/README.md`](datasets/README.md). Everything else Steps 3-6 need -- checkpoints,
  event cache, CLIP text bank, annotation dictionaries -- is downloadable.
- The judge model's two-stage training code is not in this repository (the authors will provide
  it separately later) — only its official checkpoint and application-side inference code are
  included here. Likewise, RootMotionPredictorV3, the duration allocator, the two legacy
  evaluators, and the single-leg laterality head are all provided as application-side code only;
  see §3 of [`TRAINING_COMMANDS.md`](TRAINING_COMMANDS.md) for details.
- SLURM submission scripts are tied to the authors' own cluster environment (partition names,
  account, conda paths, etc.) and are not published; users should write their own submission
  scripts for their cluster/environment. Each underlying python entry point, with its full
  command-line arguments, is already documented in `TRAINING_COMMANDS.md` and
  `docs/experiments/`.

## License

This repository mixes the authors' own code with vendored third-party code. The terms differ
per directory — please check before reuse.

| Path | Terms |
|---|---|
| `common/`, `docs/`, `mardm/motionlab_adapters/`, `molingo/motionlab_adapters/`, and `motionlab/` **excluding** `motionlab/rfmotion/` | [LICENSE](LICENSE) (MIT), the authors' own code |
| `common/data_utils/common/rotation_conversions.py` | Meta Platforms, Inc., BSD-style (the PyTorch3D rotation utilities). Its own file header governs it, **not** this repository's MIT license. |
| `motionlab/rfmotion/` | Vendored, modified snapshot of the **MotionLab** project; governed by its upstream license, **not** by this repository's MIT license. See [`motionlab/rfmotion/PROVENANCE.md`](motionlab/rfmotion/PROVENANCE.md). |
| `mardm/upstream/` | Upstream MARDM's own terms (MIT) — see [`mardm/upstream/LICENSE.txt`](mardm/upstream/LICENSE.txt). Carried unmodified, verified by diffing against a clean checkout of the recorded commit; see [`mardm/upstream/PROVENANCE.md`](mardm/upstream/PROVENANCE.md). This paper's integration lives entirely in `mardm/motionlab_adapters/`. |
| `molingo/upstream/` | Upstream MoLingo's own terms (Apache-2.0) — see [`molingo/upstream/LICENSE`](molingo/upstream/LICENSE). This snapshot **was modified** to accept this paper's 138-dim representation; the changed and added files are listed in [`molingo/upstream/MODIFICATIONS.md`](molingo/upstream/MODIFICATIONS.md), as Apache-2.0 §4(b) requires. |

⚠️ **SMPL / MPG components require your own license.** `motionlab/rfmotion/utils/geometry.py`
carries a Max-Planck-Gesellschaft proprietary notice and is on the evaluation path. As with
essentially all SMPL-based motion research code, you must obtain your own license from
https://smpl.is.tue.mpg.de/ before use. This repository grants you no rights to it. Full
file-level breakdown of all third-party notices (Meta/Facebook, HuggingFace/Stability AI,
MPG) is in [`motionlab/rfmotion/PROVENANCE.md`](motionlab/rfmotion/PROVENANCE.md).

## Citation

A BibTeX citation will be added here once the paper is accepted (withheld during double-blind
review to avoid revealing author identity).
