# Dataset Directory Notes

*[中文版 / Chinese version: README_zh.md](README_zh.md)*

This directory's structure matches the relative paths in the `CUSTOM138` data config in
`motionlab/configs/assets.yaml` (the `../datasets/...` paths inside `assets.yaml` point to this
directory), so **no script paths need to be changed** — you only need to fill the symlinked
locations with the real data as described below to make everything runnable.

## Evaluation packages: event138_eval_pkg / eval138_bundle

`event138_eval_pkg/` (new version) and `eval138_bundle/` (old version) are two sets of FID/MMDist/
R@ retrieval evaluation code. **Both internally use
`Path(__file__).resolve().parent.parent` to automatically treat their own parent directory as
`DATASETS_ROOT`**, so they must be kept at the `datasets/` level and not moved into `common/` or
another directory (an earlier repo reorganization mistakenly moved one under `common/`, which
mis-computed `DATASETS_ROOT` — this has been fixed).

- New scripts (`motionlab/export_*.py`, `common/event138_eval_pkg/...` and other currently-
  maintained paths) use `event138_eval_pkg/`
- Some historical evaluation flows (the legacy-metric evaluations for EXP1/EXP2/EXP5; the
  original authors' own SLURM submission scripts were not published with this repository) still
  call `eval138_bundle/scripts/eval_ab_chain_event138.py` directly, etc. The core files under
  both packages' `lib/` (`flexible_clip_evaluator.py`, `extract_chain_embeddings.py`,
  `metrics.py`) have identical content, but the scripts under `scripts/` differ in naming and
  coverage and are not strict drop-in replacements for each other, so both are kept
- Both packages' `checkpoints/` are symlink placeholders — see the `checkpoints/README.md` in
  each directory

## Real files already provided with the repository (small in size, our own splits/statistics)

- `HumanML3D/split/*.txt`: train/val/test split ID lists, including the `event74_stratified`
  (stratified sampling by 74 event verb classes) and `humanml_usable` (subset usable for event
  extraction) variants
- `HumanML3D/split_eventcache_raw30_v3/*.npy`: mean/variance statistics for event-aligned start
  frames
- `HumanML3D/{mean,std,mean_new,std_new,mean_b_legacy16,std_b_legacy16,mean_vec,std_vec}.npy`:
  normalization statistics for each feature version
- `custom138/{Mean,Std}.npy`: normalization statistics for CUSTOM138 (138-dim event features)
- `custom138/canonical_ids_v2.jsonl`: the frozen 1,934-name canonical order EXP2 conditions
  on. Both arms read it, which is what makes their per-sample outputs comparable
- `custom138/edit_pairs_v5.json`: the 97 replacement pairs EXP4 is evaluated on, with the
  source/target motion ids, the replaced segment bounds and the part-match eligibility of
  each pair. It carries HumanML3D caption text, which its authors distribute themselves
  under MIT, so it is redistributed here rather than left to be rebuilt
- `animation/newproj/motion_event_cache_raw30_v3/{split_report_verb74_stratified,verb_whitelist_ge100_plus_selected_50_100,mirror_train_augmentation_report,target_verb_reextract_report}.json`:
  process reports for event extraction/verb whitelisting/mirror augmentation, etc.

## Content to be downloaded and placed yourself (symlink placeholders, see the corresponding locations)

The following are all local-development symlinks (pointing to absolute cluster paths), already
excluded via `.gitignore` — **after cloning this repository, these locations will be empty/
broken**, and you need to download the real data per the instructions below and place it at the
same-named location:

| Path | Content | Source and size |
|---|---|---|
| `HumanML3D/single_motion/` | Legacy per-joint **motion18** cache, `(T, 52, 18)` float64, laid out as `[pos(3), vel(3), rot6d(6), rot6d_vel(6)]` per joint. Used as `MOTION_ROOT` by the two legacy evaluators | Derived from [HumanML3D](https://github.com/EricGuo5513/HumanML3D) by this paper, ~84GB. **Not redistributable**: it is SMPL motion derived from AMASS, and the AMASS distribution policy is the reason HumanML3D itself ships no motion data either. Regenerate it yourself, see below |
| `HumanML3D/single_motionnew/` | Per-joint **motion16** cache, `(T, 52, 16)` float32, laid out as `[pos(3), vel(3), rot6d(6), aligned_rel_xz(2), aligned_rel_xz_vel(2)]` per joint, i.e. `MOTION_ROOT` in `assets.yaml`. This is the cache the paper's models train and evaluate on. Note that the 138-dim CUSTOM138 vector is **never stored on disk** -- it is derived per sample in the dataloader, see below | Derived from `single_motion/` by this paper, ~38GB. **Not redistributable** for the same AMASS reason. Regenerate it with the shipped converter, see below |
| `HumanML3D/texts/` | HumanML3D's official text descriptions | Ships as `HumanML3D/texts.zip` in the official repository (MIT); take it from there rather than from here |
| `HumanML3D/actdisdata.pkl`, `action_dic.pkl`, `traindis5_dic.pkl`, `traindis_dic.pkl` | Action/event annotation dictionaries (relied on by the judge model, event_processing scripts in multiple places) | Extracted by this paper, ~11MB in total. They hold only verb lemmas, HumanML3D motion ids, frame segments and body-part group vectors -- no caption text -- so they are redistributed here: `annotation_dicts/` in the [download folder](https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx) |
| `animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_{train,val,test}.json` and the `_sempart` variants | This paper's core event-boundary annotation cache (each motion's event segmentation/time boundaries), i.e. `EVENT_CACHE_TRAIN/VAL/TEST` in `assets.yaml` | Extracted by this paper, ~310MB together with the CLIP banks on the next line: `event_cache/` in the [download folder](https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx) |
| `animation/newproj/motion_event_cache_raw30_v3/{local,modifier}_text_clip_bank_vitl14_336.pt` | CLIP ViT-L/14-336 encoding cache for event text fragments | Generated by CLIP-encoding the event cache's text fragments; same `event_cache/` download folder |

After downloading/generating, simply replace the same-named symlink locations with the real files
or directories — no script path configuration needs to change.

### Where each downloaded file goes

The [download folder](https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx)
holds the data assets in two subfolders next to the checkpoint subfolders documented in
[`CHECKPOINTS.md`](../CHECKPOINTS.md). Every file keeps its name, so placement is a plain copy:

| Downloaded file | Place at (repository-relative) |
|---|---|
| `event_cache/motion_event_cache_{train,val,test}.json` | `datasets/animation/newproj/motion_event_cache_raw30_v3/` |
| `event_cache/motion_event_cache_{train,val,test}_sempart.json` | `datasets/animation/newproj/motion_event_cache_raw30_v3/` |
| `event_cache/{local,modifier}_text_clip_bank_vitl14_336.pt` | `datasets/animation/newproj/motion_event_cache_raw30_v3/` |
| `annotation_dicts/{actdisdata,action_dic,traindis_dic,traindis5_dic}.pkl` | `datasets/HumanML3D/` |

Verify the download the same way as for checkpoints, from the repository root:

```bash
sha256sum -c DATA_ASSETS.sha256
```

### Regenerating the motion caches

The two motion caches cannot be redistributed, so they have to be rebuilt locally. The chain has
three stages, and only the middle one is specific to this paper:

**Stage 0 — HumanML3D → `single_motion/` (motion18).** Run the official HumanML3D preprocessing
(`raw_pose_processing.ipynb` and the notebooks that follow) to obtain the AMASS-derived SMPL
parameters, then build the per-joint motion18 layout with `split_motion()` in
[`common/data_utils/common/datautil.py`](../common/data_utils/common/datautil.py), which takes root
translation `[B, T, 3]` plus 22-joint rot6d `[B, T, 132]` and a SMPL body model and returns
`[B, T, J, 18]`. **No batch driver for this stage ships with this repository** — it depends on the
AMASS download and on SMPL model files that we cannot redistribute, so we do not publish a script
we cannot let you run end to end. The function above is the exact conversion the paper used.

**Stage 1 — `single_motion/` → `single_motionnew/` (motion16).** This one does ship:

```bash
python common/event_processing/trainfile/tools/build_single_motionnew_cache.py \
    --src datasets/HumanML3D/single_motion \
    --out datasets/HumanML3D/single_motionnew
```

It calls the same `motion18_to_motion16` the evaluation package uses, so the regenerated cache
cannot drift from the evaluator's notion of motion16. Spot-checked against the authors' own cache,
it reproduces it to float32 rounding (max absolute difference ~1.8e-07).

**Stage 2 — motion16 → CUSTOM138.** Nothing to run: `_motion16_to_138` in
[`motionlab/rfmotion/data/Custom138.py`](../motionlab/rfmotion/data/Custom138.py) derives the
138-dim vector inside the dataloader as `[22x6 rot6d (132) | root_pos (3) | root_vel (3)]`.

## Internal structural aliases (`datasets/{newproj,common,models,data,evalutil}`)

These 5 are **internal repository structural symlinks** (not external data requiring download),
already tracked and committed to the repository (not in `.gitignore`):

```
datasets/newproj   -> ../common/event_processing
datasets/common    -> ../common/data_utils/common
datasets/models    -> ../common/judge_model
datasets/data      -> ../common/data_utils/data
datasets/evalutil  -> ../common/data_utils/evalutil
```

Reason: during the repository reorganization, the original cluster's **sibling-level**
`datasets/{newproj,common,models,data,evalutil}` directories were each recategorized into
different subdirectories under `common/`, but roughly 150 files inside `common/event_processing/`
use absolute imports (`from newproj.xxx`, `from common.xxx`, `from models.xxx`, `from data.xxx`),
and these import styles require the corresponding directory to still be a direct child of
`datasets/`. Rather than modifying this already-verified internal code, symlinks were used to
restore the original sibling-level structure under `datasets/`, so the scripts can `import`
correctly without any changes.

Similarly, `motionlab/datasets/custom138`, `common/judge_model/SMPLX_NEUTRAL.npz`, and
`datasets/checkpoints/newproj/root_predictor_v{1,3}_*/`,
`datasets/mean_std/{global_mean,global_std}.npy` are also local-development symlinks (already in
`.gitignore`): some core scripts (e.g. `infer_custom138_examples.py`) have path constants
hardcoded as specific subpaths relative to `DATASETS_ROOT`, rather than simply relative to the
newly-named `common/judge_model/checkpoints/`, so these checkpoints are reachable in the
repository via two different relative paths (the same underlying real file).

## Notes

- `HumanML3D/split/backup_before_event74_stratified_*/`, various `_tmp_*`, and
  `*_before_*backup*.npy` are historical debugging leftovers and are not included.
- MARDM's and MoLingo's data interfaces are documented separately under their respective
  `motionlab_adapters/` and `upstream/` directories.
