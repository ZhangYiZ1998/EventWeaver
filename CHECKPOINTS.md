# Official Checkpoint Manifest and Hash Verification

*[中文版 / Chinese version: CHECKPOINTS_zh.md](CHECKPOINTS_zh.md)*

This file corresponds to the paper's Appendix B.3 requirement: "hashes or unique version
identifiers for all official checkpoints." The purpose, corresponding experiment, and
**SHA256** hash of each checkpoint are listed below, so integrity can be verified after
download/copy (either with `sha256sum -c` or by manual comparison).

**Usage note**: checkpoint files are too large to live in this repository's git history, so
they are distributed separately:

  https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx

That folder groups the checkpoints by role; the table below maps each downloaded file to the
path it belongs at. After downloading, verify the hash against this file first to confirm you
have the exact version used in this paper's experiments, then place it at the corresponding
"repository-relative path".

## Where each downloaded file goes

| In the download folder | Repository-relative path |
|---|---|
| `motionlab/event_epoch=194.ckpt` | `motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/checkpoints/event_epoch=194.ckpt` |
| `motionlab/fullseq_epoch=844.ckpt` | `motionlab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/checkpoints/fullseq_epoch=844.ckpt` |
| `judge/judge_stage2_consolidated.ckpt` | `common/judge_model/checkpoints/judge_stage2_consolidated.ckpt` |
| `root_predictor/best.ckpt` | `datasets/checkpoints/newproj/root_predictor_v3_jointspace_legacy16_bs256_20260528/best.ckpt` |
| `duration_predictor/total_best.ckpt` | `datasets/checkpoints/newproj/text_total_dura_predictor_raw30/total_best.ckpt` |
| `duration_predictor/event_best.ckpt` | `datasets/checkpoints/newproj/event_dura_v2_predictor_raw30/event_best.ckpt` |
| `Single-leg_regression/single_leg_head.pt` | `datasets/checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey/single_leg_head.pt` |
| `Single-leg_binary/leg_laterality_heads.pt` | `datasets/checkpoints/actdis/leg_laterality_head_v1/leg_laterality_heads.pt` |
| `Legacy_metric_evaluator/longpair_eval.ckpt` | `datasets/eval138_bundle/checkpoints/longpair138_norm/longpair_eval.ckpt` **and** `datasets/event138_eval_pkg/checkpoints/longpair138_norm/longpair_eval.ckpt` |
| `Legacy_metric_evaluator/eventpair_eval.ckpt` | `datasets/eval138_bundle/checkpoints/event138_singleevent/eventpair_eval.ckpt` **and** `datasets/event138_eval_pkg/checkpoints/event138_singleevent/eventpair_eval.ckpt` |

The two evaluator files are each needed in two places: the two evaluation packages are designed
to run independently, and hold byte-identical copies. Place the same file in both, or symlink
one to the other.

## How to verify

```bash
sha256sum -c CHECKPOINTS.sha256   # see the machine-readable version at the end of this file
# or check one file at a time:
sha256sum <downloaded-file> | cut -d' ' -f1
# and compare against the table below
```

## Checkpoint manifest

| Purpose | Corresponding experiment/module | Repository-relative path | SHA256 |
|---|---|---|---|
| Event Baseline ① generator (epoch=194) | §3.5 base generator / EXP1-4 | `motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/checkpoints/event_epoch=194.ckpt` | `57235a144815b69f1b970cacaeb919167b44ab54108c19c6433855cd337fb241` |
| FullSeq Baseline ③ generator (epoch=844) | §3.5 base generator / EXP1-4 | `motionlab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/checkpoints/fullseq_epoch=844.ckpt` | `03de9ea033f3569f28e3b3d44a6ce5a2fe92fda5242b862776fb299e7fed9030` |
| RootMotionPredictorV3 | §3.2.4 root trajectory recovery; shared by all generation/export scripts | `datasets/checkpoints/newproj/root_predictor_v3_jointspace_legacy16_bs256_20260528/best.ckpt` | `32a7a6bbd8be19928a51cac7ebf9fa1990c1fe08428ebba41446140bb6ba68a7` |
| Total-duration predictor (text -> total duration) | EXP2 free-text chain generation; consumed by `infer_custom138_freetext_chain.py` and MoLingo's EXP2 chain entry point | `datasets/checkpoints/newproj/text_total_dura_predictor_raw30/total_best.ckpt` | `c1150ad5d251113e6d2c98efa5a6830418351f1ac2c601dae27d2c5082327518` |
| Per-event duration predictor v2 | EXP2 free-text chain generation; same two consumers as above | `datasets/checkpoints/newproj/event_dura_v2_predictor_raw30/event_best.ckpt` | `5659ab5e88276c4402e18e406776a1a95ceb22fa3fdcb0926532835228b038d4` |
| Part-aware Judge (stage2 consolidated) | §3.4 judge; shared by every A/P/J metric computation | `common/judge_model/checkpoints/judge_stage2_consolidated.ckpt` (= `datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt`, the same file) | `c1b0c968779c60c59ead6e2f3e95de3d9861088cc85511d41b807282f73c1d0f` |
| Single-leg binary laterality head | §4.1.5.3 single-leg part match (kick/hop/jump) | `datasets/checkpoints/actdis/leg_laterality_head_v1/leg_laterality_heads.pt` | `e44a74e956e500a3b9071028bb4bc744334a803a02bc8a9db5b8eaafe8707eba` |
| Single-leg continuous regression head | §4.1.5.3 single-leg part match (kick/hop/jump); the version officially used | `datasets/checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey/single_leg_head.pt` | `17b19de35d2bb0d5ae4ce21efbcdb812631ba922d3248816f4a45cdb6f35afbc` |
| Legacy global-metric evaluator (long-text / longpair) | §4.1.1 FID/MMDist/R-precision; used by EXP2/EXP3 | `datasets/eval138_bundle/checkpoints/longpair138_norm/longpair_eval.ckpt` | `34434b1034883ced7282f3c9dd943856b32ac01b482a5984590f36746814ccb9` |
| Legacy global-metric evaluator (fixed event) | §4.1.1 FID/MMDist/R-precision; used by EXP1 | `datasets/eval138_bundle/checkpoints/event138_singleevent/eventpair_eval.ckpt` | `6879046a28d42a93d2dd6218deb5b59c1e0ed7e693dc022d1c282853ab5a8b18` |

## Coverage note

The table above covers every official checkpoint that the paper's current main text (EXP1-4)
actually depends on (MotionLab's two ①③ generators + judge + root predictor + the two legacy
evaluators + the single-leg laterality head). **Not included**:

- MARDM / MoLingo checkpoints — the paper's main text does not currently list them as
  empirically-evaluated comparison baselines; if they are formally incorporated into the paper
  later, this table should be extended.
- Intermediate/historical checkpoints from the judge's own two-stage training — that training
  pipeline is not part of this release and will be provided separately later, at which point its
  hash will be added here too.
- EXP5 (new-verb LoRA) — the paper's main text has not yet frozen this experiment, so there is
  no official checkpoint to record yet.

## Before publishing: clearing training-time paths

Checkpoints written by PyTorch Lightning embed the absolute directory they were trained into
(`ModelCheckpoint.dirpath`, `best_model_path`, `last_model_path`, `kth_best_model_path`, and
the keys of `best_k_models`); two of the checkpoints above additionally carry top-level
`judge_cfg` / `judge_ckpt` paths. None of these fields are read at inference time — they exist
only so a training run can be resumed — so the published checkpoints have them cleared to empty
strings. A checkpoint loaded from the published files therefore yields a bit-identical
`state_dict`, and the empty bookkeeping fields are expected rather than a sign of corruption.

**Ordering matters**: clearing these fields changes the file, and therefore its SHA256. The
hashes in this file must be regenerated *after* the fields are cleared, so that they describe
the files that are actually published.

## How the hashes were generated (for future updates to this table)

```bash
sha256sum -b <path-to-checkpoint-file>
```

Hashes were computed on 2026-08-06 against this repository's current checkpoint content.
**If any checkpoint file is later overwritten by accident during further
training/experimentation — which did happen once while this repository was being assembled —
the next hash check will immediately reveal the mismatch.**

---

## Machine-readable version (`sha256sum -c` format)

```
57235a144815b69f1b970cacaeb919167b44ab54108c19c6433855cd337fb241  motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/checkpoints/event_epoch=194.ckpt
03de9ea033f3569f28e3b3d44a6ce5a2fe92fda5242b862776fb299e7fed9030  motionlab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/checkpoints/fullseq_epoch=844.ckpt
32a7a6bbd8be19928a51cac7ebf9fa1990c1fe08428ebba41446140bb6ba68a7  datasets/checkpoints/newproj/root_predictor_v3_jointspace_legacy16_bs256_20260528/best.ckpt
c1150ad5d251113e6d2c98efa5a6830418351f1ac2c601dae27d2c5082327518  datasets/checkpoints/newproj/text_total_dura_predictor_raw30/total_best.ckpt
5659ab5e88276c4402e18e406776a1a95ceb22fa3fdcb0926532835228b038d4  datasets/checkpoints/newproj/event_dura_v2_predictor_raw30/event_best.ckpt
c1b0c968779c60c59ead6e2f3e95de3d9861088cc85511d41b807282f73c1d0f  common/judge_model/checkpoints/judge_stage2_consolidated.ckpt
e44a74e956e500a3b9071028bb4bc744334a803a02bc8a9db5b8eaafe8707eba  datasets/checkpoints/actdis/leg_laterality_head_v1/leg_laterality_heads.pt
17b19de35d2bb0d5ae4ce21efbcdb812631ba922d3248816f4a45cdb6f35afbc  datasets/checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey/single_leg_head.pt
34434b1034883ced7282f3c9dd943856b32ac01b482a5984590f36746814ccb9  datasets/eval138_bundle/checkpoints/longpair138_norm/longpair_eval.ckpt
6879046a28d42a93d2dd6218deb5b59c1e0ed7e693dc022d1c282853ab5a8b18  datasets/eval138_bundle/checkpoints/event138_singleevent/eventpair_eval.ckpt
```
