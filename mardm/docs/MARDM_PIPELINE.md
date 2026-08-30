# MARDM: how to run it

*[中文版 / Chinese version: MARDM_PIPELINE_zh.md](MARDM_PIPELINE_zh.md)*

A short map of the entry points. MARDM is a comparison line, not a baseline the paper's main
text reports numbers for, so this is deliberately brief: what to run, in what order, and where
each step's output goes. For what was changed relative to the original repository see
[`../upstream/PROVENANCE.md`](../upstream/PROVENANCE.md).

## What is here

- `upstream/` — a core-code snapshot of [MARDM](https://github.com/neu-vi/MARDM) (CVPR 2025).
- `motionlab_adapters/` — this paper's adapters. They wrap MARDM so that its generations come
  out in the same `rotroot135` NPZ contract every model in this repository is evaluated through:
  `{sample_key: float32[T, 135]}`, 132 rot6d values for 22 joints followed by a root position
  relative to frame 0.

**No MARDM checkpoint is released.** The paper's main text does not list MARDM as an
empirically-evaluated baseline, so no checkpoint was frozen for it (see the coverage note in
[`../../CHECKPOINTS.md`](../../CHECKPOINTS.md)). Step 1 below is therefore not optional.

## 1. Train

MARDM trains through this repository's own `motionlab/train.py`; the configs are the CUSTOM138
ones, differing from the rfmotion configs only in `model.model_type` and the module block, so
that the two lines stay directly comparable.

```bash
cd motionlab
python -u train.py --cfg configs/config_mardm_custom138_ae_stage1_2gpu.yaml               # stage 1: autoencoder
python -u train.py --cfg configs/config_mardm_custom138_text_baseline_2gpu.yaml            # ① event baseline
python -u train.py --cfg configs/config_mardm_custom138_text_fullseq_randsample_2gpu.yaml  # ③ fullseq baseline
```

## 2. Generate and export

All of these live in `mardm/motionlab_adapters/` and write the shared NPZ contract. Each takes
`--experiment-dir` and `--checkpoint`; `export_mardm_testset_eval_npz.py` additionally takes
`--config` / `--config-assets`, which a clone needs because the merged config snapshot only
exists for a run trained in place.

| Experiment | ① event baseline | ③ fullseq baseline |
|---|---|---|
| EXP1 event-level | `export_mardm_event_testset_eval_npz.py` | — |
| EXP2 long text | `infer_mardm_freetext_chain_batch.py` | `export_mardm_fullseq_testset_eval_npz.py` |
| EXP3 parallel events | `export_mardm_parallel_eventchain_npz.py` | `export_mardm_parallel_val_npz.py` |
| EXP4 long-text edit | `export_mardm_edit_ec_npz.py` | `export_mardm_edit_fs_npz.py` |

`export_mardm_testset_eval_npz.py` is the general split exporter the others specialize;
`mardm_decode_pipeline.py` and `infer_mardm_examples.py` are the shared library underneath them —
they apply the same temporal smoothing and RootMotionPredictorV3 reconstruction the first-party
path uses, which is what makes the outputs comparable rather than merely similarly shaped.

## 3. Evaluate

Nothing here is MARDM-specific. Once the NPZs exist, they go through exactly the entry points
listed in Step 7 of the root [`README.md`](../../README.md): judge and part-match through
`common/judge_model/`, FID/MMDist/R@ through `datasets/event138_eval_pkg/` or
`datasets/eval138_bundle/`. Read that section before reproducing any number — the evaluation
constants are fixed and must not be changed.

`aggregate_mardm_oldmetrics_runs.py` is the one aggregation helper on this side: it collects the
per-run JSON that `datasets/eval138_bundle/scripts/eval_longpair138_from_npz.py` writes into a
mean over runs.

## Environment

`PYTHONPATH=<repo_root>/motionlab:<repo_root>/datasets`, as in
[`../../TRAINING_COMMANDS.md`](../../TRAINING_COMMANDS.md). MARDM needs no path entry of its own;
the adapters resolve their imports themselves.

Every entry point named above answers `--help` from a fresh clone under that PYTHONPATH.
