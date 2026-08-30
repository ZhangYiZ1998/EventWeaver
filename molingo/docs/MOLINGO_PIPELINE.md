# MoLingo: how to run it

*[中文版 / Chinese version: MOLINGO_PIPELINE_zh.md](MOLINGO_PIPELINE_zh.md)*

A short map of the entry points. For the architecture, the data contract and the migration
decisions behind them, read
[`MOLINGO_INTERFACE_AND_MIGRATION.md`](MOLINGO_INTERFACE_AND_MIGRATION.md) instead — this file
only answers "what do I run, in what order". What was changed relative to the original
repository is in [`../upstream/MODIFICATIONS.md`](../upstream/MODIFICATIONS.md).

## What is here

- `upstream/` — a core-code snapshot of [MoLingo](https://github.com/hynann/molingo) (CVPR 2026),
  plus the inference entry points this paper added under `upstream/mogen/` (they are listed as
  author-added in `MODIFICATIONS.md`).
- `motionlab_adapters/` — the two pieces that bridge to this repository:
  `molingo_decode_pipeline.py` (MoLingo features through the shared reconstruction into
  `rotroot135`) and `eval_molingo_exp3_demo20.py` (EXP3 demo20 evaluation through the same
  `eval_parallel_core` judge path the first-party workflow uses).

**No MoLingo checkpoint is released** — same reason as MARDM; see the coverage note in
[`../../CHECKPOINTS.md`](../../CHECKPOINTS.md). Retraining is required first.

## 1. Train

MoLingo is two-stage: a motion autoencoder (SAE/VAE) and then the generative model on top of its
latents. Both trainers are upstream's own and run from inside `molingo/upstream/`; §1.2 and §1.4
of [`MOLINGO_INTERFACE_AND_MIGRATION.md`](MOLINGO_INTERFACE_AND_MIGRATION.md) give the training
entry points and where each hyperparameter lives.

## 2. Generate

The eight batch inference scripts under `molingo/upstream/mogen/` split by arm: the
`infer_molingo_event_*` ones drive the ① event model, the plain `infer_molingo_*` ones drive the
③ fullseq model. All of them write the shared `rotroot135` NPZ contract.

| Experiment | ① event model | ③ fullseq model |
|---|---|---|
| EXP1 event-level | — | `infer_molingo_exp1_batch.py` |
| EXP2 long text | `infer_molingo_event_exp2_chain_batch.py` | `infer_molingo_exp2_batch.py` |
| EXP3 parallel events | `infer_molingo_event_exp3_parallel_batch.py` | `infer_molingo_exp3_parallel_batch.py` |
| EXP4 long-text edit | `infer_molingo_event_exp4_edit_batch.py` | `infer_molingo_exp4_edit_batch.py` |

`infer_molingo_event_exp4_edit_batch_framectx8.py` is an EXP4 ablation that widens the boundary
context; it is not the reported configuration.

## 3. Evaluate

Same as every other model: the NPZs go through the entry points in Step 7 of the root
[`README.md`](../../README.md). The one MoLingo-side evaluator is
`motionlab_adapters/eval_molingo_exp3_demo20.py`, the MoLingo counterpart of
`common/event_processing/trainfile/tools/eval_parallel_18pairs.py`, sharing the same judge path.

Results this paper measured are recorded in
[`MOLINGO_FULLSEQ_EXP1-4_10RUNS_SUMMARY_20260706.md`](MOLINGO_FULLSEQ_EXP1-4_10RUNS_SUMMARY_20260706.md)
and the two `event_level_eval_molingo_*_exp1_10runs.md` files beside it.

## Environment

MoLingo has its own environment (see Step 1 of the root README — the three environments are
independent). On top of `PYTHONPATH=<repo_root>/motionlab:<repo_root>/datasets`, `mogen.*`
imports need `<repo_root>/molingo/upstream` on the path as well; the eight inference scripts
above insert it themselves, unmodified upstream files such as `eval_mogen.py` do not, so run
those from inside `molingo/upstream/` or add the entry explicitly. `eval_mogen.py` also pulls
upstream-only dependencies (`orjson` among them) that live in MoLingo's environment rather than
this repository's.

All eight inference entry points and `generate_molingo.py` answer `--help` from a fresh clone
under the shared PYTHONPATH.
