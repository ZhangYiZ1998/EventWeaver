# Training / Inference Commands Quick Reference

*[中文版 / Chinese version: TRAINING_COMMANDS_zh.md](TRAINING_COMMANDS_zh.md)*

Corresponds to the paper's Appendix B.2 requirement ("config files and training/inference
commands for the generation model / root predictor / judge"). This repository does not publish
SLURM submission scripts (see the root [`README.md`](README.md) — they are tied to the authors'
own cluster environment), but the **python entry point + full command-line arguments** for
every official component are given below, so users can write their own submission scripts for
their cluster. All commands below assume execution from inside `motionlab/` by default.

## Environment setup

```bash
conda activate <your-env-name>   # dependencies: see environment.yml / requirements.txt in each subdirectory
export PYTHONPATH=<repo_root>/motionlab:<repo_root>/datasets:${PYTHONPATH:-}
export TOKENIZERS_PARALLELISM=false
cd <repo_root>/motionlab
```

## 1. Base generator training (§3.5, this paper's MotionLab-based method)

### Event Baseline ①

```bash
python -u train.py --cfg configs/config_rfmotion_custom138_text_baseline_2gpu.yaml
```

Corresponding checkpoint: `event_epoch=194.ckpt` (hash in `CHECKPOINTS.md`).

### FullSeq Baseline ③

```bash
python -u train.py --cfg configs/config_rfmotion_custom138_text_fullseq_randsample_2gpu.yaml
```

Corresponding checkpoint: `fullseq_epoch=844.ckpt` (hash in `CHECKPOINTS.md`).

Both share the same `train.py` entry point; only the `DATASET` section of the config differs
(event-level clips vs. whole-caption sequences) — see the two config files themselves for
details.

## 2. EXP5 new-verb LoRA adaptation (§3.6.5, not yet frozen in the paper's main text — reference only)

Stage 1 (backbone trained from scratch with 10 verbs held out):

```bash
python -u train.py --cfg configs/config_rfmotion_custom138_s1_excl10_2gpu.yaml
```

Stage 2 (per-verb LoRA, run once per verb; `--verbs` accepts a comma-separated verb list):

```bash
python -u train_stage2_verb_lora.py \
  --cfg configs/config_rfmotion_custom138_s2_excl10_lora.yaml \
  --stage1_ckpt <path-to-Stage1-checkpoint> \
  --verbs <verb1,verb2,...> \
  --claim_one --claim_loop --force_retrain \
  --log_dir <output-dir> \
  --lora_rank 16 --lora_scale 1.0 --stage2_lr 5e-5
```

`--claim_one --claim_loop` is the coordination mechanism that lets multiple workers claim
different verbs in parallel; it can be omitted when running a single worker sequentially.

## 3. Application-side scripts (training code out of scope for this release — see below)

For the following components, this repository **only provides application/inference-side code
plus the official checkpoint (`CHECKPOINTS.md`)** — training scripts are not included:

| Component | Application-side entry point | Note on training code |
|---|---|---|
| RootMotionPredictorV3 | `motionlab/infer_custom138_examples.py:load_root_predictor_v3()` (called by nearly all export/generation scripts) | Training script itself is not published; the checkpoint is provided and hash-verified |
| Total-duration predictor (text → total duration) | `common/event_processing/models/text_total_dura_predictor.py` + `infer_text_total_dura_predictor.py`, consumed by `infer_custom138_freetext_chain_batch.py` (EXP2 Event Baseline Chain) | Training script itself is not published |
| Part-aware Judge (§3.4) | `common/judge_model/`, shared by every A/P/J metric computation | The two-stage training pipeline is not currently local; the authors will provide it separately and update this document |
| Legacy global-metric evaluators (§4.1.1) | `datasets/eval138_bundle/scripts/eval_longpair138_from_npz.py` / `eval_ab_chain_event138.py` | By design, only the checkpoint + calling script are provided, no training code |
| Single-leg laterality head (§4.1.5.3) | `common/event_processing/trainfile/tools/leg_laterality_official_standard.py`, used by the judge for the P decision on kick/hop/jump | Training script not published (excluded together with the user-study scope — see `.gitignore`) |

## 4. Event duration allocator (training code *is* published — not in the "not published" list above)

`event_sequence_plan.py` (`common/event_processing/event_sequence_plan.py`) takes the
total-duration prediction and further allocates it across each event in the chain; it is the
actual planning entry point invoked by EXP2 chain generation
(`infer_custom138_freetext_chain(_batch).py` and the corresponding MARDM/MoLingo chain scripts
all reuse this same module). The training code for the underlying per-event duration-allocation
model is published:

```bash
python -u common/event_processing/trainfile/train/train_event_dura_v2_predictor.py \
  --cfg common/event_processing/configs/archive_20260506/event_dura_v2_raw30.yaml
```

Corresponding checkpoint:
`datasets/checkpoints/newproj/event_dura_v2_predictor_raw30/event_best.ckpt`.

---

**Inference/evaluation commands** are documented in the docstring at the top of each `.py` file,
or via `--help` (for example `export_custom138_testset_eval_npz.py`,
`infer_custom138_freetext_chain_batch.py`, `gen_custom_parallel_demo.py`,
`infer_edit_eventchain.py` / `infer_edit_fullseq.py`, which are the Event Baseline / FullSeq
Baseline generation entry points for EXP1-4 respectively) — this document only covers training
commands.
