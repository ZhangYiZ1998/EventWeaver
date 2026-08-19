# eval138_bundle checkpoint placeholders

*[中文版 / Chinese version: README_zh.md](README_zh.md)*

This directory needs two subdirectories:

- `longpair138_norm/longpair_eval.ckpt` — full-sequence/long-text evaluation
  model (the same weights as `datasets/event138_eval_pkg/checkpoints/longpair138_norm/`)
- `event138_singleevent/eventpair_eval.ckpt` — event-level evaluation model

Download: https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx (the `Legacy_metric_evaluator` folder). After downloading, place them under
the subdirectory names above — no script paths need to change.
