# Evaluator checkpoint placeholders

*[中文版 / Chinese version: README_zh.md](README_zh.md)*

This directory needs two subdirectories, each holding one checkpoint:

- `event138_singleevent/eventpair_eval.ckpt` — single-event short-clip evaluator (used by EXP1/3/4/5)
- `longpair138_norm/longpair_eval.ckpt` — full-sequence/long-text evaluator (used by EXP2)

These are the same two files that `datasets/eval138_bundle/checkpoints/` needs; place a copy in
each location.

Download: https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx (the `Legacy_metric_evaluator` folder). After downloading, place them under
the subdirectory names above — no script paths need to change.
