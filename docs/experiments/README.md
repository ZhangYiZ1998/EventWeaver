# Experiment Documentation Index (Paper Supplementary Material)

*[中文版 / Chinese version: README_zh.md](README_zh.md)*

This directory contains the complete method, procedure, and results record for both models
(① Event Baseline / ③ FullSeq Baseline) across five experiments, for reproducing the paper's
numbers.

| Document | Content |
|---|---|
| [EXP1_event_generation.md](EXP1_event_generation.md) | Experiment 1: event-level pure generation |
| [EXP2_longtext_generation.md](EXP2_longtext_generation.md) | Experiment 2: long-text chain generation |
| [EXP3_parallel_events.md](EXP3_parallel_events.md) | Experiment 3: parallel event generation (official 18-pair + custom demo20 test sets, incl. GT construction method) |
| [EXP4_longtext_edit.md](EXP4_longtext_edit.md) | Experiment 4: long-text local editing |
| [EXP5_newverb_lora.md](EXP5_newverb_lora.md) | Experiment 5: new-verb LoRA learning |

Supplementary methodology reference documents:

| Document | Content |
|---|---|
| [judge_event_longtext_eval_system_final_20260618.md](judge_event_longtext_eval_system_final_20260618.md) | Full description of the judge + part-match evaluation system |
| [parallel_event_eval_system_20260618.md](parallel_event_eval_system_20260618.md) | Parallel-event evaluation system (metric definitions, script interfaces) |
| [leg_laterality_regression_head_v1_report_20260616.md](leg_laterality_regression_head_v1_report_20260616.md) | Design and validation report for the leg-laterality regression head |

demo20 GT construction artifacts (examples, see EXP3 document §B.7): `demo20_gt_*.{json,npz}`.

MoLingo-related experiment records are in `../../molingo/docs/`.
