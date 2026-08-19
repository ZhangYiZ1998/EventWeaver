# Event-level judge + part-match eval (current rules)

Generated: `2026-07-07T05:28:57.011226+00:00`

## Configuration

- `judge_ckpt`: `<repo_root>/datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt`
- `judge_cfg`: `<repo_root>/datasets/configs/dis.yaml`
- `cache_json`: `<repo_root>/datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json`
- `supported_verbs_json`: `<repo_root>/common/event_processing/configs/longtext_event_normalizer/supported_verbs_v1.json`
- Rule: pure event-level eval, 74 supported verbs only, non-mirror test events only.
- Action A: `topk_010_prob` on each event clip.
- Part P: single hand=`loose_mean`; both hands/legs=`bilateral_strict_peak`; single leg=`leg_laterality_head` for `kick/hop/jump` only.
- Joint: `A * P`, averaged over part-eligible events.

## Main Metrics

| source | runs | A_mean | P_found | P_zero | A*P_found | coverage |
|---|---|---|---|---|---|---|
| gt | 1 | 0.6229 | 0.8351 | 0.8351 | 0.4794 | 1.0000 |
| fullseq_exp1_seed42 | 10 | 0.4365 | 0.7863 | 0.7863 | 0.3802 | 1.0000 |

## Part Groups

| source | single_hand | both_hands | single_leg | both_legs |
|---|---|---|---|---|
| gt | 0.7922 | 0.9375 | 0.8333 | 1.0000 |
| fullseq_exp1_seed42 | 0.8627 | 0.6375 | 0.6556 | 1.0000 |

## Outputs

- JSON: `<repo_root>/datasets/thesis/event_level_eval_molingo_fullseq_exp1_10runs.json`
- CSV: `<repo_root>/datasets/thesis/event_level_eval_molingo_fullseq_exp1_10runs.csv`
