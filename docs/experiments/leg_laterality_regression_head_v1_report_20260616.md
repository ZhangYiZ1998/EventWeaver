# Leg Laterality Regression Head v1

> Status update (2026-06-21): this regression checkpoint is now the formal laterality model for `kick/hop/jump`. Its historical comparison to the binary head remains useful training evidence, but the final event-level and long-text part-match statistics must be recomputed under the unified rule.

> **Run count and aggregation: 1 run, no aggregation.** Every number in this report comes from
> a single deterministic pass -- the laterality heads are evaluated with a fixed decision
> configuration over a fixed event set, with no sampling anywhere in the path. There is nothing
> to average over and no seed to vary, and repeating the run reproduces the figures exactly.

## 2026-06-21 Kick Dispatch Verification

The regression checkpoint payload explicitly contains `kick`, `hop`, and `jump` heads. To verify the formal evaluator rather than only checkpoint metadata, `OfficialLegLateralityStandard` was run end to end on all 28 clean-test `kick` events using its current fixed decision configuration:

| quantity | value |
|---|---:|
| overall accuracy | 0.8929 |
| left-leg accuracy | 0.7000 |
| right-leg accuracy | 1.0000 |
| predicted left / right / ambiguous | 7 / 20 / 1 |

The only ambiguous prediction is a left-target clip with score 0.5274; the remaining two errors are left targets predicted as right. This verifies that `kick` already has a trained regression head and is dispatched through the same regression path as `hop/jump`; retraining is not required solely to unify the model type.

## Status

Current valid run uses **manual-review event-key grouped split**.

The earlier directory below was trained with row-level manual split and has leakage risk because different generated runs of the same `event_key` could cross train/val/test:

`datasets/checkpoints/actdis/leg_laterality_regression_head_v1`

Do not use that run as formal evidence.

The corrected run is:

`datasets/checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey`

## Purpose

Train a continuous leg laterality head instead of a hard left/right classifier.

```text
s ~= 0.0  -> left leg
s ~= 0.5  -> both legs / switched legs / ambiguous leg use
s ~= 1.0  -> right leg
```

Default decision thresholds:

```text
s <= 0.35        -> left leg
0.35 < s < 0.65 -> both / ambiguous
s >= 0.65       -> right leg
```

## Script

The training script is not part of this release (see "Training Configuration" below). The
released artefact is the trained head; the application-side entry point that consumes it is
`common/event_processing/trainfile/tools/leg_laterality_official_standard.py`.

Important correction:

```text
--extra_split_group event_key
```

This is now the default. It prevents the same source event from appearing in both train and val/test through different generated runs.

## Training Configuration

The training script for this head is **not part of this release** (it depends on the manual
laterality annotations, which are not redistributed — see the note on annotation materials in
the judge evaluation document). The trained head itself is provided; see `CHECKPOINTS.md` for
its path and SHA256.

The configuration that produced the released checkpoint
(`datasets/checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey/`) was:

| Setting | Value |
|---|---|
| epochs | 40 |
| batch size | 64 |
| extra training-sample repeat | 2 |
| split group | `event_key` (see "Split Integrity" below) |
| extra manifest | manual laterality review results for generated hop/jump samples |

## Split Integrity

Manual-review split group counts:

```text
train groups = 4
val groups   = 2
test groups  = 1
```

Group overlap:

```text
train-val  = 0
train-test = 0
val-test   = 0
```

So this run avoids source-event leakage for the manual generated labels.

## Data Counts

Train:

```text
hop  clean:  left 28, right 25
hop  manual: left 6, right 24, unclear 22
jump clean:  left 12, right 11
jump manual: left 6, right 22, unclear 12
kick clean:  left 179, right 191
```

Val:

```text
hop  clean:  left 6
hop  manual: left 2, right 3, unclear 3
jump clean:  left 3
kick clean:  left 10, right 20
```

Test:

```text
hop  clean:  left 6, right 1
jump clean:  left 1, right 1
jump manual: left 1, right 8, unclear 11
kick clean:  left 10, right 18
```

## Corrected Result Summary

Best validation epoch: 14

Validation at best epoch:

```text
val_mae = 0.1282
val_three_class_accuracy = 0.8298
```

Final test using best checkpoint:

```text
overall n = 57
MAE = 0.1661
RMSE = 0.3128
three-class accuracy = 0.7193
LR-only accuracy = 0.8696
both accuracy = 0.0909
```

By verb:

```text
hop:  n=7,  three-class acc=0.7143, LR acc=0.7143, both acc=N/A
jump: n=22, three-class acc=0.5000, LR acc=0.9091, both acc=0.0909
kick: n=28, three-class acc=0.8929, LR acc=0.8929
```

By source:

```text
clean event cache:       n=37, three-class acc=0.8378, LR acc=0.8378
manual generated review: n=20, three-class acc=0.5000, LR acc=1.0000, both acc=0.0909
```

## Interpretation

The corrected run supports a narrower conclusion than the first row-level split run.

The left/right direction is still learned reasonably well:

```text
LR-only accuracy = 0.8696 overall
manual generated LR-only accuracy = 1.0000
```

But the middle `both/ambiguous` region is not learned well yet:

```text
both accuracy = 0.0909
manual generated both: 1 / 11 recognized as both
```

Most generated `both/unclear` jump samples are still pushed toward `rleg`. Therefore this regression head is not ready to replace the binary laterality head as the formal metric. It is a useful experimental direction, but it needs more balanced middle-label data or stronger loss/sampling for the 0.5 class.

## Next Trial Suggestions

1. Add saved GT hop/jump manual review labels, especially GT switch/both cases.
2. Split manual labels by `event_key` or stricter grouping only; do not use row-level `review_id` split for formal runs.
3. Oversample or upweight `both/unclear` labels specifically, not all manual labels uniformly.
4. Sweep thresholds after training; `0.35/0.65` may be too narrow or misplaced for the current output distribution.
5. Keep the existing binary laterality head as the formal single-leg metric until the middle region is validated.
