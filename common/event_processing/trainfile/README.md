# common/event_processing/trainfile

This directory is organized by script role.

## Layout

### `train/`
Active training entrypoints.

Examples:
- `train_event_dura_predictor.py`
- `train_event_dura_v2_predictor.py`

(`train_text_total_dura_predictor.py`/`train_root_predictor.py` are not published, see repo-root
`.gitignore` — training code, application/inference side is published instead.)

### `infer/`
Active inference / chain entrypoints.

Examples:
- `infer_event_sequence_plan.py`
- `infer_text_total_dura_predictor.py`
- `judge_guidance_loader.py`

### `tools/`
Reusable build / eval / visualization / inspection utilities.

Examples:
- `build_motion_event_cache.py`
- `leg_laterality_official_standard.py`
- `leg_laterality_regression_model.py`
- `eval_event_level_judge_partmatch_current.py`

### `oneoff/`
Historical scripts kept only for reproducibility (currently empty after removing an unrelated,
pre-paper abandoned research project's code that had been swept into this directory).

## Rule of thumb

- New training entrypoints go under `train/`
- New chain or user-facing inference entrypoints go under `infer/`
- Reusable analysis/build/vis helpers go under `tools/`
- Historical scripts that are not part of the current mainline go under `oneoff/`
