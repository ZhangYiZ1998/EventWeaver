# tools/

Reusable build / eval / vis / inspect utilities.

Put a script here when it is mainly used to:
- build cached assets or datasets
- evaluate checkpoints
- visualize results
- inspect predictions or debug pipeline behavior

Typical contents:
- build_* scripts
- eval_* scripts
- vis_* scripts
- shared helper modules such as `leg_laterality_regression_model.py`

Do not put:
- main training entrypoints
- user-facing chain inference entrypoints
- legacy one-off experiment scripts

