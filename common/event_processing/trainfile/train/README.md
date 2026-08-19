# train/

Active training entrypoints only.

Put a script here when it is part of the current mainline and may still be launched by:
- sbatch scripts
- claim loops
- resumed training jobs

Typical contents:
- stage1 / stage2 model training
- rollout / noroll variants
- current predictor training

Do not put:
- one-off recovery scripts
- analysis / eval helpers
- visualization scripts

