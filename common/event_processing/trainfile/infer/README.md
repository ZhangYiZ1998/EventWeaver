# infer/

Active inference and chain entrypoints.

Put a script here when it is used to:
- run a model forward for prediction
- build an end-to-end generation chain
- serve as a reusable inference entry for later experiments

Typical contents:
- single-model infer scripts
- chain orchestration scripts
- batch inference frontends

Do not put:
- training entrypoints
- pure evaluation scripts
- historical ablation scripts that are no longer part of the active workflow

