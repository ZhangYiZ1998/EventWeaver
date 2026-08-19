# Modifications to the upstream MoLingo code

This directory is a vendored snapshot of the upstream **MoLingo** project, licensed under the
Apache License 2.0 (see [`LICENSE`](LICENSE)). Section 4(b) of that license requires that
modified files carry notice that they were changed. This file provides that notice.

**The snapshot in this directory is not pristine.** It was adapted so that MoLingo could be
trained and evaluated on this paper's 138-dimensional CUSTOM138 motion representation, and so
that it could be driven by the same event-level protocol as the other models compared in the
paper. Nothing about MoLingo's model architecture or its training objective was changed; the
changes are confined to the data contract and to entry points.

## Upstream snapshot

| Item | Value |
|---|---|
| Upstream project | MoLingo |
| Upstream repository | `https://github.com/hynann/molingo` |
| Upstream commit | `52e3b4c309256ce1bb29c8c038fe34b88682db08` (2026-04-20) |
| Snapshot scope | 94 tracked files under `molingo/upstream/` |
| Upstream license | Apache License 2.0, see [`LICENSE`](LICENSE) |

## Files changed from upstream

| File | Nature of the change |
|---|---|
| `mogen/core/sae_trainer.py` | Accepts the 138-dim feature track alongside the original representation |
| `mogen/core/molingo_trainer.py` | Same, for stage-two training |
| `mogen/options/sae_option.py` | Options for the added feature track |
| `mogen/train_sae.py` | Wiring for the above |
| `mogen/train_molingo.py` | Wiring for the above |
| `mogen/generate_molingo.py` | Emits motion in the 138-dim representation |
| `mogen/precompute_vae_latents.py` | Latent precomputation over the 138-dim track |
| `mogen/eval_vae_recon_report.py` | Reconstruction reporting over the 138-dim track |
| `mogen/infer_molingo_exp1_batch.py` | Batch inference entry point for this paper's EXP1 |

## Files added by this paper's authors

These are new files, not modifications of upstream files. They are the authors' own work and
are placed inside this tree only because they import MoLingo internals directly.

`mogen/data/custom138_dataset.py`, `mogen/precompute_event_latents.py`,
`mogen/smoke_vae_custom138.py`, `mogen/infer_molingo_exp2_batch.py`,
`mogen/infer_molingo_exp3_parallel_batch.py`, `mogen/infer_molingo_exp4_edit_batch.py`,
`mogen/infer_molingo_event_exp2_chain_batch.py`,
`mogen/infer_molingo_event_exp3_parallel_batch.py`,
`mogen/infer_molingo_event_exp4_edit_batch.py`,
`mogen/infer_molingo_event_exp4_edit_batch_framectx8.py`.

## Further detail

The interface differences between MoLingo and this paper's representation, and the migration
decisions taken, are documented in
[`../docs/MOLINGO_INTERFACE_AND_MIGRATION.md`](../docs/MOLINGO_INTERFACE_AND_MIGRATION.md).
