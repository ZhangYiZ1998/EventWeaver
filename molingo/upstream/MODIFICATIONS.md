# Modifications to the upstream MoLingo code

This directory is a vendored snapshot of the upstream **MoLingo** project, licensed under the
Apache License 2.0 (see [`LICENSE`](LICENSE)). Section 4(b) of that license requires that
modified files carry notice that they were changed. This file provides that notice.

**The snapshot in this directory is not pristine.** It was adapted so that MoLingo could be
trained and evaluated on this paper's 138-dimensional CUSTOM138 motion representation, and so
that it could be driven by the same event-level protocol as the other models compared in the
paper. Most changes are confined to the data contract and to entry points, but **two are not**:
`mogen/models/molingo/molingo.py` changes how the training mask schedule is computed and adds a
new inference method, and `mogen/utils/misc.py` changes optimizer-step behaviour. Both are
described in the table below.

## How this list was produced

Every file in this directory was compared byte-for-byte against the recorded upstream commit,
obtained by cloning the upstream repository and checking that commit out. The lists below are
the result of that comparison, not a hand-maintained record. Comment text in the modified files
was subsequently translated from the authors' working language into English; that translation
did not alter any code.

## Upstream snapshot

| Item | Value |
|---|---|
| Upstream project | MoLingo |
| Upstream repository | `https://github.com/hynann/molingo` |
| Upstream commit | `52e3b4c309256ce1bb29c8c038fe34b88682db08` (2026-04-20) |
| Snapshot scope | 98 tracked files under `molingo/upstream/` |
| Of which unchanged from upstream | 64 |
| Of which modified | 8 (listed below) |
| Of which added by this paper's authors | 26 (listed below) |
| Upstream license | Apache License 2.0, see [`LICENSE`](LICENSE) |

Upstream files that this paper does not use were dropped when the snapshot was trimmed; only
the subset needed to train, generate, and evaluate is vendored here.

## Files changed from upstream

| File | Nature of the change |
|---|---|
| `mogen/core/sae_trainer.py` | Accepts the 138-dim feature track alongside the original representation |
| `mogen/core/molingo_trainer.py` | Same, for stage-two training; also adds the loss-spike, gradient-norm and runaway-skip guards and their diagnostic instrumentation |
| `mogen/options/sae_option.py` | Options for the added feature track |
| `mogen/options/molingo_option.py` | Adds `--cache_name` to select the latent cache folder |
| `mogen/train_sae.py` | Wiring for the above |
| `mogen/train_molingo.py` | Wiring for the above |
| `mogen/models/molingo/molingo.py` | **Changes the training objective's masking schedule**: the mask count is derived from each sample's true token length rather than from the padded sequence length, and padding positions are excluded from the random ranking. Also adds `diag_*` entries to `loss_dict` and a new `sample_tokens_with_clamping()` inference method used by the edit experiments |
| `mogen/utils/misc.py` | **Changes optimizer-step behaviour**: adds `skip_step_if_norm_gt=` to `NativeScalerWithGradNormCount.__call__`, which zeroes gradients above the given pre-clip norm and returns `(norm, skipped)`; also returns `nan` instead of raising on empty-deque / zero-count statistics |

## Files added by this paper's authors

These are new files, not modifications of upstream files. They are the authors' own work and
are placed inside this tree only because they import MoLingo internals directly.

Under `mogen/` (15 files):
`mogen/data/custom138_dataset.py`, `mogen/eval_vae_recon_report.py`, `mogen/generate_molingo.py`,
`mogen/infer_molingo_event_exp2_chain_batch.py`,
`mogen/infer_molingo_event_exp3_parallel_batch.py`,
`mogen/infer_molingo_event_exp4_edit_batch.py`,
`mogen/infer_molingo_event_exp4_edit_batch_framectx8.py`,
`mogen/infer_molingo_exp1_batch.py`, `mogen/infer_molingo_exp2_batch.py`,
`mogen/infer_molingo_exp3_parallel_batch.py`, `mogen/infer_molingo_exp4_edit_batch.py`,
`mogen/plot_training_log.py`, `mogen/precompute_event_latents.py`,
`mogen/precompute_vae_latents.py`, `mogen/smoke_vae_custom138.py`.

Also added: this file, and `UPSTREAM_ORIG/` (9 source files plus a README) — a frozen, unmodified copy
of the upstream versions of the files that were later changed, kept so that the modifications
above can be diffed against the code they were made to without cloning upstream.

## Further detail

The interface differences between MoLingo and this paper's representation, and the migration
decisions taken, are documented in
[`../docs/MOLINGO_INTERFACE_AND_MIGRATION.md`](../docs/MOLINGO_INTERFACE_AND_MIGRATION.md).
