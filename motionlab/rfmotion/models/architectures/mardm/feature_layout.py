"""
138D <-> 136D feature layout for the MARDM AE, mirroring the decision already
made (and validated end-to-end) for the MoLingo VAE migration -- see project
memory `project_molingo_migration_plan.md` and
`datasets/thesis/MOLINGO_INTERFACE_AND_MIGRATION.md`.

Our shared custom138 layout (unchanged for this model):
    [0:132]   = 22 joints x rot6d
    [132]     = root_pos X (absolute, translation-*variant*)
    [133]     = root_pos Y (height, translation-invariant)
    [134]     = root_pos Z (absolute, translation-variant)
    [135:138] = root_vel (vx, vy, vz; translation-invariant instantaneous quantity)

Root position X/Z are absolute, unbounded, room-position-dependent
coordinates -- not translation invariant, and (per the MoLingo migration
writeup) exactly the kind of dimension-mismatched, drift-inducing feature
that hurts a feature-space AE/VAE. They're also functionally redundant for
this project's generation pipeline: `_feats_to_rotroot135` /
`reconstruct_root_predictor_trajectory_joints` (infer_custom138_examples.py)
already discard the model's own root_pos X/Z for every frame beyond the
(always-relative-to-frame-0, hence always exactly (0, ., 0)) init anchor --
only rot6d and root_pos Y (via `preserve_source_y`) actually reach the final
rotroot135 output. So dropping X/Z from the AE's target space costs nothing
downstream while removing a distribution-mismatched, drift-prone pair of
dimensions from what the AE has to encode/reconstruct.

Root height Y and root velocity, by contrast, are kept: Y is consumed
per-frame by the root predictor's `preserve_source_y` path, and velocity is a
translation-invariant instantaneous quantity worth encoding directly (same
reasoning as MoLingo's 136D layout).
"""

import torch

NFEATS_FULL = 138
NFEATS_AE = 136

# Indices of the 138D layout kept in the 136D AE space: all of rot6d, root_pos
# Y only (not X/Z), and all of root_vel.
_KEEP_IDX = list(range(0, 132)) + [133] + list(range(135, 138))
assert len(_KEEP_IDX) == NFEATS_AE

_ROOT_X_IDX = 132
_ROOT_Y_IDX = 133
_ROOT_Z_IDX = 134


def _keep_idx_tensor(device: torch.device) -> torch.Tensor:
    return torch.as_tensor(_KEEP_IDX, device=device, dtype=torch.long)


def slice_138_to_136(feat138: torch.Tensor) -> torch.Tensor:
    """(..., 138) -> (..., 136), dropping root_pos X (idx 132) and Z (idx 134)."""
    assert feat138.shape[-1] == NFEATS_FULL, f"expected last dim {NFEATS_FULL}, got {feat138.shape[-1]}"
    idx = _keep_idx_tensor(feat138.device)
    return feat138.index_select(dim=-1, index=idx)


def reassemble_136_to_138(feat136: torch.Tensor) -> torch.Tensor:
    """(..., 136) -> (..., 138), reinserting root_pos X/Z as exact zeros.

    Matches the MoLingo `MolingoDecodePipeline` reassembly convention
    ("XZ denorm=0, Y preserved"): downstream root-predictor-v3 based
    reconstruction only ever consumes rot6d and root_pos Y from the model's
    own feature output (see module docstring), so X/Z are functionally
    unused placeholders here -- they must still be present as literal zeros
    so the tensor matches the shared (T, 138) contract consumed by
    `_feats_to_rotroot135` / eval / root predictor v3.
    """
    assert feat136.shape[-1] == NFEATS_AE, f"expected last dim {NFEATS_AE}, got {feat136.shape[-1]}"
    shape = list(feat136.shape[:-1]) + [NFEATS_FULL]
    feat138 = feat136.new_zeros(shape)
    idx = _keep_idx_tensor(feat136.device)
    feat138.index_copy_(-1, idx, feat136)
    return feat138
