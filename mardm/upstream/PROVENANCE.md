# Provenance of the vendored MARDM code

This directory is a snapshot of the upstream **MARDM** project, taken unmodified.

| Item | Value |
|---|---|
| Upstream project | MARDM |
| Upstream repository | `https://github.com/neu-vi/MARDM` |
| Upstream commit | `5e32b69723376028f38125ccee33011549cd341d` (2026-07-22) |
| Snapshot scope | 33 tracked files under `mardm/upstream/` |
| Upstream license | MIT, Meta Platforms, Inc. — see [`LICENSE.txt`](LICENSE.txt) |

**No source file here differs from upstream at that commit.** This was checked by diffing the
whole tree against a clean checkout: the only entries that differ are `__pycache__` directories
and a `checkpoints/` directory holding nothing but a placeholder README, neither of which is
source.

This paper's integration with MARDM lives entirely outside this directory, in
`mardm/motionlab_adapters/`, so the MIT terms above apply to this tree unchanged and the
Apache-style obligation to mark modified files does not arise.
