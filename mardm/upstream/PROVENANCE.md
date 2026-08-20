# Provenance of the vendored MARDM code

This directory is a snapshot of the upstream **MARDM** project, taken unmodified.

| Item | Value |
|---|---|
| Upstream project | MARDM |
| Upstream repository | `https://github.com/neu-vi/MARDM` |
| Upstream commit | `5e32b69723376028f38125ccee33011549cd341d` (2026-07-22) |
| Snapshot scope | 38 tracked files under `mardm/upstream/` |
| Of which come from upstream | 35, all byte-identical |
| Of which added here | 3: this file and the two `checkpoints/README*.md` placeholders |
| Upstream license | MIT, Meta Platforms, Inc. — see [`LICENSE.txt`](LICENSE.txt) |

**No source file here differs from upstream at that commit.** This was verified by cloning the
upstream repository, checking out the commit above, and comparing every shared file by hash: all
35 are byte-identical, with no differences of any kind, not even line endings. The only other
entries in this tree are `__pycache__` directories and the three added files listed above,
none of which is upstream source.

This paper's integration with MARDM lives entirely outside this directory, in
`mardm/motionlab_adapters/`, so the MIT terms above apply to this tree unchanged and the
Apache-style obligation to mark modified files does not arise.
