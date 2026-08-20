"""Shared library behind the ``tools/`` entry points.

The user-facing executables are one level up (``tools/*.py``) plus the
paper-figure scripts in ``tools/figures/``. The only runnable file inside this
package is ``webapp/start_local_server.py``, which is copied into a built bundle
so the bundle can be served without a repository checkout. Import order inside a
tool is always:

    from toolkit import paths      # resolves the repository root, once
    paths.ensure_import_paths()    # then legacy in-repo packages become importable

Modules:
    paths:            repository root and every default path (single source).
    bank_io:          NPZ motion-bank loading, key selection, side files.
    convert:          rotroot135 <-> joints, motion12 compatibility.
    render_backends:  SMPL-X mesh and matplotlib skeleton renderers.
    compose:          concatenation and body-part channel blending.
    cli:              argparse conventions, exit codes, --json/--dry-run plumbing.
    viewer_data:      multi-bank sample indexing behind the interactive viewer.
    edit_pairs:       EXP4 edit-pair splicing and its ground-truth loading.
"""

__all__ = [
    "bank_io",
    "cli",
    "compose",
    "convert",
    "edit_pairs",
    "paths",
    "render_backends",
    "viewer_data",
]
