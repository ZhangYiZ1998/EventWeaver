"""Browser assets shipped inside generated mesh-comparison bundles.

These files used to be triple-quoted string literals inside the exporter
scripts. They live here as real files so they can be diffed, linted and
verified byte-for-byte against an already-published bundle.

Contents:
    ``mesh_compare.html``          the served bundle's viewer page
    ``mesh_compare_static.html``   the direct-open variant, with the
                                   ``__MANIFEST__`` and ``__FACES_B64__``
                                   placeholders the static builder fills in
    ``start_local_server.py``      the tiny local server copied into a bundle
    ``static_bundle_README.md``    the README copied into a static bundle

Note: the shared front-end of the interactive ``serve_*`` viewers has not been
extracted here. Those viewers are out of scope for the current migration and
still carry their own inlined HTML.
"""

from __future__ import annotations

from pathlib import Path

ASSET_DIR = Path(__file__).resolve().parent


def asset_path(name: str) -> Path:
    """Return the path of one bundled asset.

    Raises:
        FileNotFoundError: If the asset is not present.
    """
    path = ASSET_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"missing bundled web asset: {path}")
    return path


def read_asset(name: str) -> str:
    """Return the UTF-8 text of one bundled asset."""
    return asset_path(name).read_text(encoding="utf-8")
