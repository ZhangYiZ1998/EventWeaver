"""The single place where repository paths are resolved.

Why this module exists
----------------------
Scripts in this repository historically each recomputed the repository root with
``Path(__file__).resolve().parents[N]``. ``N`` depends on how deeply the file is
nested, so every move silently corrupts every default path in the file. This
module resolves the root exactly once and every entry point imports it, so no
tool ever hand-counts ``parents[N]`` again.

This file lives at ``<repo>/tools/toolkit/paths.py``. Therefore:

    parents[0] = <repo>/tools/toolkit
    parents[1] = <repo>/tools
    parents[2] = <repo>            <- REPO_ROOT

Entry points in ``tools/`` and ``tools/figures/`` sit at different depths but
never compute the root themselves, so their depth is irrelevant.

Legacy import roots
-------------------
Several in-repo packages are imported by bare top-level name because the code
predates the current layout:

    ``common.datautil``    resolves through ``<repo>/datasets``
    ``models.smpl_joint``  resolves through ``<repo>/datasets``
    ``event_processing.*`` resolves through ``<repo>/common``
    ``rfmotion.*``         resolves through ``<repo>/motionlab``

``ensure_import_paths`` installs exactly those roots and nothing else.
"""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# --- top-level directories -------------------------------------------------
TOOLS_DIR = REPO_ROOT / "tools"
TOOLKIT_DIR = TOOLS_DIR / "toolkit"
FIGURES_DIR = TOOLS_DIR / "figures"
DATASETS_DIR = REPO_ROOT / "datasets"
COMMON_DIR = REPO_ROOT / "common"
MOTIONLAB_DIR = REPO_ROOT / "motionlab"

# The qualitative tools that stay in place (interactive viewers and the
# vendored browser assets they ship with their bundles).
LEGACY_QUALITATIVE_TOOLS_DIR = COMMON_DIR / "event_processing" / "trainfile" / "tools"

# --- output contract -------------------------------------------------------
# C4: everything a batch tool writes goes below one root, except the paper
# bundle path below, which is a published contract and must stay verbatim.
OUTPUT_ROOT = REPO_ROOT / "outputs" / "qualitative"

# Published EXP1 qualitative-figure contract path. Changing this string makes an
# already-published figure unreproducible. Do not "clean it up".
EXP1_BUNDLE_REL = "datasets/thesis/qualitative_mesh_bundles/exp1_selected_mesh_compare"
EXP1_STATIC_BUNDLE_REL = "datasets/thesis/qualitative_mesh_bundles/exp1_selected_mesh_compare_static"

SMPL_MODEL_REL = "datasets/models/SMPLX_NEUTRAL.npz"

FRAMEWORK_FIGURE_SPEC = FIGURES_DIR / "framework_figure_spec.json"


def ensure_import_paths(include_motionlab: bool = False) -> list[str]:
    """Install the legacy import roots this repository needs.

    Args:
        include_motionlab: Also expose ``<repo>/motionlab`` so ``rfmotion.*``
            and the generation entry points there can be imported. Off by
            default because it pulls in heavy model dependencies.

    Returns:
        The path entries that were added, in the order they were inserted.
    """
    roots = [DATASETS_DIR, COMMON_DIR]
    if include_motionlab:
        roots.append(MOTIONLAB_DIR)
    added: list[str] = []
    for root in roots:
        entry = str(root)
        if entry not in sys.path:
            sys.path.insert(0, entry)
            added.append(entry)
    return added


def resolve_under_repo(value: str | os.PathLike[str]) -> Path:
    """Interpret a CLI path argument.

    Absolute paths are used as given; relative paths are resolved against the
    repository root rather than the current working directory, so a command
    behaves the same no matter where it is invoked from.

    Symlinks are deliberately **not** followed. Several data directories in this
    repository are symlinks pointing at storage outside the tree; resolving them
    would turn a clean repository-relative path into a machine-specific absolute
    one and leak it into manifests and JSON results.
    """
    p = Path(value)
    if p.is_absolute():
        return Path(os.path.normpath(str(p)))
    return Path(os.path.normpath(str(REPO_ROOT / p)))


def rel_to_repo(path: str | os.PathLike[str]) -> str:
    """Return ``path`` relative to the repository root when it lies inside it.

    Used for anything written into a manifest or a JSON result, so published
    artifacts never carry a machine-specific absolute path. The lexical path is
    tried before the symlink-resolved one, for the reason given in
    :func:`resolve_under_repo`.
    """
    p = Path(path)
    lexical = Path(os.path.normpath(str(p if p.is_absolute() else REPO_ROOT / p)))
    try:
        return str(lexical.relative_to(REPO_ROOT))
    except ValueError:
        pass
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except (ValueError, OSError):
        return str(lexical)


def default_smpl_model() -> Path:
    """Repository-relative default SMPL-X neutral model path."""
    return REPO_ROOT / SMPL_MODEL_REL


def find_event_cache(split: str = "test") -> Path | None:
    """Locate the raw30-v3 motion event cache for one split.

    The cache directory is discovered rather than hard-coded: its parent
    directory carries a retired internal project code name, and spelling that
    name into new code is not allowed by the release rules. Discovery also
    survives the directory being renamed.

    Args:
        split: ``train``, ``val`` or ``test``.

    Returns:
        The cache file, or ``None`` when the dataset is not present locally.
    """
    pattern = f"animation/*/motion_event_cache_raw30_v3/motion_event_cache_{split}.json"
    matches = sorted(DATASETS_DIR.glob(pattern))
    return matches[0] if matches else None


def find_web_vendor_dir() -> Path | None:
    """Locate the vendored browser dependencies used by mesh bundles.

    Preference order:
      1. ``web_vendor/`` next to the legacy qualitative tools (the original
         source location, which is not part of the released tree);
      2. the ``vendor/`` directory of an already-built EXP1 bundle, which
         contains the same two files.

    Returns:
        A directory containing ``three.module.js`` and ``OrbitControls.js``,
        or ``None`` when neither is available.
    """
    candidates = [
        LEGACY_QUALITATIVE_TOOLS_DIR / "web_vendor",
        REPO_ROOT / EXP1_BUNDLE_REL / "vendor",
        REPO_ROOT / EXP1_STATIC_BUNDLE_REL / "vendor",
    ]
    for candidate in candidates:
        if (candidate / "three.module.js").is_file() and (candidate / "OrbitControls.js").is_file():
            return candidate
    return None


def find_vendor_file(name: str) -> Path | None:
    """Locate one vendored browser file by name across the known vendor roots."""
    candidates = [
        LEGACY_QUALITATIVE_TOOLS_DIR / "web_vendor" / name,
        REPO_ROOT / EXP1_BUNDLE_REL / "vendor" / name,
        REPO_ROOT / EXP1_STATIC_BUNDLE_REL / "vendor" / name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def run_id() -> str:
    """A sortable, collision-resistant identifier for one tool invocation."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def default_out_dir(tool: str, run: str | None = None) -> Path:
    """Default output directory for a batch tool: ``outputs/qualitative/<tool>/<run-id>``."""
    return OUTPUT_ROOT / tool / (run or run_id())


def git_rev() -> str:
    """Short git revision of the working tree, or ``"unknown"`` when unavailable."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    rev = out.stdout.strip()
    return rev or "unknown"


@contextmanager
def working_directory(path: str | os.PathLike[str]):
    """Temporarily change the process working directory, then restore it.

    The action/part judge resolves several of its assets relative to the working
    directory. The scripts this toolkit replaces called ``os.chdir`` once and
    never changed back, which silently reinterpreted every relative path that
    came after. Restoring the previous directory keeps that from happening.
    """
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield Path(path)
    finally:
        os.chdir(previous)


def utc_timestamp() -> str:
    """Current UTC time in ISO-8601 with a trailing ``Z``."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
