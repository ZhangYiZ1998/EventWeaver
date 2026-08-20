"""Loader for ``tools/figures/framework_figure_spec.json``.

The paper's framework-figure clips were driven by module-level constants copied
across five scripts: the instance table, the output directory, the 12-frame
concatenation window, the ``[0.6,1.6)`` second overlay window, the body parts
each clip owns. Five separate scripts imported those constants from a sixth,
which is why moving any of them broke the other five.

The constants now live in one JSON file that is read at run time. Reproducing
the published figure and composing your own clips therefore take exactly the
same code path: point ``--spec`` at a copy with different values.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import paths
from .cli import MissingInputError


class FigureSpec:
    """Read-only accessor over the figure specification."""

    def __init__(self, data: dict[str, Any], source: Path) -> None:
        self.data = data
        self.source = source

    @property
    def fps(self) -> int:
        """Frame rate every clip in the specification is stored at."""
        return int(self.data.get("fps", 30))

    @property
    def clips_dir(self) -> Path:
        """Directory holding the ``<instance>_BEST.npz`` clips."""
        return paths.resolve_under_repo(self.data["clips_dir"])

    @property
    def experiment_dir(self) -> Path:
        """Experiment directory whose ``config_*_train.yaml`` supplies the SMPL path."""
        return paths.resolve_under_repo(self.data["experiment_dir"])

    @property
    def checkpoint(self) -> Path:
        """Generator checkpoint used by the model-backed figure scripts."""
        return paths.resolve_under_repo(self.data["checkpoint"])

    @property
    def instances(self) -> list[dict[str, Any]]:
        """The fixed single-event instance table."""
        return list(self.data.get("single_event", {}).get("instances", []))

    def section(self, *keys: str) -> dict[str, Any]:
        """Return a nested section of the specification.

        Raises:
            MissingInputError: If the section is absent.
        """
        node: Any = self.data
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                raise MissingInputError(
                    f"section {'.'.join(keys)!r} not found in {paths.rel_to_repo(self.source)}"
                )
            node = node[key]
        if not isinstance(node, dict):
            raise MissingInputError(f"section {'.'.join(keys)!r} is not an object")
        return node

    def judge_paths(self) -> tuple[Path, Path, Path]:
        """Return ``(config, checkpoint, asset_cwd)`` for the action/part judge.

        The judge resolves some of its assets relative to the working directory,
        so callers must run it with ``asset_cwd`` as the current directory.
        """
        judge = self.section("judge")
        return (
            paths.resolve_under_repo(judge["config"]),
            paths.resolve_under_repo(judge["checkpoint"]),
            paths.resolve_under_repo(judge["asset_cwd"]),
        )

    def clip_path(self, clip_id: str, suffix: str = "_BEST.npz") -> Path:
        """Path of one stored clip inside ``clips_dir``."""
        return self.clips_dir / f"{clip_id}{suffix}"


def load_figure_spec(path: str | Path | None = None) -> FigureSpec:
    """Load the figure specification.

    Args:
        path: Override location. Defaults to ``tools/figures/framework_figure_spec.json``.

    Raises:
        MissingInputError: If the file is absent or is not a JSON object.
    """
    resolved = paths.resolve_under_repo(path) if path else paths.FRAMEWORK_FIGURE_SPEC
    if not resolved.is_file():
        raise MissingInputError(f"figure specification not found: {paths.rel_to_repo(resolved)}")
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise MissingInputError(f"figure specification is not a JSON object: {paths.rel_to_repo(resolved)}")
    return FigureSpec(data, resolved)
