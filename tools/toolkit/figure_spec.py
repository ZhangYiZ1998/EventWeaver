"""Loader for ``tools/figures/framework_figure_spec.json``.

The paper's framework-figure clips were driven by module-level constants copied
across five scripts: the instance table, the output directory, the 12-frame
concatenation window, the ``[0.6,1.6)`` second overlay window, the body parts
each clip owns. Five separate scripts imported those constants from a sixth,
which is why moving any of them broke the other five.

The constants now live in one JSON file that is read at run time. Reproducing
the published figure and composing your own clips therefore take exactly the
same code path: point ``--spec`` at a copy with different values.

The same applies to the model assets. Every trained artifact a tool loads --
the generator experiment directory and checkpoint, the action/part judge, the
root predictor -- is a value in this file, and every one of them also has a
command-line override. :func:`override_or` is the single place that implements
the precedence: an explicit flag wins, otherwise the specification decides.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import paths
from .cli import MissingInputError


def override_or(override: str | None, fallback: Path) -> Path:
    """Resolve one asset path: a non-empty CLI override, else the specification value.

    Every model-asset flag in ``tools/`` defaults to the empty string rather
    than to a path, so that "the caller said nothing" stays distinguishable
    from "the caller repeated the default". This helper is the only place that
    distinction is acted on.

    Args:
        override: The flag's value, empty or ``None`` when it was not passed.
        fallback: Path already resolved from the specification.

    Returns:
        The resolved override when one was given, otherwise ``fallback``.
    """
    return paths.resolve_under_repo(override) if override else fallback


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

    def judge_paths(
        self, config: str = "", checkpoint: str = "", asset_cwd: str = ""
    ) -> tuple[Path, Path, Path]:
        """Return ``(config, checkpoint, asset_cwd)`` for the action/part judge.

        The judge resolves some of its assets relative to the working directory
        -- ``HumanML3D/action_dic.pkl`` and its normalization statistics are
        opened by bare relative name -- so callers must run it with
        ``asset_cwd`` as the current directory. A judge whose assets live
        somewhere else therefore needs all three values changed together.

        Args:
            config: Override for the judge YAML. Empty means "use the spec".
            checkpoint: Override for the judge checkpoint.
            asset_cwd: Override for the directory the judge's relative assets
                resolve against.
        """
        judge = self.section("judge")
        return (
            override_or(config, paths.resolve_under_repo(judge["config"])),
            override_or(checkpoint, paths.resolve_under_repo(judge["checkpoint"])),
            override_or(asset_cwd, paths.resolve_under_repo(judge["asset_cwd"])),
        )

    def root_predictor_paths(
        self, config: str = "", checkpoint: str = "", mean: str = "", std: str = ""
    ) -> dict[str, Path | None]:
        """Resolve the four root-predictor assets, or ``None`` where unconfigured.

        Precedence per asset is CLI override, then the optional
        ``root_predictor`` section of the specification, then ``None``. ``None``
        means "not configured here": the caller falls back to the constants in
        ``motionlab/infer_custom138_examples.py``, which is where these paths
        lived before they were made configurable, so a specification copy
        written before that section existed keeps working unchanged.

        Returns:
            Mapping with keys ``config``, ``checkpoint``, ``mean`` and ``std``.
        """
        section = self.data.get("root_predictor") or {}
        if not isinstance(section, dict):
            raise MissingInputError(
                f"'root_predictor' is not an object in {paths.rel_to_repo(self.source)}"
            )
        resolved: dict[str, Path | None] = {}
        for key, flag in (
            ("config", config),
            ("checkpoint", checkpoint),
            ("mean", mean),
            ("std", std),
        ):
            value = flag or section.get(key) or ""
            resolved[key] = paths.resolve_under_repo(value) if value else None
        return resolved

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
