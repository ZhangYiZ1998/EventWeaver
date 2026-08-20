#!/usr/bin/env python3
"""Regenerate ``tools/TOOLS.json``, the machine-readable index of this toolkit.

``TOOLS.json`` is **generated, never hand-edited**. Every argument entry is read
straight out of the tool's own ``argparse`` definition by importing the module
and calling its ``build_parser()``, so the manifest cannot describe a flag that
does not exist or miss one that does. The prose fields (``summary``,
``when_to_use``, ``inputs``, ``outputs``, ``example``) come from a
``TOOL_MANIFEST`` dictionary defined in the tool module itself, so they live
next to the code they describe.

To change what the manifest says, edit the tool, then run:

    python tools/build_tools_manifest.py

The output carries no timestamp, so regenerating it without changing a tool
produces a byte-identical file and an empty diff.

Example
    python tools/build_tools_manifest.py --check --json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from toolkit import cli, paths  # noqa: E402

TOOL = "build_tools_manifest"
ENTRY = "tools/build_tools_manifest.py"
MANIFEST_REL = "tools/TOOLS.json"
SCHEMA_VERSION = 1

# Entry points to document, in the order they should appear.
TOOL_MODULES = [
    "tools/view_motion.py",
    "tools/view_motion_bank.py",
    "tools/render_motion.py",
    "tools/build_mesh_bundle.py",
    "tools/compose_saved_clips.py",
    "tools/figures/gen_single_event_clips.py",
    "tools/figures/vis_semantic_merged_events.py",
]

EXIT_CODES = {
    "0": "success",
    "1": "any other failure",
    "2": "usage error (bad or missing flags, unknown subcommand)",
    "3": "a required input is missing or unreadable",
}

CONVENTIONS = {
    "flag_style": "kebab-case",
    "machine_output": (
        "Every tool accepts --json and then prints exactly one JSON object to stdout; all logging "
        "goes to stderr, so json.loads(stdout) never needs filtering. This holds for successes, "
        "failures and usage errors alike."
    ),
    "dry_run": "Every tool accepts --dry-run, which reports the files it would write and writes none of them.",
    "relative_paths": "Relative path arguments resolve against the repository root, not the working directory.",
    "run_meta": (
        "Every run that writes anything also writes run_meta.json next to its outputs, recording "
        "created_by, argv, git_rev and timestamp."
    ),
    "output_root": (
        "Default output directories are outputs/qualitative/<tool>/<run-id>. The single exception is "
        "build_mesh_bundle, whose default is the published EXP1 figure contract path."
    ),
}

SEE_ALSO = {
    "interactive_viewers": (
        "The interactive browser viewers are not part of this manifest and are not invocable without a "
        "human at a browser. They are indexed in docs/qualitative_tools.md."
    ),
    "figure_spec": (
        "tools/figures/framework_figure_spec.json holds the fixed constants behind the paper's "
        "framework figure; point --spec at a copy of it to run the same code on your own clips."
    ),
    "readme": "tools/README.md (English) and tools/README_zh.md (Chinese).",
}


def _load_module(rel_path: str):
    """Import one tool module by file path, without executing its main()."""
    path = paths.REPO_ROOT / rel_path
    if not path.is_file():
        raise cli.MissingInputError(f"tool module not found: {rel_path}")
    name = f"_toolmanifest_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise cli.ToolError(f"cannot import {rel_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _arg_type(action: argparse.Action) -> str:
    """Describe one argparse action's value type for a machine reader."""
    if isinstance(action, argparse._StoreTrueAction):  # noqa: SLF001 - argparse has no public API here
        return "bool"
    if action.choices:
        return "choice"
    if action.type is int:
        return "int"
    if action.type is float:
        return "float"
    return "str"


def _describe_args(parser: argparse.ArgumentParser) -> list[dict[str, Any]]:
    """Turn a parser's actions into manifest argument records."""
    args: list[dict[str, Any]] = []
    for action in parser._actions:  # noqa: SLF001 - argparse has no public introspection API
        if isinstance(action, argparse._HelpAction):  # noqa: SLF001
            continue
        flag = action.option_strings[0] if action.option_strings else action.metavar or action.dest
        record: dict[str, Any] = {
            "flag": flag,
            "type": _arg_type(action),
            "repeatable": isinstance(action, argparse._AppendAction),  # noqa: SLF001
            "required": bool(action.required) or not action.option_strings,
            "help": (action.help or "").strip(),
            "default": action.default if action.default not in (None, []) else None,
        }
        if action.choices:
            record["choices"] = list(action.choices)
        if isinstance(action.default, Path):
            record["default"] = paths.rel_to_repo(action.default)
        args.append(record)
    return args


def build_manifest() -> dict[str, Any]:
    """Assemble the whole manifest by introspecting every tool module."""
    tools: list[dict[str, Any]] = []
    for rel_path in TOOL_MODULES:
        module = _load_module(rel_path)
        meta = dict(getattr(module, "TOOL_MANIFEST", {}))
        if not meta:
            raise cli.ToolError(f"{rel_path} defines no TOOL_MANIFEST")
        entry: dict[str, Any] = {
            "name": getattr(module, "TOOL", Path(rel_path).stem),
            "entry": getattr(module, "ENTRY", rel_path),
            "summary": meta["summary"],
            "when_to_use": meta["when_to_use"],
            "requires_model": bool(meta["requires_model"]),
            "interactive": bool(meta["interactive"]),
        }
        if "subcommands" in meta:
            entry["subcommands"] = meta["subcommands"]
        entry["args"] = _describe_args(module.build_parser())
        entry["inputs"] = meta["inputs"]
        entry["outputs"] = meta["outputs"]
        entry["example"] = meta["example"]
        tools.append(entry)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_by": ENTRY,
        "note": "Generated file. Do not hand-edit; run the generator instead.",
        "exit_codes": EXIT_CODES,
        "conventions": CONVENTIONS,
        "see_also": SEE_ALSO,
        "tools": tools,
    }


def build_parser() -> cli.ToolArgumentParser:
    """Define the command-line interface."""
    parser = cli.new_parser(
        prog=ENTRY,
        description="Regenerate tools/TOOLS.json from the tools' own argparse definitions.",
    )
    cli.add_out_dir_arg(parser, default=MANIFEST_REL, help_text=f"Manifest path to write. Default: {MANIFEST_REL}")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write; exit 1 when the manifest on disk differs from what would be generated.",
    )
    return cli.add_machine_args(parser)


def execute(args, result: cli.RunResult) -> None:
    """Generate the manifest, then write it or compare it."""
    target = paths.resolve_under_repo(args.out_dir)
    result.set_out_dir(target.parent)
    rendered = json.dumps(build_manifest(), ensure_ascii=False, indent=2) + "\n"
    current = target.read_text(encoding="utf-8") if target.is_file() else ""
    up_to_date = current == rendered
    result.count("tools", len(TOOL_MODULES))
    result.extra["up_to_date"] = up_to_date

    if args.check:
        result.add_output(target, "manifest", written=False)
        if not up_to_date:
            raise cli.ToolError(f"{paths.rel_to_repo(target)} is out of date; run {ENTRY}")
        return

    if not args.dry_run:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered, encoding="utf-8")
    result.add_output(target, "manifest")


def main() -> int:
    """Entry point. Returns the process exit code."""
    paths.ensure_import_paths()
    return cli.run(TOOL, build_parser, execute)


if __name__ == "__main__":
    raise SystemExit(main())
