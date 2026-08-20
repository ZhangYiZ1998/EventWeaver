"""Shared CLI conventions for every batch tool under ``tools/``.

The contract an automated caller can rely on
-------------------------------------------
* Flags are kebab-case (``--out-dir``, never ``--out_dir``).
* ``--json`` makes stdout carry **exactly one** JSON object and nothing else.
  All human-readable progress goes to stderr, so ``json.loads(stdout)`` never
  needs filtering. This holds for successes, for failures, and for argparse
  usage errors. It also holds for the model-loading code these tools import:
  :func:`run` redirects stdout to stderr for the whole of a tool's work, because
  the generator, the judge and the SMPL loaders all ``print`` progress -- the
  judge alone prints one line per verb head -- and that used to land on stdout
  ahead of the result object.
* ``--dry-run`` reports the files that would be written and writes none of
  them, and still honours ``--json``. It validates the **model assets** it
  resolved -- checkpoints, judge and predictor artifacts, body models -- and
  exits 3 when one is missing, because a run pointed at a checkpoint that does
  not exist cannot succeed and the dry run is the cheap pass that should say
  so. Missing *data* inputs stay warnings on stderr: a clip a later step has
  not generated yet is a normal state, not an error.
* Exit codes:

  =====  ==========================================================
  code   meaning
  =====  ==========================================================
  0      success
  1      any other failure
  2      usage error (bad or missing flags, unknown subcommand)
  3      a required input is missing or unreadable
  =====  ==========================================================

* Every run that writes anything also writes ``run_meta.json`` next to its
  outputs, recording ``created_by``, ``argv``, ``git_rev`` and ``timestamp``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from . import paths

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_MISSING_INPUT = 3


class ToolError(Exception):
    """A failure that should be reported without a Python traceback."""

    exit_code = EXIT_ERROR


class UsageError(ToolError):
    """The caller passed an invalid combination of arguments."""

    exit_code = EXIT_USAGE


class MissingInputError(ToolError):
    """A required input file, directory or dependency is missing."""

    exit_code = EXIT_MISSING_INPUT


def log(message: str) -> None:
    """Write one human-readable progress line to stderr."""
    print(message, file=sys.stderr, flush=True)


def _json_requested(argv: Sequence[str] | None = None) -> bool:
    return "--json" in list(sys.argv if argv is None else argv)


def emit_json(payload: dict[str, Any]) -> None:
    """Write one JSON object to stdout, followed by a single newline."""
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, sort_keys=False))
    sys.stdout.write("\n")
    sys.stdout.flush()


class ToolArgumentParser(argparse.ArgumentParser):
    """An ``ArgumentParser`` that keeps the ``--json`` contract on usage errors.

    ``argparse`` normally exits 2 with a message on stderr and nothing on
    stdout. That is the right exit code, but a caller running with ``--json``
    would then read an empty stdout. This subclass emits the error as the single
    stdout JSON object in that case.
    """

    def error(self, message: str) -> None:  # type: ignore[override]
        if _json_requested():
            emit_json(
                {
                    "tool": self.prog,
                    "status": "error",
                    "error_type": "UsageError",
                    "error": message,
                    "exit_code": EXIT_USAGE,
                }
            )
        else:
            self.print_usage(sys.stderr)
            log(f"{self.prog}: error: {message}")
        raise SystemExit(EXIT_USAGE)


def new_parser(prog: str, description: str, epilog: str = "") -> ToolArgumentParser:
    """Create a parser that follows the conventions in this module's docstring."""
    return ToolArgumentParser(
        prog=prog,
        description=description,
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def add_machine_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add ``--dry-run`` and ``--json``, which every batch tool must accept."""
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report the files that would be written and write none of them.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print exactly one JSON result object to stdout; logs go to stderr.",
    )
    return parser


def add_out_dir_arg(parser: argparse.ArgumentParser, default: str, help_text: str = "") -> None:
    """Add the single output-root flag. Relative values resolve against the repo root."""
    parser.add_argument(
        "--out-dir",
        default=default,
        help=help_text or f"Root directory for every artifact this tool writes. Default: {default}",
    )


def add_bank_arg(parser: argparse.ArgumentParser, help_text: str = "", required: bool = False) -> None:
    """Add the repeatable input-bank flag shared by all bank-consuming tools.

    Args:
        parser: Parser to extend.
        help_text: Override for the default help string.
        required: Mark the flag required, for tools that have no default bank.
    """
    parser.add_argument(
        "--bank",
        action="append",
        default=[],
        required=required,
        metavar="NAME=PATH",
        help=help_text
        or "Input motion bank as NAME=PATH; NAME= may be omitted for a single bank. Repeatable.",
    )


def add_key_args(parser: argparse.ArgumentParser) -> None:
    """Add the shared sample-selection flags."""
    parser.add_argument(
        "--keys",
        action="append",
        default=[],
        metavar="KEY",
        help="Sample key to process. Repeatable.",
    )
    parser.add_argument(
        "--keys-file",
        default="",
        metavar="PATH",
        help="Text file with one sample key per line.",
    )


@dataclass
class Output:
    """One file or directory a tool wrote, or would write under ``--dry-run``."""

    path: str
    kind: str
    written: bool
    bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "kind": self.kind, "written": self.written, "bytes": self.bytes}


@dataclass
class RunResult:
    """Accumulates everything the single stdout JSON object will report."""

    tool: str
    dry_run: bool = False
    out_dir: str | None = None
    outputs: list[Output] = field(default_factory=list)
    counts: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    _started: float = field(default_factory=time.monotonic)

    def set_out_dir(self, path: Path) -> None:
        self.out_dir = paths.rel_to_repo(path)

    def add_output(self, path: Path, kind: str, written: bool | None = None) -> Path:
        """Record one artifact. ``written`` defaults to "not in a dry run"."""
        really_written = (not self.dry_run) if written is None else written
        size: int | None = None
        if really_written:
            try:
                size = path.stat().st_size
            except OSError:
                size = None
        self.outputs.append(
            Output(path=paths.rel_to_repo(path), kind=kind, written=really_written, bytes=size)
        )
        return path

    def count(self, name: str, value: Any) -> None:
        self.counts[name] = value

    def to_dict(self, status: str = "ok") -> dict[str, Any]:
        payload: dict[str, Any] = {
            "tool": self.tool,
            "status": status,
            "dry_run": self.dry_run,
            "out_dir": self.out_dir,
            "outputs": [o.to_dict() for o in self.outputs],
            "counts": self.counts,
            "elapsed_sec": round(time.monotonic() - self._started, 3),
            "exit_code": EXIT_OK if status == "ok" else EXIT_ERROR,
        }
        if self.extra:
            payload["extra"] = self.extra
        return payload

    def human_summary(self) -> str:
        # The verb has to follow what actually happened, not just ``--dry-run``:
        # a tool such as ``build_tools_manifest --check`` runs for real, reports
        # its planned output and writes nothing, and saying "wrote" there is a
        # lie in the one line a human is most likely to read.
        if self.dry_run:
            verb = "would write"
        elif any(out.written for out in self.outputs):
            verb = "wrote"
        else:
            verb = "left unchanged"
        lines = [f"[{self.tool}] {verb} {len(self.outputs)} artifact(s)"]
        if self.out_dir:
            lines.append(f"[{self.tool}] out-dir: {self.out_dir}")
        for out in self.outputs:
            lines.append(f"  - {out.kind}: {out.path}")
        return "\n".join(lines)


def write_run_meta(out_dir: Path, result: RunResult, tool_entry: str) -> None:
    """Write the C4 ``run_meta.json`` provenance record into ``out_dir``.

    Skipped, but still reported as a planned output, during a dry run.
    """
    meta_path = out_dir / "run_meta.json"
    if not result.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "created_by": tool_entry,
            "argv": list(sys.argv),
            "git_rev": paths.git_rev(),
            "timestamp": paths.utc_timestamp(),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    result.add_output(meta_path, "run_meta")


def require_file(path: Path, what: str) -> Path:
    """Return ``path`` if it is a readable file, else raise :class:`MissingInputError`."""
    if not path.is_file():
        raise MissingInputError(f"{what} not found: {paths.rel_to_repo(path)}")
    return path


def require_dir(path: Path, what: str) -> Path:
    """Return ``path`` if it is a directory, else raise :class:`MissingInputError`."""
    if not path.is_dir():
        raise MissingInputError(f"{what} not found: {paths.rel_to_repo(path)}")
    return path


def require_assets(assets: Sequence[tuple[str, Path, bool]]) -> None:
    """Check a tool's required model assets, in order, and stop at the first missing one.

    Tools call this from both their dry run and their real run, from the same
    asset list, so a dry run fails exactly where the real run would and with an
    identical message. Only the path is stat-ed: nothing is opened, imported or
    moved onto a device, which is what keeps a dry run cheap and GPU-free.

    Args:
        assets: ``(description, path, is_directory)`` triples, most fundamental
            first, because the first missing one is the error the caller sees.

    Raises:
        MissingInputError: On the first entry that is not present.
    """
    for what, path, is_dir in assets:
        if is_dir:
            require_dir(path, what)
        else:
            require_file(path, what)


def run(
    tool: str,
    build_parser: Callable[[], argparse.ArgumentParser],
    execute: Callable[[argparse.Namespace, RunResult], None],
    argv: Sequence[str] | None = None,
) -> int:
    """Parse arguments, run ``execute``, and honour the whole CLI contract.

    Args:
        tool: Tool name reported in the JSON result.
        build_parser: Builds the tool's argument parser.
        execute: Does the work, recording artifacts on the :class:`RunResult`.
        argv: Argument list, defaulting to ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    as_json = bool(getattr(args, "json", False))
    result = RunResult(tool=tool, dry_run=bool(getattr(args, "dry_run", False)))

    try:
        # Imported model code prints its progress with bare ``print``, which
        # would otherwise share stdout with the result object. Redirecting for
        # the duration of the work is what keeps the one-JSON-object promise
        # true no matter what a tool loads; the result itself is written after
        # the redirect has been undone.
        with contextlib.redirect_stdout(sys.stderr):
            execute(args, result)
    except ToolError as exc:
        payload = {
            "tool": tool,
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "exit_code": exc.exit_code,
            "dry_run": result.dry_run,
        }
        if as_json:
            emit_json(payload)
        else:
            log(f"[{tool}] {type(exc).__name__}: {exc}")
        return exc.exit_code
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError) as exc:
        payload = {
            "tool": tool,
            "status": "error",
            "error_type": "MissingInputError",
            "error": str(exc),
            "exit_code": EXIT_MISSING_INPUT,
            "dry_run": result.dry_run,
        }
        if as_json:
            emit_json(payload)
        else:
            log(f"[{tool}] missing input: {exc}")
        return EXIT_MISSING_INPUT
    except KeyboardInterrupt:
        log(f"[{tool}] interrupted")
        return EXIT_ERROR
    except Exception as exc:  # noqa: BLE001 - deliberate: one exit-code surface
        import traceback

        if as_json:
            emit_json(
                {
                    "tool": tool,
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "exit_code": EXIT_ERROR,
                    "dry_run": result.dry_run,
                }
            )
        else:
            traceback.print_exc()
        return EXIT_ERROR

    if as_json:
        emit_json(result.to_dict("ok"))
    else:
        log(result.human_summary())
    return EXIT_OK
