"""Reading motion banks and resolving which samples to work on.

A *bank* is one ``.npz`` (or ``.npy``) file holding motion for many samples,
keyed by sample id. Two side conventions appear throughout the repository and
are handled here rather than in each tool:

``<key>::txt00``
    Chain outputs suffix the sample key with the text index used to produce it.
``<key>::text``
    A ``uint8`` byte array carrying the prompt that produced ``<key>``.

The command-line spelling is ``--bank NAME=PATH``, repeatable. ``NAME=`` may be
omitted when there is only one bank, in which case the file stem becomes the
name. The older three-field spelling ``key,label,path`` is still accepted so
that existing mesh-bundle commands keep working.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import paths
from .cli import MissingInputError, UsageError
from .convert import motion_score, parse_motion_array

TEXT_SUFFIX = "::text"


@dataclass(frozen=True)
class BankSpec:
    """One named input bank."""

    name: str
    label: str
    path: Path

    def to_dict(self) -> dict[str, str]:
        return {"key": self.name, "label": self.label, "source": paths.rel_to_repo(self.path)}


def parse_bank_spec(raw: str) -> BankSpec:
    """Parse one ``--bank`` value.

    Accepted spellings:
        ``PATH``                  name and label taken from the file stem
        ``NAME=PATH``             label defaults to NAME
        ``NAME:LABEL=PATH``       explicit display label
        ``NAME,LABEL,PATH``       legacy three-field form

    Raises:
        UsageError: If the value cannot be parsed.
    """
    text = raw.strip()
    if not text:
        raise UsageError("--bank was given an empty value")

    if "=" not in text and text.count(",") == 2:
        name, label, path = (part.strip() for part in text.split(",", 2))
        if not path:
            raise UsageError(f"--bank {raw!r}: missing path in NAME,LABEL,PATH form")
        return BankSpec(name=name, label=label or name, path=paths.resolve_under_repo(path))

    if "=" in text:
        head, path = text.split("=", 1)
        head = head.strip()
        path = path.strip()
        if not path:
            raise UsageError(f"--bank {raw!r}: missing path after '='")
        if ":" in head:
            name, label = (part.strip() for part in head.split(":", 1))
        else:
            name, label = head, head
        if not name:
            raise UsageError(f"--bank {raw!r}: missing name before '='")
        return BankSpec(name=name, label=label or name, path=paths.resolve_under_repo(path))

    resolved = paths.resolve_under_repo(text)
    stem = resolved.stem or "bank"
    return BankSpec(name=stem, label=stem, path=resolved)


def parse_bank_specs(raw_values: list[str], default: list[BankSpec] | None = None) -> list[BankSpec]:
    """Parse every ``--bank`` value, falling back to ``default`` when none given.

    Raises:
        UsageError: If nothing was given and there is no default.
    """
    if raw_values:
        specs = [parse_bank_spec(v) for v in raw_values]
        seen: set[str] = set()
        for spec in specs:
            if spec.name in seen:
                raise UsageError(f"--bank name {spec.name!r} was given more than once")
            seen.add(spec.name)
        return specs
    if default:
        return list(default)
    raise UsageError("no --bank given and this tool has no default bank")


def read_keys(keys: list[str], keys_file: str, default: list[str] | None = None) -> list[str]:
    """Resolve the requested sample keys from ``--keys`` / ``--keys-file``.

    ``--keys`` wins over ``--keys-file``; ``default`` is used when neither is
    given. An empty result is returned as an empty list, which callers treat as
    "auto-select".

    Raises:
        MissingInputError: If ``--keys-file`` was given but does not exist.
    """
    if keys:
        return [k.strip() for k in keys if k.strip()]
    if keys_file:
        path = paths.resolve_under_repo(keys_file)
        if not path.is_file():
            raise MissingInputError(f"--keys-file not found: {paths.rel_to_repo(path)}")
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return list(default or [])


def decode_text(arr: np.ndarray) -> str:
    """Decode a ``<key>::text`` byte array into a UTF-8 string."""
    try:
        return bytes(np.asarray(arr, dtype=np.uint8).tolist()).decode("utf-8", errors="ignore")
    except Exception:  # noqa: BLE001 - malformed legacy side entries are non-fatal
        return ""


def open_bank(path: Path) -> Any:
    """Open an ``.npz`` bank.

    Raises:
        MissingInputError: If the file does not exist.
    """
    if not path.is_file():
        raise MissingInputError(f"bank not found: {paths.rel_to_repo(path)}")
    return np.load(path, allow_pickle=True)


def list_motion_keys(bank: Any) -> list[str]:
    """Return the motion-like entry keys of an open bank, best candidates first."""
    scored: list[tuple[int, str]] = []
    for key in bank.files:
        if key.endswith(TEXT_SUFFIX):
            continue
        score = motion_score(bank[key])
        if score >= 0:
            scored.append((score, key))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [key for _, key in scored]


def base_key(key: str) -> str:
    """Strip a ``::txt00``-style suffix, returning the underlying sample id."""
    return key.rsplit("::", 1)[0] if "::" in key else key


def load_motion(path: Path, key: str = "") -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load one motion from an NPY or NPZ bank.

    NPZ files may expose a top-level ``root_pos`` with ``full_rot6d``/``rot6d``,
    or many keyed rotroot135 arrays. Without ``key`` the highest-scoring
    motion-like entry is selected. A sibling ``<key>::text`` entry, or the one
    belonging to the base key, is decoded into the metadata when present.

    Returns:
        Float32 root positions ``[T,3]`` in metres, float32 local rotations
        ``[T,22,6]``, and metadata with ``source``, ``key``, the NPZ ``files``
        list and an optional ``text``.

    Raises:
        MissingInputError: If the file is absent or holds no motion-like entry.
        KeyError: If an explicitly requested key is not in the bank.
    """
    if not path.is_file():
        raise MissingInputError(f"motion file not found: {paths.rel_to_repo(path)}")

    if path.suffix.lower() == ".npy":
        arr = np.load(path, allow_pickle=True)
        root, rot, src = parse_motion_array(arr, source=path.name)
        return root, rot, {"source": src, "key": ""}

    bank = np.load(path, allow_pickle=True)
    meta: dict[str, Any] = {"files": list(bank.files)}
    if "root_pos" in bank.files and "full_rot6d" in bank.files:
        root = np.asarray(bank["root_pos"], dtype=np.float32)
        rot = np.asarray(bank["full_rot6d"], dtype=np.float32)
        meta.update({"source": "top-level:root_pos+full_rot6d", "key": key})
        return root, rot, meta
    if "root_pos" in bank.files and "rot6d" in bank.files:
        root = np.asarray(bank["root_pos"], dtype=np.float32)
        rot = np.asarray(bank["rot6d"], dtype=np.float32)
        meta.update({"source": "top-level:root_pos+rot6d", "key": key})
        return root, rot, meta

    selected = key
    if selected:
        if selected not in bank.files:
            raise KeyError(f"Key not found: {selected}. Available examples: {bank.files[:20]}")
    else:
        candidates = list_motion_keys(bank)
        if not candidates:
            raise MissingInputError(
                f"no motion-like entry in {paths.rel_to_repo(path)}. Keys: {bank.files[:40]}"
            )
        selected = candidates[0]

    root, rot, src = parse_motion_array(bank[selected], source=selected)
    meta.update({"source": src, "key": selected})
    for text_key in (selected + TEXT_SUFFIX, base_key(selected) + TEXT_SUFFIX):
        if text_key in bank.files:
            meta["text"] = decode_text(bank[text_key])
            break
    return root, rot, meta


def load_rotroot135(path: Path, key: str = "rotroot135") -> np.ndarray:
    """Load a single stored rotroot135 array from a clip NPZ.

    Args:
        path: NPZ written by the generation or composition tools.
        key: Entry name; the stored clips use ``rotroot135``.

    Raises:
        MissingInputError: If the file or the entry is missing.
    """
    if not path.is_file():
        raise MissingInputError(f"clip not found: {paths.rel_to_repo(path)}")
    data = np.load(str(path), allow_pickle=True)
    if key not in data.files:
        raise MissingInputError(
            f"entry {key!r} not found in {paths.rel_to_repo(path)} (has: {list(data.files)[:10]})"
        )
    return np.asarray(data[key], dtype=np.float32)


def load_event_items(path: Path | None) -> dict[str, Any]:
    """Load the ``items`` mapping of an event-cache JSON.

    A missing file, or a JSON object without a dictionary ``items``, yields an
    empty mapping on purpose: display metadata is optional and its absence must
    not stop a render.
    """
    if path is None or not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("items"), dict):
        return data["items"]
    return {}


def load_text_jsonl(path: Path | None) -> dict[str, str]:
    """Load a ``key -> text`` mapping from a JSON Lines side file.

    Each line is an object; the sample id is read from ``key``, ``id`` or
    ``name`` and the prompt from ``text``, ``caption`` or ``local_text``.
    Unparseable lines are skipped.
    """
    if path is None or not path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        key = row.get("key") or row.get("id") or row.get("name")
        text = row.get("text") or row.get("caption") or row.get("local_text")
        if key and text:
            out[str(key)] = str(text)
    return out
