"""Sample indexing behind the interactive viewer.

This module holds the read-only data layer of ``tools/view_motion.py``: it opens
several motion banks at once, decides which sample keys the sidebar shows, and
turns one selected key into the JSON payload the page draws.

Why the shapes are peeked rather than loaded
--------------------------------------------
The sidebar needs one number per sample -- its frame count -- and nothing else.
Reading it by decompressing every member of a four-thousand-sample bank costs
tens of seconds before the first pixel appears. An ``.npz`` is a zip of ``.npy``
members and each member declares its shape in a header of a few dozen bytes, so
:func:`peek_length` reads only that header. Loading the array is left for the
moment a sample is actually selected.

Tracks
------
Both viewer modes present the same thing to the browser: a list of *tracks*, one
per bank, each carrying joints for the selected sample. Edit mode builds its
tracks by splicing (see :mod:`toolkit.edit_pairs`) instead of by reading a bank,
but the payload is identical, so the page has one rendering path.

Conditioning text is resolved in a fixed order, first hit wins:

1. ``<key>::text`` inside the bank, then ``<base-key>::text``;
2. the ``--text-map`` JSONL, by full key and then by the parsed sample name;
3. the event cache, by ``local_text`` and then ``caption``.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import paths
from .bank_io import TEXT_SUFFIX, base_key, decode_text
from .cli import MissingInputError, log
from .convert import rotroot135_to_joints, split_rotroot135

# The 22-joint kinematic chains and their names, as every viewer in this
# repository draws them. Kept here so the page and the API agree on one list.
CHAINS = [
    [0, 2, 5, 8, 11],
    [0, 1, 4, 7, 10],
    [0, 3, 6, 9, 12, 15],
    [9, 14, 17, 19, 21],
    [9, 13, 16, 18, 20],
]

JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]

# Distinct, print-safe stage colours assigned to banks in declaration order.
# The first is the mesh viewer's own coral so a single-bank page looks unchanged.
BANK_COLORS = ["#f15f6b", "#4f78ff", "#00b894", "#d89a16", "#8165a9", "#e8603c", "#3d6b5a"]

ROUND_DECIMALS = 5


class UnknownTrack(KeyError):
    """The caller named a track this viewer is not serving.

    A subclass of :class:`KeyError` so that callers which only distinguish
    "something was not found" keep working, but distinguishable from a missing
    sample key -- reporting an unknown track as a missing key produced messages
    like ``key not found: 'unknown bank: gt'``.
    """



def peek_length(bank: Any, key: str) -> int:
    """Return the frame count of one bank entry without decompressing it.

    Args:
        bank: An open ``NpzFile``.
        key: Member name inside the archive.

    Returns:
        The length of the first axis, or ``0`` when the header cannot be read
        and the array is not loadable either.
    """
    zf: zipfile.ZipFile | None = getattr(bank, "zip", None)
    if zf is not None:
        for member in (key + ".npy", key):
            try:
                with zf.open(member) as handle:
                    version = np.lib.format.read_magic(handle)
                    shape, _fortran, _dtype = np.lib.format._read_array_header(handle, version)
            except (KeyError, OSError, ValueError):
                continue
            return int(shape[0]) if shape else 0
    try:
        return int(np.asarray(bank[key]).shape[0])
    except Exception:  # noqa: BLE001 - a malformed member must not break the sidebar
        return 0


def parse_key(key: str) -> dict[str, Any]:
    """Split a sample key into the fields the sidebar displays.

    Two spellings appear across this repository's banks:
    ``verb|name|start|end`` event keys, and plain ``name`` keys. Either may
    carry a ``::tag`` suffix such as ``::txt00``.

    Returns:
        A dict with ``verb``, ``name``, ``seg`` and ``run``. ``seg`` is metadata
        only: its stored end convention is preserved and never used as a Python
        slice bound.
    """
    parts = str(key).split("::")
    run = parts[1] if len(parts) > 1 else ""
    core = parts[0]
    verb = ""
    seg: list[int] = []
    if "|" in core:
        fields = core.split("|")
        verb = fields[0] if fields else ""
        name = fields[1] if len(fields) > 1 else ""
        if len(fields) >= 4:
            try:
                seg = [int(fields[2]), int(fields[3])]
            except ValueError:
                seg = []
    else:
        name = core
    return {"verb": verb, "name": name, "seg": seg, "run": run}


def event_text(item: dict[str, Any]) -> str:
    """Pull the display text out of one event-cache item."""
    if not isinstance(item, dict):
        return ""
    event = item.get("event") if isinstance(item.get("event"), dict) else {}
    local = str((event or {}).get("local_text", "") or "").strip()
    if local:
        return local
    return str(item.get("caption", "") or "").strip()


@dataclass
class Track:
    """One named motion source drawn on the stage."""

    name: str
    label: str
    color: str
    source: str = ""
    path: Path | None = None
    keys: list[str] = field(default_factory=list)
    lengths: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "color": self.color,
            "source": self.source,
            "count": len(self.keys),
        }


class BankTracks:
    """Several motion banks opened together, indexed by sample key.

    Args:
        specs: Parsed ``--bank`` values, in command-line order.
        text_map: ``key -> text`` mapping from ``--text-map``.
        event_items: ``key -> item`` mapping from ``--event-cache``.
        joint_backend: ``approx`` for the model-free rest-skeleton
            reconstruction the browser viewers have always used, or ``smpl_fk``
            for real SMPL forward kinematics. The two are not interchangeable.
        smpl_model_path: Needed only by the ``smpl_fk`` backend.

    Raises:
        MissingInputError: If a bank file is absent or cannot be opened.
    """

    mode = "bank"

    def __init__(
        self,
        specs: list[Any],
        text_map: dict[str, str] | None = None,
        event_items: dict[str, Any] | None = None,
        joint_backend: str = "approx",
        smpl_model_path: Path | None = None,
    ) -> None:
        self.text_map = dict(text_map or {})
        self.event_items = dict(event_items or {})
        self.joint_backend = joint_backend
        self.smpl_model_path = smpl_model_path
        self._smpl_model: Any | None = None

        self.tracks: list[Track] = []
        self._banks: dict[str, Any] = {}
        for index, spec in enumerate(specs):
            if not spec.path.is_file():
                raise MissingInputError(f"bank not found: {paths.rel_to_repo(spec.path)}")
            try:
                bank = np.load(str(spec.path), allow_pickle=True)
            except Exception as exc:  # noqa: BLE001 - reported as a missing input, not a traceback
                raise MissingInputError(
                    f"cannot read bank {paths.rel_to_repo(spec.path)}: {exc}"
                ) from exc
            keys = sorted(k for k in bank.files if not k.endswith(TEXT_SUFFIX))
            track = Track(
                name=spec.name,
                label=spec.label,
                color=BANK_COLORS[index % len(BANK_COLORS)],
                source=paths.rel_to_repo(spec.path),
                path=spec.path,
                keys=keys,
                lengths={k: peek_length(bank, k) for k in keys},
            )
            self._banks[spec.name] = bank
            self.tracks.append(track)
            log(f"[view_motion] bank {spec.name}: {len(keys)} samples from {track.source}")

        self.union_keys = sorted({k for t in self.tracks for k in t.keys})
        common: set[str] | None = None
        for track in self.tracks:
            common = set(track.keys) if common is None else (common & set(track.keys))
        self.common_keys = sorted(common or set())
        self._rows_cache: dict[bool, list[dict[str, Any]]] = {}

    # -- text -------------------------------------------------------------

    def text_for(self, key: str) -> str:
        """Resolve the conditioning text of one sample. See the module docstring."""
        for track in self.tracks:
            bank = self._banks[track.name]
            if key not in track.keys:
                continue
            for text_key in (key + TEXT_SUFFIX, base_key(key) + TEXT_SUFFIX):
                if text_key in bank.files:
                    text = decode_text(bank[text_key]).strip()
                    if text:
                        return text
        parsed = parse_key(key)
        for candidate in (key, base_key(key), parsed["name"]):
            if candidate and candidate in self.text_map:
                text = str(self.text_map[candidate]).strip()
                if text:
                    return text
        for candidate in (key, base_key(key)):
            if candidate in self.event_items:
                text = event_text(self.event_items[candidate])
                if text:
                    return text
        return ""

    # -- rows -------------------------------------------------------------

    def rows(self, intersect: bool = False) -> list[dict[str, Any]]:
        """Build one sidebar record per key, cached per intersection setting."""
        if intersect in self._rows_cache:
            return self._rows_cache[intersect]
        keys = self.common_keys if intersect else self.union_keys
        rows: list[dict[str, Any]] = []
        for key in keys:
            parsed = parse_key(key)
            present = [t.name for t in self.tracks if key in t.lengths]
            lengths = {t.name: t.lengths.get(key, 0) for t in self.tracks if key in t.lengths}
            item = self.event_items.get(key) or self.event_items.get(base_key(key)) or {}
            event = item.get("event") if isinstance(item, dict) and isinstance(item.get("event"), dict) else {}
            rows.append(
                {
                    "key": key,
                    "verb": parsed["verb"] or str((event or {}).get("verb", "") or ""),
                    "name": parsed["name"],
                    "seg": parsed["seg"] or (list(item.get("seg")) if isinstance(item, dict) and isinstance(item.get("seg"), (list, tuple)) else []),
                    "run": parsed["run"],
                    "T": max(lengths.values()) if lengths else 0,
                    "lengths": lengths,
                    "banks": present,
                    "missing": [t.name for t in self.tracks if key not in t.lengths],
                    "text": self.text_for(key),
                    "parts_hint": [str(x) for x in ((event or {}).get("parts_hint") or [])],
                }
            )
        rows.sort(key=lambda r: (r["verb"], r["key"]))
        self._rows_cache[intersect] = rows
        return rows

    def verbs(self, intersect: bool = False) -> list[str]:
        """Sorted distinct non-empty verbs across the visible rows."""
        return sorted({r["verb"] for r in self.rows(intersect) if r["verb"]})

    # -- samples ----------------------------------------------------------

    @property
    def smpl_model(self) -> Any:
        """The lazily instantiated ``SMPLJoint`` used by the ``smpl_fk`` backend."""
        if self._smpl_model is None:
            from .convert import load_smpl_joint_model

            if self.smpl_model_path is None or not Path(self.smpl_model_path).is_file():
                raise MissingInputError(
                    "joint backend 'smpl_fk' needs --smpl-model; the body model is not "
                    "redistributed with this repository"
                )
            self._smpl_model = load_smpl_joint_model(self.smpl_model_path)
        return self._smpl_model

    def rotroot135(self, track_name: str, key: str) -> np.ndarray:
        """Return one raw ``[T,135]`` sample from one bank.

        Raises:
            KeyError: If the track or the key is unknown.
        """
        if track_name not in self._banks:
            raise UnknownTrack(f"unknown track: {track_name}")
        bank = self._banks[track_name]
        if key not in bank.files:
            raise KeyError(key)
        arr = np.asarray(bank[key], dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        return arr

    def joints(self, track_name: str, key: str) -> np.ndarray:
        """Reconstruct world-space joints ``[T,22,3]`` for one bank sample."""
        arr = self.rotroot135(track_name, key)
        model = self.smpl_model if self.joint_backend == "smpl_fk" else None
        joints = rotroot135_to_joints(arr, backend=self.joint_backend, smpl_model=model)
        if not bool(np.isfinite(joints).all()):
            joints = np.nan_to_num(joints, nan=0.0, posinf=0.0, neginf=0.0)
        return joints

    def motion(self, track_name: str, key: str) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(root_pos[T,3], rot6d[T,22,6])`` for the mesh path."""
        return split_rotroot135(self.rotroot135(track_name, key))

    def sample(self, key: str, stride: int = 1) -> dict[str, Any]:
        """Build the ``/api/sample`` payload for one key.

        Args:
            key: Exact sample key.
            stride: Positive temporal subsampling step.

        Returns:
            The row metadata plus one entry per track that holds the key, with
            joints rounded to five decimals -- the precision every viewer in
            this repository has always sent to the browser.

        Raises:
            KeyError: If no track holds the key.
        """
        stride = max(1, int(stride))
        row = next((r for r in self.rows(False) if r["key"] == key), None)
        if row is None:
            raise KeyError(key)
        tracks_out = []
        for track in self.tracks:
            if key not in track.lengths:
                tracks_out.append(
                    {"name": track.name, "label": track.label, "color": track.color,
                     "present": False, "T": 0, "joints": None}
                )
                continue
            joints = self.joints(track.name, key)[::stride]
            tracks_out.append(
                {
                    "name": track.name,
                    "label": track.label,
                    "color": track.color,
                    "present": True,
                    "T": int(joints.shape[0]),
                    "joints": np.round(joints, ROUND_DECIMALS).tolist(),
                }
            )
        return {
            "key": key,
            "stride": stride,
            "row": row,
            "text": row.get("text", ""),
            "chains": CHAINS,
            "joint_names": JOINT_NAMES,
            "tracks": tracks_out,
        }

    def info(self) -> dict[str, Any]:
        """Static description of what this viewer instance is showing."""
        return {
            "mode": self.mode,
            "tracks": [t.to_dict() for t in self.tracks],
            "union_keys": len(self.union_keys),
            "common_keys": len(self.common_keys),
            "joint_backend": self.joint_backend,
            "chains": CHAINS,
            "joint_names": JOINT_NAMES,
            "text_map_entries": len(self.text_map),
            "event_cache_items": len(self.event_items),
        }


def filter_rows(rows: list[dict[str, Any]], params: dict[str, list[str]]) -> dict[str, Any]:
    """Filter, sort and paginate sidebar rows for ``/api/list``.

    Args:
        rows: Every row the current mode offers.
        params: ``parse_qs``-style mapping. Supported fields are exact ``verb``,
            free-text ``q``, ``sort`` (``key``/``length_desc``/``length_asc``),
            ``offset`` and ``limit``. ``limit`` is clamped to ``[1,500]`` and
            defaults to 80, matching the viewers this tool replaces.

    Returns:
        A JSON-ready page of rows with pagination counts and the verb list.
    """
    verb = (params.get("verb", [""])[0] or "").strip()
    query = (params.get("q", [""])[0] or "").strip().lower()
    sort = (params.get("sort", ["key"])[0] or "key")
    try:
        offset = max(0, int(params.get("offset", ["0"])[0]))
    except ValueError:
        offset = 0
    try:
        limit = max(1, min(500, int(params.get("limit", ["80"])[0])))
    except ValueError:
        limit = 80

    all_count = len(rows)
    if verb:
        rows = [r for r in rows if r.get("verb") == verb]
    if query:
        def hit(row: dict[str, Any]) -> bool:
            blob = " ".join(
                str(row.get(fieldname, "") or "")
                for fieldname in ("key", "verb", "name", "text", "caption_orig", "local_text_b")
            ).lower()
            return query in blob

        rows = [r for r in rows if hit(r)]
    if sort == "length_desc":
        rows = sorted(rows, key=lambda r: (-int(r.get("T", 0)), r["key"]))
    elif sort == "length_asc":
        rows = sorted(rows, key=lambda r: (int(r.get("T", 0)), r["key"]))
    else:
        rows = sorted(rows, key=lambda r: r["key"])
    page = rows[offset: offset + limit]
    verbs = sorted({r.get("verb", "") for r in rows if r.get("verb")})
    return {
        "rows": page,
        "total": len(rows),
        "offset": offset,
        "limit": limit,
        "all_count": all_count,
        "verbs": [{"verb": v} for v in verbs],
    }
