"""EXP4 edit pairs: ground-truth context spliced around a generated B segment.

An *edit pair* replaces one event of a source motion with a different event. The
generated result covers only the replacement (the B segment), so seeing the edit
in place means putting the untouched ground-truth context back around it: the
frames before the replaced event, then the generated segment, then the frames
after. That splice is what :func:`stitch_edit_segments` does, and it is the only
reason this module exists rather than the viewer simply drawing a bank.

Alignment rule
--------------
The generated segment starts wherever the generator happened to put it, so it is
rigidly moved: its first frame's root translation and yaw are matched to the last
frame of the prefix (or to the world origin when the pair has no prefix). The
suffix is then matched to the last frame of the aligned segment. Nothing is
blended across the seams, and no local joint rotation is touched.

Two modes
---------
With one or more directories of generated NPZ results this reproduces
``motionlab/viz_edit_results.py``: one spliced track per directory, each
directory's repeated runs averaged per key. With no generated directory it
degrades to ``common/exp_eval/viz_edit_pairs_review.py``: the source motion and
the donor motion side by side, with the A and B event bounds reported so the
page can highlight them.

Compatibility note kept deliberately
------------------------------------
:func:`load_gt_rotroot135` applies ``features * std + mean`` to the raw output of
``_motion16_to_138``. That expression normally denotes de-normalization and may
double-transform already-raw features. Both original viewers do exactly this, and
the EXP4 figures were selected by looking at that geometry, so the behaviour is
reproduced rather than corrected. Changing it would silently move every EXP4
sample away from what was published.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from . import paths
from .cli import MissingInputError, log
from .convert import rot6d_to_rotmat, rotroot135_to_joints
from .viewer_data import BANK_COLORS, CHAINS, JOINT_NAMES, ROUND_DECIMALS, Track

MEAN_REL = "motionlab/datasets/custom138/Mean.npy"
STD_REL = "motionlab/datasets/custom138/Std.npy"


# -- rigid alignment ---------------------------------------------------------


def extract_yaw(frame135: np.ndarray) -> float:
    """Yaw angle, in radians, of one ``rotroot135`` frame's root rotation."""
    rot = rot6d_to_rotmat(np.asarray(frame135[:6], dtype=np.float32).reshape(1, 6)).squeeze()
    return float(np.arctan2(rot[0, 2], rot[2, 2]))


def apply_yaw_rot(seg: np.ndarray, yaw: float) -> np.ndarray:
    """Rotate a ``[T,135]`` segment about the vertical axis by ``yaw`` radians."""
    seg = seg.copy()
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    x, z = seg[:, 132].copy(), seg[:, 134].copy()
    seg[:, 132] = c * x + s * z
    seg[:, 134] = -s * x + c * z
    r_yaw = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    r_old = rot6d_to_rotmat(seg[:, :6].reshape(-1, 6))
    r_new = r_yaw[None] @ r_old
    seg[:, :3] = r_new[:, :, 0]
    seg[:, 3:6] = r_new[:, :, 1]
    return seg


def align_seg_to(seg: np.ndarray, target_pos: np.ndarray, target_yaw: float) -> np.ndarray:
    """Place a segment's first root at a target position and yaw.

    Args:
        seg: Float array shaped ``[T,135]`` with ``T > 0``.
        target_pos: Root translation shaped ``[3]`` in metres.
        target_yaw: Desired first-frame yaw in radians.

    Returns:
        An aligned copy shaped ``[T,135]``. Local joint rotations and relative
        root motion are preserved apart from the global yaw transform.
    """
    seg = seg.copy()
    cur_pos = seg[0, 132:135].copy()
    cur_yaw = extract_yaw(seg[0])
    seg[:, 132:135] -= cur_pos[None]
    seg = apply_yaw_rot(seg, -cur_yaw)
    seg = apply_yaw_rot(seg, target_yaw)
    seg[:, 132:135] += target_pos[None]
    return seg


def stitch_edit_segments(
    pre_a: np.ndarray | None,
    gen_b: np.ndarray,
    post_a: np.ndarray | None,
) -> np.ndarray:
    """Rigidly concatenate unchanged context and a generated edit segment.

    Args:
        pre_a: Optional prefix ``[T_pre,135]``.
        gen_b: Non-empty generated edit ``[T_b,135]``.
        post_a: Optional suffix ``[T_post,135]``.

    Returns:
        Concatenated float array shaped ``[T_pre+T_b+T_post,135]``. No
        transition blending is applied at either seam.
    """
    parts: list[np.ndarray] = []
    if pre_a is not None and len(pre_a) > 0:
        parts.append(pre_a)
        ref_pos = pre_a[-1, 132:135].copy()
        ref_yaw = extract_yaw(pre_a[-1])
    else:
        ref_pos = np.zeros(3, dtype=np.float32)
        ref_yaw = 0.0
    aligned_b = align_seg_to(gen_b, ref_pos, ref_yaw)
    parts.append(aligned_b)
    if post_a is not None and len(post_a) > 0:
        parts.append(align_seg_to(post_a, aligned_b[-1, 132:135].copy(), extract_yaw(aligned_b[-1])))
    return np.concatenate(parts, axis=0)


# -- ground truth ------------------------------------------------------------


def load_custom138_stats() -> tuple[np.ndarray, np.ndarray]:
    """Load the CUSTOM138 mean and standard deviation arrays.

    Raises:
        MissingInputError: If either file is absent.
    """
    mean_path = paths.REPO_ROOT / MEAN_REL
    std_path = paths.REPO_ROOT / STD_REL
    for path in (mean_path, std_path):
        if not path.is_file():
            raise MissingInputError(f"CUSTOM138 statistics not found: {paths.rel_to_repo(path)}")
    return (
        np.load(str(mean_path)).astype(np.float32),
        np.load(str(std_path)).astype(np.float32),
    )


def load_gt_rotroot135(
    motion_id: str,
    motion_dir: Path,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Load one raw motion16 file as ``rotroot135``, rebased to its first frame.

    See the module docstring for why the ``features * std + mean`` step is kept.

    Raises:
        MissingInputError: If the motion file is absent.
    """
    from rfmotion.data.Custom138 import _motion16_to_138  # noqa: PLC0415 - needs sys.path bootstrap

    path = motion_dir / f"{motion_id}.npy"
    if not path.is_file():
        raise MissingInputError(f"ground-truth motion not found: {paths.rel_to_repo(path)}")
    arr = np.load(str(path)).astype(np.float32)
    feat138 = _motion16_to_138(arr)
    denorm = feat138 * std + mean
    rot6d = denorm[:, :132]
    root_pos = denorm[:, 132:135] - denorm[:1, 132:135]
    return np.concatenate([rot6d, root_pos], axis=1)


def load_npz_dir(npz_dir: Path | None) -> dict[str, np.ndarray]:
    """Average every repeated ``[T,135]`` value by sample key across a directory.

    A directory of ``run_XX.npz`` files holds one generation run each. The
    viewer shows their per-key mean, as ``viz_edit_results.py`` does.
    """
    if npz_dir is None or not npz_dir.is_dir():
        return {}
    runs: dict[str, list[np.ndarray]] = {}
    for path in sorted(npz_dir.glob("*.npz")):
        data = np.load(str(path))
        for key in data.files:
            runs.setdefault(key, []).append(data[key])
    return {k: np.mean(np.stack(v, axis=0), axis=0) for k, v in runs.items()}


def edited_caption(caption_orig: str, local_text_b: str, word_start: Any, word_end: Any) -> str:
    """Rewrite the source caption with the replacement event's wording."""
    words = re.findall(r"[A-Za-z0-9\-']+", caption_orig or "")
    b_tokens = re.findall(r"[A-Za-z0-9\-']+", local_text_b or "")
    if word_start is not None and word_end is not None:
        return " ".join(words[: int(word_start)] + b_tokens + words[int(word_end) + 1:])
    return (caption_orig or "").rstrip(".") + ", " + (local_text_b or "") + "."


# -- the index ---------------------------------------------------------------


class EditPairTracks:
    """Edit pairs presented with the same track interface as a set of banks.

    Args:
        pairs_path: The ``--pairs-json`` array of pair records.
        motion_dir: Directory of raw motion16 ``<motion_id>.npy`` ground truth.
        gen_dirs: ``name -> directory`` of generated NPZ results. Empty turns on
            the pair-review behaviour.
        joint_backend: As in :class:`toolkit.viewer_data.BankTracks`.
        smpl_model_path: Needed only by the ``smpl_fk`` backend.

    Raises:
        MissingInputError: If the pair JSON, the motion directory or the
            CUSTOM138 statistics are absent.
    """

    mode = "edit"

    def __init__(
        self,
        pairs_path: Path,
        motion_dir: Path,
        gen_dirs: dict[str, Path] | None = None,
        joint_backend: str = "approx",
        smpl_model_path: Path | None = None,
    ) -> None:
        if not pairs_path.is_file():
            raise MissingInputError(f"--pairs-json not found: {paths.rel_to_repo(pairs_path)}")
        if not motion_dir.is_dir():
            raise MissingInputError(f"--motion-dir not found: {paths.rel_to_repo(motion_dir)}")
        self.pairs_path = pairs_path
        self.motion_dir = motion_dir
        self.joint_backend = joint_backend
        self.smpl_model_path = smpl_model_path
        self._smpl_model: Any | None = None

        mean, std = load_custom138_stats()
        pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
        if not isinstance(pairs, list):
            raise MissingInputError(f"--pairs-json is not a JSON array: {paths.rel_to_repo(pairs_path)}")

        self.generated: dict[str, dict[str, np.ndarray]] = {}
        for name, directory in (gen_dirs or {}).items():
            loaded = load_npz_dir(directory)
            self.generated[name] = loaded
            log(f"[view_motion] edit results {name}: {len(loaded)} keys from {paths.rel_to_repo(directory)}")
            # A directory that exists but holds no usable NPZ is the one failure
            # that would otherwise pass silently: the track is still created, so
            # the page looks right, but it can never show anything -- and if
            # every generated directory is like that the viewer quietly drops
            # back to pair review. Say so rather than let it be discovered by a
            # blank stage.
            if not loaded:
                log(f"[view_motion] warning: {name} track will stay empty -- "
                    f"no readable .npz samples in {paths.rel_to_repo(directory)}")
        self.review_mode = not any(self.generated.values())
        if self.review_mode and gen_dirs:
            log("[view_motion] warning: no generated results were loaded from any of "
                f"{', '.join(sorted(gen_dirs))}; falling back to ground-truth pair review")

        needed: set[str] = set()
        if self.review_mode:
            for pair in pairs:
                needed.add(str(pair["src_motion_id"]))
                if pair.get("dst_motion_id"):
                    needed.add(str(pair["dst_motion_id"]))
        else:
            gen_keys = {k for table in self.generated.values() for k in table}
            needed = {k.split("|")[0] for k in gen_keys}
        self.gt_cache: dict[str, np.ndarray] = {}
        for motion_id in sorted(needed):
            try:
                self.gt_cache[motion_id] = load_gt_rotroot135(motion_id, motion_dir, mean, std)
            except Exception as exc:  # noqa: BLE001 - one unreadable motion drops one pair
                log(f"[view_motion] warning: ground truth {motion_id}: {exc}")
        log(f"[view_motion] edit mode: {len(self.gt_cache)}/{len(needed)} ground-truth motions loaded")

        self._rows: list[dict[str, Any]] = []
        for pair in pairs:
            key = "{}|{}|{}|{}".format(
                pair["src_motion_id"], pair["slot_idx"], pair["verb_a"], pair["verb_b"]
            )
            if str(pair["src_motion_id"]) not in self.gt_cache:
                continue
            has = {name: key in table for name, table in self.generated.items()}
            if self.review_mode:
                if str(pair.get("dst_motion_id", "")) not in self.gt_cache:
                    continue
            elif not any(has.values()):
                continue
            self._rows.append(
                {
                    "key": key,
                    "motion_id": str(pair["src_motion_id"]),
                    "dst_motion_id": str(pair.get("dst_motion_id", "") or ""),
                    "name": str(pair["src_motion_id"]),
                    "verb": str(pair["verb_a"]),
                    "verb_a": str(pair["verb_a"]),
                    "verb_b": str(pair["verb_b"]),
                    "slot_idx": pair["slot_idx"],
                    "seg_a": list(pair["seg_a"]),
                    "seg_b": list(pair["seg_b"]),
                    "seg": list(pair["seg_a"]),
                    "T": int(self.gt_cache[str(pair["src_motion_id"])].shape[0]),
                    "caption_orig": str(pair.get("src_caption", "") or ""),
                    "local_text_a": str(pair.get("local_text_a", "") or ""),
                    "local_text_b": str(pair.get("local_text_b", "") or ""),
                    "word_start_a": pair.get("word_start_a"),
                    "word_end_a": pair.get("word_end_a"),
                    "has_pre": pair.get("has_pre", True),
                    "has_post": pair.get("has_post", True),
                    "cat_a": pair.get("cat_a", "?"),
                    "cat_b": pair.get("cat_b", "?"),
                    "text": str(pair.get("local_text_b", "") or ""),
                    "banks": ["orig"] + [n for n, hit in has.items() if hit]
                    + (["dst"] if self.review_mode else []),
                    "missing": [n for n, hit in has.items() if not hit],
                    "lengths": {},
                }
            )
        log(f"[view_motion] edit mode: {len(self._rows)} displayable pairs")

        colors = iter(BANK_COLORS[1:] + BANK_COLORS)
        self.tracks = [
            Track(name="orig", label="GT source", color=BANK_COLORS[0], source=paths.rel_to_repo(motion_dir))
        ]
        if self.review_mode:
            self.tracks.append(
                Track(name="dst", label="GT donor", color=next(colors), source=paths.rel_to_repo(motion_dir))
            )
        for name, directory in (gen_dirs or {}).items():
            self.tracks.append(
                Track(name=name, label=name, color=next(colors), source=paths.rel_to_repo(directory))
            )
        for track in self.tracks:
            track.keys = [r["key"] for r in self._rows if track.name in r["banks"]]

        self.union_keys = [r["key"] for r in self._rows]
        self.common_keys = [
            r["key"] for r in self._rows if not r["missing"]
        ]

    # -- interface shared with BankTracks ---------------------------------

    @property
    def smpl_model(self) -> Any:
        """The lazily instantiated ``SMPLJoint`` used by the ``smpl_fk`` backend."""
        if self._smpl_model is None:
            from .convert import load_smpl_joint_model

            if self.smpl_model_path is None or not Path(self.smpl_model_path).is_file():
                raise MissingInputError("joint backend 'smpl_fk' needs --smpl-model")
            self._smpl_model = load_smpl_joint_model(self.smpl_model_path)
        return self._smpl_model

    def rows(self, intersect: bool = False) -> list[dict[str, Any]]:
        """Sidebar records; ``intersect`` keeps only pairs every method produced."""
        if intersect:
            return [r for r in self._rows if not r["missing"]]
        return self._rows

    def verbs(self, intersect: bool = False) -> list[str]:
        return sorted({r["verb"] for r in self.rows(intersect) if r["verb"]})

    def _row(self, key: str) -> dict[str, Any]:
        row = next((r for r in self._rows if r["key"] == key), None)
        if row is None:
            raise KeyError(key)
        return row

    def rotroot135(self, track_name: str, key: str) -> np.ndarray:
        """Return the spliced (or ground-truth) ``[T,135]`` motion of one track."""
        row = self._row(key)
        if track_name == "orig":
            return np.asarray(self.gt_cache[row["motion_id"]], dtype=np.float32)
        if track_name == "dst":
            if not row["dst_motion_id"] or row["dst_motion_id"] not in self.gt_cache:
                raise KeyError(f"no donor motion for {key}")
            return np.asarray(self.gt_cache[row["dst_motion_id"]], dtype=np.float32)
        table = self.generated.get(track_name)
        if table is None:
            raise KeyError(f"unknown track: {track_name}")
        if key not in table:
            raise KeyError(key)
        gt_full = self.gt_cache[row["motion_id"]]
        a_start, a_end = int(row["seg_a"][0]), int(row["seg_a"][1])
        pre_part = gt_full[:a_start] if a_start > 0 else None
        post_part = gt_full[a_end:] if gt_full.shape[0] - a_end > 0 else None
        return np.asarray(
            stitch_edit_segments(pre_part, table[key], post_part), dtype=np.float32
        )

    def motion(self, track_name: str, key: str) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(root_pos[T,3], rot6d[T,22,6])`` for the mesh path."""
        from .convert import split_rotroot135

        return split_rotroot135(self.rotroot135(track_name, key))

    def joints(self, track_name: str, key: str) -> np.ndarray:
        """Reconstruct world-space joints ``[T,22,3]`` for one track."""
        model = self.smpl_model if self.joint_backend == "smpl_fk" else None
        joints = rotroot135_to_joints(
            self.rotroot135(track_name, key), backend=self.joint_backend, smpl_model=model
        )
        return np.nan_to_num(joints, nan=0.0, posinf=0.0, neginf=0.0)

    def sample(self, key: str, stride: int = 1) -> dict[str, Any]:
        """Build the ``/api/sample`` payload for one edit pair."""
        stride = max(1, int(stride))
        row = dict(self._row(key))
        row["caption_edit"] = edited_caption(
            row["caption_orig"], row["local_text_b"], row["word_start_a"], row["word_end_a"]
        )
        a_start, a_end = int(row["seg_a"][0]), int(row["seg_a"][1])
        b_len = int(row["seg_b"][1]) - int(row["seg_b"][0])
        tracks_out = []
        for track in self.tracks:
            if track.name not in row["banks"]:
                tracks_out.append(
                    {"name": track.name, "label": track.label, "color": track.color,
                     "present": False, "T": 0, "joints": None}
                )
                continue
            joints = self.joints(track.name, key)[::stride]
            entry = {
                "name": track.name,
                "label": track.label,
                "color": track.color,
                "present": True,
                "T": int(joints.shape[0]),
                "joints": np.round(joints, ROUND_DECIMALS).tolist(),
                "a_start": a_start,
                "a_end": a_end if track.name in ("orig", "dst") else a_start + b_len,
            }
            if track.name == "dst":
                entry["a_start"] = int(row["seg_b"][0])
                entry["a_end"] = int(row["seg_b"][1])
            tracks_out.append(entry)
        return {
            "key": key,
            "stride": stride,
            "row": row,
            "text": row.get("caption_edit", ""),
            "chains": CHAINS,
            "joint_names": JOINT_NAMES,
            "tracks": tracks_out,
        }

    def info(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "review_mode": self.review_mode,
            "tracks": [t.to_dict() for t in self.tracks],
            "union_keys": len(self.union_keys),
            "common_keys": len(self.common_keys),
            "joint_backend": self.joint_backend,
            "chains": CHAINS,
            "joint_names": JOINT_NAMES,
            "pairs_json": paths.rel_to_repo(self.pairs_path),
            "motion_dir": paths.rel_to_repo(self.motion_dir),
        }
