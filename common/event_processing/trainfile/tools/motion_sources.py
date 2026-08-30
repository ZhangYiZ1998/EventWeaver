#!/usr/bin/env python3
"""Export ground-truth media for Block A of the judge user study.

This user-study packaging stage crops manifest-selected HumanML3D motions,
recovers SMPL-X joints, and renders paired-view skeleton GIFs.

Inputs: A manifest JSON with a ``samples`` list; each sample supplies
    ``sample_id``, ``verb``, ``clip.{name,seg,seg_display}``, and
    ``media.{gif_relpath,npz_relpath,meta_relpath}``; source float32 motion12
    NPY files and ``datasets/models/SMPLX_NEUTRAL.npz`` are also required.
Outputs: Per sample, a GIF, a JSON metadata record, and an NPZ containing
    ``motion12`` float32 ``[T,22,12]``, ``joints`` float32 ``[T,22,3]`` in
    metres, integer frame segments, and scalar sample labels.

Example:
    python common/event_processing/trainfile/tools/export_judge_user_study_blockA_media.py --manifest <study-dir>/manifest.json --study_root <study-dir>

Determinism: no model is run and no random numbers are drawn, so there is no --seed;
the same inputs always produce the same media set.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import animation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

TOOLS_DIR = Path(__file__).resolve().parent
DATASETS_ROOT = TOOLS_DIR.parents[2]

from common.datautil import T2M_KINEMATIC_CHAIN, split_motion
from common.rawdatautil import get_config
from models.smpl_joint import SMPLJoint


def _load_json(path: Path) -> Dict[str, Any]:
    """Read a UTF-8 JSON object from ``path``."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _resolve_motion_dirs() -> List[Path]:
    """Resolve unique motion12 search directories in fallback order.

    The optional ``NEWPROJ_HUMAN3D_MOTION12D_PATH`` takes precedence, followed
    by the dataset configuration and two repository-relative compatibility
    locations. This function only resolves paths and does not create them.
    """
    dirs: List[Path] = []
    env_primary = os.environ.get("NEWPROJ_HUMAN3D_MOTION12D_PATH", "").strip()
    if env_primary:
        dirs.append(Path(env_primary))
    cfg = get_config(str(DATASETS_ROOT / "configs" / "datasets.yaml"))
    default_12d = str(cfg["human3d_path"]["12d"])
    dirs.append(Path("datasets") / default_12d if not default_12d.startswith("/") else Path(default_12d))
    dirs.append(Path("datasets/HumanML3D/single_motionnew"))
    dirs.append(Path("datasets/HumanML3D/single_motion"))
    out: List[Path] = []
    seen = set()
    for d in dirs:
        d = d.resolve()
        if str(d) in seen:
            continue
        seen.add(str(d))
        out.append(d)
    return out


def _load_motion12(name: str, motion_dirs: Sequence[Path]) -> Tuple[np.ndarray, str]:
    """Load one motion12 array from the first matching search directory.

    Returns:
        A float32 array of shape ``[T, 22, 12]`` and its source path. Channels
        ``0:3`` of joint zero hold the root translation in metres and channels
        ``6:12`` hold each joint's local 6D rotation.
    """
    for d in motion_dirs:
        p = d / f"{name}.npy"
        if p.exists():
            arr = np.load(p, allow_pickle=True)
            return arr[:, :22, :12].astype(np.float32), str(p)
    raise FileNotFoundError(f"Could not find motion for {name!r} in {[str(x) for x in motion_dirs]}")


def _to_local_joints(motion12: np.ndarray, smpl_model: SMPLJoint) -> np.ndarray:
    """Recover float32 SMPL-X joints of shape ``[T, 22, 3]`` in metres."""
    root_pos = torch.from_numpy(motion12[:, 0, 0:3]).unsqueeze(0)
    full_rot6d = torch.from_numpy(motion12[:, :, 6:12]).unsqueeze(0)
    d18 = split_motion(root_pos, full_rot6d, smpl_model, 22).to(dtype=torch.float32)
    return d18[0, :, :, :3].detach().cpu().numpy()


def _setup_axis(ax, all_joints: np.ndarray, *, azim: float, elev: float = 30.0) -> List[Any]:
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.grid(False); ax.axis("off")
    lines = [ax.plot([], [], [], marker=None, linewidth=2.0)[0] for _ in T2M_KINEMATIC_CHAIN]
    ax.set_xlim(np.min(all_joints[:, 0]), np.max(all_joints[:, 0]))
    ax.set_ylim(np.min(all_joints[:, 1]), np.max(all_joints[:, 1]))
    ax.set_zlim(np.min(all_joints[:, 2]), np.max(all_joints[:, 2]))
    ax.view_init(elev=elev, azim=azim)

    minx, maxx = np.min(all_joints[:, 0]), np.max(all_joints[:, 0])
    miny, maxy = np.min(all_joints[:, 1]), np.max(all_joints[:, 1])
    z0 = np.min(all_joints[:, 2])
    verts = [[
        [minx, miny, z0],
        [minx, maxy, z0],
        [maxx, maxy, z0],
        [maxx, miny, z0],
    ]]
    xy_plane = Poly3DCollection(verts)
    xy_plane.set_facecolor((0.5, 0.5, 0.5, 0.25))
    ax.add_collection3d(xy_plane)
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    return lines


def _render_gif(joints: np.ndarray, save_path: Path, *, title: str, fps: int) -> None:
    """Render two skeleton views to an animated GIF.

    Args:
        joints: Joint coordinates in metres with shape ``[T, 22, 3]``.
        save_path: Local GIF destination; its parent must already exist.
        title: Figure title.
        fps: Playback rate. Timing clamps the divisor to at least one, while
            Pillow receives the supplied integer FPS.

    Side Effects:
        Creates and closes a Matplotlib figure and writes ``save_path``.
    """
    joints = joints[..., [0, 2, 1]]
    fig = plt.figure(figsize=(10, 5))
    fig.suptitle(title, fontsize=10)
    all_joints = joints.reshape(-1, 3)
    ax_left = fig.add_subplot(121, projection="3d")
    ax_right = fig.add_subplot(122, projection="3d")
    lines_left = _setup_axis(ax_left, all_joints, azim=-120.0)
    # Secondary view is closer to a side/front angle to clarify limb motion.
    lines_right = _setup_axis(ax_right, all_joints, azim=-35.0)

    def init():
        out = []
        for lines in (lines_left, lines_right):
            for line in lines:
                line.set_data([], [])
                line.set_3d_properties([])
                out.append(line)
        return out

    def update(frame_idx: int):
        out = []
        for lines in (lines_left, lines_right):
            for i, chain in enumerate(T2M_KINEMATIC_CHAIN):
                coords = joints[frame_idx, chain]
                lines[i].set_data(coords[:, 0], coords[:, 1])
                lines[i].set_3d_properties(coords[:, 2])
                out.append(lines[i])
        return out

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=int(joints.shape[0]),
        init_func=init,
        blit=False,
        interval=max(1, int(round(1000 / max(1, fps)))),
        repeat=True,
    )
    writer = animation.PillowWriter(fps=int(fps))
    ani.save(str(save_path), writer=writer)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Export Block-A GT clips as GIF/NPZ/JSON from the manifest.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/thesis/user_study/blockA_v1/manifest.json"),
    )
    parser.add_argument("--study_root", type=Path, default=None, help="Defaults to manifest parent.")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Smoke-test only: export first N samples if >0.")
    parser.add_argument("--verbs", type=str, default="", help="Optional comma-separated verb subset.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = _load_json(args.manifest)
    study_root = (args.study_root or args.manifest.parent).resolve()
    samples = list(manifest.get("samples", []) or [])
    if args.verbs.strip():
        keep = {x.strip() for x in args.verbs.split(",") if x.strip()}
        samples = [s for s in samples if str(s.get("verb", "")) in keep]
    if int(args.limit) > 0:
        samples = samples[: int(args.limit)]

    motion_dirs = _resolve_motion_dirs()
    smpl_candidates = [
        DATASETS_ROOT / "models" / "SMPLX_NEUTRAL.npz",
        Path("datasets/models/SMPLX_NEUTRAL.npz").resolve(),
        Path("models/SMPLX_NEUTRAL.npz").resolve(),
    ]
    smpl_path = None
    for cand in smpl_candidates:
        if cand.exists():
            smpl_path = cand
            break
    if smpl_path is None:
        raise FileNotFoundError("Could not resolve SMPLX_NEUTRAL.npz")
    smpl_model = SMPLJoint(str(smpl_path))

    count = 0
    for sample in samples:
        sample_id = str(sample["sample_id"])
        verb = str(sample["verb"])
        clip = dict(sample.get("clip", {}) or {})
        media = dict(sample.get("media", {}) or {})
        name = str(clip.get("name", ""))
        seg = list(clip.get("seg", [0, 0]))
        seg_display = list(clip.get("seg_display", seg))
        gif_path = study_root / str(media["gif_relpath"])
        npz_path = study_root / str(media["npz_relpath"])
        meta_path = study_root / str(media["meta_relpath"])
        if not args.overwrite and gif_path.exists() and npz_path.exists() and meta_path.exists():
            count += 1
            continue

        _ensure_dir(gif_path.parent)
        motion12_all, motion_path = _load_motion12(name, motion_dirs)
        seq_len = int(motion12_all.shape[0])
        core_start, core_end = int(seg[0]), int(seg[1])
        disp_start = max(0, int(seg_display[0]))
        disp_end = min(seq_len, int(seg_display[1]))
        if disp_end <= disp_start:
            disp_start, disp_end = max(0, core_start), min(seq_len, core_end)
        motion12 = motion12_all[disp_start:disp_end].copy()
        joints = _to_local_joints(motion12, smpl_model)
        title = " "
        _render_gif(joints, gif_path, title=title, fps=int(args.fps))
        np.savez(
            npz_path,
            motion12=motion12,
            joints=joints,
            seg=np.asarray(seg, dtype=np.int32),
            seg_display=np.asarray([disp_start, disp_end], dtype=np.int32),
            sample_id=sample_id,
            verb=verb,
            role=str(sample.get("role", "")),
        )
        meta = {
            "sample_id": sample_id,
            "verb": verb,
            "role": str(sample.get("role", "")),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_motion_path": motion_path,
            "seg_core": [core_start, core_end],
            "seg_display": [disp_start, disp_end],
            "length": int(disp_end - disp_start),
            "files": {
                "gif": str(gif_path),
                "npz": str(npz_path),
                "json": str(meta_path),
            },
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=True, indent=2), encoding="utf-8")
        count += 1
        if count % 10 == 0 or count == len(samples):
            print(f"[blockA-export] exported {count}/{len(samples)}")

    print(f"[blockA-export] done: {count} samples under {study_root}")


if __name__ == "__main__":
    main()
