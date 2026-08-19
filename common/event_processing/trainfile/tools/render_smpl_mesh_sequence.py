#!/usr/bin/env python3
"""Render a rotroot135 motion as a skinned SMPL-X mesh video.

This qualitative-inspection stage decodes generated motion, runs neutral
SMPL-X forward kinematics, and produces offline video and optional debug assets.

Inputs: An NPY/NPZ containing float32 ``[T,135]`` rotroot135 data, ``[T,22,6]``
    local rotations, or ``root_pos`` plus ``full_rot6d``/``rot6d`` arrays, and
    an SMPL-X model NPZ. Root translations and resulting geometry use metres.
Outputs: An H.264 MP4; optionally a compressed NPZ with ``vertices``, ``faces``,
    ``root_pos``, ``full_rot6d``, and JSON-string ``meta``; a skeleton MP4; and
    PNG keyframes.

Example:
    python common/event_processing/trainfile/tools/render_smpl_mesh_sequence.py --input <motions.npz> --key <sample-key> --output <render.mp4>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

# Must be set before importing pyrender/OpenGL in headless jobs.
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import imageio.v2 as imageio
import numpy as np
import torch


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _add_project_paths() -> None:
    root = _repo_root()
    for p in [root / "datasets", root / "datasets" / "common", root / "datasets" / "models"]:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


_add_project_paths()
from common.rotation_conversions import rotation_6d_to_matrix, matrix_to_axis_angle  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Render a generated/local-rotation motion as a skinned SMPL-X mesh sequence."
    )
    p.add_argument("--input", required=True, help="Input .npz/.npy motion file.")
    p.add_argument("--key", default="", help="Entry key inside .npz. If omitted, auto-select the first motion-like array.")
    p.add_argument("--output", default="", help="Output mp4 path. Default: <input_stem>[_key]_smplmesh.mp4")
    p.add_argument("--smpl-model", default="datasets/models/SMPLX_NEUTRAL.npz", help="SMPL-X npz model path.")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--frame-stride", type=int, default=1, help="Render every N-th frame.")
    p.add_argument("--max-frames", type=int, default=0, help="Optional cap after striding; 0 means all frames.")
    p.add_argument("--batch-size", type=int, default=128, help="SMPL-X forward batch size.")
    p.add_argument("--device", default="auto", help="auto|cpu|cuda:0")
    p.add_argument("--color", default="0.95,0.18,0.22", help="Body RGB in [0,1], comma-separated.")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument(
        "--view",
        default="threequarter",
        choices=["threequarter", "front", "back", "left", "right"],
        help="Camera view. threequarter is usually the clearest for qualitative checks.",
    )
    p.add_argument("--no-floor", action="store_true")
    p.add_argument("--title", default="", help="Optional title drawn on rendered frames.")
    p.add_argument("--save-vertices", default="", help="Optional .npz path to save vertices/faces/root/rot6d.")
    p.add_argument("--save-skeleton", default="", help="Optional mp4 path to render the same motion as a skeleton for debugging.")
    p.add_argument("--save-keyframes", default="", help="Optional directory for several rendered keyframe pngs.")
    p.add_argument("--num-keyframes", type=int, default=6)
    return p.parse_args()


def _slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    return s[:120] or "motion"


def _decode_text(arr: np.ndarray) -> str:
    try:
        return bytes(np.asarray(arr, dtype=np.uint8).tolist()).decode("utf-8", errors="ignore")
    except Exception:
        return ""


def _motion_score(arr: np.ndarray) -> int:
    a = np.asarray(arr)
    if a.dtype == object:
        return -1
    if a.ndim == 2 and a.shape[-1] == 135:
        return 100
    if a.ndim == 3 and a.shape[-2:] == (22, 6):
        return 80
    if a.ndim == 3 and a.shape[-1] == 135:
        return 70
    return -1


def _extract_from_obj(obj: Any) -> tuple[np.ndarray, np.ndarray, str]:
    if isinstance(obj, dict):
        lower = {str(k).lower(): k for k in obj.keys()}
        if "full_rot6d" in lower and "root_pos" in lower:
            rot = np.asarray(obj[lower["full_rot6d"]], dtype=np.float32)
            root = np.asarray(obj[lower["root_pos"]], dtype=np.float32)
            return root, rot, "dict:root_pos+full_rot6d"
        if "rot6d" in lower and "root_pos" in lower:
            rot = np.asarray(obj[lower["rot6d"]], dtype=np.float32)
            root = np.asarray(obj[lower["root_pos"]], dtype=np.float32)
            return root, rot, "dict:root_pos+rot6d"
        for k, v in obj.items():
            try:
                return parse_motion_array(np.asarray(v), source=f"dict:{k}")
            except Exception:
                continue
    raise ValueError(f"Unsupported object entry type: {type(obj)}")


def parse_motion_array(arr: np.ndarray, source: str = "array") -> tuple[np.ndarray, np.ndarray, str]:
    """Normalize one supported motion array to the SMPL-X input contract.

    Args:
        arr: A float-compatible rotroot135 array ``[T,135]`` or local-rotation
            array ``[T,22,6]``; a leading singleton batch is accepted. Scalar
            object arrays may contain dictionaries with ``root_pos`` and
            ``full_rot6d`` or ``rot6d`` keys.
        source: Human-readable source label copied into returned metadata.

    Returns:
        ``(root_pos, rot6d, source_description)`` where both arrays are
        float32, root positions have shape ``[T,3]`` in metres, and rotations
        have shape ``[T,22,6]``. Rotation-only input receives a zero root.
    """
    a = np.asarray(arr)
    if a.dtype == object:
        if a.shape == ():
            return _extract_from_obj(a.item())
        return _extract_from_obj(a.flat[0])
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 2 and a.shape[-1] == 135:
        # rotroot135 project convention:
        #   [0:132]   = 22 joints * local 6D rotations
        #   [132:135] = relative root position
        root = a[:, 132:135].astype(np.float32)
        rot = a[:, :132].reshape(a.shape[0], 22, 6).astype(np.float32)
        return root, rot, f"{source}:T135"
    if a.ndim == 3 and a.shape[-2:] == (22, 6):
        root = np.zeros((a.shape[0], 3), dtype=np.float32)
        return root, a.astype(np.float32), f"{source}:rot6d_only_zero_root"
    raise ValueError(f"Unsupported motion array shape/dtype from {source}: shape={a.shape}, dtype={a.dtype}")


def load_motion(path: Path, key: str = "") -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load one motion from an NPY or NPZ file.

    NPZ files may expose top-level ``root_pos`` with ``full_rot6d``/``rot6d``
    or keyed rotroot135 arrays. Without ``key``, the highest-scoring motion-like
    numeric entry is selected; a sibling ``<key>::text`` byte array is decoded
    into metadata when present. Pickled object input is enabled for legacy
    dictionary payloads.

    Returns:
        Float32 root positions ``[T,3]`` in metres, float32 local rotations
        ``[T,22,6]``, and metadata containing ``source``, ``key``, NPZ ``files``,
        and optional ``text``.
    """
    if path.suffix.lower() == ".npy":
        arr = np.load(path, allow_pickle=True)
        root, rot, src = parse_motion_array(arr, source=path.name)
        return root, rot, {"source": src, "key": ""}

    z = np.load(path, allow_pickle=True)
    meta: dict[str, Any] = {"files": list(z.files)}
    if "root_pos" in z.files and "full_rot6d" in z.files:
        root = np.asarray(z["root_pos"], dtype=np.float32)
        rot = np.asarray(z["full_rot6d"], dtype=np.float32)
        meta.update({"source": "top-level:root_pos+full_rot6d", "key": key})
        return root, rot, meta
    if "root_pos" in z.files and "rot6d" in z.files:
        root = np.asarray(z["root_pos"], dtype=np.float32)
        rot = np.asarray(z["rot6d"], dtype=np.float32)
        meta.update({"source": "top-level:root_pos+rot6d", "key": key})
        return root, rot, meta

    selected = key
    if selected:
        if selected not in z.files:
            raise KeyError(f"Key not found: {selected}. Available examples: {z.files[:20]}")
    else:
        candidates = []
        for k in z.files:
            score = _motion_score(z[k])
            if score >= 0 and not k.endswith("::text"):
                candidates.append((score, k))
        if not candidates:
            raise ValueError(f"No motion-like entry found in {path}. Keys: {z.files[:40]}")
        candidates.sort(reverse=True)
        selected = candidates[0][1]

    root, rot, src = parse_motion_array(z[selected], source=selected)
    meta.update({"source": src, "key": selected})
    text_candidates = [selected + "::text"]
    if "::" in selected:
        text_candidates.append(selected.rsplit("::", 1)[0] + "::text")
    for text_key in text_candidates:
        if text_key in z.files:
            meta["text"] = _decode_text(z[text_key])
            break
    return root, rot, meta


def resolve_device(name: str) -> torch.device:
    """Resolve ``auto`` to CUDA when available, otherwise CPU.

    Raises:
        RuntimeError: If a CUDA device is explicitly requested but unavailable.
    """
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {name}, but CUDA is unavailable")
    return dev


# Project rotroot135 files are already stored in the same 22-body-joint order
# expected by the existing SMPLJoint/SMPL-X forward path used throughout this
# repo.  Do not swap left/right joints here: doing so feeds shoulder/elbow pose
# channels into the wrong SMPL body joints and visibly breaks the mesh posture.
SMPLX_FROM_T2M_22 = list(range(22))


def t2m22_axis_to_smplx22_axis(axis: torch.Tensor) -> torch.Tensor:
    """Map ``[T,22,3]`` axis-angle poses to the project's SMPL-X joint order.

    The current mapping is intentionally the identity; changing left/right
    indices would corrupt the established rotroot135 pose convention.
    """
    order = torch.as_tensor(SMPLX_FROM_T2M_22, dtype=torch.long, device=axis.device)
    return axis.index_select(1, order)


def rot6d_to_vertices(
    root_pos: np.ndarray,
    rot6d: np.ndarray,
    smpl_model_path: Path,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Run neutral SMPL-X forward kinematics for a rotroot135 sequence.

    Args:
        root_pos: Float-compatible root translations ``[T,3]`` in metres.
        rot6d: Float-compatible local rotations ``[T,22,6]``.
        smpl_model_path: Neutral SMPL-X model NPZ or model directory.
        device: Torch execution device.
        batch_size: Maximum SMPL-X forward chunk size.

    Returns:
        Float32 vertices ``[T,V,3]`` in metres and int32 triangle indices
        ``[F,3]``. Shape betas, hands, face, and expression are fixed to zero.
    """
    import smplx

    root = torch.as_tensor(root_pos, dtype=torch.float32, device=device)
    rot = torch.as_tensor(rot6d, dtype=torch.float32, device=device)
    if rot.ndim != 3 or rot.shape[1:] != (22, 6):
        raise ValueError(f"Expected rot6d shape [T,22,6], got {tuple(rot.shape)}")
    if root.shape[0] != rot.shape[0]:
        raise ValueError(f"root_pos and rot6d length mismatch: {root.shape[0]} vs {rot.shape[0]}")

    # Match the existing project FK path:
    #   rot6d -> rotation matrix -> axis-angle -> SMPL/SMPL-X.
    # Feeding matrices directly to SMPLXLayer is possible, but the local matrix
    # convention can differ from the axis-angle path used by split_motion.
    axis = matrix_to_axis_angle(rotation_6d_to_matrix(rot).float())  # [T,22,3]
    axis = t2m22_axis_to_smplx22_axis(axis)
    T = int(axis.shape[0])
    model = smplx.create(
        str(smpl_model_path),
        model_type="smplx",
        gender="neutral",
        ext="npz",
        use_pca=False,
        batch_size=min(batch_size, T),
    ).to(device)
    model.eval()

    vertices = []
    with torch.inference_mode():
        for start in range(0, T, batch_size):
            end = min(T, start + batch_size)
            n = end - start
            # The SMPLX class uses self.batch_size internally for face
            # landmarks, so keep it synchronized with the current chunk.
            model.batch_size = n
            out = model(
                betas=torch.zeros(n, 10, dtype=torch.float32, device=device),
                global_orient=axis[start:end, 0],
                body_pose=axis[start:end, 1:22].reshape(n, 63),
                transl=root[start:end],
                left_hand_pose=torch.zeros(n, 45, dtype=torch.float32, device=device),
                right_hand_pose=torch.zeros(n, 45, dtype=torch.float32, device=device),
                jaw_pose=torch.zeros(n, 3, dtype=torch.float32, device=device),
                leye_pose=torch.zeros(n, 3, dtype=torch.float32, device=device),
                reye_pose=torch.zeros(n, 3, dtype=torch.float32, device=device),
                expression=torch.zeros(n, 10, dtype=torch.float32, device=device),
                return_verts=True,
            )
            vertices.append(out.vertices.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(vertices, axis=0), np.asarray(model.faces, dtype=np.int32)


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    forward = target - eye
    forward = forward / (np.linalg.norm(forward) + 1e-8)
    right = np.cross(forward, up)
    right = right / (np.linalg.norm(right) + 1e-8)
    true_up = np.cross(right, forward)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = right
    pose[:3, 1] = true_up
    pose[:3, 2] = -forward
    pose[:3, 3] = eye
    return pose


def make_checkerboard(xmin: float, xmax: float, zmin: float, zmax: float, y: float, step: float = 0.5):
    import trimesh

    xmin = np.floor(xmin / step) * step
    xmax = np.ceil(xmax / step) * step
    zmin = np.floor(zmin / step) * step
    zmax = np.ceil(zmax / step) * step
    verts = []
    faces = []
    colors = []
    ix = 0
    xs = np.arange(xmin, xmax, step)
    zs = np.arange(zmin, zmax, step)
    for i, x in enumerate(xs):
        for j, z in enumerate(zs):
            verts.extend([[x, y, z], [x + step, y, z], [x + step, y, z + step], [x, y, z + step]])
            # Counter-clockwise when viewed from +y, so the floor is visible
            # from the camera side with back-face culling enabled.
            faces.extend([[ix, ix + 2, ix + 1], [ix, ix + 3, ix + 2]])
            c = 180 if (i + j) % 2 == 0 else 115
            colors.extend([[c, c, c, 255]] * 4)
            ix += 4
    mesh = trimesh.Trimesh(vertices=np.asarray(verts), faces=np.asarray(faces), vertex_colors=np.asarray(colors), process=False)
    return mesh


def draw_title(frame: np.ndarray, title: str) -> np.ndarray:
    if not title:
        return frame
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 36), (245, 245, 245), -1)
    cv2.putText(out, title[:140], (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 1, cv2.LINE_AA)
    return out


def render_video(
    vertices: np.ndarray,
    faces: np.ndarray,
    output: Path,
    fps: int,
    width: int,
    height: int,
    color: tuple[float, float, float],
    alpha: float,
    view: str,
    title: str,
    no_floor: bool,
    save_keyframes: Path | None,
    num_keyframes: int,
) -> None:
    """Render SMPL-X vertices to H.264 video and optional PNG keyframes.

    ``vertices`` is float32-compatible ``[T,V,3]`` geometry in metres and
    ``faces`` is integer ``[F,3]`` topology. The camera is fitted to sequence
    bounds; the floor sits 0.015 m below the lowest vertex and uses 0.5 m
    checker cells. ``num_keyframes`` frames are sampled uniformly when a
    keyframe directory is requested.

    Side Effects:
        Creates output directories, initializes an off-screen OpenGL renderer,
        writes an H.264 MP4 and optional PNG files, then releases both writers.
    """
    import pyrender
    import trimesh

    output.parent.mkdir(parents=True, exist_ok=True)
    allv = vertices.reshape(-1, 3)
    vmin = allv.min(axis=0)
    vmax = allv.max(axis=0)
    center = (vmin + vmax) / 2.0
    extent = np.maximum(vmax - vmin, 1e-3)
    floor_y = float(vmin[1] - 0.015)

    radius = float(max(extent[0], extent[2], 1.0))
    # SMPL coordinates are y-up here. A three-quarter view makes limb motion
    # much easier to inspect than a pure front/back view.
    target = np.array([center[0], vmin[1] + 0.55 * extent[1], center[2]], dtype=np.float64)
    dist = 2.4 * radius + 1.8
    view_offsets = {
        "front": np.array([0.0, 0.18 * extent[1], dist], dtype=np.float64),
        "back": np.array([0.0, 0.18 * extent[1], -dist], dtype=np.float64),
        "left": np.array([-dist, 0.18 * extent[1], 0.0], dtype=np.float64),
        "right": np.array([dist, 0.18 * extent[1], 0.0], dtype=np.float64),
        "threequarter": np.array([-0.85 * dist, 0.25 * extent[1], -0.85 * dist], dtype=np.float64),
    }
    eye = target + view_offsets.get(view, view_offsets["threequarter"])

    scene = pyrender.Scene(bg_color=[255, 255, 255, 255], ambient_light=[0.38, 0.38, 0.38])
    camera = pyrender.PerspectiveCamera(yfov=np.deg2rad(42.0))
    cam_pose = look_at(eye, target)
    scene.add(camera, pose=cam_pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=3.2), pose=cam_pose)
    top_pose = np.eye(4)
    top_pose[:3, 3] = center + np.array([0.0, -0.4, 4.0])
    scene.add(pyrender.PointLight(color=np.ones(3), intensity=8.0), pose=top_pose)

    if not no_floor:
        pad = max(radius, 1.5)
        floor = make_checkerboard(vmin[0] - pad, vmax[0] + pad, vmin[2] - pad, vmax[2] + pad, floor_y, step=0.5)
        scene.add(pyrender.Mesh.from_trimesh(floor, smooth=False))

    material = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.0,
        roughnessFactor=0.72,
        alphaMode="BLEND" if alpha < 1.0 else "OPAQUE",
        baseColorFactor=(float(color[0]), float(color[1]), float(color[2]), float(alpha)),
    )
    renderer = pyrender.OffscreenRenderer(viewport_width=width, viewport_height=height)
    writer = imageio.get_writer(str(output), fps=fps, codec="libx264", quality=8, macro_block_size=1)

    key_ids = set()
    if save_keyframes is not None and num_keyframes > 0:
        save_keyframes.mkdir(parents=True, exist_ok=True)
        key_ids = set(np.linspace(0, len(vertices) - 1, min(num_keyframes, len(vertices)), dtype=int).tolist())

    mesh_node = None
    try:
        for i, verts in enumerate(vertices):
            if mesh_node is not None:
                scene.remove_node(mesh_node)
            tri = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            mesh_node = scene.add(pyrender.Mesh.from_trimesh(tri, material=material, smooth=True))
            frame, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
            frame = frame[:, :, :3]
            frame = draw_title(frame, title)
            writer.append_data(frame)
            if i in key_ids and save_keyframes is not None:
                imageio.imwrite(save_keyframes / f"frame_{i:04d}.png", frame)
    finally:
        writer.close()
        renderer.delete()


def render_skeleton_debug(
    root_pos: np.ndarray,
    rot6d: np.ndarray,
    output: Path,
    title: str,
    fps: int,
) -> None:
    """Render a skeleton-debug MP4 from root and local rotations.

    Args:
        root_pos: Float32-compatible root translations ``[T,3]`` in metres.
        rot6d: Float32-compatible local rotations ``[T,22,6]``.
        output: Local MP4 destination.
        title: Text passed to the project skeleton renderer.
        fps: Output playback rate.

    Side Effects:
        Loads the repository SMPL-X model and writes ``output``.
    """
    datasets_root = _repo_root() / "datasets"
    models_dir = datasets_root / "models"
    if str(models_dir) not in sys.path:
        sys.path.append(str(models_dir))
    from common.datautil import animation_multi, split_motion
    from smpl_joint import SMPLJoint

    smpl = SMPLJoint(str(models_dir / "SMPLX_NEUTRAL.npz"), ext="npz")
    root_t = torch.as_tensor(root_pos, dtype=torch.float32).unsqueeze(0)
    rot_t = torch.as_tensor(rot6d, dtype=torch.float32).unsqueeze(0)
    joints = split_motion(root_t, rot_t, smpl, 22)[0].detach().cpu().numpy().astype(np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    animation_multi([joints], str(output), title=title, fps=int(fps))


def main() -> int:
    args = parse_args()
    in_path = Path(args.input).resolve()
    smpl_path = Path(args.smpl_model).resolve()
    if not in_path.is_file():
        raise FileNotFoundError(in_path)
    if not smpl_path.is_file():
        raise FileNotFoundError(smpl_path)

    root, rot, meta = load_motion(in_path, args.key)
    stride = max(1, int(args.frame_stride))
    root = root[::stride]
    rot = rot[::stride]
    if args.max_frames and args.max_frames > 0:
        root = root[: args.max_frames]
        rot = rot[: args.max_frames]
    if len(root) == 0:
        raise ValueError("No frames left after stride/max-frames filtering")

    title = args.title or str(meta.get("text") or meta.get("key") or in_path.stem)
    device = resolve_device(args.device)
    color = tuple(float(x.strip()) for x in args.color.split(","))
    if len(color) != 3:
        raise ValueError("--color must be R,G,B")

    key_suffix = f"_{_slug(str(meta.get('key', '')))}" if meta.get("key") else ""
    out_path = Path(args.output).resolve() if args.output else in_path.with_name(f"{in_path.stem}{key_suffix}_smplmesh.mp4").resolve()

    print(f"[mesh-render] input={in_path}")
    print(f"[mesh-render] source={meta.get('source')} key={meta.get('key')} frames={len(root)} device={device}")
    vertices, faces = rot6d_to_vertices(root, rot, smpl_path, device=device, batch_size=int(args.batch_size))
    print(f"[mesh-render] vertices={vertices.shape} faces={faces.shape}")

    if args.save_vertices:
        vpath = Path(args.save_vertices).resolve()
        vpath.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(vpath, vertices=vertices, faces=faces, root_pos=root, full_rot6d=rot, meta=json.dumps(meta, ensure_ascii=False))
        print(f"[mesh-render] saved vertices: {vpath}")

    if args.save_skeleton:
        skel_path = Path(args.save_skeleton).resolve()
        render_skeleton_debug(root, rot, skel_path, title=title, fps=int(args.fps))
        print(f"[mesh-render] wrote skeleton video: {skel_path}")

    key_dir = Path(args.save_keyframes).resolve() if args.save_keyframes else None
    render_video(
        vertices=vertices,
        faces=faces,
        output=out_path,
        fps=int(args.fps),
        width=int(args.width),
        height=int(args.height),
        color=color,
        alpha=float(args.alpha),
        view=str(args.view),
        title=title,
        no_floor=bool(args.no_floor),
        save_keyframes=key_dir,
        num_keyframes=int(args.num_keyframes),
    )
    print(f"[mesh-render] wrote video: {out_path}")
    if key_dir is not None:
        print(f"[mesh-render] wrote keyframes: {key_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
