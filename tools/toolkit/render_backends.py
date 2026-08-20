"""Offline renderers behind ``tools/render_motion.py`` and the mesh bundles.

Two backends, one interface
---------------------------
``mesh``
    Neutral SMPL-X forward kinematics rendered off-screen with pyrender and
    trimesh. Needs ``smplx``, ``pyrender``, ``trimesh`` and an SMPL-X model
    file, none of which are redistributed with this repository.

``skeleton``
    The repository's own matplotlib skeleton animation. This function is not
    reimplemented here: it lives in ``common/data_utils/common/datautil.py``,
    is imported by a dozen other modules, and is called through rather than
    copied.

Heavy imports (``smplx``, ``pyrender``, ``trimesh``, ``matplotlib``) happen
inside the functions that need them, so ``--help`` and ``--dry-run`` work on a
machine that has none of them installed.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .cli import MissingInputError, log

# pyrender and PyOpenGL must see this before they are imported, or a headless
# job tries to open a display and fails.
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

# The rotroot135 files in this repository already use the 22-body-joint order
# that the SMPLJoint / SMPL-X forward path expects. This mapping is the
# identity on purpose: swapping left and right here feeds shoulder and elbow
# channels into the wrong SMPL joints and visibly breaks the posture.
SMPLX_FROM_T2M_22 = list(range(22))

# Composition defaults of the interactive viewer's timelapse export, mirrored
# here so the batch export produces the same layout. See
# ``tools/README.md`` for what "same" does and does not mean.
TIMELAPSE_BASE_COLOR = (0.945, 0.373, 0.420)  # 0xf15f6b
TIMELAPSE_LIGHTEN = 0.78
TIMELAPSE_MIN_OPACITY = 0.56
TIMELAPSE_OPACITY_RANGE = 0.40
TIMELAPSE_SPREAD_GAP = 0.42
TIMELAPSE_SPREAD_AXIS = "x"

VIEW_CHOICES = ("threequarter", "front", "back", "left", "right")


def slug(text: str) -> str:
    """Filesystem-safe short form of an arbitrary sample key."""
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    return s[:120] or "motion"


def resolve_device(name: str) -> Any:
    """Resolve ``auto`` to CUDA when available, otherwise CPU.

    Raises:
        RuntimeError: If a CUDA device is explicitly requested but unavailable.
    """
    import torch

    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {name}, but CUDA is unavailable")
    return dev


def t2m22_axis_to_smplx22_axis(axis: Any) -> Any:
    """Map ``[T,22,3]`` axis-angle poses to the project's SMPL-X joint order."""
    import torch

    order = torch.as_tensor(SMPLX_FROM_T2M_22, dtype=torch.long, device=axis.device)
    return axis.index_select(1, order)


def _require_smpl_model(smpl_model_path: Path) -> Path:
    if not Path(smpl_model_path).exists():
        raise MissingInputError(
            f"SMPL-X model not found: {smpl_model_path}. "
            "The body model is not redistributed with this repository."
        )
    return Path(smpl_model_path)


def rot6d_to_vertices(
    root_pos: np.ndarray,
    rot6d: np.ndarray,
    smpl_model_path: Path,
    device: Any,
    batch_size: int = 128,
    return_joints: bool = False,
) -> tuple[np.ndarray, ...]:
    """Run neutral SMPL-X forward kinematics for a rotroot135 sequence.

    Args:
        root_pos: Root translations ``[T,3]`` in metres.
        rot6d: Local rotations ``[T,22,6]``.
        smpl_model_path: Neutral SMPL-X model NPZ, or a model directory.
        device: Torch execution device.
        batch_size: Maximum SMPL-X forward chunk size.
        return_joints: Also return the ``[T,22,3]`` joints.

    Returns:
        ``(vertices, faces)`` or ``(vertices, joints, faces)``. Vertices are
        float32 ``[T,V,3]`` in metres, joints float32 ``[T,22,3]``, faces int32
        ``[F,3]``. Betas, hands, face and expression are fixed to zero.
    """
    import smplx
    import torch

    from common.rotation_conversions import matrix_to_axis_angle, rotation_6d_to_matrix

    _require_smpl_model(smpl_model_path)
    root = torch.as_tensor(root_pos, dtype=torch.float32, device=device)
    rot = torch.as_tensor(rot6d, dtype=torch.float32, device=device)
    if rot.ndim != 3 or rot.shape[1:] != (22, 6):
        raise ValueError(f"Expected rot6d shape [T,22,6], got {tuple(rot.shape)}")
    if root.shape[0] != rot.shape[0]:
        raise ValueError(f"root_pos and rot6d length mismatch: {root.shape[0]} vs {rot.shape[0]}")

    # Match the project FK path: rot6d -> rotation matrix -> axis-angle -> SMPL-X.
    # Feeding matrices straight to SMPLXLayer is possible, but the local matrix
    # convention can differ from the axis-angle path used by split_motion.
    axis = matrix_to_axis_angle(rotation_6d_to_matrix(rot).float())
    axis = t2m22_axis_to_smplx22_axis(axis)
    total = int(axis.shape[0])
    model = smplx.create(
        str(smpl_model_path),
        model_type="smplx",
        gender="neutral",
        ext="npz",
        use_pca=False,
        batch_size=min(batch_size, total),
    ).to(device)
    model.eval()

    vertices: list[np.ndarray] = []
    joints: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, total, batch_size):
            end = min(total, start + batch_size)
            n = end - start
            # SMPLX uses self.batch_size internally for face landmarks, so keep
            # it synchronized with the current chunk.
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
            if return_joints:
                joints.append(out.joints[:, :22].detach().cpu().numpy().astype(np.float32))
    verts = np.concatenate(vertices, axis=0)
    faces = np.asarray(model.faces, dtype=np.int32)
    if return_joints:
        return verts, np.concatenate(joints, axis=0), faces
    return verts, faces


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray | None = None) -> np.ndarray:
    """Build a camera pose matrix looking from ``eye`` towards ``target``."""
    up = np.array([0.0, 1.0, 0.0]) if up is None else up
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
    """Build a two-tone floor mesh spanning the given bounds."""
    import trimesh

    xmin = np.floor(xmin / step) * step
    xmax = np.ceil(xmax / step) * step
    zmin = np.floor(zmin / step) * step
    zmax = np.ceil(zmax / step) * step
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    colors: list[list[int]] = []
    ix = 0
    for i, x in enumerate(np.arange(xmin, xmax, step)):
        for j, z in enumerate(np.arange(zmin, zmax, step)):
            verts.extend([[x, y, z], [x + step, y, z], [x + step, y, z + step], [x, y, z + step]])
            # Counter-clockwise seen from +y, so the floor stays visible from the
            # camera side with back-face culling on.
            faces.extend([[ix, ix + 2, ix + 1], [ix, ix + 3, ix + 2]])
            c = 180 if (i + j) % 2 == 0 else 115
            colors.extend([[c, c, c, 255]] * 4)
            ix += 4
    return trimesh.Trimesh(
        vertices=np.asarray(verts),
        faces=np.asarray(faces),
        vertex_colors=np.asarray(colors),
        process=False,
    )


def draw_title(frame: np.ndarray, title: str) -> np.ndarray:
    """Draw a title banner across the top of a rendered frame."""
    if not title:
        return frame
    import cv2

    out = frame.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 36), (245, 245, 245), -1)
    cv2.putText(out, title[:140], (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 1, cv2.LINE_AA)
    return out


def _camera_rig(vertices: np.ndarray, view: str, extra_x: float = 0.0):
    """Fit a camera to the sequence bounds and return the rig parameters."""
    allv = vertices.reshape(-1, 3)
    vmin = allv.min(axis=0)
    vmax = allv.max(axis=0)
    center = (vmin + vmax) / 2.0
    extent = np.maximum(vmax - vmin, 1e-3)
    radius = float(max(extent[0] + extra_x, extent[2], 1.0))
    # SMPL coordinates are y-up. A three-quarter view makes limb motion much
    # easier to inspect than a pure front or back view.
    target = np.array([center[0], vmin[1] + 0.55 * extent[1], center[2]], dtype=np.float64)
    dist = 2.4 * radius + 1.8
    offsets = {
        "front": np.array([0.0, 0.18 * extent[1], dist]),
        "back": np.array([0.0, 0.18 * extent[1], -dist]),
        "left": np.array([-dist, 0.18 * extent[1], 0.0]),
        "right": np.array([dist, 0.18 * extent[1], 0.0]),
        "threequarter": np.array([-0.85 * dist, 0.25 * extent[1], -0.85 * dist]),
    }
    eye = target + offsets.get(view, offsets["threequarter"])
    return vmin, vmax, center, radius, target, eye


def _base_scene(vertices: np.ndarray, view: str, no_floor: bool, extra_x: float = 0.0):
    """Create a pyrender scene with camera, lights and optional floor."""
    import pyrender

    vmin, vmax, center, radius, target, eye = _camera_rig(vertices, view, extra_x)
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
        floor = make_checkerboard(
            vmin[0] - pad - extra_x, vmax[0] + pad + extra_x,
            vmin[2] - pad, vmax[2] + pad,
            float(vmin[1] - 0.015), step=0.5,
        )
        scene.add(pyrender.Mesh.from_trimesh(floor, smooth=False))
    return scene


def render_mesh_video(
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
    keyframe_dir: Path | None = None,
    num_keyframes: int = 6,
) -> list[Path]:
    """Render SMPL-X vertices to an H.264 MP4 and optional PNG keyframes.

    The camera is fitted to the whole sequence, the floor sits 0.015 m below the
    lowest vertex and uses 0.5 m checker cells, and keyframes are sampled
    uniformly across the sequence.

    Returns:
        The keyframe PNG paths that were written, in frame order.
    """
    import imageio.v2 as imageio
    import pyrender
    import trimesh

    output.parent.mkdir(parents=True, exist_ok=True)
    scene = _base_scene(vertices, view, no_floor)
    material = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.0,
        roughnessFactor=0.72,
        alphaMode="BLEND" if alpha < 1.0 else "OPAQUE",
        baseColorFactor=(float(color[0]), float(color[1]), float(color[2]), float(alpha)),
    )
    renderer = pyrender.OffscreenRenderer(viewport_width=width, viewport_height=height)
    writer = imageio.get_writer(str(output), fps=fps, codec="libx264", quality=8, macro_block_size=1)

    key_ids: set[int] = set()
    written: list[Path] = []
    if keyframe_dir is not None and num_keyframes > 0:
        keyframe_dir.mkdir(parents=True, exist_ok=True)
        key_ids = set(
            np.linspace(0, len(vertices) - 1, min(num_keyframes, len(vertices)), dtype=int).tolist()
        )

    mesh_node = None
    try:
        for i, verts in enumerate(vertices):
            if mesh_node is not None:
                scene.remove_node(mesh_node)
            tri = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            mesh_node = scene.add(pyrender.Mesh.from_trimesh(tri, material=material, smooth=True))
            frame, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
            frame = draw_title(frame[:, :, :3], title)
            writer.append_data(frame)
            if i in key_ids and keyframe_dir is not None:
                png = keyframe_dir / f"frame_{i:04d}.png"
                imageio.imwrite(png, frame)
                written.append(png)
    finally:
        writer.close()
        renderer.delete()
    return written


def timelapse_frame_indices(num_frames: int, count: int) -> list[int]:
    """Uniformly sample ``count`` frame indices across a sequence."""
    count = max(1, min(int(count), int(num_frames)))
    return sorted(set(np.linspace(0, num_frames - 1, count, dtype=int).tolist()))


def timelapse_filename(key: str, frames: Sequence[int]) -> str:
    """Reproduce the interactive viewer's timelapse filename convention.

    The viewer names its download ``<key>_timelapse_<f1>-<f2>-...png`` using
    one-based frame numbers. Matching it keeps batch output and hand-exported
    output interchangeable in a figure directory.
    """
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", key or "motion")[:80]
    stamp = "-".join(str(int(f) + 1) for f in frames) or "1"
    return f"{safe}_timelapse_{stamp}.png"


def render_timelapse_png(
    vertices: np.ndarray,
    faces: np.ndarray,
    frames: Sequence[int],
    output: Path,
    width: int,
    height: int,
    view: str,
    no_floor: bool,
    base_color: tuple[float, float, float] = TIMELAPSE_BASE_COLOR,
    spread_gap: float = TIMELAPSE_SPREAD_GAP,
    spread_axis: str = TIMELAPSE_SPREAD_AXIS,
    title: str = "",
) -> Path:
    """Render one composite timelapse PNG from several frames of one sequence.

    This is the batch equivalent of the interactive viewer's "Compose PNG"
    button. The composition rule is taken from that page: shots are ordered by
    frame; shot ``i`` of ``n`` uses ``t = i/(n-1)``, is lightened towards white
    by ``0.78*(1-t)``, drawn at opacity ``0.56 + 0.40*t``, and offset along the
    spread axis by ``(i - (n-1)/2) * gap`` metres. Earlier frames are therefore
    paler and further "behind" in reading order.

    It reproduces the composition, not the shading: this renders with pyrender
    while the page renders with WebGL, so the two PNGs are not pixel-identical.

    Returns:
        The written PNG path.
    """
    import imageio.v2 as imageio
    import pyrender
    import trimesh

    if len(frames) == 0:
        raise ValueError("render_timelapse_png needs at least one frame index")
    ordered = sorted(int(f) for f in frames)
    n = len(ordered)
    center_index = (n - 1) / 2.0
    offsets = [(i - center_index) * float(spread_gap) for i in range(n)]

    shot_vertices = []
    for i, frame_idx in enumerate(ordered):
        verts = np.array(vertices[frame_idx], dtype=np.float32, copy=True)
        if spread_axis == "z":
            verts[:, 2] += offsets[i]
        else:
            verts[:, 0] += offsets[i]
        shot_vertices.append(verts)

    stacked = np.stack(shot_vertices, axis=0)
    scene = _base_scene(stacked, view, no_floor)
    base = np.asarray(base_color, dtype=np.float64)

    for i, verts in enumerate(shot_vertices):
        t = 1.0 if n <= 1 else i / (n - 1)
        lighten = TIMELAPSE_LIGHTEN * (1.0 - t)
        color = base + (np.ones(3) - base) * lighten
        opacity = 1.0 if n <= 1 else TIMELAPSE_MIN_OPACITY + TIMELAPSE_OPACITY_RANGE * t
        material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.0,
            roughnessFactor=0.72,
            alphaMode="BLEND" if opacity < 1.0 else "OPAQUE",
            baseColorFactor=(float(color[0]), float(color[1]), float(color[2]), float(opacity)),
        )
        tri = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        scene.add(pyrender.Mesh.from_trimesh(tri, material=material, smooth=True))

    renderer = pyrender.OffscreenRenderer(viewport_width=width, viewport_height=height)
    try:
        image, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    finally:
        renderer.delete()
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(output, draw_title(image[:, :, :3], title))
    return output


def render_skeleton_video(
    joints: np.ndarray | list[np.ndarray],
    output: Path,
    title: str,
    fps: int,
) -> Path:
    """Render joints as the repository's standard matplotlib skeleton MP4.

    Args:
        joints: One ``[T,22,3]`` array, or a list of them to draw side by side.
        output: Destination MP4.
        title: Title drawn on the animation.
        fps: Playback rate.

    Returns:
        The written MP4 path.
    """
    from common.datautil import animation_multi

    sequences = joints if isinstance(joints, list) else [joints]
    output.parent.mkdir(parents=True, exist_ok=True)
    animation_multi(sequences, str(output), title=title, fps=int(fps))
    return output


def render_skeleton_from_rotroot135(
    root_pos: np.ndarray,
    rot6d: np.ndarray,
    smpl_model_path: Path,
    output: Path,
    title: str,
    fps: int,
) -> Path:
    """Render a skeleton MP4 from root translations and local rotations."""
    import torch

    from common.datautil import split_motion

    from .convert import load_smpl_joint_model

    _require_smpl_model(smpl_model_path)
    smpl = load_smpl_joint_model(smpl_model_path)
    root_t = torch.as_tensor(root_pos, dtype=torch.float32).unsqueeze(0)
    rot_t = torch.as_tensor(rot6d, dtype=torch.float32).unsqueeze(0)
    joints = split_motion(root_t, rot_t, smpl, 22)[0].detach().cpu().numpy().astype(np.float32)
    return render_skeleton_video(joints, output, title=title, fps=fps)


class MeshViewerData:
    """Floor-normalized SMPL-X buffers plus the metadata a viewer needs.

    Input frames are strided by at least one and optionally capped by
    ``max_frames``. The neutral-body forward pass yields float32 vertices
    ``[T,V,3]`` and joints ``[T,22,3]`` in metres plus uint32 faces ``[F,3]``.
    Geometry is shifted so its minimum y is zero.

    ``mirror_x`` mirrors display geometry only and reverses the face winding to
    keep the surface orientation correct. It never touches the source motion:
    HumanML3D/T2M side labels are opposite to the SMPL anatomical side in this
    mesh view, and mirroring the rendered geometry is the safe fix. Swapping
    SMPL pose parameters instead would corrupt limb rotations.
    """

    def __init__(
        self,
        input_path: Path,
        key: str,
        smpl_model: Path,
        device: Any,
        frame_stride: int = 1,
        max_frames: int = 0,
        batch_size: int = 128,
        title_override: str = "",
        mirror_x: bool = False,
    ) -> None:
        from .bank_io import load_motion

        root, rot, meta = load_motion(input_path, key)
        self._build(
            root_pos=root,
            rot6d=rot,
            input_label=str(input_path),
            key=str(meta.get("key") or key),
            source=str(meta.get("source") or ""),
            title=str(title_override or meta.get("text") or meta.get("key") or key or input_path.name),
            smpl_model=smpl_model,
            device=device,
            frame_stride=frame_stride,
            max_frames=max_frames,
            batch_size=batch_size,
            mirror_x=mirror_x,
        )
        self.input_path = input_path

    @classmethod
    def from_motion(
        cls,
        root_pos: np.ndarray,
        rot6d: np.ndarray,
        *,
        key: str,
        smpl_model: Path,
        device: Any,
        input_label: str = "",
        title: str = "",
        source: str = "in-memory",
        frame_stride: int = 1,
        max_frames: int = 0,
        batch_size: int = 128,
        mirror_x: bool = False,
    ) -> "MeshViewerData":
        """Build the same buffers from motion that is already in memory.

        The interactive viewer needs this for motion that exists nowhere on
        disk: an edit-mode track is ground-truth context spliced around a
        generated segment, so there is no file to point :meth:`__init__` at.
        Everything after the load is identical, which is what keeps the two
        paths' output interchangeable.
        """
        obj = cls.__new__(cls)
        obj._build(
            root_pos=root_pos,
            rot6d=rot6d,
            input_label=input_label or key,
            key=key,
            source=source,
            title=title or key,
            smpl_model=smpl_model,
            device=device,
            frame_stride=frame_stride,
            max_frames=max_frames,
            batch_size=batch_size,
            mirror_x=mirror_x,
        )
        obj.input_path = Path(input_label) if input_label else Path(key or "motion")
        return obj

    def _build(
        self,
        root_pos: np.ndarray,
        rot6d: np.ndarray,
        input_label: str,
        key: str,
        source: str,
        title: str,
        smpl_model: Path,
        device: Any,
        frame_stride: int,
        max_frames: int,
        batch_size: int,
        mirror_x: bool,
    ) -> None:
        """Stride, run SMPL-X forward kinematics, normalize the floor, record metadata."""
        root = np.asarray(root_pos, dtype=np.float32)
        rot = np.asarray(rot6d, dtype=np.float32)
        stride = max(1, int(frame_stride))
        root = root[::stride]
        rot = rot[::stride]
        if max_frames > 0:
            root = root[:max_frames]
            rot = rot[:max_frames]
        if len(root) == 0:
            raise ValueError("No frames left after stride/max-frames filtering")

        self.key = str(key)
        self.source = str(source)
        self.title = str(title or self.key or input_label)

        vertices, joints, faces = rot6d_to_vertices(
            root, rot, smpl_model, device=device, batch_size=batch_size, return_joints=True
        )
        self.vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        self.joints = np.ascontiguousarray(joints, dtype=np.float32)
        self.faces = np.ascontiguousarray(faces, dtype=np.uint32)

        if mirror_x:
            self.vertices[:, :, 0] *= -1.0
            self.joints[:, :, 0] *= -1.0
            self.faces = np.ascontiguousarray(self.faces[:, [0, 2, 1]], dtype=np.uint32)

        floor_y = float(self.vertices[:, :, 1].min())
        self.vertices[:, :, 1] -= floor_y
        self.joints[:, :, 1] -= floor_y

        allv = self.vertices.reshape(-1, 3)
        vmin = allv.min(axis=0)
        vmax = allv.max(axis=0)
        self.meta: dict[str, Any] = {
            "input": str(input_label),
            "key": self.key,
            "source": self.source,
            "title": self.title,
            "display_text": self.title,
            "display_mirror_x": bool(mirror_x),
            "frames": int(self.vertices.shape[0]),
            "vertex_count": int(self.vertices.shape[1]),
            "joint_count": int(self.joints.shape[1]),
            "face_count": int(self.faces.shape[0]),
            "bounds": {
                "min": [float(x) for x in vmin],
                "max": [float(x) for x in vmax],
                "center": [float(x) for x in ((vmin + vmax) / 2.0)],
                "extent": [float(x) for x in np.maximum(vmax - vmin, 1e-4)],
            },
        }

    def meta_json(self) -> str:
        """The viewer metadata as a JSON string."""
        return json.dumps(self.meta, ensure_ascii=False, indent=2)


def save_vertices_npz(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    root_pos: np.ndarray,
    rot6d: np.ndarray,
    meta: dict[str, Any],
) -> Path:
    """Save a compressed vertex/face/pose bundle for later reuse."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        vertices=vertices,
        faces=faces,
        root_pos=root_pos,
        full_rot6d=rot6d,
        meta=json.dumps(meta, ensure_ascii=False),
    )
    return path


def report_backend_availability() -> dict[str, bool]:
    """Check which optional render dependencies are importable.

    Used by ``--dry-run`` so a caller learns about a missing renderer before
    committing to a long job.
    """
    import importlib.util

    names = ["smplx", "pyrender", "trimesh", "imageio", "cv2", "matplotlib"]
    available = {}
    for name in names:
        try:
            available[name] = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            available[name] = False
    missing = [k for k, v in available.items() if not v]
    if missing:
        log(f"[render] optional dependencies missing: {', '.join(missing)}")
    return available
