#!/usr/bin/env python3
"""Render motion from one or more banks to video, keyframes or a timelapse PNG.

This is the batch renderer of the qualitative toolkit. It reads rotroot135
samples, runs neutral SMPL-X forward kinematics, and writes an MP4 per sample,
optionally with PNG keyframes, a saved vertex bundle, or a composite timelapse
still. With ``--backend skeleton`` it renders the repository's matplotlib
skeleton animation instead, which needs no SMPL body model.

Inputs
    One or more ``--bank NAME=PATH`` NPZ motion banks holding float32
    ``[T,135]`` samples (22 local 6D rotations followed by a root translation in
    metres). ``[T,22,6]`` rotation-only arrays and top-level
    ``root_pos``/``full_rot6d`` layouts are also accepted. Mesh rendering needs
    an SMPL-X model, which is not redistributed with this repository.

Outputs
    Below ``--out-dir``: ``<bank>/<key>.mp4`` per rendered sample, plus
    ``<bank>/<key>_keyframes/`` (``--save-keyframes``), ``<bank>/<key>_vertices.npz``
    (``--save-vertices``), ``<bank>/<key>_timelapse_<frames>.png``
    (``--export-timelapse``), and one ``run_meta.json`` for the run.

Example
    python tools/render_motion.py \
        --bank demo=motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/custom_single_event_demo/02_raise_rhand_BEST.npz \
        --out-dir outputs/qualitative/render_motion/demo --json

Determinism: no model is sampled and no random numbers are drawn, so there is
no ``--seed``; the same inputs always produce the same frames.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ``tools/`` must be importable so ``toolkit`` resolves. The repository root is
# never computed here; toolkit.paths owns that.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from toolkit import bank_io, cli, paths, render_backends  # noqa: E402

TOOL = "render_motion"
ENTRY = "tools/render_motion.py"

TOOL_MANIFEST = {
    "summary": "Renders motion samples to MP4, PNG keyframes, a vertex NPZ, or a composite timelapse still.",
    "when_to_use": (
        "Reach for this when you have a results bank on disk and want to look at what is in it "
        "without starting a browser. It is also the reproducible way to produce the timelapse "
        "stills that the interactive mesh viewer exports by hand."
    ),
    "requires_model": False,
    "interactive": False,
    "inputs": (
        "NPZ or NPY motion banks holding float32 [T,135] rotroot135 samples, [T,22,6] rotation-only "
        "arrays, or top-level root_pos plus full_rot6d/rot6d. A sibling <key>::text entry is used as "
        "the frame title. The mesh backend additionally needs an SMPL-X model NPZ, which is not "
        "redistributed with this repository."
    ),
    "outputs": (
        "Under --out-dir: <bank>/<key>.mp4 (or <key>_skeleton.mp4), optional <key>_keyframes/frame_NNNN.png, "
        "optional <key>_vertices.npz, optional <key>_timelapse_<frames>.png, and run_meta.json carrying "
        "created_by, argv, git_rev and timestamp."
    ),
    "example": (
        "python tools/render_motion.py --bank raise=motionlab/experiments/rfmotion_seperate/"
        "custom138_text_baseline_2gpu/custom_single_event_demo/02_raise_rhand_BEST.npz "
        "--out-dir outputs/qualitative/render_motion/raise --json"
    ),
}


def build_parser() -> cli.ToolArgumentParser:
    """Define the command-line interface."""
    parser = cli.new_parser(
        prog=ENTRY,
        description="Render motion banks to MP4, PNG keyframes or a composite timelapse still.",
    )
    cli.add_bank_arg(parser, required=True)
    cli.add_key_args(parser)
    cli.add_out_dir_arg(parser, default=f"outputs/qualitative/{TOOL}/<run-id>")
    parser.add_argument(
        "--backend",
        default="mesh",
        choices=["mesh", "skeleton"],
        help="mesh renders SMPL-X geometry with pyrender; skeleton renders the project matplotlib animation.",
    )
    parser.add_argument("--smpl-model", default=paths.SMPL_MODEL_REL, help="Neutral SMPL-X model NPZ.")
    parser.add_argument("--device", default="auto", help="auto|cpu|cuda:0")
    parser.add_argument("--fps", type=int, default=30, help="Output playback rate.")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--frame-stride", type=int, default=1, help="Render every N-th frame.")
    parser.add_argument("--max-frames", type=int, default=0, help="Cap after striding; 0 keeps all frames.")
    parser.add_argument("--batch-size", type=int, default=128, help="SMPL-X forward batch size.")
    parser.add_argument("--color", default="0.95,0.18,0.22", help="Body RGB in [0,1], comma separated.")
    parser.add_argument("--alpha", type=float, default=1.0, help="Body opacity in [0,1].")
    parser.add_argument(
        "--view",
        default="threequarter",
        choices=list(render_backends.VIEW_CHOICES),
        help="Camera view. threequarter is usually clearest for qualitative checks.",
    )
    parser.add_argument("--no-floor", action="store_true", help="Render without the checkerboard floor.")
    parser.add_argument("--title", default="", help="Title drawn on the frames. Defaults to the sample text or key.")
    parser.add_argument("--save-keyframes", action="store_true", help="Also write PNG keyframes per sample.")
    parser.add_argument("--num-keyframes", type=int, default=6, help="How many keyframes to sample.")
    parser.add_argument("--save-vertices", action="store_true", help="Also write an NPZ of vertices, faces and pose.")
    parser.add_argument("--no-video", action="store_true", help="Skip the MP4; useful with --export-timelapse.")
    parser.add_argument(
        "--export-timelapse",
        action="store_true",
        help="Write the composite timelapse PNG that the interactive viewer exports by hand.",
    )
    parser.add_argument("--timelapse-count", type=int, default=5, help="Frames in the timelapse when none are listed.")
    parser.add_argument(
        "--timelapse-frames",
        default="",
        help="Explicit zero-based frame indices for the timelapse, comma separated.",
    )
    parser.add_argument(
        "--timelapse-gap",
        type=float,
        default=render_backends.TIMELAPSE_SPREAD_GAP,
        help="Metres between consecutive timelapse poses; 0 stacks them in place.",
    )
    parser.add_argument(
        "--timelapse-axis",
        default=render_backends.TIMELAPSE_SPREAD_AXIS,
        choices=["x", "z"],
        help="Axis the timelapse poses are spread along.",
    )
    return cli.add_machine_args(parser)


def _resolve_out_dir(raw: str) -> Path:
    """Expand the ``<run-id>`` placeholder in the default output directory."""
    if "<run-id>" in raw:
        raw = raw.replace("<run-id>", paths.run_id())
    return paths.resolve_under_repo(raw)


def _parse_color(raw: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise cli.UsageError("--color must be three comma-separated numbers, R,G,B")
    try:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError as exc:
        raise cli.UsageError(f"--color is not numeric: {raw!r}") from exc


def _parse_frame_list(raw: str) -> list[int]:
    if not raw.strip():
        return []
    try:
        return sorted({int(p.strip()) for p in raw.split(",") if p.strip()})
    except ValueError as exc:
        raise cli.UsageError(f"--timelapse-frames must be comma-separated integers: {raw!r}") from exc


def _select_keys(bank_path: Path, requested: list[str]) -> list[str]:
    """Resolve which keys to render for one bank."""
    if bank_path.suffix.lower() == ".npy":
        return [""]
    handle = bank_io.open_bank(bank_path)
    available = set(handle.files)
    if requested:
        missing = [k for k in requested if k not in available]
        if missing and len(missing) == len(requested):
            raise cli.MissingInputError(
                f"none of the requested keys are in {paths.rel_to_repo(bank_path)}: {missing[:5]}"
            )
        for key in missing:
            cli.log(f"[{TOOL}] key not in {paths.rel_to_repo(bank_path)}, skipping: {key}")
        return [k for k in requested if k in available]
    candidates = bank_io.list_motion_keys(handle)
    if not candidates:
        raise cli.MissingInputError(f"no motion-like entry in {paths.rel_to_repo(bank_path)}")
    return candidates[:1]


def execute(args, result: cli.RunResult) -> None:
    """Render every requested sample."""
    banks = bank_io.parse_bank_specs(args.bank)
    requested_keys = bank_io.read_keys(args.keys, args.keys_file)
    out_dir = _resolve_out_dir(args.out_dir)
    result.set_out_dir(out_dir)
    color = _parse_color(args.color)
    explicit_frames = _parse_frame_list(args.timelapse_frames)
    smpl_model = paths.resolve_under_repo(args.smpl_model)

    if args.no_video and not (args.export_timelapse or args.save_keyframes or args.save_vertices):
        raise cli.UsageError("--no-video leaves nothing to write; add --export-timelapse, --save-keyframes or --save-vertices")
    if args.export_timelapse and args.backend != "mesh":
        raise cli.UsageError("--export-timelapse requires --backend mesh")

    plan: list[tuple[bank_io.BankSpec, str]] = []
    for spec in banks:
        for key in _select_keys(spec.path, requested_keys):
            plan.append((spec, key))
    result.count("banks", len(banks))
    result.count("samples", len(plan))

    if args.dry_run:
        render_backends.report_backend_availability()
        if args.backend == "mesh" and not smpl_model.exists():
            cli.log(f"[{TOOL}] SMPL-X model would be missing at run time: {paths.rel_to_repo(smpl_model)}")
        for spec, key in plan:
            stem = render_backends.slug(key or spec.path.stem)
            base = out_dir / spec.name
            if not args.no_video:
                suffix = "_skeleton" if args.backend == "skeleton" else ""
                result.add_output(base / f"{stem}{suffix}.mp4", "video", written=False)
            if args.save_keyframes:
                result.add_output(base / f"{stem}_keyframes", "keyframe_dir", written=False)
            if args.save_vertices:
                result.add_output(base / f"{stem}_vertices.npz", "vertices", written=False)
            if args.export_timelapse:
                result.add_output(base / f"{stem}_timelapse.png", "timelapse", written=False)
        cli.write_run_meta(out_dir, result, ENTRY)
        return

    device = render_backends.resolve_device(args.device)
    cli.log(f"[{TOOL}] device={device} backend={args.backend} samples={len(plan)}")
    stride = max(1, int(args.frame_stride))
    rendered = 0

    for spec, key in plan:
        root, rot, meta = bank_io.load_motion(spec.path, key)
        root = root[::stride]
        rot = rot[::stride]
        if args.max_frames and args.max_frames > 0:
            root = root[: args.max_frames]
            rot = rot[: args.max_frames]
        if len(root) == 0:
            cli.log(f"[{TOOL}] no frames left after filtering, skipping: {spec.name}/{key}")
            continue

        title = args.title or str(meta.get("text") or meta.get("key") or spec.path.stem)
        stem = render_backends.slug(str(meta.get("key") or key or spec.path.stem))
        base = out_dir / spec.name
        base.mkdir(parents=True, exist_ok=True)
        cli.log(f"[{TOOL}] {spec.name}/{stem}: {len(root)} frames")

        if args.backend == "skeleton":
            if not args.no_video:
                mp4 = render_backends.render_skeleton_from_rotroot135(
                    root, rot, smpl_model, base / f"{stem}_skeleton.mp4", title=title, fps=int(args.fps)
                )
                result.add_output(mp4, "video")
            rendered += 1
            continue

        vertices, faces = render_backends.rot6d_to_vertices(
            root, rot, smpl_model, device=device, batch_size=int(args.batch_size)
        )

        if args.save_vertices:
            npz = render_backends.save_vertices_npz(
                base / f"{stem}_vertices.npz", vertices, faces, root, rot, dict(meta)
            )
            result.add_output(npz, "vertices")

        if not args.no_video:
            keyframe_dir = (base / f"{stem}_keyframes") if args.save_keyframes else None
            keyframes = render_backends.render_mesh_video(
                vertices=vertices,
                faces=faces,
                output=base / f"{stem}.mp4",
                fps=int(args.fps),
                width=int(args.width),
                height=int(args.height),
                color=color,
                alpha=float(args.alpha),
                view=str(args.view),
                title=title,
                no_floor=bool(args.no_floor),
                keyframe_dir=keyframe_dir,
                num_keyframes=int(args.num_keyframes),
            )
            result.add_output(base / f"{stem}.mp4", "video")
            for png in keyframes:
                result.add_output(png, "keyframe")

        if args.export_timelapse:
            frames = explicit_frames or render_backends.timelapse_frame_indices(
                len(vertices), int(args.timelapse_count)
            )
            frames = [f for f in frames if 0 <= f < len(vertices)]
            if not frames:
                raise cli.UsageError("--timelapse-frames selected no frame inside the sequence")
            png = base / render_backends.timelapse_filename(str(meta.get("key") or key or stem), frames)
            render_backends.render_timelapse_png(
                vertices=vertices,
                faces=faces,
                frames=frames,
                output=png,
                width=int(args.width),
                height=int(args.height),
                view=str(args.view),
                no_floor=bool(args.no_floor),
                spread_gap=float(args.timelapse_gap),
                spread_axis=str(args.timelapse_axis),
                title="",
            )
            result.add_output(png, "timelapse")

        rendered += 1

    result.count("rendered", rendered)
    cli.write_run_meta(out_dir, result, ENTRY)


def main() -> int:
    """Entry point. Returns the process exit code."""
    paths.ensure_import_paths()
    return cli.run(TOOL, build_parser, execute)


if __name__ == "__main__":
    raise SystemExit(main())
