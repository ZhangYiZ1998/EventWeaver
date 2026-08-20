#!/usr/bin/env python3
"""Render selected merged semantic events as ground-truth versus generation videos.

For every event in the figure specification, raw motion16 is cropped into a
target event plus its boundary-conditioned source, both are converted to
normalized CUSTOM138, source-text inference is run, and the predicted and target
sequences are rendered side by side.

The data preparation, inference and joint reconstruction all come from
``motionlab/vis_semantic_merged_events.py``, which stays the single
implementation. What this entry adds is the ``tools/`` command-line contract and
an event table read from ``--spec`` instead of a module-level constant.

Inputs
    The semantic-stage experiment directory and checkpoint, raw motion16 files
    ``[T,J,>=12]``, CUSTOM138 mean/std ``[138]``, and an SMPL-X neutral model.
    Segment bounds are passed through unchanged and no FPS resampling happens.

Outputs
    Below ``--out-dir``: one ``<motion-id>_<members>.mp4`` per event that could
    be processed, plus ``run_meta.json``. Events that fail are reported and
    skipped rather than aborting the run.

Example
    python tools/figures/vis_semantic_merged_events.py --dry-run --json
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from toolkit import cli, figure_spec, paths, render_backends  # noqa: E402

TOOL = "vis_semantic_merged_events"
ENTRY = "tools/figures/vis_semantic_merged_events.py"

TOOL_MANIFEST = {
    "summary": "Renders ground truth and generation side by side for the fixed merged semantic events.",
    "when_to_use": (
        "Use this to reproduce the merged-semantic-event comparison videos, or to run the same "
        "comparison over your own event list via --spec. It loads the semantic-stage checkpoint, so it "
        "is the slowest tool here and the only one besides gen_single_event_clips that needs a generator."
    ),
    "requires_model": True,
    "interactive": False,
    "inputs": (
        "The semantic-stage experiment directory and checkpoint, raw motion16 files [T,J,>=12] under "
        "--motion-root, CUSTOM138 mean and std [138], an SMPL-X neutral model, and the event table in "
        "tools/figures/framework_figure_spec.json."
    ),
    "outputs": (
        "Under --out-dir: one <motion-id>_<members>.mp4 per event that could be processed, plus "
        "run_meta.json. Events that fail are recorded under extra.failed_events in the JSON result and "
        "do not abort the run."
    ),
    "example": "python tools/figures/vis_semantic_merged_events.py --events 004985 --json",
}


def build_parser() -> cli.ToolArgumentParser:
    """Define the command-line interface."""
    parser = cli.new_parser(
        prog=ENTRY,
        description="Render fixed merged semantic events as ground-truth versus generation videos.",
    )
    parser.add_argument("--spec", default="", help="Figure specification JSON. Defaults to tools/figures/framework_figure_spec.json.")
    cli.add_out_dir_arg(parser, default=f"outputs/qualitative/{TOOL}/<run-id>")
    parser.add_argument("--exp-dir", default="", help="Experiment directory. Defaults to the value in --spec.")
    parser.add_argument("--checkpoint", default="", help="Stage checkpoint. Defaults to the value in --spec.")
    parser.add_argument("--motion-root", default="", help="Raw motion16 directory. Defaults to the value in --spec.")
    parser.add_argument("--mean", default="", help="CUSTOM138 mean .npy. Defaults to the value in --spec.")
    parser.add_argument("--std", default="", help="CUSTOM138 std .npy. Defaults to the value in --spec.")
    parser.add_argument("--events", action="append", default=[], metavar="ID", help="Restrict rendering to these motion ids. Repeatable.")
    parser.add_argument("--fps", type=int, default=0, help="Playback rate. Defaults to the value in --spec.")
    parser.add_argument("--seed", type=int, default=-1, help="Torch seed. Negative uses the value in --spec.")
    parser.add_argument("--device", default="auto", help="auto|cpu|cuda:0")
    return cli.add_machine_args(parser)


def _resolve_out_dir(raw: str) -> Path:
    if "<run-id>" in raw:
        raw = raw.replace("<run-id>", paths.run_id())
    return paths.resolve_under_repo(raw)


def execute(args, result: cli.RunResult) -> None:
    """Render every requested event."""
    spec = figure_spec.load_figure_spec(args.spec or None)
    section = spec.section("semantic_merged_events")
    out_dir = _resolve_out_dir(args.out_dir)
    exp_dir = paths.resolve_under_repo(args.exp_dir or section["experiment_dir"])
    checkpoint = paths.resolve_under_repo(args.checkpoint or section["checkpoint"])
    motion_root = paths.resolve_under_repo(args.motion_root or section["motion_root"])
    mean_path = paths.resolve_under_repo(args.mean or section["mean"])
    std_path = paths.resolve_under_repo(args.std or section["std"])
    fps = int(args.fps) if args.fps else spec.fps
    seed = int(args.seed) if args.seed >= 0 else int(section.get("seed", 42))

    events = list(section.get("events", []))
    if args.events:
        wanted = set(args.events)
        events = [ev for ev in events if str(ev["name"]) in wanted]
        missing = wanted - {str(ev["name"]) for ev in section.get("events", [])}
        if missing:
            raise cli.UsageError(f"unknown event id(s): {sorted(missing)}")
    if not events:
        raise cli.UsageError("no events selected")

    result.set_out_dir(out_dir)
    result.extra["spec"] = paths.rel_to_repo(spec.source)
    result.count("events", len(events))

    def output_name(event: dict) -> str:
        return f"{event['name']}_{'+'.join(event['members'])}.mp4"

    if args.dry_run:
        for label, path in (
            ("experiment directory", exp_dir),
            ("checkpoint", checkpoint),
            ("motion root", motion_root),
            ("mean", mean_path),
            ("std", std_path),
        ):
            if not path.exists():
                cli.log(f"[{TOOL}] {label} would be missing at run time: {paths.rel_to_repo(path)}")
        for event in events:
            result.add_output(out_dir / output_name(event), "video", written=False)
        cli.write_run_meta(out_dir, result, ENTRY)
        return

    cli.require_dir(exp_dir, "experiment directory")
    cli.require_file(checkpoint, "checkpoint")
    cli.require_file(mean_path, "CUSTOM138 mean")
    cli.require_file(std_path, "CUSTOM138 std")

    import torch

    from vis_semantic_merged_events import (
        build_batch_from_semantic_event,
        feat138_to_joints,
        load_model_and_dataset,
        load_smpl,
        run_inference_on_batch,
    )

    torch.manual_seed(seed)
    device = render_backends.resolve_device(args.device)
    out_dir.mkdir(parents=True, exist_ok=True)
    cli.log(f"[{TOOL}] device={device} seed={seed} events={len(events)}")

    mean = np.load(str(mean_path))
    std = np.load(str(std_path))
    std = np.where(std < 1e-8, 1.0, std)

    cli.log(f"[{TOOL}] loading model from {paths.rel_to_repo(checkpoint)}")
    model, cfg, _ = load_model_and_dataset(str(exp_dir), str(checkpoint), device)
    smpl_model = load_smpl(cfg)

    rendered = 0
    failures: dict[str, str] = {}
    for event in events:
        name = str(event["name"])
        members = "+".join(str(m) for m in event["members"])
        cli.log(f"[{TOOL}] {name} | {members} | seg={event['seg']}")
        try:
            batch = build_batch_from_semantic_event(
                name=name,
                verb=str(event["verb"]),
                seg=list(event["seg"]),
                caption=str(event["caption"]),
                motion_root=str(motion_root),
                mean=mean,
                std=std,
                device=device,
            )
            clip_t = batch["length"][0]
            inference = run_inference_on_batch(model, batch, device)
            gen_feat = inference["edited_features"][0, :clip_t].cpu().numpy() * std + mean
            gt_feat = inference["target_features"][0, :clip_t].cpu().numpy() * std + mean
            gt_joints = feat138_to_joints(gt_feat, smpl_model, device)
            gen_joints = feat138_to_joints(gen_feat, smpl_model, device)
            mp4 = out_dir / output_name(event)
            title = f"GT vs generation | {name} {members}\n{str(event['caption'])[:90]}"
            render_backends.render_skeleton_video([gt_joints, gen_joints], mp4, title=title, fps=fps)
            result.add_output(mp4, "video")
            rendered += 1
        except Exception as exc:  # noqa: BLE001 - one bad event must not lose the rest
            cli.log(f"[{TOOL}]   failed: {type(exc).__name__}: {exc}")
            failures[name] = f"{type(exc).__name__}: {exc}"

    result.count("rendered", rendered)
    if failures:
        result.extra["failed_events"] = failures
    cli.write_run_meta(out_dir, result, ENTRY)


def main() -> int:
    """Entry point. Returns the process exit code."""
    paths.ensure_import_paths(include_motionlab=True)
    return cli.run(TOOL, build_parser, execute)


if __name__ == "__main__":
    raise SystemExit(main())
