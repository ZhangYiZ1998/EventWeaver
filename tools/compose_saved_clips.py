#!/usr/bin/env python3
"""Chain, blend and re-render motion clips that are already on disk.

All five subcommands operate on stored ``rotroot135`` clips. Four of them run no
generative model at all, which is what makes them cheap enough to iterate on
while assembling a figure.

Subcommands
    ``concat``        tail-align two clips and concatenate them, smoothing the
                      rotation jump at the seam. No model.
    ``blend-parallel`` body-part blend: one clip owns the lower body and root,
                      another owns the hands. No generative model; the optional
                      scoring pass loads the action/part judge.
    ``blend-timed``   like ``blend-parallel`` but the overlay owns its channels
                      only inside a frame window. Same judge note.
    ``rerender``      rebuild joints from stored rotations through SMPL forward
                      kinematics and re-render the preview. CPU only, no model.
    ``regen-verify``  regenerate a stored winner from its recorded seed, check
                      it reproduces, and re-render. This one needs the
                      generator checkpoint.

Every fixed constant, including which clips to use, the 12-frame seam window
and the overlay interval, comes from ``--spec``
(``tools/figures/framework_figure_spec.json``) rather than from the code. So do
the model assets: the generator ``--exp-dir``/``--checkpoint`` behind
``regen-verify``, the ``--judge-*`` assets behind the scoring pass and the
``--root-predictor-*`` assets all default to the specification and are
overridable one flag at a time.

Inputs
    ``<clips-dir>/<id>_BEST.npz`` files holding float32 ``rotroot135[T,135]``,
    written by ``tools/figures/gen_single_event_clips.py``.

Outputs
    Below ``--out-dir``: the composed ``<id>.npz`` with ``rotroot135`` and FK
    ``joints[T,22,3]``, a matching MP4, an optional ``<id>_eval.json``, and one
    ``run_meta.json``. ``rerender`` and ``regen-verify`` write copies by default
    and only touch the source clips with ``--in-place``.

Example
    python tools/compose_saved_clips.py concat --out-dir outputs/qualitative/compose_saved_clips/chain --json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from toolkit import bank_io, cli, compose, convert, figure_spec, paths, render_backends  # noqa: E402

TOOL = "compose_saved_clips"
ENTRY = "tools/compose_saved_clips.py"

SUBCOMMANDS = {
    "concat": {
        "summary": "Tail-align and concatenate two stored clips into one chain.",
        "requires_model": False,
    },
    "blend-parallel": {
        "summary": "Body-part blend of two stored clips into one parallel motion.",
        "requires_model": False,
    },
    "blend-timed": {
        "summary": "Body-part blend confined to a frame window of the base clip.",
        "requires_model": False,
    },
    "rerender": {
        "summary": "Rebuild SMPL FK joints and previews for stored clips.",
        "requires_model": False,
    },
    "regen-verify": {
        "summary": "Regenerate a stored winner from its recorded seed and verify it reproduces.",
        "requires_model": True,
    },
}

TOOL_MANIFEST = {
    "summary": "Chains, blends and re-renders rotroot135 clips that already exist on disk.",
    "when_to_use": (
        "Reach for this when you want to see how two generated events combine, in sequence or "
        "simultaneously, without paying for another generation pass. It is how the paper's framework "
        "figure material was assembled and it doubles as a worked example of chaining and body-part "
        "blending outside the full pipeline. Only regen-verify needs a checkpoint; the other four "
        "subcommands run on CPU, and --no-eval keeps the two blend subcommands free of the judge too."
    ),
    "requires_model": True,
    "interactive": False,
    "inputs": (
        "<clips-dir>/<id>_BEST.npz files holding float32 rotroot135[T,135], normally produced by "
        "tools/figures/gen_single_event_clips.py, plus tools/figures/framework_figure_spec.json for "
        "which clips to use and every fixed constant. The judge scoring pass additionally needs the "
        "judge config and checkpoint; regen-verify additionally needs report.json, the generator "
        "checkpoint and the root predictor. Every one of those model assets defaults to the value in "
        "--spec and can be pointed at a different trained model with the matching flag."
    ),
    "outputs": (
        "Under --out-dir: <id>.npz with rotroot135 and FK joints[T,22,3] plus subcommand-specific "
        "provenance fields, a matching MP4 unless --no-render, an optional <id>_eval.json, and "
        "run_meta.json. rerender and regen-verify write copies by default and overwrite the source "
        "clips only with --in-place."
    ),
    "example": (
        "python tools/compose_saved_clips.py concat "
        "--out-dir outputs/qualitative/compose_saved_clips/chain --json"
    ),
    "subcommands": [
        {"name": name, "summary": info["summary"], "requires_model": info["requires_model"]}
        for name, info in SUBCOMMANDS.items()
    ],
}


def build_parser() -> cli.ToolArgumentParser:
    """Define the command-line interface."""
    parser = cli.new_parser(
        prog=ENTRY,
        description="Chain, blend and re-render stored rotroot135 clips.",
        epilog="Subcommands: " + ", ".join(f"{k} ({v['summary']})" for k, v in SUBCOMMANDS.items()),
    )
    parser.add_argument("--spec", default="", help="Figure specification JSON. Defaults to tools/figures/framework_figure_spec.json.")
    parser.add_argument("--clips-dir", default="", help="Directory of stored clips. Defaults to the value in --spec.")
    cli.add_out_dir_arg(parser, default=f"outputs/qualitative/{TOOL}/<run-id>")
    parser.add_argument("--exp-dir", default="", help="regen-verify only: generator experiment directory. Defaults to the value in --spec.")
    parser.add_argument("--checkpoint", default="", help="regen-verify only: generator checkpoint. Defaults to the value in --spec.")
    parser.add_argument("--judge-config", default="", help="Action/part judge config for the scoring pass. Defaults to the value in --spec.")
    parser.add_argument("--judge-checkpoint", default="", help="Action/part judge checkpoint for the scoring pass. Defaults to the value in --spec.")
    parser.add_argument("--judge-asset-cwd", default="", help="Directory the judge's own relative assets resolve against. Defaults to the value in --spec.")
    parser.add_argument("--root-predictor-config", default="", help="regen-verify only: root predictor YAML. Defaults to the value in --spec.")
    parser.add_argument("--root-predictor-checkpoint", default="", help="regen-verify only: root predictor checkpoint. Defaults to the value in --spec.")
    parser.add_argument("--root-predictor-mean", default="", help="regen-verify only: root predictor HumanML3D mean .npy. Defaults to the value in --spec.")
    parser.add_argument("--root-predictor-std", default="", help="regen-verify only: root predictor HumanML3D std .npy. Defaults to the value in --spec.")
    parser.add_argument("--smpl-model", default="", help="SMPL model for forward kinematics. Auto-resolved from the experiment config when omitted.")
    parser.add_argument("--fps", type=int, default=0, help="Playback rate for rendered previews. Defaults to the value in --spec.")
    parser.add_argument("--device", default="auto", help="auto|cpu|cuda:0")
    parser.add_argument("--no-render", action="store_true", help="Write the composed NPZ but skip the MP4 preview.")
    parser.add_argument("--no-eval", action="store_true", help="Skip the judge scoring pass, so no checkpoint is loaded.")
    parser.add_argument("--in-place", action="store_true", help="rerender and regen-verify only: overwrite the source clips instead of writing copies.")
    parser.add_argument("--boundary-frames", type=int, default=-1, help="concat only: seam smoothing length. Negative uses the value in --spec.")
    parser.add_argument("--window", default="", help="blend-timed only: overlay window as START:END in seconds. Defaults to the value in --spec.")
    # A plain positional rather than argparse subparsers, so that every flag
    # stays global and may appear on either side of the subcommand.
    parser.add_argument(
        "command",
        metavar="SUBCOMMAND",
        choices=list(SUBCOMMANDS),
        help="One of: " + ", ".join(SUBCOMMANDS),
    )
    return cli.add_machine_args(parser)


def _resolve_out_dir(raw: str) -> Path:
    if "<run-id>" in raw:
        raw = raw.replace("<run-id>", paths.run_id())
    return paths.resolve_under_repo(raw)


def _generator_paths(args, spec: figure_spec.FigureSpec) -> tuple[Path, Path]:
    """Resolve ``(experiment_dir, checkpoint)`` for the generator regen-verify loads."""
    return (
        figure_spec.override_or(args.exp_dir, spec.experiment_dir),
        figure_spec.override_or(args.checkpoint, spec.checkpoint),
    )


def _judge_paths(args, spec: figure_spec.FigureSpec) -> tuple[Path, Path, Path]:
    """Resolve ``(config, checkpoint, asset_cwd)`` for the judge scoring pass."""
    return spec.judge_paths(args.judge_config, args.judge_checkpoint, args.judge_asset_cwd)


def _root_predictor_paths(args, spec: figure_spec.FigureSpec) -> dict[str, Path | None]:
    """Resolve the root-predictor assets; ``None`` means "use the motionlab default"."""
    return spec.root_predictor_paths(
        args.root_predictor_config,
        args.root_predictor_checkpoint,
        args.root_predictor_mean,
        args.root_predictor_std,
    )


def _named_paths(assets: dict[str, Path | None], prefix: str) -> list[tuple[str, Path]]:
    """Label the configured entries of an asset mapping, skipping unconfigured ones."""
    return [(f"{prefix} {key}", path) for key, path in assets.items() if path is not None]


def _required_model_assets(args, spec: figure_spec.FigureSpec) -> list[tuple[str, Path, bool]]:
    """List the model assets the selected subcommand loads, most fundamental first.

    The set is per subcommand, because four of the five load no generator and
    two of them load the judge only when scoring is enabled:

    ==================  =================================================
    subcommand          model assets it actually loads
    ==================  =================================================
    concat              none (body model only, and only if given)
    rerender            none (body model only, and only if given)
    blend-parallel      the judge, unless --no-eval
    blend-timed         the judge, unless --no-eval
    regen-verify        the generator and the root predictor
    ==================  =================================================

    One list serves the dry run and the real run, so the cheap pass fails
    exactly where the expensive one would, with the same message. Validating
    the judge under ``--no-eval`` would turn an asset the run never opens into
    a hard failure, so it is left out of the set entirely.
    """
    assets: list[tuple[str, Path, bool]] = []
    if args.command == "regen-verify":
        exp_dir, checkpoint = _generator_paths(args, spec)
        assets.append(("experiment directory", exp_dir, True))
        assets.append(("generator checkpoint", checkpoint, False))
        for key, path in _root_predictor_paths(args, spec).items():
            if path is not None:
                assets.append((f"root predictor {key}", path, False))
    if args.command in ("blend-parallel", "blend-timed") and not args.no_eval:
        cfg_path, ckpt_path, asset_cwd = _judge_paths(args, spec)
        assets.append(("judge config", cfg_path, False))
        assets.append(("judge checkpoint", ckpt_path, False))
        assets.append(("judge asset directory", asset_cwd, True))
    # Every subcommand rebuilds joints through forward kinematics, so an
    # explicitly named body model is required by all five.
    if args.smpl_model:
        assets.append(("SMPL model", paths.resolve_under_repo(args.smpl_model), False))
    return assets


def _warn_unused_judge(args, spec: figure_spec.FigureSpec) -> None:
    """Note a missing judge asset that ``--no-eval`` means this run will not open.

    Without this the two blend subcommands would silently ignore a mistyped
    ``--judge-checkpoint`` under ``--no-eval``. It stays a warning rather than
    an error precisely because the scoring pass is switched off: the run has no
    use for the asset and must not be blocked by it.
    """
    if args.command not in ("blend-parallel", "blend-timed") or not args.no_eval:
        return
    cfg_path, ckpt_path, asset_cwd = _judge_paths(args, spec)
    for label, path in (
        ("judge config", cfg_path),
        ("judge checkpoint", ckpt_path),
        ("judge asset directory", asset_cwd),
    ):
        if not path.exists():
            cli.log(
                f"[{TOOL}] {label} is missing, but --no-eval means it is never loaded: "
                f"{paths.rel_to_repo(path)}"
            )


def _model_report(args, spec: figure_spec.FigureSpec) -> dict[str, str]:
    """Resolved model assets the selected subcommand will load, for the JSON result.

    Reported so that a caller swapping in another model can confirm from
    ``--dry-run --json`` which artifacts would actually be read, without
    loading any of them. Root-predictor entries are omitted when the
    specification leaves them to the motionlab defaults.
    """
    report: dict[str, str] = {}
    if args.command == "regen-verify":
        exp_dir, checkpoint = _generator_paths(args, spec)
        report["experiment_dir"] = paths.rel_to_repo(exp_dir)
        report["checkpoint"] = paths.rel_to_repo(checkpoint)
        for label, path in _named_paths(_root_predictor_paths(args, spec), "root_predictor"):
            report[label.replace(" ", "_")] = paths.rel_to_repo(path)
    if args.command in ("blend-parallel", "blend-timed") and not args.no_eval:
        cfg_path, ckpt_path, asset_cwd = _judge_paths(args, spec)
        report["judge_config"] = paths.rel_to_repo(cfg_path)
        report["judge_checkpoint"] = paths.rel_to_repo(ckpt_path)
        report["judge_asset_cwd"] = paths.rel_to_repo(asset_cwd)
    return report


def _resolve_smpl_model(args, spec: figure_spec.FigureSpec) -> Path:
    """Pick the SMPL model file: explicit flag, then experiment config, then default.

    The experiment config consulted is the one belonging to the generator
    actually selected, so pointing ``--exp-dir`` at another model also moves the
    body model this reads.
    """
    if args.smpl_model:
        return paths.resolve_under_repo(args.smpl_model)
    exp_dir, _ = _generator_paths(args, spec)
    try:
        from omegaconf import OmegaConf

        from infer_custom138_examples import resolve_smpl_model_path

        configs = sorted(exp_dir.glob("config_*_train.yaml"))
        if configs:
            return Path(resolve_smpl_model_path(OmegaConf.load(configs[-1])))
    except Exception as exc:  # noqa: BLE001 - config resolution is best-effort
        cli.log(f"[{TOOL}] could not resolve the SMPL model from the experiment config: {exc}")
    return paths.default_smpl_model()


def _load_clip(spec: figure_spec.FigureSpec, clips_dir: Path, clip_id: str) -> np.ndarray:
    return bank_io.load_rotroot135(clips_dir / f"{clip_id}_BEST.npz", "rotroot135")


def _write_clip(
    out_dir: Path,
    clip_id: str,
    rr135: np.ndarray,
    joints: np.ndarray,
    extra: dict[str, Any],
    result: cli.RunResult,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{clip_id}.npz"
    np.savez(str(path), rotroot135=rr135, joints=joints, **extra)
    result.add_output(path, "clip")
    return path


def _render_preview(
    joints: np.ndarray,
    out_dir: Path,
    clip_id: str,
    title: str,
    fps: int,
    result: cli.RunResult,
    disabled: bool,
) -> None:
    if disabled:
        return
    mp4 = out_dir / f"{clip_id}.mp4"
    render_backends.render_skeleton_video(joints, mp4, title=title, fps=fps)
    result.add_output(mp4, "video")


def _load_judge(args, spec: figure_spec.FigureSpec, device: Any):
    """Load the action/part judge with its assets resolved from the right directory."""
    from event_processing.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance
    from event_processing.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (
        _refresh_judge_head_masks,
    )

    cfg_path, ckpt_path, asset_cwd = _judge_paths(args, spec)
    cli.require_file(cfg_path, "judge config")
    cli.require_file(ckpt_path, "judge checkpoint")
    cli.log(f"[{TOOL}] loading judge")
    with paths.working_directory(asset_cwd):
        judge = _load_judge_for_guidance(
            device=device, judge_cfg_path=str(cfg_path), judge_ckpt_path=str(ckpt_path)
        )
        _refresh_judge_head_masks(judge)
    return judge


# --- subcommands -------------------------------------------------------------


def _cmd_concat(args, result, spec, clips_dir, out_dir, fps) -> None:
    cfg = spec.section("compose", "concat")
    clip_id = str(cfg["id"])
    first, second = str(cfg["first"]), str(cfg["second"])
    window = int(cfg["boundary_frames"]) if args.boundary_frames < 0 else int(args.boundary_frames)

    if args.dry_run:
        for clip in (first, second):
            src = clips_dir / f"{clip}_BEST.npz"
            if not src.is_file():
                cli.log(f"[{TOOL}] input clip would be missing at run time: {paths.rel_to_repo(src)}")
        result.add_output(out_dir / f"{clip_id}.npz", "clip", written=False)
        if not args.no_render:
            result.add_output(out_dir / f"{clip_id}.mp4", "video", written=False)
        result.count("boundary_frames", window)
        return

    clip_a = _load_clip(spec, clips_dir, first)
    clip_b = _load_clip(spec, clips_dir, second)
    cli.log(f"[{TOOL}] first={clip_a.shape} second={clip_b.shape} boundary_frames={window}")
    combined = compose.concat_tail_aligned(clip_a, clip_b, window)
    cli.log(f"[{TOOL}] combined={combined.shape} (no frames dropped)")

    smpl = convert.load_smpl_joint_model(_resolve_smpl_model(args, spec))
    joints = convert.rotroot135_to_joints(combined, backend="smpl_fk", smpl_model=smpl)
    _write_clip(
        out_dir, clip_id, combined, joints,
        {"first_id": first, "second_id": second, "boundary_frame": int(clip_a.shape[0])},
        result,
    )
    _render_preview(joints, out_dir, clip_id, str(cfg.get("title", clip_id)), fps, result, args.no_render)
    result.count("frames", int(combined.shape[0]))
    result.count("boundary_frame", int(clip_a.shape[0]))


def _cmd_blend_parallel(args, result, spec, clips_dir, out_dir, fps) -> None:
    cfg = spec.section("compose", "blend_parallel")
    clip_id = str(cfg["id"])
    base_cfg, overlay_cfg = cfg["base"], cfg["overlay"]

    if args.dry_run:
        for clip in (base_cfg["clip"], overlay_cfg["clip"]):
            src = clips_dir / f"{clip}_BEST.npz"
            if not src.is_file():
                cli.log(f"[{TOOL}] input clip would be missing at run time: {paths.rel_to_repo(src)}")
        result.add_output(out_dir / f"{clip_id}.npz", "clip", written=False)
        if not args.no_render:
            result.add_output(out_dir / f"{clip_id}.mp4", "video", written=False)
        if not args.no_eval:
            result.add_output(out_dir / f"{clip_id}_eval.json", "eval", written=False)
        return

    base = _load_clip(spec, clips_dir, str(base_cfg["clip"]))
    overlay = _load_clip(spec, clips_dir, str(overlay_cfg["clip"]))
    cli.log(f"[{TOOL}] base={base.shape} overlay={overlay.shape}")
    blended = compose.blend_by_part_ownership(
        [
            ({"active_parts": list(base_cfg["parts"])}, base),
            ({"active_parts": list(overlay_cfg["parts"])}, overlay),
        ]
    )
    cli.log(f"[{TOOL}] blended={blended.shape}")

    smpl = convert.load_smpl_joint_model(_resolve_smpl_model(args, spec))
    joints = convert.rotroot135_to_joints(blended, backend="smpl_fk", smpl_model=smpl)
    _write_clip(
        out_dir, clip_id, blended, joints,
        {"lower_id": str(base_cfg["clip"]), "upper_id": str(overlay_cfg["clip"])},
        result,
    )
    _render_preview(joints, out_dir, clip_id, str(cfg.get("title", clip_id)), fps, result, args.no_render)
    result.count("frames", int(blended.shape[0]))

    if args.no_eval:
        return

    from event_processing.trainfile.tools.eval_parallel_core import eval_pair_on_generated

    device = render_backends.resolve_device(args.device)
    judge = _load_judge(args, spec, device)
    pair = {
        "lower": {"act": str(base_cfg["verb"])},
        "upper": {"act": str(overlay_cfg["verb"]), "local_text": str(overlay_cfg["text"])},
    }
    _, _, asset_cwd = _judge_paths(args, spec)
    with paths.working_directory(asset_cwd):
        motion12 = convert.rotroot135_to_motion12(blended)
        evaluation = eval_pair_on_generated(judge, pair, motion12, device)
    payload = {
        "lower": {"id": str(base_cfg["clip"]), "verb": str(base_cfg["verb"]), "text": str(base_cfg["text"])},
        "upper": {"id": str(overlay_cfg["clip"]), "verb": str(overlay_cfg["verb"]), "text": str(overlay_cfg["text"])},
        "eval": evaluation,
    }
    eval_path = out_dir / f"{clip_id}_eval.json"
    eval_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    result.add_output(eval_path, "eval")
    result.extra["eval"] = evaluation


def _cmd_blend_timed(args, result, spec, clips_dir, out_dir, fps) -> None:
    cfg = spec.section("compose", "blend_timed")
    clip_id = str(cfg["id"])
    base_cfg, overlay_cfg = cfg["base"], cfg["overlay"]
    if args.window:
        try:
            start_sec, end_sec = (float(v) for v in args.window.split(":", 1))
        except ValueError as exc:
            raise cli.UsageError(f"--window must be START:END in seconds, got {args.window!r}") from exc
    else:
        start_sec, end_sec = (float(v) for v in cfg["window_sec"])
    part = str(overlay_cfg["part"])
    win_start = compose.seconds_to_frames(start_sec, fps)
    win_end = compose.seconds_to_frames(end_sec, fps)

    if args.dry_run:
        for clip in (base_cfg["clip"], overlay_cfg["clip"]):
            src = clips_dir / f"{clip}_BEST.npz"
            if not src.is_file():
                cli.log(f"[{TOOL}] input clip would be missing at run time: {paths.rel_to_repo(src)}")
        result.add_output(out_dir / f"{clip_id}.npz", "clip", written=False)
        if not args.no_render:
            result.add_output(out_dir / f"{clip_id}.mp4", "video", written=False)
        if not args.no_eval:
            result.add_output(out_dir / f"{clip_id}_eval.json", "eval", written=False)
        result.count("window_frames", [win_start, win_end])
        return

    base = _load_clip(spec, clips_dir, str(base_cfg["clip"]))
    overlay = _load_clip(spec, clips_dir, str(overlay_cfg["clip"]))
    cli.log(
        f"[{TOOL}] window [{start_sec}s,{end_sec}s) = frames [{win_start}:{win_end}); "
        f"overlay has {overlay.shape[0]} frames"
    )
    blended, eff_start, eff_end = compose.blend_timed_channels(base, overlay, part, win_start, win_end)
    cli.log(f"[{TOOL}] replaced {part} channels for frames [{eff_start}:{eff_end})")

    smpl = convert.load_smpl_joint_model(_resolve_smpl_model(args, spec))
    joints = convert.rotroot135_to_joints(blended, backend="smpl_fk", smpl_model=smpl)
    _write_clip(
        out_dir, clip_id, blended, joints,
        {
            "base_id": str(base_cfg["clip"]),
            "overlay_id": str(overlay_cfg["clip"]),
            "window_start_frame": eff_start,
            "window_end_frame": eff_end,
        },
        result,
    )
    _render_preview(joints, out_dir, clip_id, str(cfg.get("title", clip_id)), fps, result, args.no_render)
    result.count("window_frames", [eff_start, eff_end])

    if args.no_eval:
        return

    from event_processing.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (
        _judge_part6_result,
        _part6_checks,
        _score_event,
    )

    device = render_backends.resolve_device(args.device)
    judge = _load_judge(args, spec, device)
    _, _, asset_cwd = _judge_paths(args, spec)
    # This windowed diagnostic scores the base over the whole sequence and the
    # overlay only inside the replacement interval. Unlike the main parallel
    # evaluator it does not localize or intersect segments.
    with paths.working_directory(asset_cwd):
        motion12_full = convert.rotroot135_to_motion12(blended)
        motion12_window = motion12_full[eff_start:eff_end]
        a_base_full = _score_event(judge, str(base_cfg["verb"]), motion12_full, device=device)["topk_010_prob"]
        a_overlay_window = _score_event(
            judge, str(overlay_cfg["verb"]), motion12_window, device=device
        )["topk_010_prob"]
        body_window = _judge_part6_result(judge, str(overlay_cfg["verb"]), motion12_window, device=device)
    checks = _part6_checks({"part6": part}, body_window)
    payload = {
        "base": {"id": str(base_cfg["clip"]), "verb": str(base_cfg["verb"]), "text": str(base_cfg["text"])},
        "overlay": {"id": str(overlay_cfg["clip"]), "verb": str(overlay_cfg["verb"]), "text": str(overlay_cfg["text"])},
        "window": {
            "start_sec": start_sec,
            "end_sec": end_sec,
            "start_frame": eff_start,
            "end_frame": eff_end,
        },
        "A_base_full_sequence": a_base_full,
        "A_overlay_in_window": a_overlay_window,
        "P_overlay_in_window": int(bool(checks.get("part6_match_by_mean"))),
        "part6_mean_prob_in_window": body_window["part6_mean_prob"],
    }
    eval_path = out_dir / f"{clip_id}_eval.json"
    eval_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    result.add_output(eval_path, "eval")
    result.extra["eval"] = {
        "A_base_full_sequence": a_base_full,
        "A_overlay_in_window": a_overlay_window,
        "P_overlay_in_window": payload["P_overlay_in_window"],
    }


def _cmd_rerender(args, result, spec, clips_dir, out_dir, fps) -> None:
    instances = spec.instances
    target_dir = clips_dir if args.in_place else out_dir

    if args.dry_run:
        for inst in instances:
            src = clips_dir / f"{inst['id']}_BEST.npz"
            if not src.is_file():
                cli.log(f"[{TOOL}] input clip would be missing at run time: {paths.rel_to_repo(src)}")
            result.add_output(target_dir / f"{inst['id']}_BEST.npz", "clip", written=False)
            if not args.no_render:
                result.add_output(target_dir / f"{inst['id']}_BEST.mp4", "video", written=False)
        result.count("instances", len(instances))
        return

    smpl = convert.load_smpl_joint_model(_resolve_smpl_model(args, spec))
    target_dir.mkdir(parents=True, exist_ok=True)
    for inst in instances:
        inst_id = str(inst["id"])
        src = clips_dir / f"{inst_id}_BEST.npz"
        cli.require_file(src, f"clip {inst_id!r}")
        data = dict(np.load(str(src), allow_pickle=True))
        rr135 = np.asarray(data["rotroot135"], dtype=np.float32)
        joints = convert.rotroot135_to_joints(rr135, backend="smpl_fk", smpl_model=smpl)
        data["joints"] = joints
        dst = target_dir / f"{inst_id}_BEST.npz"
        np.savez(str(dst), **data)
        result.add_output(dst, "clip")
        cli.log(
            f"[{TOOL}] {inst_id}: joints={joints.shape} "
            f"root_range=[{joints[:, 0].min():.3f},{joints[:, 0].max():.3f}]"
        )
        if not args.no_render:
            mp4 = target_dir / f"{inst_id}_BEST.mp4"
            render_backends.render_skeleton_video(
                joints, mp4, title=f"[BEST] {inst_id} | {inst['text']}", fps=fps
            )
            result.add_output(mp4, "video")
    result.count("instances", len(instances))


def _cmd_regen_verify(args, result, spec, clips_dir, out_dir, fps) -> None:
    instances = spec.instances
    report_path = clips_dir / "report.json"
    target_dir = clips_dir if args.in_place else out_dir
    exp_dir, checkpoint = _generator_paths(args, spec)
    predictor = _root_predictor_paths(args, spec)

    if args.dry_run:
        if not report_path.is_file():
            cli.log(f"[{TOOL}] report would be missing at run time: {paths.rel_to_repo(report_path)}")
        for inst in instances:
            result.add_output(target_dir / f"{inst['id']}_BEST.npz", "clip", written=False)
            if not args.no_render:
                result.add_output(target_dir / f"{inst['id']}_BEST.mp4", "video", written=False)
        result.count("instances", len(instances))
        return

    import random

    import torch

    from gen_custom_single_event_demo import generate_single_event, load_motion_model
    from infer_custom138_examples import (
        ROOT_PREDICTOR_HUMAN3D_MEAN,
        ROOT_PREDICTOR_HUMAN3D_STD,
        ROOT_PREDICTOR_V1_CFG,
        ROOT_PREDICTOR_V3_CKPT,
        load_root_predictor_v3,
        resolve_smpl_model_path,
    )

    cli.require_file(report_path, "candidate report")
    # An unconfigured root-predictor asset falls back to the constant in
    # motionlab, which is where these four paths lived before they became
    # configurable; a specification without the section behaves as before.
    predictor_cfg = predictor["config"] or ROOT_PREDICTOR_V1_CFG
    predictor_ckpt = predictor["checkpoint"] or ROOT_PREDICTOR_V3_CKPT
    predictor_mean = predictor["mean"] or ROOT_PREDICTOR_HUMAN3D_MEAN
    predictor_std = predictor["std"] or ROOT_PREDICTOR_HUMAN3D_STD
    # Assets the specification did configure were validated before the
    # subcommand ran; this covers the ones that fell back to the motionlab
    # constants, whose paths are only known once that module is imported.
    cli.require_assets(
        [
            ("root predictor config", Path(predictor_cfg), False),
            ("root predictor checkpoint", Path(predictor_ckpt), False),
            ("root predictor mean", Path(predictor_mean), False),
            ("root predictor std", Path(predictor_std), False),
        ]
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    device = render_backends.resolve_device(args.device)

    cli.log(f"[{TOOL}] loading generator from {paths.rel_to_repo(checkpoint)}")
    model, mean, std, cfg = load_motion_model(exp_dir, checkpoint, device)
    smpl = convert.load_smpl_joint_model(
        paths.resolve_under_repo(args.smpl_model) if args.smpl_model else resolve_smpl_model_path(cfg)
    )
    root_predictor = load_root_predictor_v3(
        cfg_path=predictor_cfg,
        checkpoint_path=predictor_ckpt,
        human3d_mean_path=predictor_mean,
        human3d_std_path=predictor_std,
        device=device,
        init_mode="source_first",
        preserve_source_y=True,
    )

    target_dir.mkdir(parents=True, exist_ok=True)
    diffs: dict[str, float] = {}
    for inst in instances:
        inst_id = str(inst["id"])
        info = report["instances"][inst_id]
        best = info["best"]
        seed = int(best["seed"])
        cli.log(f"[{TOOL}] {inst_id}: seed={seed} run_id={best['run_id']} expected A={best['A']:.4f}")
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        rr135, joints = generate_single_event(
            model, mean, std, smpl, root_predictor,
            str(inst["text"]), int(info["num_frames"]), device, key=f"{inst_id}_regen",
        )
        old = bank_io.load_rotroot135(clips_dir / f"{inst_id}_BEST.npz", "rotroot135")
        max_diff = float(np.abs(rr135 - old).max())
        diffs[inst_id] = max_diff
        cli.log(f"[{TOOL}]   max|new - stored| = {max_diff:.6f} (near zero confirms a deterministic reproduction)")

        dst = target_dir / f"{inst_id}_BEST.npz"
        np.savez(
            str(dst), rotroot135=rr135, joints=joints,
            **{k: v for k, v in best.items() if k not in ("part6_mean_prob",)},
        )
        result.add_output(dst, "clip")
        if not args.no_render:
            mp4 = target_dir / f"{inst_id}_BEST.mp4"
            render_backends.render_skeleton_video(
                joints, mp4, title=f"[BEST] {inst_id} | {inst['text']}", fps=fps
            )
            result.add_output(mp4, "video")

    result.count("instances", len(instances))
    result.extra["max_abs_diff"] = diffs


_DISPATCH = {
    "concat": _cmd_concat,
    "blend-parallel": _cmd_blend_parallel,
    "blend-timed": _cmd_blend_timed,
    "rerender": _cmd_rerender,
    "regen-verify": _cmd_regen_verify,
}


def execute(args, result: cli.RunResult) -> None:
    """Run the selected subcommand."""
    spec = figure_spec.load_figure_spec(args.spec or None)
    clips_dir = paths.resolve_under_repo(args.clips_dir) if args.clips_dir else spec.clips_dir
    out_dir = _resolve_out_dir(args.out_dir)
    fps = int(args.fps) if args.fps else spec.fps

    result.set_out_dir(out_dir)
    result.extra["command"] = args.command
    result.extra["spec"] = paths.rel_to_repo(spec.source)
    result.extra["clips_dir"] = paths.rel_to_repo(clips_dir)
    models = _model_report(args, spec)
    if models:
        result.extra["models"] = models
    result.count("fps", fps)

    if not args.dry_run and not clips_dir.is_dir():
        raise cli.MissingInputError(f"clips directory not found: {paths.rel_to_repo(clips_dir)}")

    # Checked for the dry run too, so pointing --checkpoint at something that
    # does not exist fails on the cheap pass instead of after a GPU job has
    # been queued. Nothing is loaded here; the paths are only stat-ed.
    cli.require_assets(_required_model_assets(args, spec))
    _warn_unused_judge(args, spec)

    # Blending reuses the part-ownership primitives from the chain inference
    # module, the judge pass reuses the evaluation package, and regen-verify
    # reuses the generator. Making motionlab importable costs one sys.path entry
    # and imports nothing on its own.
    paths.ensure_import_paths(include_motionlab=True)

    _DISPATCH[args.command](args, result, spec, clips_dir, out_dir, fps)
    cli.write_run_meta(out_dir, result, ENTRY)


def main() -> int:
    """Entry point. Returns the process exit code."""
    paths.ensure_import_paths()
    return cli.run(TOOL, build_parser, execute)


if __name__ == "__main__":
    raise SystemExit(main())
