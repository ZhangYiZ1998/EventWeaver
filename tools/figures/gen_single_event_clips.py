#!/usr/bin/env python3
"""Generate, rank and render the fixed single-event clips behind the framework figure.

For every instance in the figure specification, the event baseline generates a
fixed number of seeded candidates, each candidate is scored by the action judge,
and the best one is kept. One instance additionally carries a part-match target,
in which case selection maximizes ``(part_match, action_score)`` rather than the
action score alone.

The clips this writes are the input of ``tools/compose_saved_clips.py``.

Model code is not duplicated here: the generator loading, the per-candidate
generation and the scoring all come from ``motionlab/gen_custom_single_event_demo.py``,
which remains the single implementation. What this entry adds is the ``tools/``
command-line contract and, more importantly, the instance table coming from
``--spec`` instead of from a module-level constant that five other scripts used
to import.

Inputs
    The event-baseline experiment directory and checkpoint, the CUSTOM138
    normalization statistics, SMPL and root-predictor assets, the action/part
    judge assets, and the instance table in the specification.

Outputs
    Below ``--out-dir``: ``<id>/run_XX.npz`` per candidate with float32
    ``rotroot135[T,135]``, FK ``joints[T,22,3]``, ``seed`` and ``run_id``;
    ``<id>_BEST.npz`` and ``<id>_BEST.mp4`` for the winner; ``report.json`` with
    every candidate score and the winners; and ``run_meta.json``.

Example
    python tools/figures/gen_single_event_clips.py --dry-run --json

Determinism: candidate seeds are derived from the instance and run indices, so
there is no ``--seed``; the winning seed is stored with the result and can be
replayed with ``tools/compose_saved_clips.py regen-verify``.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

# ``tools/`` must be importable so ``toolkit`` resolves; the repository root is
# owned by toolkit.paths and is never computed here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from toolkit import cli, figure_spec, paths, render_backends  # noqa: E402

TOOL = "gen_single_event_clips"
ENTRY = "tools/figures/gen_single_event_clips.py"

TOOL_MANIFEST = {
    "summary": "Generates, judge-ranks and renders the fixed single-event clips the framework figure is built from.",
    "when_to_use": (
        "Run this first when the stored *_BEST.npz clips do not exist yet, or when you want the same "
        "generate-and-rank procedure for your own prompts by pointing --spec at an edited copy of the "
        "figure specification. Everything else in tools/ consumes its output. It needs the event-baseline "
        "checkpoint and the judge checkpoint."
    ),
    "requires_model": True,
    "interactive": False,
    "inputs": (
        "The event-baseline experiment directory and checkpoint, CUSTOM138 normalization statistics, "
        "SMPL and root-predictor assets, the action/part judge config and checkpoint, and the instance "
        "table in tools/figures/framework_figure_spec.json."
    ),
    "outputs": (
        "Under --out-dir (default: the clips_dir in the specification): <id>/run_NN.npz per candidate "
        "with rotroot135, joints, seed and run_id; <id>_BEST.npz and <id>_BEST.mp4 for each winner; "
        "report.json with every candidate score; and run_meta.json."
    ),
    "example": "python tools/figures/gen_single_event_clips.py --instances 02_raise_rhand --n-candidates 4 --json",
}


def build_parser() -> cli.ToolArgumentParser:
    """Define the command-line interface."""
    parser = cli.new_parser(
        prog=ENTRY,
        description="Generate and rank the fixed single-event demo clips (requires the event-baseline checkpoint).",
    )
    parser.add_argument("--spec", default="", help="Figure specification JSON. Defaults to tools/figures/framework_figure_spec.json.")
    cli.add_out_dir_arg(parser, default="", help_text="Where the clips are written. Defaults to the clips_dir in --spec.")
    parser.add_argument("--exp-dir", default="", help="Experiment directory. Defaults to the value in --spec.")
    parser.add_argument("--checkpoint", default="", help="Generator checkpoint. Defaults to the value in --spec.")
    parser.add_argument("--smpl-model", default="", help="SMPL model. Auto-resolved from the experiment config when omitted.")
    parser.add_argument("--instances", action="append", default=[], metavar="ID", help="Restrict generation to these instance ids. Repeatable.")
    parser.add_argument("--n-candidates", type=int, default=0, help="Candidates per instance. Defaults to the value in --spec.")
    parser.add_argument("--fps", type=int, default=0, help="Preview playback rate. Defaults to the value in --spec.")
    parser.add_argument("--device", default="auto", help="auto|cpu|cuda:0")
    parser.add_argument("--no-render", action="store_true", help="Write the NPZ artifacts but skip the MP4 previews.")
    return cli.add_machine_args(parser)


def execute(args, result: cli.RunResult) -> None:
    """Generate every requested instance and record the winners."""
    spec = figure_spec.load_figure_spec(args.spec or None)
    out_dir = paths.resolve_under_repo(args.out_dir) if args.out_dir else spec.clips_dir
    exp_dir = paths.resolve_under_repo(args.exp_dir) if args.exp_dir else spec.experiment_dir
    checkpoint = paths.resolve_under_repo(args.checkpoint) if args.checkpoint else spec.checkpoint
    fps = int(args.fps) if args.fps else spec.fps
    single = spec.section("single_event")
    n_candidates = int(args.n_candidates) if args.n_candidates else int(single.get("n_candidates", 20))
    seed_stride = int(single.get("seed_stride", 1000))

    instances = spec.instances
    if args.instances:
        wanted = set(args.instances)
        instances = [inst for inst in instances if str(inst["id"]) in wanted]
        missing = wanted - {str(inst["id"]) for inst in spec.instances}
        if missing:
            raise cli.UsageError(f"unknown instance id(s): {sorted(missing)}")
    if not instances:
        raise cli.UsageError("no instances selected")

    result.set_out_dir(out_dir)
    result.extra["spec"] = paths.rel_to_repo(spec.source)
    result.count("instances", len(instances))
    result.count("candidates_per_instance", n_candidates)

    if args.dry_run:
        if not checkpoint.is_file():
            cli.log(f"[{TOOL}] generator checkpoint would be missing at run time: {paths.rel_to_repo(checkpoint)}")
        if not exp_dir.is_dir():
            cli.log(f"[{TOOL}] experiment directory would be missing at run time: {paths.rel_to_repo(exp_dir)}")
        cfg_path, ckpt_path, _ = spec.judge_paths()
        for label, path in (("judge config", cfg_path), ("judge checkpoint", ckpt_path)):
            if not path.is_file():
                cli.log(f"[{TOOL}] {label} would be missing at run time: {paths.rel_to_repo(path)}")
        for inst in instances:
            inst_id = str(inst["id"])
            for run_idx in range(n_candidates):
                result.add_output(out_dir / inst_id / f"run_{run_idx:02d}.npz", "candidate", written=False)
            result.add_output(out_dir / f"{inst_id}_BEST.npz", "clip", written=False)
            if not args.no_render:
                result.add_output(out_dir / f"{inst_id}_BEST.mp4", "video", written=False)
        result.add_output(out_dir / "report.json", "report", written=False)
        cli.write_run_meta(out_dir, result, ENTRY)
        return

    cli.require_dir(exp_dir, "experiment directory")
    cli.require_file(checkpoint, "generator checkpoint")

    import torch

    # The generator, the candidate scorer and the SMPL/root-predictor loading
    # all live in the original module; nothing model-related is reimplemented.
    from gen_custom_single_event_demo import (
        generate_single_event,
        load_motion_model,
        score_candidate,
    )
    from infer_custom138_examples import (
        ROOT_PREDICTOR_HUMAN3D_MEAN,
        ROOT_PREDICTOR_HUMAN3D_STD,
        ROOT_PREDICTOR_V1_CFG,
        ROOT_PREDICTOR_V3_CKPT,
        load_root_predictor_v3,
        resolve_smpl_model_path,
    )
    from event_processing.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance
    from event_processing.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (
        _refresh_judge_head_masks,
    )

    from toolkit import convert

    device = render_backends.resolve_device(args.device)
    out_dir.mkdir(parents=True, exist_ok=True)
    cli.log(f"[{TOOL}] device={device} candidates={n_candidates} out-dir={paths.rel_to_repo(out_dir)}")

    cli.log(f"[{TOOL}] loading generator from {paths.rel_to_repo(checkpoint)}")
    model, mean, std, cfg = load_motion_model(exp_dir, checkpoint, device)
    smpl_model_path = (
        paths.resolve_under_repo(args.smpl_model) if args.smpl_model else Path(resolve_smpl_model_path(cfg))
    )
    smpl = convert.load_smpl_joint_model(smpl_model_path)
    root_predictor = load_root_predictor_v3(
        cfg_path=ROOT_PREDICTOR_V1_CFG,
        checkpoint_path=ROOT_PREDICTOR_V3_CKPT,
        human3d_mean_path=ROOT_PREDICTOR_HUMAN3D_MEAN,
        human3d_std_path=ROOT_PREDICTOR_HUMAN3D_STD,
        device=device,
        init_mode="source_first",
        preserve_source_y=True,
    )

    judge_cfg, judge_ckpt, judge_cwd = spec.judge_paths()
    cli.require_file(judge_cfg, "judge config")
    cli.require_file(judge_ckpt, "judge checkpoint")
    cli.log(f"[{TOOL}] loading judge")
    with paths.working_directory(judge_cwd):
        judge = _load_judge_for_guidance(
            device=device, judge_cfg_path=str(judge_cfg), judge_ckpt_path=str(judge_ckpt)
        )
        _refresh_judge_head_masks(judge)

    report: dict[str, object] = {"n_candidates": n_candidates, "instances": {}}
    winners: dict[str, dict[str, float]] = {}

    for inst_idx, inst in enumerate(instances):
        inst_id = str(inst["id"])
        verb = str(inst["verb"])
        text = str(inst["text"])
        num_frames = int(round(float(inst["duration_sec"]) * fps))
        pm_target = inst.get("part6_target") or None
        cli.log(
            f"[{TOOL}] {inst_id}: verb={verb} frames={num_frames} "
            f"part-match={'yes(' + str(pm_target) + ')' if pm_target else 'no'}"
        )

        inst_dir = out_dir / inst_id
        inst_dir.mkdir(parents=True, exist_ok=True)
        candidates: list[dict] = []

        for run_idx in range(n_candidates):
            seed = seed_stride * inst_idx + run_idx
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            rr135, joints = generate_single_event(
                model, mean, std, smpl, root_predictor,
                text, num_frames, device, key=f"{inst_id}_run{run_idx:02d}",
            )
            with paths.working_directory(judge_cwd):
                record = score_candidate(judge, verb, rr135, device, pm_target)
            record["run_id"] = run_idx
            record["seed"] = seed
            candidates.append(record)

            candidate_path = inst_dir / f"run_{run_idx:02d}.npz"
            np.savez(str(candidate_path), rotroot135=rr135, joints=joints, seed=seed, run_id=run_idx)
            result.add_output(candidate_path, "candidate")
            extra = f" PM={record['PM']}" if "PM" in record else ""
            cli.log(f"[{TOOL}]   run{run_idx:02d} seed={seed} A={record['A']:.4f}{extra}")

        # Part match outranks the action score, but only where a target exists.
        best = (
            max(candidates, key=lambda r: (r["PM"], r["A"]))
            if pm_target
            else max(candidates, key=lambda r: r["A"])
        )
        best_source = np.load(str(inst_dir / f"run_{best['run_id']:02d}.npz"))
        best_rr135 = best_source["rotroot135"]
        best_joints = best_source["joints"]
        best_path = out_dir / f"{inst_id}_BEST.npz"
        np.savez(
            str(best_path), rotroot135=best_rr135, joints=best_joints,
            **{k: v for k, v in best.items() if k not in ("part6_mean_prob",)},
        )
        result.add_output(best_path, "clip")

        if not args.no_render:
            mp4 = out_dir / f"{inst_id}_BEST.mp4"
            try:
                render_backends.render_skeleton_video(
                    best_joints, mp4, title=f"[BEST] {inst_id} | {text}", fps=fps
                )
                result.add_output(mp4, "video")
            except Exception as exc:  # noqa: BLE001 - a failed preview must not lose the clip
                cli.log(f"[{TOOL}]   preview render failed: {exc}")

        pm_note = f" PM={best['PM']}" if "PM" in best else ""
        cli.log(f"[{TOOL}]   winner run{best['run_id']:02d} seed={best['seed']} A={best['A']:.4f}{pm_note}")
        winners[inst_id] = {"seed": best["seed"], "run_id": best["run_id"], "A": best["A"]}
        report["instances"][inst_id] = {  # type: ignore[index]
            "verb": verb,
            "text": text,
            "duration_sec": float(inst["duration_sec"]),
            "num_frames": num_frames,
            "pm_target_part6": pm_target,
            "candidates": candidates,
            "best": {k: v for k, v in best.items() if k not in ("part6_mean_prob",)},
            "best_part6_mean_prob": best.get("part6_mean_prob"),
        }

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    result.add_output(report_path, "report")
    result.extra["winners"] = winners
    cli.write_run_meta(out_dir, result, ENTRY)


def main() -> int:
    """Entry point. Returns the process exit code."""
    paths.ensure_import_paths(include_motionlab=True)
    return cli.run(TOOL, build_parser, execute)


if __name__ == "__main__":
    raise SystemExit(main())
