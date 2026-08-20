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
    judge assets, and the instance table in the specification. Each of those
    model assets comes from ``--spec`` and has a flag that overrides it, so
    another trained model can be run without editing anything.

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
        "table in tools/figures/framework_figure_spec.json. Every model asset defaults to the value in "
        "--spec and can be pointed at a different trained model with the matching flag."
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
    parser.add_argument("--judge-config", default="", help="Action/part judge config. Defaults to the value in --spec.")
    parser.add_argument("--judge-checkpoint", default="", help="Action/part judge checkpoint. Defaults to the value in --spec.")
    parser.add_argument("--judge-asset-cwd", default="", help="Directory the judge's own relative assets resolve against. Defaults to the value in --spec.")
    parser.add_argument("--root-predictor-config", default="", help="Root predictor YAML. Defaults to the value in --spec.")
    parser.add_argument("--root-predictor-checkpoint", default="", help="Root predictor checkpoint. Defaults to the value in --spec.")
    parser.add_argument("--root-predictor-mean", default="", help="Root predictor HumanML3D mean .npy. Defaults to the value in --spec.")
    parser.add_argument("--root-predictor-std", default="", help="Root predictor HumanML3D std .npy. Defaults to the value in --spec.")
    parser.add_argument("--instances", action="append", default=[], metavar="ID", help="Restrict generation to these instance ids. Repeatable.")
    parser.add_argument("--n-candidates", type=int, default=0, help="Candidates per instance. Defaults to the value in --spec.")
    parser.add_argument("--fps", type=int, default=0, help="Preview playback rate. Defaults to the value in --spec.")
    parser.add_argument("--device", default="auto", help="auto|cpu|cuda:0")
    parser.add_argument("--no-render", action="store_true", help="Write the NPZ artifacts but skip the MP4 previews.")
    return cli.add_machine_args(parser)


def _required_model_assets(
    args,
    exp_dir: Path,
    checkpoint: Path,
    judge_cfg: Path,
    judge_ckpt: Path,
    judge_cwd: Path,
    predictor: dict,
) -> list[tuple[str, Path, bool]]:
    """List every model asset this tool loads, most fundamental first.

    One list serves the dry run and the real run, so the cheap pass fails
    exactly where the expensive one would, with the same message. Root
    predictor entries left unset by the specification are absent: those fall
    back to the constants in motionlab, and resolving them here would mean
    importing the model code a dry run is meant to avoid. The body model is
    listed only when it was given explicitly -- otherwise its path is not known
    until the experiment config has been read.
    """
    assets: list[tuple[str, Path, bool]] = [
        ("experiment directory", exp_dir, True),
        ("generator checkpoint", checkpoint, False),
        ("judge config", judge_cfg, False),
        ("judge checkpoint", judge_ckpt, False),
        ("judge asset directory", judge_cwd, True),
    ]
    for key, path in predictor.items():
        if path is not None:
            assets.append((f"root predictor {key}", path, False))
    if args.smpl_model:
        assets.append(("SMPL model", paths.resolve_under_repo(args.smpl_model), False))
    return assets


def execute(args, result: cli.RunResult) -> None:
    """Generate every requested instance and record the winners."""
    spec = figure_spec.load_figure_spec(args.spec or None)
    out_dir = paths.resolve_under_repo(args.out_dir) if args.out_dir else spec.clips_dir
    exp_dir = figure_spec.override_or(args.exp_dir, spec.experiment_dir)
    checkpoint = figure_spec.override_or(args.checkpoint, spec.checkpoint)
    judge_cfg, judge_ckpt, judge_cwd = spec.judge_paths(
        args.judge_config, args.judge_checkpoint, args.judge_asset_cwd
    )
    predictor = spec.root_predictor_paths(
        args.root_predictor_config,
        args.root_predictor_checkpoint,
        args.root_predictor_mean,
        args.root_predictor_std,
    )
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
    # Reported so that a caller swapping in another model can confirm from
    # --dry-run --json which artifacts would be read, without loading any.
    models = {
        "experiment_dir": paths.rel_to_repo(exp_dir),
        "checkpoint": paths.rel_to_repo(checkpoint),
        "judge_config": paths.rel_to_repo(judge_cfg),
        "judge_checkpoint": paths.rel_to_repo(judge_ckpt),
        "judge_asset_cwd": paths.rel_to_repo(judge_cwd),
    }
    if args.smpl_model:
        models["smpl_model"] = paths.rel_to_repo(paths.resolve_under_repo(args.smpl_model))
    for key, path in predictor.items():
        if path is not None:
            models[f"root_predictor_{key}"] = paths.rel_to_repo(path)
    result.extra["models"] = models
    result.count("instances", len(instances))
    result.count("candidates_per_instance", n_candidates)

    # Checked before the dry-run branch, so pointing --checkpoint at something
    # that does not exist fails on the cheap pass instead of after a GPU job
    # has been queued. Nothing is loaded here; the paths are only stat-ed.
    cli.require_assets(
        _required_model_assets(args, exp_dir, checkpoint, judge_cfg, judge_ckpt, judge_cwd, predictor)
    )

    if args.dry_run:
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
    # An unconfigured root-predictor asset falls back to the constant in
    # motionlab, which is where these four paths lived before they became
    # configurable; a specification without the section behaves as before.
    predictor_cfg = predictor["config"] or ROOT_PREDICTOR_V1_CFG
    predictor_ckpt = predictor["checkpoint"] or ROOT_PREDICTOR_V3_CKPT
    predictor_mean = predictor["mean"] or ROOT_PREDICTOR_HUMAN3D_MEAN
    predictor_std = predictor["std"] or ROOT_PREDICTOR_HUMAN3D_STD
    # Assets the specification did configure were validated before the dry-run
    # branch; this covers the ones that fell back to the motionlab constants,
    # whose paths are only known once that module has been imported.
    cli.require_assets(
        [
            ("root predictor config", Path(predictor_cfg), False),
            ("root predictor checkpoint", Path(predictor_ckpt), False),
            ("root predictor mean", Path(predictor_mean), False),
            ("root predictor std", Path(predictor_std), False),
        ]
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
