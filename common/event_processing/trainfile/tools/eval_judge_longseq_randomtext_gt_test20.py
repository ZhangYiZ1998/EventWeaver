#!/usr/bin/env python3
"""Evaluate judge A/P/J on randomly captioned GT long motions.

For each repeat this entry samples one caption per test motion, parses only the
configured supported verbs, and re-extracts raw-30-fps event windows from the
evaluated GT motion. A is ``topk_010_prob`` on the localized clip; eligible P
uses the shared current part rule; J=A*P is averaged per eligible event.
Missing windows contribute A=0 and, when part-eligible, P/J=0.

Inputs: A MotionLab experiment config and split, judge/laterality checkpoints,
    a supported-verb JSON, and raw GT motions resolved by the dataset loader.
Outputs: JSON with ``metadata``, cross-repeat ``summary``, and per-repeat
    ``runs``; CSV contains mean/std/min/max rows for aggregate and group metrics.

Example:
    python common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_gt_test20.py \
        --exp_config config.yaml --num_repeats 20 \
        --output_json gt_longseq.json --output_csv gt_longseq.csv
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from omegaconf import OmegaConf

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

import eval_judge_longseq_randomtext_test20 as base


DEFAULT_EXP_CONFIG = Path(
    "MotionLab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/"
    "config_2026-06-08-05-25-48_train.yaml"
)
DEFAULT_OUTPUT = Path("datasets/thesis/judge_longseq_randomtext_gt_test20_eval_v1.json")
DEFAULT_CSV = Path("datasets/thesis/judge_longseq_randomtext_gt_test20_eval_v1.csv")


def _load_gt_dataset(cfg_path: Path, split: str):
    """Load the full-text CUSTOM138 dataset used by GT long-sequence eval.

    Args:
        cfg_path: MotionLab OmegaConf YAML.
        split: Dataset split name.

    Returns:
        ``Custom138TextDataset`` configured without cached event segments or
        boundary conditioning and with random full-text selection enabled.
        Dataset motion loading later yields float32 ``Motion12[T,22,12]`` clips
        on the raw 30-fps timeline.
    """
    base._load_runtime_helpers()
    from MotionLab.rfmotion.data.Custom138 import Custom138TextDataset

    cfg = OmegaConf.load(cfg_path)
    cfg.DATASET.CUSTOM138.USE_EVENT_SEGMENTS = False
    cfg.DATASET.CUSTOM138.USE_BOUNDARY_CONDITION = False
    cfg.DATASET.CUSTOM138.FULL_TEXT_RANDOM_SAMPLE = True
    cfg.DATASET.CUSTOM138.FULL_TEXT_PICK_FIRST = False
    dataset = Custom138TextDataset(
        cfg=cfg,
        dataset_name="custom138",
        split_file="",
        split=split,
        progress_bar=False,
    )
    return dataset


def _sample_text(item: Dict[str, Any]) -> str:
    texts = list(item.get("texts") or [])
    if texts:
        return str(random.choice(texts))
    return str(item.get("text") or "")


def _evaluate_one_repeat(
    *,
    repeat_idx: int,
    seed: int,
    dataset,
    motion_dirs,
    judge,
    allowed_verbs: List[str],
    strict_side_margin_peak: float,
    strict_bilateral_peak_min: float,
    leg_presence_weight: float,
    leg_hybrid_match_threshold: float,
    official_leg_standard,
    max_samples: int,
) -> Dict[str, Any]:
    """Run one seeded caption-resampling pass over GT motions.

    Each supported text event is aligned by verb occurrence order to a dynamic
    judge segment. Segment decoding uses ``thr_part=0.4``, ``gap_merge=10``,
    ``min_len=10``, and the remaining ``TRAINDIS5_EXTRACTION_DEFAULTS``; the
    localized clip adds 20 raw-30-fps context frames on each side. Stored
    segment endpoints are passed to the shared crop helper, whose result is
    consumed as a Python half-open slice.

    Args:
        repeat_idx: Zero-based repeat identifier used in ``run_name``.
        seed: Seed applied to Python and NumPy caption sampling.
        dataset: Dataset exposing an ``items`` sequence of motion/text records.
        motion_dirs: Search roots passed to the shared raw-motion loader.
        judge: Loaded judge on its inference device.
        allowed_verbs: Intersection of configured verbs and judge heads.
        strict_side_margin_peak: Margin for legacy strict-peak diagnostics.
        strict_bilateral_peak_min: Bilateral P minimum; normally 0.30.
        leg_presence_weight: Weight used only by legacy hybrid diagnostics.
        leg_hybrid_match_threshold: Cutoff for the legacy hybrid diagnostic.
        official_leg_standard: Regression laterality wrapper for kick/hop/jump.
        max_samples: Optional prefix limit; zero evaluates the whole split.

    Returns:
        One run dictionary with sequence/event counts, coverage, A metrics,
        eligible-part P metrics, J, group diagnostics, and the seed.
    """
    random.seed(seed)
    np.random.seed(seed)

    counter = base._new_run_counter(f"gt_repeat_{repeat_idx:02d}")
    items = list(dataset.items)
    if max_samples > 0:
        items = items[: int(max_samples)]

    for item in items:
        key = str(item.get("key") or "")
        text = _sample_text(item)
        sample_name = str(item.get("name") or base._normalize_sample_name(key))
        counter["num_sequences"] += 1
        motion12, _ = base._load_motion12(str(item["name"]), motion_dirs)
        try:
            text_events = base._parse_clean_supported_events(
                text=text,
                allowed_verbs=allowed_verbs,
            )
            events = base._attach_dynamic_motion_windows(
                events=text_events,
                judge=judge,
                motion12=motion12,
            )
        except Exception:
            events = []
            counter["parse_failures"] += 1
        if not events:
            continue
        counter["num_sequences_with_events"] += 1

        for ev in events:
            event_meta = dict(ev.get("event") or {})
            verb = str(ev.get("gen_verb") or event_meta.get("gen_verb") or event_meta.get("verb") or "")
            local_text = str(event_meta.get("local_text") or event_meta.get("normalized_local_text") or verb)
            counter["num_events"] += 1

            whole_scores = base._score_event(judge, verb, motion12, device=next(judge.parameters()).device)
            counter["action_whole_ref_sum"] += float(whole_scores.get("topk_010_prob", 0.0))

            target = base._target_for_event(verb, local_text)
            clip12 = base._clip_from_event_window(motion12, ev)
            if clip12 is None or int(clip12.shape[0]) <= 0:
                counter["num_action_fail_zero"] += 1
                if target is not None:
                    group = str(target["group"])
                    counter["part_eligible"] += 1
                    counter["groups"][group]["eligible"] += 1
                    empty_body = {
                        "part6_peak_prob": {name: 0.0 for name in base.PART6_NAMES},
                        "part6_mean_prob": {name: 0.0 for name in base.PART6_NAMES},
                        "pred_part6_by_peak": "",
                        "pred_part6_by_mean": "",
                    }
                    methods = base._part_match_all_methods(
                        target,
                        empty_body,
                        strict_side_margin_peak=strict_side_margin_peak,
                        strict_bilateral_peak_min=strict_bilateral_peak_min,
                        leg_presence_weight=leg_presence_weight,
                        leg_hybrid_match_threshold=leg_hybrid_match_threshold,
                    )
                    base._update_method_groups(counter, target=target, methods=methods, action_score=0.0, window_found=False)
                continue

            scores = base._score_event(judge, verb, clip12, device=next(judge.parameters()).device)
            action_score = float(scores.get("topk_010_prob", 0.0))
            counter["num_windows_found"] += 1
            counter["action_sum"] += action_score

            if target is None:
                continue

            body = base._judge_part6_result(judge, verb, clip12, device=next(judge.parameters()).device)
            p_match, _, methods = base._part_match_for_event_clip(
                target=target,
                body=body,
                motion12=clip12,
                verb=verb,
                official_leg_standard=official_leg_standard,
                strict_side_margin_peak=strict_side_margin_peak,
                strict_bilateral_peak_min=strict_bilateral_peak_min,
                leg_presence_weight=leg_presence_weight,
                leg_hybrid_match_threshold=leg_hybrid_match_threshold,
            )
            group = str(target["group"])
            counter["part_eligible"] += 1
            counter["part_window_found"] += 1
            counter["part_match_sum_found"] += float(p_match)
            counter["part_match_sum_missing_zero"] += float(p_match)
            counter["joint_part_sum"] += action_score * float(p_match)
            counter["groups"][group]["eligible"] += 1
            counter["groups"][group]["window_found"] += 1
            counter["groups"][group]["match_sum"] += float(p_match)
            counter["groups"][group]["joint_sum"] += action_score * float(p_match)
            base._update_method_groups(counter, target=target, methods=methods, action_score=action_score, window_found=True)

    result = base._finalize_run(counter)
    result["seed"] = int(seed)
    return result


def evaluate_gt_repeats(
    *,
    exp_config: Path,
    split: str,
    num_repeats: int,
    seed_base: int,
    output_json: Path,
    output_csv: Path,
    judge_cfg: Path,
    judge_ckpt: Path,
    supported_verbs_json: Path,
    strict_side_margin_peak: float,
    strict_bilateral_peak_min: float,
    leg_presence_weight: float,
    leg_hybrid_match_threshold: float,
    binary_leg_laterality_head_ckpt: Path,
    regression_leg_laterality_head_ckpt: Path,
    reg_leg_left_thr: float,
    reg_leg_right_thr: float,
    max_samples: int,
) -> None:
    """Aggregate repeated GT long-sequence judge evaluations.

    Args:
        exp_config: MotionLab dataset configuration YAML.
        split: Dataset split to evaluate.
        num_repeats: Number of independently seeded caption samples.
        seed_base: Seed for repeat zero; repeat ``i`` uses ``seed_base+i``.
        output_json: Destination for ``metadata``, ``summary``, and ``runs``.
        output_csv: Destination for flattened summary metric rows.
        judge_cfg: Judge configuration path.
        judge_ckpt: Judge checkpoint path.
        supported_verbs_json: JSON with a ``verbs`` list defining eval scope.
        strict_side_margin_peak: Legacy single-side diagnostic margin.
        strict_bilateral_peak_min: Bilateral P peak minimum, normally 0.30.
        leg_presence_weight: Legacy hybrid-diagnostic presence weight.
        leg_hybrid_match_threshold: Legacy hybrid-diagnostic cutoff.
        binary_leg_laterality_head_ckpt: Backward-compatible wrapper argument;
            the current official wrapper uses regression for all three verbs.
        regression_leg_laterality_head_ckpt: Kick/hop/jump regression heads.
        reg_leg_left_thr: Score cutoff predicting left leg.
        reg_leg_right_thr: Score cutoff predicting right leg; the open interval
            between thresholds is bilateral/ambiguous and mismatches a single
            leg target.
        max_samples: Optional per-repeat dataset prefix limit; zero means all.

    Returns:
        None. Writes JSON and CSV artifacts.

    Raises:
        RuntimeError: If no configured supported verb exists in judge heads.
    """
    import torch

    exp_config = exp_config.resolve()
    output_json = output_json.resolve()
    output_csv = output_csv.resolve()
    judge_cfg = judge_cfg.resolve()
    judge_ckpt = judge_ckpt.resolve()
    supported_verbs_json = supported_verbs_json.resolve()
    binary_leg_laterality_head_ckpt = binary_leg_laterality_head_ckpt.resolve()
    regression_leg_laterality_head_ckpt = regression_leg_laterality_head_ckpt.resolve()

    dataset = _load_gt_dataset(exp_config, split)
    from newproj.trainfile.tools.export_judge_user_study_blockA_media import _load_motion12, _resolve_motion_dirs

    base._load_motion12 = _load_motion12
    motion_dirs = _resolve_motion_dirs()
    base._ensure_human3d_stats_env()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    judge_cfg_abs = judge_cfg
    judge_ckpt_abs = judge_ckpt
    datasets_root = Path(__file__).resolve().parents[4] / "datasets"
    cwd_prev = Path.cwd()
    os.chdir(datasets_root)
    try:
        judge = base._load_judge_for_guidance(
            device=device,
            judge_cfg_path=str(judge_cfg_abs),
            judge_ckpt_path=str(judge_ckpt_abs),
        )
    finally:
        os.chdir(cwd_prev)
    base._refresh_judge_head_masks(judge)
    official_leg_standard = base.OfficialLegLateralityStandard(
        binary_head_ckpt=binary_leg_laterality_head_ckpt,
        regression_head_ckpt=regression_leg_laterality_head_ckpt,
        judge_cfg=judge_cfg,
        judge_ckpt=judge_ckpt,
        left_thr=float(reg_leg_left_thr),
        right_thr=float(reg_leg_right_thr),
        device=device,
    )
    supported_verbs = base._load_supported_verbs(supported_verbs_json)
    judge_heads = {str(v) for v in judge.heads.keys()}
    allowed_verbs = sorted(v for v in supported_verbs if v in judge_heads)
    if not allowed_verbs:
        raise RuntimeError(f"No supported verbs from {supported_verbs_json} are available in judge heads.")

    runs: List[Dict[str, Any]] = []
    for repeat_idx in range(int(num_repeats)):
        seed = int(seed_base + repeat_idx)
        print(f"[longseq-gt-test20] repeat {repeat_idx + 1}/{num_repeats} seed={seed}", flush=True)
        runs.append(
            _evaluate_one_repeat(
                repeat_idx=repeat_idx,
                seed=seed,
                dataset=dataset,
                motion_dirs=motion_dirs,
                judge=judge,
                allowed_verbs=allowed_verbs,
                strict_side_margin_peak=strict_side_margin_peak,
                strict_bilateral_peak_min=strict_bilateral_peak_min,
                leg_presence_weight=leg_presence_weight,
                leg_hybrid_match_threshold=leg_hybrid_match_threshold,
                official_leg_standard=official_leg_standard,
                max_samples=max_samples,
            )
        )

    summary = base._summarize_runs(runs)
    payload = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "eval_version": "judge_longseq_randomtext_gt_test20_v1",
            "source": "gt_full_test",
            "exp_config": str(exp_config),
            "split": str(split),
            "num_repeats": int(num_repeats),
            "seed_base": int(seed_base),
            "judge_cfg": str(judge_cfg),
            "judge_ckpt": str(judge_ckpt),
            "supported_verbs_json": str(supported_verbs_json),
            "num_sequences_in_split": int(len(dataset.items)),
            "max_samples": int(max_samples),
            "scoring_mode": "GT full-motion, random one text per sequence per repeat; clean-supported-dynamic-window-first evaluation. Text parsing keeps only configured supported verbs; action windows are re-extracted from the evaluated GT motion by the judge segmenter.",
            "action_score": "action_mean is mean topk_010_prob over clean supported text events, scored on judge-extracted event clips from the evaluated motion.",
            "action_whole_ref": "Diagnostic mean topk_010_prob over full motion for each event verb.",
            "part_score": "part_mean_found_windows averages binary P only over part-eligible events whose windows are found; missing_as_zero includes missing windows as 0.",
            "joint_score": "joint_part_mean averages A*P over part-eligible events, with missing windows contributing 0.",
            "segment_source": "Dynamic judge extraction on each evaluated motion via common.action_segment_extract.extract_action_segments_from_motion using TRAINDIS5_EXTRACTION_DEFAULTS. Unsupported/OOV verbs are ignored for long-text eval.",
            "segment_extraction_defaults": dict(base.TRAINDIS5_EXTRACTION_DEFAULTS),
            "selected_eval_verbs": sorted(allowed_verbs),
            "part_rules": {
                "single_hand": "loose_mean: target hand must match judge part6 mean argmax.",
                "single_leg": f"official laterality: kick=binary head; hop/jump=regression head with score <= {reg_leg_left_thr} left, score >= {reg_leg_right_thr} right, middle ambiguous/mismatch. Legacy hybrid={leg_presence_weight}*presence_peak + {1.0 - leg_presence_weight}*side_peak >= {leg_hybrid_match_threshold} is exported only as diagnostic.",
                "both_hands_or_legs": f"min(target_part_peaks) >= {strict_bilateral_peak_min} and greater than max(non-target peaks)",
            },
            "binary_leg_laterality_head_ckpt": str(binary_leg_laterality_head_ckpt),
            "regression_leg_laterality_head_ckpt": str(regression_leg_laterality_head_ckpt),
            "reg_leg_left_thr": float(reg_leg_left_thr),
            "reg_leg_right_thr": float(reg_leg_right_thr),
            "leg_laterality_verbs": sorted(base.OFFICIAL_LEG_VERBS),
        },
        "summary": summary,
        "runs": runs,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    base._write_csv(output_csv, summary)
    print(f"[longseq-gt-test20] wrote: {output_json}", flush=True)
    print(f"[longseq-gt-test20] wrote: {output_csv}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate GT full-test long-sequence judge/part-match metrics with random text resampling.")
    p.add_argument("--exp_config", type=Path, default=DEFAULT_EXP_CONFIG)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--num_repeats", type=int, default=20)
    p.add_argument("--seed_base", type=int, default=0)
    p.add_argument("--output_json", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--output_csv", type=Path, default=DEFAULT_CSV)
    p.add_argument("--judge_cfg", type=Path, default=base.DEFAULT_CFG)
    p.add_argument("--judge_ckpt", type=Path, default=base.DEFAULT_CKPT)
    p.add_argument("--supported_verbs_json", type=Path, default=base.DEFAULT_SUPPORTED_VERBS)
    p.add_argument("--strict_side_margin_peak", type=float, default=0.01)
    p.add_argument("--strict_bilateral_peak_min", type=float, default=0.30)
    p.add_argument("--leg_presence_weight", type=float, default=0.70)
    p.add_argument("--leg_hybrid_match_threshold", type=float, default=0.45)
    p.add_argument("--binary_leg_laterality_head_ckpt", type=Path, default=None)
    p.add_argument("--regression_leg_laterality_head_ckpt", type=Path, default=None)
    p.add_argument("--reg_leg_left_thr", type=float, default=0.20)
    p.add_argument("--reg_leg_right_thr", type=float, default=0.80)
    p.add_argument("--max_samples", type=int, default=0, help="Optional smoke-test limit; 0 means full split.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_gt_repeats(
        exp_config=args.exp_config,
        split=str(args.split),
        num_repeats=int(args.num_repeats),
        seed_base=int(args.seed_base),
        output_json=args.output_json,
        output_csv=args.output_csv,
        judge_cfg=args.judge_cfg,
        judge_ckpt=args.judge_ckpt,
        supported_verbs_json=args.supported_verbs_json,
        strict_side_margin_peak=float(args.strict_side_margin_peak),
        strict_bilateral_peak_min=float(args.strict_bilateral_peak_min),
        leg_presence_weight=float(args.leg_presence_weight),
        leg_hybrid_match_threshold=float(args.leg_hybrid_match_threshold),
        binary_leg_laterality_head_ckpt=Path(args.binary_leg_laterality_head_ckpt or base.DEFAULT_BINARY_HEAD_CKPT),
        regression_leg_laterality_head_ckpt=Path(args.regression_leg_laterality_head_ckpt or base.DEFAULT_REGRESSION_HEAD_CKPT),
        reg_leg_left_thr=float(args.reg_leg_left_thr),
        reg_leg_right_thr=float(args.reg_leg_right_thr),
        max_samples=int(args.max_samples),
    )


if __name__ == "__main__":
    raise SystemExit(main())
