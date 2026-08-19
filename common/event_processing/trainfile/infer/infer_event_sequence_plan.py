"""Infer a complete text-to-event sequence plan and write it as JSON.

Inputs: one caption, total/event duration configs and optional checkpoint overrides.
Outputs: the planner dictionary from ``build_event_sequence_plan`` containing parsed events,
30-fps frame durations, chunk bounds, and transition gaps.

Example:
    python common/event_processing/trainfile/infer/infer_event_sequence_plan.py \
        --text "walk forward, then wave" --out_json /path/to/plan.json
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from newproj.event_sequence_plan import build_event_sequence_plan


def parse_args():
    parser = argparse.ArgumentParser("Infer text -> event sequence plan")
    parser.add_argument("--text", type=str, required=True, help="Input caption text.")
    parser.add_argument("--out_json", type=str, default="checkpoints/newproj/inference_samples/event_sequence_plan.json")
    parser.add_argument("--total_cfg", type=str, default="newproj/configs/text_total_dura_raw30.yaml")
    parser.add_argument("--event_cfg", type=str, default="newproj/configs/event_dura_v2_raw30.yaml")
    parser.add_argument("--total_ckpt", type=str, default="", help="Optional explicit total-duration checkpoint.")
    parser.add_argument("--event_ckpt", type=str, default="", help="Optional explicit event-duration checkpoint.")
    parser.add_argument("--given_total_dura", type=int, default=-1, help="Optional fixed total duration in raw 30fps frames.")
    parser.add_argument("--min_gap_dura", type=int, default=10, help="Minimum gap between chunks, in raw 30fps frames.")
    parser.add_argument(
        "--chunk_slack_ratio",
        type=float,
        default=0.5,
        help="Fraction of tail slack used to expand chunk durations; the remainder becomes explicit transition gaps.",
    )
    parser.add_argument("--sample_total", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--sample_event", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--total_temperature", type=float, default=1.0)
    parser.add_argument("--event_temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main():
    """Parse CLI options, build one plan, and serialize it as indented JSON."""
    args = parse_args()
    out_dir = os.path.dirname(args.out_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    given_total = None if int(args.given_total_dura) < 0 else int(args.given_total_dura)
    plan = build_event_sequence_plan(
        args.text,
        total_cfg_path=args.total_cfg,
        event_cfg_path=args.event_cfg,
        total_ckpt_path=args.total_ckpt,
        event_ckpt_path=args.event_ckpt,
        given_total_dura=given_total,
        min_gap_dura=int(args.min_gap_dura),
        chunk_slack_ratio=float(args.chunk_slack_ratio),
        sample_total=bool(args.sample_total),
        sample_event=bool(args.sample_event),
        total_temperature=float(args.total_temperature),
        event_temperature=float(args.event_temperature),
        seed=int(args.seed),
        device=str(args.device),
    )
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=True, indent=2)
    print(f"[event-seq-plan] saved: {args.out_json}")


if __name__ == "__main__":
    main()
