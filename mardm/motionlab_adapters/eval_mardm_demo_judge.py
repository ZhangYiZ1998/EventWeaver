"""Generate and judge MARDM demos with the first-party MotionLab protocol.

This is the MARDM counterpart of the generation-and-scoring phase in
``motionlab/gen_custom_single_event_demo.py``. It obtains prompts from
``gen_mardm_demo.py``, generates CUSTOM138 clips in memory, converts each clip
to the judge's motion12 representation, and reuses the shared first-party
action and body-part scoring helpers.

The output is a JSON mapping from demo key to
``{"text": str, "T": int, "per_verb": {...}}``. Each verb record contains
``A_topk010``, ``A_topk005``, ``focused_mean_prob``, ``part6_mean_prob``, and
``pred_part6_by_mean``. ``T`` is measured in frames. No motion NPZ is written.

MARDM-specific deviations are checkpoint loading and generation through
``MARDMDecodePipeline``. The script also regenerates clips instead of reading
saved demo motions and uses the fixed ``DEMO_VERBS`` mapping. Compound prompts
are scored once per listed verb over the whole clip; this intentionally omits
event localization, target-part inference, laterality rules, and the full
part-match metric, so the output is a quick diagnostic rather than a complete
paper evaluation.

Example:
    python eval_mardm_demo_judge.py --cfg <config.yaml> \
        --ckpt <checkpoint.ckpt> --out <judge_scores.json>
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent  # Repository root.
MOTIONLAB_ROOT = WORKSPACE_ROOT / "motionlab"
DATASETS_ROOT = WORKSPACE_ROOT / "datasets"
for p in (str(DATASETS_ROOT), str(MOTIONLAB_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
sys.path.insert(0, str(MOTIONLAB_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))

# _ensure_human3d_stats_env() (called below) only fills these in if unset,
# using a CWD-relative "datasets/HumanML3D" path -- our job scripts `cd`
# into MotionLab/, not WORKSPACE_ROOT, so that default resolves to the
# wrong (non-existent) MotionLab/datasets/HumanML3D. Set them explicitly
# with absolute paths first so the CWD-relative fallback is never used.
_human3d = (DATASETS_ROOT / "HumanML3D").resolve()
os.environ.setdefault("NEWPROJ_HUMAN3D_MOTION12D_PATH", str(_human3d / "single_motionnew"))
os.environ.setdefault("NEWPROJ_HUMAN3D_MEAN_PATH", str(_human3d / "mean_new.npy"))
os.environ.setdefault("NEWPROJ_HUMAN3D_STD_PATH", str(_human3d / "std_new.npy"))

from mardm_decode_pipeline import MARDMDecodePipeline  # noqa: E402
from infer_custom138_examples import temporary_cwd  # noqa: E402

from newproj.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance  # noqa: E402
from newproj.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (  # noqa: E402
    _ensure_human3d_stats_env,
    _refresh_judge_head_masks,
    _score_event,
    _judge_part6_result,
    _rotroot135_to_motion12,
)

JUDGE_CFG = DATASETS_ROOT / "configs" / "dis.yaml"
JUDGE_CKPT = DATASETS_ROOT / "checkpoints" / "actdis" / "stage2_joint" / "stage2_consolidated.ckpt"

# (demo_key, text, target_len, verb-for-judge). "walk_then_sit" is a
# compound two-verb caption -- scored against BOTH verbs as a best-effort
# whole-clip score, not a real segmented multi-event eval (that needs the
# dynamic-window long-seq eval path, out of scope for this quick check).
DEMO_VERBS = {
    "walk_forward": ["walk"],
    "wave_both_arms": ["wave"],
    "walk_then_sit": ["walk", "sit"],
    "jump_up_down": ["jump"],
    "kick_right_leg": ["kick"],
    "walk_circle": ["walk"],
}


def main():
    """Generate configured demo clips and write their judge diagnostics.

    Returns:
        None. ``--out`` receives the nested JSON schema documented at module
        level; its parent directory is created when necessary.

    Raises:
        FileNotFoundError: If required config, checkpoint, dataset statistics,
            or judge assets are unavailable.
        KeyError: If a generated demo key has no ``DEMO_VERBS`` entry or a
            shared judge result omits a required field.
        OSError: If the output JSON cannot be written.

    Notes:
        Generation and judge inference use the pipeline device. The script
        writes only the score JSON and standard-output progress messages.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from gen_mardm_demo import DEMO_PROMPTS
    keys = [k for k, _, _ in DEMO_PROMPTS]
    texts = [t for _, t, _ in DEMO_PROMPTS]
    lengths = [l for _, _, l in DEMO_PROMPTS]

    pipe = MARDMDecodePipeline(cfg_path=args.cfg, ckpt_path=args.ckpt)
    print(f"pipeline ready (device={pipe.device})")
    rotroot135_list = pipe.generate_rotroot135(texts=texts, target_lengths=lengths)

    _ensure_human3d_stats_env()
    # dis.yaml / judge construction reference resources (e.g. action_dic.pkl)
    # via paths relative to CWD=DATASETS_ROOT (the convention every other
    # judge-eval script in this project follows by running as `cd datasets;
    # python .../eval_*.py`); our job `cd`s into MotionLab instead (needed
    # for the MARDM generation half above), so scope this to a temporary cwd.
    with temporary_cwd(DATASETS_ROOT):
        judge = _load_judge_for_guidance(pipe.device, str(JUDGE_CFG), str(JUDGE_CKPT))
        _refresh_judge_head_masks(judge)
    print("judge loaded")

    results = {}
    for key, text, rotroot135 in zip(keys, texts, rotroot135_list):
        motion12 = _rotroot135_to_motion12(rotroot135)
        verbs = DEMO_VERBS[key]
        per_verb = {}
        for verb in verbs:
            score = _score_event(judge, verb, motion12, device=pipe.device)
            part6 = _judge_part6_result(judge, verb, motion12, device=pipe.device)
            per_verb[verb] = {
                "A_topk010": score["topk_010_prob"],
                "A_topk005": score["topk_005_prob"],
                "focused_mean_prob": score["focused_mean_prob"],
                "part6_mean_prob": part6["part6_mean_prob"],
                "pred_part6_by_mean": part6["pred_part6_by_mean"],
            }
            print(f"  {key} [{verb}]: A(top10%)={score['topk_010_prob']:.3f}  "
                  f"focused_mean={score['focused_mean_prob']:.3f}  "
                  f"pred_part6={part6['pred_part6_by_mean']}")
        results[key] = {"text": text, "T": int(motion12.shape[0]), "per_verb": per_verb}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
