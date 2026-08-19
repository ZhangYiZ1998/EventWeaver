"""Evaluate MoLingo generations on the EXP3 demo20 parallel-event set.

This is the MoLingo counterpart of
``common/event_processing/trainfile/tools/eval_parallel_18pairs.py`` and uses
the same ``eval_parallel_core`` judge path as the first-party MotionLab EXP3
workflow. Input NPZs follow the unified ``{sample_key: float32[T, 135]}``
contract: 132 denormalized rot6d values followed by a three-coordinate root
position relative to frame 0. Keys are ``<pair_id>::txt00``.

The necessary MoLingo deviation is dataset and run discovery: this script uses
the 20 hand-selected demo pairs shared with
``motionlab/gen_custom_parallel_demo.py`` and loads files named by MoLingo's
run prefix. Unlike the 18-pair comparator, it evaluates one model without a GT
comparison table and writes JSON containing ``global``, ``per_pair``, and
``meta`` records. Motion conversion, localization, overlap scoring, action
scores, and upper-body part matching remain in the shared first-party core.

Example:
    python molingo/motionlab_adapters/eval_molingo_exp3_demo20.py \
        --npz_dir /path/to/molingo_demo20_npz \
        --n_runs 10 \
        --out_json /path/to/exp3_molingo_demo20.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent  # Repository root.
MOTIONLAB_ROOT = WORKSPACE_ROOT / "motionlab"
DATASETS_ROOT  = WORKSPACE_ROOT / "datasets"
TOOLS_DIR      = DATASETS_ROOT / "newproj/trainfile/tools"

for p in [str(DATASETS_ROOT), str(WORKSPACE_ROOT), str(MOTIONLAB_ROOT), str(TOOLS_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_parallel_core import (
    load_judge, eval_pair_on_generated, rotroot135_to_motion12,
    DEFAULT_JUDGE_CFG, DEFAULT_JUDGE_CKPT,
)

# The 20 definitions are shared with the first-party and MoLingo generators.
# (pair_id, lower_verb, lower_text, upper_verb, upper_text, fullseq_text, num_frames)
CUSTOM_PAIRS = [
    ("01_walk_wave",    "walk",    "a person walks forward",
     "wave",    "a person waves their right hand",
     "a person walks forward while waving their right hand", 150),
    ("02_run_raise",    "run",     "a person runs forward",
     "raise",   "a person raises both arms",
     "a person runs forward while raising both arms", 150),
    ("03_jog_swing",    "jog",     "a person jogs",
     "swing",   "a person swings their arms",
     "a person jogs while swinging their arms", 150),
    ("04_walk_throw",   "walk",    "a person walks forward",
     "throw",   "a person throws something with their right hand",
     "a person walks forward while throwing something with their right hand", 150),
    ("05_squat_raise",  "squat",   "a person squats down",
     "raise",   "a person raises both hands above their head",
     "a person squats down while raising both hands above their head", 150),
    ("06_kick_raise",   "kick",    "a person kicks with their right leg",
     "raise",   "a person raises their left arm",
     "a person kicks with their right leg while raising their left arm", 150),
    ("07_walk_clap",    "walk",    "a person walks forward",
     "clap",    "a person claps their hands",
     "a person walks forward while clapping their hands", 150),
    ("08_walk_punch",   "walk",    "a person walks forward",
     "punch",   "a person punches with their right hand",
     "a person walks forward while punching with their right hand", 150),
    ("09_stand_wave",   "stand",   "a person stands",
     "wave",    "a person waves their right arm",
     "a person stands while waving their right arm", 150),
    ("10_walk_lift",    "walk",    "a person walks forward",
     "lift",    "a person lifts their right arm",
     "a person walks forward while lifting their right arm", 150),
    ("11_hop_wave",     "hop",     "a person hops",
     "wave",    "a person waves their right hand",
     "a person hops while waving their right hand", 150),
    ("12_walk_reach",   "walk",    "a person walks forward",
     "reach",   "a person reaches forward with their right hand",
     "a person walks forward while reaching forward with their right hand", 150),
    ("13_stand_point",  "stand",   "a person stands still",
     "point",   "a person points with their right hand",
     "a person stands still while pointing with their right hand", 150),
    ("14_shuffle_raise","shuffle", "a person shuffles forward",
     "raise",   "a person raises their right arm",
     "a person shuffles forward while raising their right arm", 150),
    ("15_squat_reach",  "squat",   "a person squats down",
     "reach",   "a person reaches out with both hands",
     "a person squats down while reaching out with both hands", 150),
    ("16_walk_stretch", "walk",    "a person walks forward",
     "stretch", "a person stretches their left arm",
     "a person walks forward while stretching their left arm", 150),
    ("17_step_wave",    "step",    "a person steps forward",
     "wave",    "a person waves their left hand",
     "a person steps forward while waving their left hand", 150),
    ("18_crouch_reach", "crouch",  "a person crouches down",
     "reach",   "a person reaches out with their right hand",
     "a person crouches down while reaching out with their right hand", 150),
    ("19_run_wave",     "run",     "a person runs forward",
     "wave",    "a person waves their right arm",
     "a person runs forward while waving their right arm", 150),
    ("20_stand_grab",   "stand",   "a person stands",
     "grab",    "a person grabs something with their right hand",
     "a person stands while grabbing something with their right hand", 150),
]

def _make_pair_dict(cp):
    """Build the lower/upper fields consumed by the shared pair evaluator.

    Args:
        cp: Seven-field demo20 tuple containing pair ID, lower verb/text, upper
            verb/text, full-sequence text, and requested length in frames.

    Returns:
        A mapping with ``lower`` and ``upper`` records, each containing ``act``
        and ``local_text``.
    """
    pair_id, lower_verb, lower_text, upper_verb, upper_text, fullseq_text, num_frames = cp
    return {
        "lower": {"act": lower_verb, "local_text": lower_text},
        "upper": {"act": upper_verb, "local_text": upper_text},
    }


def _agg_runs(run_evals: list[dict]) -> dict:
    """Aggregate repeated judge results for one demo20 pair.

    Args:
        run_evals: One result mapping per loaded run, as returned by
            ``eval_pair_on_generated``. Records containing ``error`` are failed
            runs; absent NPZ files are not added to this list.

    Returns:
        A mapping with ``fail_rate``, ``n_ok``, and ``n_total`` plus population
        mean/standard deviation pairs for average action score, overlap ratio,
        and eligible upper-part matches. ``A_avg`` is
        ``(A_lower + A_upper) / 2``. A metric mean/std is ``None`` when it has no
        eligible successful values; an empty run list has ``fail_rate=1.0``.
    """
    ok   = [e for e in run_evals if "error" not in e]
    fail = len(run_evals) - len(ok)
    fail_rate = fail / len(run_evals) if run_evals else 1.0

    def _mean_std(vals):
        if not vals:
            return None, None
        return float(np.mean(vals)), float(np.std(vals))

    a_avgs   = [(e["A_lower"] + e["A_upper"]) / 2 for e in ok]
    overlaps = [e["overlap_ratio"] for e in ok]
    p_upper  = [e["P_upper"] for e in ok if e.get("upper_eligible") and e["P_upper"] is not None]

    a_m,  a_s  = _mean_std(a_avgs)
    ov_m, ov_s = _mean_std(overlaps)
    p_m,  p_s  = _mean_std(p_upper)
    return {
        "fail_rate": fail_rate, "n_ok": len(ok), "n_total": len(run_evals),
        "A_avg_mean": a_m, "A_avg_std": a_s,
        "overlap_mean": ov_m, "overlap_std": ov_s,
        "P_upper_mean": p_m, "P_upper_std": p_s,
    }


def main():
    """Run demo20 judge evaluation and write the aggregate JSON report.

    Each requested run is read from
    ``<npz_dir>/<prefix>_runNN.npz``. Missing run files are skipped, while a
    missing ``<pair_id>::txt00`` key is recorded as a failed pair evaluation.
    Every ``float32[T, 135]`` input is converted to ``float32[T, 22, 12]`` by
    the shared evaluator before judge inference.

    Outputs:
        Writes ``--out_json`` with ``global`` metric means, ``per_pair`` run
        aggregates, and ``meta`` containing the resolved input directory,
        filename prefix, and requested run count.

    Notes:
        The judge has CWD-relative dataset assets, so path arguments are made
        absolute before changing the working directory to ``datasets/``.
        Summary printing assumes at least one successful result supplies action
        and overlap metrics; an empty or all-failed input currently raises before
        the JSON report is written.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_dir", default=str(MOTIONLAB_ROOT / "vis/molingo_exp3"))
    ap.add_argument("--prefix",  default="mol_fs_exp3_demo20_seed300")
    ap.add_argument("--n_runs",  type=int, default=5)
    ap.add_argument("--device",  default="cuda")
    ap.add_argument("--out_json", default=str(
        DATASETS_ROOT / "thesis/eval_molingo_exp3_demo20.json"))
    args = ap.parse_args()

    # Resolve every path arg to absolute BEFORE chdir (mirrors
    # eval_parallel_18pairs.py's own defensive pattern) -- load_judge's own
    # call chain (PartWiseWTALSingleVerb.__init__) opens
    # 'HumanML3D/action_dic.pkl' as a CWD-relative path and needs CWD=datasets/;
    # this script previously had no chdir at all and only worked by the
    # caller happening to already be in datasets/ (broke when invoked from
    # MotionLab/, as MARDM's EXP3 job script does -- fixed 2026-07-28).
    args.npz_dir = str(Path(args.npz_dir).resolve())
    args.out_json = str(Path(args.out_json).resolve())
    os.chdir(str(DATASETS_ROOT))

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu"
                          else "cpu")
    print(f"[demo20_eval] device={device}  n_runs={args.n_runs}")

    judge = load_judge(device=device)
    print(f"[demo20_eval] judge loaded")

    npz_dir = Path(args.npz_dir)
    pair_run_evals: dict[str, list] = {cp[0]: [] for cp in CUSTOM_PAIRS}

    for r in range(args.n_runs):
        npz_path = npz_dir / f"{args.prefix}_run{r:02d}.npz"
        if not npz_path.exists():
            print(f"[demo20_eval] SKIP run{r:02d}: {npz_path} not found")
            continue
        npz = np.load(str(npz_path))
        print(f"\n[demo20_eval] run{r:02d}")

        for cp in CUSTOM_PAIRS:
            pair_id = cp[0]
            key = f"{pair_id}::txt00"
            if key not in npz.files:
                print(f"  [{pair_id}] key not found in NPZ")
                pair_run_evals[pair_id].append({"error": "key_not_found"})
                continue

            arr = npz[key].astype(np.float32)       # (150, 135) rotroot135
            motion12 = rotroot135_to_motion12(arr)  # (150, 22, 12)
            pair_dict = _make_pair_dict(cp)
            res = eval_pair_on_generated(judge, pair_dict, motion12, device)

            pair_run_evals[pair_id].append(res)
            if "error" in res:
                print(f"  [{pair_id}] FAIL: {res['error']}")
            else:
                a_avg = (res["A_lower"] + res["A_upper"]) / 2
                print(f"  [{pair_id}] A_avg={a_avg:.3f} ovl={res['overlap_ratio']:.2f}"
                      + (f" P={res['P_upper']}" if res.get("upper_eligible") else ""))

    # Aggregate only runs whose NPZ files were present.
    agg_per_pair = {pid: _agg_runs(evals) for pid, evals in pair_run_evals.items()}

    # The protocol reports an unweighted mean across the 20 pair aggregates.
    def _global(metric):
        vals = [agg_per_pair[pid][metric] for pid in agg_per_pair
                if agg_per_pair[pid][metric] is not None]
        return float(np.mean(vals)) if vals else None

    global_agg = {
        "fail_rate":    _global("fail_rate"),
        "A_avg_mean":   _global("A_avg_mean"),
        "overlap_mean": _global("overlap_mean"),
        "P_upper_mean": _global("P_upper_mean"),
    }

    print(f"\n{'='*60}")
    print(f"[demo20_eval] MoLingo fullseq  (20 pairs × {args.n_runs} runs)")
    print(f"  seg_success : {(1-global_agg['fail_rate'])*100:.1f}%")
    print(f"  A_avg       : {global_agg['A_avg_mean']:.4f}")
    print(f"  overlap     : {global_agg['overlap_mean']:.4f}")
    p_str = f"{global_agg['P_upper_mean']:.4f}" if global_agg['P_upper_mean'] is not None else "N/A"
    print(f"  P_upper     : {p_str}")

    out = {
        "global": global_agg,
        "per_pair": agg_per_pair,
        "meta": {"npz_dir": str(npz_dir), "prefix": args.prefix, "n_runs": args.n_runs},
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[demo20_eval] saved -> {out_path}")


if __name__ == "__main__":
    main()
