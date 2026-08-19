#!/usr/bin/env python3
"""Run MotionLab closed-set retrieval for the frozen EXP3/EXP4 variants.

This entry point delegates all embedding and metric logic to
``datasets/event138_eval_pkg/scripts/eval_closedset_batch_retrieval.py`` so the
MotionLab and MARDM comparisons use the same evaluator. For EXP3 it computes the
FullSeq merged batch (15 sublibrary pairs + demo20 = 35) and its coverage-matched
GT; the already-produced Event-Chain 18+20 batch is intentionally skipped.
FullSeq has only the 15 validation sublibrary pairs, whereas Event-Chain has all
18, so the two merged closed sets retain their historical 35/38 sample scopes.
For EXP4 it evaluates Event-Chain, FullSeq, and GT using two 48-sample closed
sets made from the 97 edit pairs.

Inputs: the evaluator checkpoint/config and normalizer defaults from
``event138_eval_pkg``; sublibrary/demo20/edit metadata JSON; and generated/GT
NPZ files using ``{sample_key: float32[T,135]}`` rotroot135. The constants point
to workspace-local intermediate assets that must be created separately.
Outputs: JSON files under ``datasets/thesis/exp_retrieval_results`` containing
mode/target/model-family metadata and lower-is-better MMDist plus
higher-is-better R@1--R@3 aggregates. The output directory must already exist.

Example:
    python motionlab/run_motionlab_exp34_closedset.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent  # paper_code_release/
PKG_SCRIPTS = ROOT / "datasets/event138_eval_pkg/scripts"
sys.path.insert(0, str(PKG_SCRIPTS))
sys.path.insert(0, str(PKG_SCRIPTS.parent / "lib"))
sys.path.insert(0, str(ROOT / "datasets"))

from eval_closedset_batch_retrieval import (  # noqa: E402
    run_exp3_merged, run_exp3_merged_gt, run_exp4_split48, run_exp4_split48_gt,
)
from eval_per_sample_retrieval import load_model, load_normalizer, _default_ckpt, _default_cfg  # noqa: E402

# These workspace-local intermediates are not bundled; create them separately.
SUBLIB_JSON = ROOT / "datasets/thesis/parallel_eval_sublibrary_raw30v3.json"
DEMO20_JSON = ROOT / "datasets/thesis/experiments/demo20_meta_for_retrieval.json"
DEMO20_GT_NPZ = ROOT / "datasets/thesis/experiments/demo20_gt_blended_rotroot135.npz"
EDIT_JSON = ROOT / "datasets/thesis/edit_workspace/edit_pairs_v5.json"

EC_SUBLIB_DIR = ROOT / "motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/fullseq"
EC_SUBLIB_GLOB = "event_parallel_epoch=194_rootv3_run*.npz"
FS_SUBLIB_DIR = ROOT / "motionlab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/fullseq"
FS_SUBLIB_GLOB = "val_parallel_epoch=844_rootv3_run*.npz"

DEMO20_DIR = ROOT / "datasets/thesis/exp_retrieval_results/demo20_packed"
EC_DEMO20_GLOB = "demo20_eb_run*.npz"
FS_DEMO20_GLOB = "demo20_fs_run*.npz"

EC_EDIT_DIR = ROOT / "datasets/thesis/edit_workspace/edit_results/eventchain"
FS_EDIT_DIR = ROOT / "datasets/thesis/edit_workspace/edit_results/fullseq"
EDIT_GLOB_EC = "edit_ec_run*.npz"
EDIT_GLOB_FS = "edit_fs_run*.npz"

OUT = ROOT / "datasets/thesis/exp_retrieval_results"


def main():
    """Load the shared evaluator and write the fixed EXP3/EXP4 JSON reports."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 32
    print(f"[model] loading on {device}")
    model, report = load_model(Path(str(_default_ckpt())), Path(str(_default_cfg())), device)
    print(f"[model] unexpected keys: {report.get('unexpected_keys', [])}")
    normalizer = load_normalizer(ROOT / "datasets")

    import json

    # ---------- EXP3 merged: EC = 18+20=38 (already completed successfully pre-fix; results verified, skip recompute) ----------
    print("### EXP3 merged EC (18+20=38) — skipped, already saved ###")

    print("### EXP3 merged GT (matches EC coverage, 18+20=38) — skipped, already saved ###")

    # ---------- EXP3 merged: FS = 15+20=35 ----------
    print("### EXP3 merged FS (15+20=35) ###")
    res = run_exp3_merged(model, normalizer, device, batch_size,
                           SUBLIB_JSON, DEMO20_JSON,
                           FS_SUBLIB_DIR, DEMO20_DIR, FS_SUBLIB_GLOB, FS_DEMO20_GLOB, n_runs=10)
    out = {"mode": "exp3_merged", "target": "fs", "model_family": "motionlab_rfmotion", **res}
    (OUT / "exp3_merged1520_motionlab_fs_retrieval_10runs.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))

    print("### EXP3 merged GT (matches FS coverage, 15+20=35) ###")
    ref_npz_fs = sorted(FS_SUBLIB_DIR.glob(FS_SUBLIB_GLOB))[0]
    gt35 = run_exp3_merged_gt(model, normalizer, device, batch_size,
                                SUBLIB_JSON, DEMO20_JSON, ref_npz_fs, DEMO20_GT_NPZ)
    (OUT / "exp3_merged1520_motionlab_gt_retrieval.json").write_text(
        json.dumps({"mode": "exp3_merged", "target": "gt", "n_samples": gt35["n"], **gt35}, ensure_ascii=False, indent=2))

    # ---------- EXP4 split48: EC / FS ----------
    print("### EXP4 split48 EC ###")
    res = run_exp4_split48(model, normalizer, device, batch_size, EDIT_JSON, EC_EDIT_DIR, EDIT_GLOB_EC, n_runs=20)
    out = {"mode": "exp4_split48", "target": "ec", "model_family": "motionlab_rfmotion", **res}
    (OUT / "exp4_split48_motionlab_ec_retrieval_20runs.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))

    print("### EXP4 split48 FS ###")
    res = run_exp4_split48(model, normalizer, device, batch_size, EDIT_JSON, FS_EDIT_DIR, EDIT_GLOB_FS, n_runs=20)
    out = {"mode": "exp4_split48", "target": "fs", "model_family": "motionlab_rfmotion", **res}
    (OUT / "exp4_split48_motionlab_fs_retrieval_20runs.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))

    print("### EXP4 split48 GT ###")
    resg = run_exp4_split48_gt(model, normalizer, device, batch_size, EDIT_JSON)
    (OUT / "exp4_split48_motionlab_gt_retrieval.json").write_text(
        json.dumps({"mode": "exp4_split48", "target": "gt", **resg}, ensure_ascii=False, indent=2))

    print("ALL_DONE")


if __name__ == "__main__":
    main()
