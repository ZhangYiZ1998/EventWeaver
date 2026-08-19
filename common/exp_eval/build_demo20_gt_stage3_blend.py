#!/usr/bin/env python3
"""Build and verify the demo20 stage-3 blended ground-truth motions.

For each matched stage-2 record, the script loads real lower- and upper-event
motion crops, converts them to normalized Custom138 features, truncates both to
the shorter length, reconstructs root trajectories, and blends disjoint body-part
channels. A final root trajectory is reconstructed before exporting rotroot135.

Inputs: a stage-2 JSON object with a ``results`` list whose matched records contain
lower/upper motion names, stored segments, verbs, and the upper target part; the
Custom138 statistics; SMPL-X model; root-predictor assets; and judge assets.

Outputs: an NPZ mapping ``{demo_id}::txt00`` to ``float32[T, 135]`` arrays with
``rot6d[0:132] + root_pos[132:135]``, plus a JSON object with ``summary`` and
``verify`` records. Successful verification records contain half-open intersection
bounds, ``A_lower``, ``A_upper``, ``A_parallel``, and optional binary ``P_upper``.

Notes:
    Localization uses the fixed 20-frame context implemented by
    ``find_first_segment`` and requires a two-frame half-open intersection. The
    legacy ``--ctx`` option is currently parsed but ignored; changing it does not
    alter evaluation. Stored crop segments retain the evaluator's compatibility
    convention in which an end modeled as inclusive is consumed as an exclusive
    slice bound.

Example:
    python common/exp_eval/build_demo20_gt_stage3_blend.py \
        --pairs_json /path/to/demo20_gt_stage2_pairs.json \
        --out_npz /path/to/demo20_gt_blended.npz
"""
import json, sys, argparse
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parent.parent.parent  # paper_code_release/
sys.path.insert(0, str(ROOT / "motionlab")); sys.path.insert(0, str(ROOT / "datasets"))
sys.path.insert(0, str(ROOT / "datasets/event138_eval_pkg/lib"))

from rfmotion.data.Custom138 import _motion16_to_138, _maybe_align_motion_crop
from event_data_utils import load_motion_crop
from infer_custom138_freetext_chain import _blend_parallel_features
from infer_custom138_examples import (
    reconstruct_root_predictor_trajectory_joints, _replace_custom138_feature_root_positions,
    load_root_predictor_v3, resolve_smpl_model_path,
    ROOT_PREDICTOR_V1_CFG, ROOT_PREDICTOR_V3_CKPT, ROOT_PREDICTOR_HUMAN3D_MEAN, ROOT_PREDICTOR_HUMAN3D_STD,
)
from export_custom138_testset_eval_npz import _feats_to_rotroot135
from models.smpl_joint import SMPLJoint
from newproj.trainfile.tools.eval_parallel_core import load_judge, rotroot135_to_motion12, find_first_segment
from newproj.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import _score_event, _judge_part6_result
from newproj.trainfile.tools.eval_parallel_core import compute_P_upper

SM_ROOT = ROOT / "datasets/HumanML3D/single_motion"
CUSTOM_MEAN = ROOT / "datasets/custom138/Mean.npy"
CUSTOM_STD  = ROOT / "datasets/custom138/Std.npy"
JUDGE_CFG = ROOT / "common/configs/dis.yaml"
JUDGE_CKPT = ROOT / "common/judge_model/checkpoints/judge_stage2_consolidated.ckpt"
PART_MAP = {"rhand": ["rhand"], "lhand": ["lhand"], "both_hands": ["rhand", "lhand"]}

def real_event_feat138(name, seg, mean, std, align=True):
    """Load a real event crop and convert it to normalized Custom138.

    Args:
        name: Motion identifier resolved under ``SM_ROOT``.
        seg: Stored two-element event bounds passed to ``load_motion_crop``.
        mean: ``float32[138]`` Custom138 normalization mean.
        std: ``float32[138]`` Custom138 normalization standard deviation.
        align: Whether to align the crop's starting pose before feature conversion.

    Returns:
        Normalized ``float32[T, 138]`` features with 22 joint rot6d values,
        root position, and root velocity in the Custom138 contract.

    Notes:
        The crop loader currently consumes the stored end as a Python-exclusive
        bound even though cache construction models it as inclusive. This behavior
        is preserved for compatibility with existing demo records.
    """
    m16 = load_motion_crop(name, seg, SM_ROOT, apply_align=False)   # [T, 22, 16]
    if align:
        m16 = _maybe_align_motion_crop(np.asarray(m16), align_start_enabled=True)
    feat = _motion16_to_138(np.asarray(m16))       # Unnormalized [T, 138].
    feat = ((feat - mean) / std).astype(np.float32)
    return feat

def main():
    """Run stage-3 blending, export rotroot135 NPZ, and write judge verification."""
    ap = argparse.ArgumentParser()
    # The default thesis workspace is not released; provide explicit input/output paths.
    ap.add_argument("--pairs_json", default=str(ROOT / "datasets/thesis/experiments/demo20_gt_stage2_pairs.json"))
    ap.add_argument("--out_npz", default=str(ROOT / "datasets/thesis/experiments/demo20_gt_blended_rotroot135.npz"))
    ap.add_argument("--out_json", default=str(ROOT / "datasets/thesis/experiments/demo20_gt_stage3_verify.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", default="")
    # Kept for CLI compatibility; localization currently always uses 20 frames.
    ap.add_argument("--ctx", type=int, default=20, help="context_frames for segment localization")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"
    print("[s3] device=%s" % dev, flush=True)

    mean = np.load(CUSTOM_MEAN).astype(np.float32)
    std  = np.load(CUSTOM_STD).astype(np.float32)
    fmean = torch.from_numpy(mean).to(dev); fstd = torch.from_numpy(std).to(dev)

    import inspect
    # Use the same SMPL and root-predictor assets as the rotroot135 exporter.
    smpl_model = SMPLJoint(str(ROOT / "datasets/models/SMPLX_NEUTRAL.npz"), ext="npz")
    rp = load_root_predictor_v3(cfg_path=ROOT_PREDICTOR_V1_CFG, checkpoint_path=ROOT_PREDICTOR_V3_CKPT,
        human3d_mean_path=ROOT_PREDICTOR_HUMAN3D_MEAN, human3d_std_path=ROOT_PREDICTOR_HUMAN3D_STD,
        device=torch.device(dev), init_mode="source_first", preserve_source_y=True)
    print("[s3] root predictor loaded", flush=True)
    judge = load_judge(JUDGE_CFG, JUDGE_CKPT, dev)
    print("[s3] judge loaded", flush=True)

    def apply_root(feat_t):
        """Replace normalized Custom138 root channels with predicted positions."""
        _, root_traj, _ = reconstruct_root_predictor_trajectory_joints(feat_t, fmean, fstd, smpl_model, rp)
        return _replace_custom138_feature_root_positions(feat_t, root_traj, fmean, fstd)

    pairs = json.loads(Path(args.pairs_json).read_text())["results"]
    if args.only:
        keep = set(args.only.split(",")); pairs = [p for p in pairs if p["id"] in keep]

    npz_out = {}; verify = []
    for r in pairs:
        if not r.get("matched"): continue
        did = r["id"]; b = r["best"]
        uverb = r["upper_verb"]; lverb = r["lower_verb"]; upart = r["upper_part"]
        # Convert both real event crops before assigning body-part ownership.
        lf = real_event_feat138(b["lower"]["name"], b["lower"]["seg"], mean, std)
        uf = real_event_feat138(b["upper"]["name"], b["upper"]["seg"], mean, std)
        T = min(lf.shape[0], uf.shape[0])
        lf = torch.from_numpy(lf[:T]).to(dev); uf = torch.from_numpy(uf[:T]).to(dev)
        lf = apply_root(lf); uf = apply_root(uf)
        uparts = PART_MAP.get(upart, ["rhand", "lhand"])
        blended = _blend_parallel_features([({"active_parts": ["lower"]}, lf),
                                            ({"active_parts": uparts}, uf)])
        _, root_traj_b, _ = reconstruct_root_predictor_trajectory_joints(blended, fmean, fstd, smpl_model, rp)
        rotroot135 = _feats_to_rotroot135(blended, fmean, fstd, root_traj_b)
        rr = rotroot135.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(rotroot135) else np.asarray(rotroot135, np.float32)
        key = "%s::txt00" % did
        npz_out[key] = rr
        # Verify action and part scores on the shared half-open temporal window.
        m12 = rotroot135_to_motion12(rr)
        lseg = find_first_segment(judge, m12, lverb)
        useg = find_first_segment(judge, m12, uverb)
        vrec = {"id": did, "T": int(T), "lower_seg": lseg, "upper_seg": useg}
        if lseg and useg:
            s = max(lseg[0], useg[0]); e = min(lseg[1], useg[1])
            if e - s >= 2:
                clip = m12[s:e]
                a_l = float(_score_event(judge, lverb, clip, device=dev).get("topk_010_prob", 0.0))
                a_u = float(_score_event(judge, uverb, clip, device=dev).get("topk_010_prob", 0.0))
                vrec.update({"inter": [s, e], "A_lower": round(a_l, 4), "A_upper": round(a_u, 4),
                             "A_parallel": round(0.5*(a_l+a_u), 4)})
                if upart in ("rhand", "lhand", "both_hands"):
                    p6 = _judge_part6_result(judge, uverb, clip, device=dev).get("part6_mean_prob", {})
                    tk = "both_hands" if upart == "both_hands" else upart
                    vrec["P_upper"] = int(compute_P_upper(p6, tk))
                vrec["ok"] = True
            else:
                vrec["ok"] = False; vrec["note"] = "no_overlap"
        else:
            vrec["ok"] = False; vrec["note"] = "seg_miss"
        verify.append(vrec)
        print("[%s] T=%d seg_l=%s seg_u=%s %s" % (did, T, lseg, useg,
              ("A_par=%.3f P=%s"%(vrec.get("A_parallel",-1),vrec.get("P_upper","-")) if vrec.get("ok") else "FAIL:"+vrec.get("note",""))), flush=True)

    np.savez_compressed(args.out_npz, **npz_out)
    n_ok = sum(1 for v in verify if v.get("ok"))
    Path(args.out_json).write_text(json.dumps({"summary": {"n": len(verify), "n_ok": n_ok}, "verify": verify}, ensure_ascii=False, indent=2))
    print("\n[s3] blended %d, seg+overlap ok %d/%d -> %s" % (len(npz_out), n_ok, len(verify), args.out_npz), flush=True)

if __name__ == "__main__":
    main()
