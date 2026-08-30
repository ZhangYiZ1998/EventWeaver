#!/usr/bin/env python3
"""Generate EXP2 long-text motions directly with the FullSeq baseline.

This is baseline ③'s generation stage for the 1,934 canonical EXP2 samples.
Unlike baseline ①, each full caption is conditioned and generated in one pass:
there is no event-chain decomposition or inpainting stitch. Requested lengths
come from GT and are capped at the model's fixed 196-frame window. Missing GT
motion falls back to 196 frames; missing or empty caption files fall back to an
empty text condition. Data are normally interpreted at 20 FPS.

Inputs: ``canonical_ids_v2.jsonl`` records with a ``name`` field,
``HumanML3D/single_motion/{name}.npy`` for lengths,
``HumanML3D/texts/{name}.txt`` for ``#``-delimited caption candidates, the
epoch-844 FullSeq checkpoint/config, CUSTOM138 statistics, and root-predictor-v3
assets. Outputs: ``fs_freetext_run{RR}.npz`` mapping ``{name}::txt00`` to
float32 ``[T,135]`` rotroot135 arrays (22 rot6d joints then root XYZ), plus JSON
metadata containing checkpoint/run/seed/length and per-sample captions.

Usage:
    python export_fullseq_freetext_npz.py --run-id 0 [--seed 42] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

MOTIONLAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = MOTIONLAB_ROOT.parent
DATASETS_ROOT  = WORKSPACE_ROOT / "datasets"
if str(DATASETS_ROOT) in sys.path:
    sys.path.remove(str(DATASETS_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))

from omegaconf import OmegaConf
from rfmotion.data.get_data import get_datasets
from rfmotion.models.get_model import get_model
from models.smpl_joint import SMPLJoint

from infer_custom138_examples import (
    ROOT_PREDICTOR_V3_CKPT,
    load_runtime_config,
    ROOT_PREDICTOR_HUMAN3D_MEAN,
    ROOT_PREDICTOR_HUMAN3D_STD,
    ROOT_PREDICTOR_V1_CFG,
    _load_checkpoint_into_model,
    generate_text_features_batch,
    load_root_predictor_v3,
    reconstruct_root_predictor_trajectory_joints,
    resolve_smpl_model_path,
    smooth_temporal_features,
)
from export_custom138_testset_eval_npz import _feats_to_rotroot135

# Fixed protocol paths and constants.
EXP_DIR    = MOTIONLAB_ROOT / "experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu"
CKPT_PATH  = EXP_DIR / "checkpoints/fullseq_epoch=844.ckpt"
OUT_DIR    = EXP_DIR / "freetext_direct"

CANONICAL_JSONL = MOTIONLAB_ROOT / "experiments/rfmotion_seperate/custom138_text_baseline_2gpu/freetext_chain_test/canonical_ids_v2.jsonl"
SINGLE_MOTION_ROOT = DATASETS_ROOT / "HumanML3D/single_motion"
TEXTS_ROOT         = DATASETS_ROOT / "HumanML3D/texts"

MAX_MOTION_LENGTH = 196   # The fixed generation window in the FullSeq config.
BATCH_SIZE        = 32
SMOOTH_WINDOW     = 9
SMOOTH_PASSES     = 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id",  type=int, required=True, help="Run index (0-based); also written into the output file name")
    p.add_argument("--seed",    type=int, default=-1,    help="Random seed; -1 uses run-id as the seed")
    p.add_argument("--device",  default="cuda")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    # These four used to be module constants pointing inside the training experiment
    # directory. That directory is a symlink into a private workspace, so a fresh
    # clone cannot resolve it; every one of them is now an explicit argument whose
    # default preserves the original behaviour when the symlink is present.
    p.add_argument("--experiment-dir", default=str(EXP_DIR),
                   help="Training experiment directory; only used to find a merged config snapshot.")
    p.add_argument("--config", default=None,
                   help="Config yaml. Defaults to the newest config_*.yaml inside --experiment-dir. "
                        "A raw experiment yaml is fine; it is merged with base/module/assets configs.")
    p.add_argument("--config-assets", default=str(MOTIONLAB_ROOT / "configs" / "assets.yaml"),
                   help="assets.yaml supplying dataset and model asset paths.")
    p.add_argument("--checkpoint", default=str(CKPT_PATH), help="FullSeq checkpoint to load.")
    p.add_argument("--out-dir", default=str(OUT_DIR), help="Directory the run npz/json are written to.")
    p.add_argument("--canonical-jsonl", default=str(CANONICAL_JSONL),
                   help="Fixed canonical id list (one {\"name\": ...} object per line).")
    return p.parse_args()


def _pick_text(name: str, rng: random.Random) -> str:
    """Select one non-empty caption deterministically from the seeded RNG.

    Returns an empty string when the caption file is missing or has no usable
    text before the first ``#`` separator.
    """
    txt_file = TEXTS_ROOT / f"{name}.txt"
    if not txt_file.exists():
        return ""
    candidates = []
    for line in txt_file.read_text(encoding="utf-8").splitlines():
        parts = line.split("#")
        if parts and parts[0].strip():
            candidates.append(parts[0].strip())
    if not candidates:
        return ""
    return rng.choice(candidates)


def _gt_length(name: str) -> int:
    """Return the GT frame count capped at 196, or 196 if the file is missing."""
    npy = SINGLE_MOTION_ROOT / f"{name}.npy"
    if not npy.exists():
        return MAX_MOTION_LENGTH
    arr = np.load(str(npy))
    return min(int(arr.shape[0]), MAX_MOTION_LENGTH)


def main() -> None:
    """Restore FullSeq/root models, generate all canonical items, and save NPZ/JSON."""
    args = parse_args()
    seed = args.seed if args.seed >= 0 else args.run_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    rng = random.Random(seed)

# Fixed protocol paths and constants.
    exp_dir  = Path(args.experiment_dir)
    ckpt_path = Path(args.checkpoint)
    out_dir   = Path(args.out_dir)
    canonical_jsonl = Path(args.canonical_jsonl)
    if args.config:
        config_path = Path(args.config)
    else:
        cfg_paths = sorted(exp_dir.glob("config_*.yaml"))
        if not cfg_paths:
            raise FileNotFoundError(
                f"No config_*.yaml in {exp_dir}. Pass --config explicitly; a raw "
                f"experiment yaml from motionlab/configs/ is accepted."
            )
        config_path = cfg_paths[-1]
    # A merged training snapshot passes through unchanged; a raw experiment yaml is
    # merged with base.yaml + the model module config + assets.yaml. Plain
    # OmegaConf.load() only worked for the former and silently produced a config
    # without model.denoiser for the latter.
    cfg = load_runtime_config(config_path, Path(args.config_assets))
    cfg.DATASET.CUSTOM138.USE_BOUNDARY_CONDITION = False  # FullSeq is pure text conditioned.

    datasets = get_datasets(cfg)
    datamodule = datasets[0]
    model = get_model(cfg, datamodule)
    _load_checkpoint_into_model(model, str(ckpt_path))
    model = model.to(device).eval()

    feature_mean = datamodule.mean.to(device=device, dtype=torch.float32)
    feature_std  = datamodule.std.to(device=device, dtype=torch.float32)
    nfeats = int(feature_mean.shape[0])

    # Load the latest experiment config with the fixed epoch-844 checkpoint.
    smpl_model = SMPLJoint(str(resolve_smpl_model_path(cfg)), ext="npz")
    root_predictor_runtime = load_root_predictor_v3(
        cfg_path=ROOT_PREDICTOR_V1_CFG,
        checkpoint_path=ROOT_PREDICTOR_V3_CKPT,
        human3d_mean_path=ROOT_PREDICTOR_HUMAN3D_MEAN,
        human3d_std_path=ROOT_PREDICTOR_HUMAN3D_STD,
        device=device,
        init_mode="source_first",
        preserve_source_y=True,
    )
    print(f"[fs_freetext] model + root predictor loaded")

    # Root predictor v3 reconstructs translation absent from generated rotations.
    items = []
    supplied_text = 0
    for line in canonical_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line.strip())
        name = str(obj["name"]).zfill(6)
        # A bare canonical id list carries no text, so a caption is drawn here with the
        # run seed. When the line already supplies one - as the shared input JSONL from
        # make_exp2_freetext_input.py does - it is used verbatim, which is what makes a
        # paired FullSeq/EventChain comparison possible: otherwise the two arms draw
        # their captions with different rules and end up conditioned on different text.
        text = obj.get("text")
        if text:
            supplied_text += 1
        else:
            text = _pick_text(name, rng)
        # _gt_length() caps at MAX_MOTION_LENGTH, and that cap is the protocol: FullSeq
        # is defined by being squeezed into one fixed window. A total_frames supplied by
        # the shared input file is the raw GT length, so it must be capped the same way.
        length = min(int(obj.get("total_frames") or _gt_length(name)), MAX_MOTION_LENGTH)
        items.append({"name": name, "text": text, "length": length})
    print(f"[fs_freetext] {len(items)} canonical items | run_id={args.run_id} seed={seed} "
          f"| text supplied by input file: {supplied_text}/{len(items)}")

    # Materialize the frozen 1,934-sample canonical order before batching.
    results: dict[str, np.ndarray] = {}
    metadata: dict[str, dict] = {}
    total = len(items)

    for batch_start in range(0, total, args.batch_size):
        batch_items = items[batch_start: batch_start + args.batch_size]
        texts   = [it["text"] for it in batch_items]
        lengths = [it["length"] for it in batch_items]
        names   = [it["name"] for it in batch_items]
        max_len = max(lengths)

        motion_placeholder = torch.zeros(len(batch_items), max_len, nfeats, device=device)

        batch_gpu = {
            "text":   texts,
            "motion": motion_placeholder,
            "length": lengths,
            "key":    [f"{n}::txt00" for n in names],
        }

        with torch.no_grad():
            batch_result = generate_text_features_batch(model, batch_gpu, stage="demo")

        for i, (name, length) in enumerate(zip(names, lengths)):
            feat = batch_result["inpaint_features"][i, :length].to(device=device, dtype=torch.float32)
            feat_smoothed, _ = smooth_temporal_features(feat, SMOOTH_WINDOW, SMOOTH_PASSES)
            _, root_traj, _ = reconstruct_root_predictor_trajectory_joints(
                feat_smoothed, feature_mean, feature_std, smpl_model, root_predictor_runtime
            )
            rotroot135 = _feats_to_rotroot135(feat_smoothed, feature_mean, feature_std, root_traj)
            key = f"{name}::txt00"
            results[key] = rotroot135
            # Embed the caption next to the motion, the same way the chain export
            # does. Without it the npz is not self-describing: downstream tools
            # (the qualitative picker, and the judge eval's caption lookup) fall
            # back to an adjacent sidecar whose name has to match the npz exactly.
            results[f"{name}::text"] = np.frombuffer(
                str(texts[i]).encode("utf-8"), dtype=np.uint8)
            metadata[key] = {
                "name": name,
                "text": texts[i],
                "length": length,
                "run_id": args.run_id,
                "seed": seed,
            }

        done = min(batch_start + args.batch_size, total)
        if done % 200 < args.batch_size or done == total:
            print(f"[fs_freetext] {done}/{total} done")

    # Generate whole captions directly, preserving each capped requested length.
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz  = out_dir / f"fs_freetext_run{args.run_id:02d}.npz"
    out_json = out_dir / f"fs_freetext_run{args.run_id:02d}.json"

    np.savez(str(out_npz), **results)
    out_json.write_text(
        json.dumps({
            "metadata": {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "checkpoint": str(ckpt_path),
                "num_samples": len(results),
                "run_id": args.run_id,
                "seed": seed,
                "max_motion_length": MAX_MOTION_LENGTH,
            },
            "samples": metadata,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[fs_freetext] saved {len(results)} samples → {out_npz}")


if __name__ == "__main__":
    main()
