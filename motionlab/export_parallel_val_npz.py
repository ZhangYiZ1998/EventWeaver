#!/usr/bin/env python3
"""Export FullSeq validation generations for the EXP3 parallel-event protocol.

This script selects the 15 ``split=val`` motion IDs from the frozen parallel
sublibrary, bypasses a config quirk that exposes the test set as the datamodule's
validation set, and generates 20 runs with the epoch-844 FullSeq random-caption
model. Seeds 200--219 control both caption selection and diffusion noise.

Inputs: the sublibrary JSON ``pairs`` list, true CUSTOM138 validation event
cache/motion assets, the FullSeq config/checkpoint, CUSTOM138 normalization, and
root-predictor-v3/SMPL assets. The filtered set must contain at least one item.
Outputs: ``val_parallel_epoch=844_rootv3_run{00..19}.npz`` files mapping event
keys to float32 ``[T,135]`` rotroot135 at the dataset rate (normally 20 FPS),
with rot6d in ``0:132`` and reconstructed root XYZ in ``132:135``. Each NPZ has
a JSON sidecar containing run, seed, checkpoint, split, and per-sample text and
frame length. Generated root trajectories are smoothed with a 9-frame window.

Usage (dev node, CPU):
    cd /path/to/MotionLab
    python export_parallel_val_npz.py

Determinism: generation is stochastic, but each run's seed is BASE_SEED + run_id, fixed by
construction rather than exposed as --seed. BASE_SEED is deliberately offset from the seeds
used for the test split so validation and test runs never coincide. The seed is recorded in
the JSON sidecar.
"""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

MOTIONLAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = MOTIONLAB_ROOT.parent
DATASETS_ROOT  = WORKSPACE_ROOT / "datasets"
if str(DATASETS_ROOT) in sys.path:
    sys.path.remove(str(DATASETS_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))

from rfmotion.config import get_module_config          # noqa: E402
from rfmotion.data.get_data import get_datasets, get_collate_fn  # noqa: E402
from rfmotion.data.Custom138 import Custom138TextDataset  # noqa: E402
from rfmotion.models.get_model import get_model        # noqa: E402
from models.smpl_joint import SMPLJoint                # noqa: E402

from infer_custom138_examples import (                  # noqa: E402
    add_config_arguments,
    resolve_runtime_config,
    ROOT_PREDICTOR_V3_CKPT,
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
from export_custom138_testset_eval_npz import _feats_to_rotroot135  # noqa: E402

# ── constants ─────────────────────────────────────────────────────────────────
EXP_DIR   = MOTIONLAB_ROOT / "experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu"
CKPT_PATH = EXP_DIR / "checkpoints/fullseq_epoch=844.ckpt"
OUT_DIR   = EXP_DIR / "fullseq"
SUBLIB    = DATASETS_ROOT / "thesis/parallel_eval_sublibrary_raw30v3.json"

SMOOTH_WINDOW  = 9
SMOOTH_PASSES  = 1
BATCH_SIZE     = 15          # all 15 val pairs in one batch
N_RUNS         = 20
BASE_SEED      = 200         # seeds 200-219 (distinct from test-set seeds ~42+n)
DEVICE         = "cuda" if __import__("torch").cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and torch RNGs for one reproducible generation run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    """Parse the paths this export needs, defaulting to the previous constants.

    ``EXP_DIR``/``CKPT_PATH``/``OUT_DIR`` used to be read directly. The experiment
    directory is a symlink into a private workspace and does not resolve in a
    clone, so each is now an argument whose default is the old constant.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    p = argparse.ArgumentParser(description='Export EXP3 parallel val-split generations to eval-format npz.')
    p.add_argument("--experiment-dir", default=str(EXP_DIR),
                   help="Experiment directory searched for a config snapshot.")
    add_config_arguments(p, snapshot_pattern="config_*.yaml")
    p.add_argument("--checkpoint", default=str(CKPT_PATH), help="Generator checkpoint to load.")
    p.add_argument("--out-dir", default=str(OUT_DIR), help="Directory the npz/json go to.")
    return p.parse_args()


def main() -> None:
    """Load the fixed EXP3 assets and write 20 evaluator-ready NPZ/JSON runs."""
    args = parse_args()
    exp_dir   = Path(args.experiment_dir)
    ckpt_path = Path(args.checkpoint)
    out_dir   = Path(args.out_dir)
    # ── load target val motion IDs from sublib ────────────────────────────────
    sublib = json.loads(SUBLIB.read_text())
    val_ids: set[str] = {
        p["motion_id"] for p in sublib["pairs"] if p.get("split") == "val"
    }
    print(f"[export_parallel_val] val parallel pair IDs ({len(val_ids)}): {sorted(val_ids)}")

    device = torch.device(DEVICE)

    # ── load cfg ──────────────────────────────────────────────────────────────
    cfg = resolve_runtime_config(exp_dir, args.config, args.config_assets,
                                 snapshot_pattern="config_*.yaml")
    cfg.DATASET.CUSTOM138.USE_BOUNDARY_CONDITION = False   # pure-text model

    # ── build true val dataset (split="val") ─────────────────────────────────
    # NOTE: datamodule.val_dataset uses EVAL.SPLIT="test" (model config quirk),
    # so we bypass it and directly instantiate Custom138TextDataset with split="val".
    # This uses EVENT_CACHE_VAL → motion_event_cache_val.json → includes our 15 IDs.
    val_dataset = Custom138TextDataset(
        cfg=cfg,
        dataset_name="custom138",
        split_file="",   # ignored by constructor (del'd)
        split="val",
    )
    print(f"[export_parallel_val] true val_dataset size: {len(val_dataset)}")

    # filter to only the 15 target parallel pair IDs
    target_indices = [
        i for i, item in enumerate(val_dataset.items)
        if item.get("name", "") in val_ids
    ]
    print(f"[export_parallel_val] filtered to {len(target_indices)} items")
    if len(target_indices) == 0:
        raise RuntimeError("No matching items found — check motion ID format in val event cache.")
    for idx in target_indices:
        item = val_dataset.items[idx]
        print(f"  idx={idx:4d}  name={item['name']}  key={item['key']}  texts={len(item.get('texts',[]))}  text[:50]={item.get('text','')[:50]}")

    filtered_dataset = Subset(val_dataset, target_indices)

    # ── load model ────────────────────────────────────────────────────────────
    # Need datamodule for model instantiation (it provides nfeats, etc.)
    datasets_list = get_datasets(cfg)
    datamodule = datasets_list[0]
    model = get_model(cfg, datamodule)
    _load_checkpoint_into_model(model, ckpt_path)
    model = model.to(device).eval()
    print(f"[export_parallel_val] model loaded from {ckpt_path.name}")

    feature_mean = datamodule.mean.to(device=device, dtype=torch.float32)
    feature_std  = datamodule.std.to(device=device, dtype=torch.float32)

    # ── load root predictor v3 ────────────────────────────────────────────────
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
    print("[export_parallel_val] root predictor v3 loaded")

    collate_fn = get_collate_fn("custom138", phase="test")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 20 runs ───────────────────────────────────────────────────────────────
    t_start = datetime.now(timezone.utc)
    for run_id in range(N_RUNS):
        seed = BASE_SEED + run_id
        set_seed(seed)

        loader = DataLoader(
            filtered_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn,
        )

        results:  dict[str, np.ndarray] = {}
        metadata: dict[str, dict]       = {}

        for batch in loader:
            batch_gpu = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            with torch.no_grad():
                batch_result = generate_text_features_batch(model, batch_gpu, stage="demo")

            lengths = [int(x) for x in (
                batch["length"].tolist() if isinstance(batch["length"], torch.Tensor)
                else batch["length"]
            )]
            keys  = [str(k) for k in batch["key"]]
            texts = [str(t) for t in batch.get("text", [""] * len(keys))]

            for i, (key, length) in enumerate(zip(keys, lengths)):
                feat = batch_result["inpaint_features"][i, :length].to(
                    device=device, dtype=torch.float32
                )
                feat_smoothed, _ = smooth_temporal_features(feat, SMOOTH_WINDOW, SMOOTH_PASSES)
                _, root_traj, _ = reconstruct_root_predictor_trajectory_joints(
                    feat_smoothed, feature_mean, feature_std, smpl_model, root_predictor_runtime
                )
                rotroot135 = _feats_to_rotroot135(feat_smoothed, feature_mean, feature_std, root_traj)
                results[key] = rotroot135
                metadata[key] = {
                    "key": key,
                    "text": texts[i] if i < len(texts) else "",
                    "length": int(length),
                    "run_id": run_id,
                    "seed": seed,
                    "split": "val_parallel",
                }

        # save NPZ + sidecar JSON
        out_npz  = out_dir / f"val_parallel_epoch=844_rootv3_run{run_id:02d}.npz"
        out_json = out_npz.with_suffix(".json")
        np.savez(str(out_npz), **results)
        out_json.write_text(json.dumps({
            "metadata": {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "experiment_dir": str(EXP_DIR),
                "checkpoint": str(ckpt_path),
                "output_npz": str(out_npz),
                "split": "val_parallel",
                "seed": seed,
                "run_id": run_id,
                "num_samples": len(results),
            },
            "samples": metadata,
        }, ensure_ascii=False, indent=2))

        elapsed = (datetime.now(timezone.utc) - t_start).total_seconds()
        print(f"  [run {run_id:02d}] seed={seed}  {len(results)} samples  "
              f"elapsed={elapsed:.0f}s  → {out_npz.name}")

    total = (datetime.now(timezone.utc) - t_start).total_seconds()
    print(f"\n[export_parallel_val] done. {N_RUNS} runs in {total:.0f}s → {out_dir}")


if __name__ == "__main__":
    raise SystemExit(main())
