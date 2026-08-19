"""Export paired source/VAE-reconstruction joints for visual inspection.

This diagnostic corresponds to the reconstruction and root-recovery path in
``motionlab/infer_custom138_examples.py`` and the joint visualization performed
by ``motionlab/viz_npz.py``. The normal evaluation contract is
``{sample_key: float32[T, 135]}``, with 132 denormalized rot6d values and a
three-coordinate root position relative to frame 0.

This script deliberately deviates from that contract because it targets the
joint viewer: it stores ``<name>__gt`` and ``<name>__recon`` as
``float32[T, 22, 3]`` global joint arrays. Raw motion16 is reduced to normalized
136D (rot6d, root Y, root velocity); both branches reassemble normalized 138D,
recover X/Z with the shared root predictor, and run SMPL forward kinematics.
Only the reconstruction branch passes through MoLingo's VAE, isolating its
visible reconstruction effect under otherwise identical post-processing.

Example:
    python molingo/motionlab_adapters/vae_recon_to_npz.py --num 6
"""
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch

from molingo_decode_pipeline import MolingoDecodePipeline, save_joints_npz, MOLINGO_ROOT

sys.path.insert(0, str(MOLINGO_ROOT))
from mogen.data.custom138_dataset import Custom138VAEDataset, load_custom138_mean_std_136  # noqa: E402


def main():
    """Reconstruct selected split motions and write joints plus caption metadata.

    The first ``--num`` names from ``Custom138VAEDataset.name_list`` are read
    without that dataset's random crop. Each raw ``float32[T, 136]`` motion is
    normalized with the sliced CUSTOM138 statistics, optionally limited to
    ``--max_len`` frames, and sent through both the source and VAE round-trip
    branches of :class:`MolingoDecodePipeline`.

    Outputs:
        Writes ``--out`` as an NPZ mapping ``<name>__gt`` and
        ``<name>__recon`` to ``float32[T, 22, 3]`` global joints. Also writes
        ``<out_stem>.captions.json``, mapping each motion name to its first
        full-sequence caption.

    Raises:
        FileNotFoundError: If required checkpoints, statistics, data, or body
            model assets are unavailable.
        KeyError: If the VAE checkpoint lacks ``state_dict`` or a selected
            dataset record lacks its expected motion/text fields.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", default=str(MOLINGO_ROOT / "mogen/checkpoints/ms/vae_custom138_l2_2_32_1024_d3_kl_1e-05_cos_0.0/model/net_best_fid.ckpt"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--num", type=int, default=6)
    ap.add_argument("--max_len", type=int, default=300)
    ap.add_argument("--out", default=str(MOLINGO_ROOT / "mogen/checkpoints/ms/vae_recon_viz/results_recon_joints.npz"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = MolingoDecodePipeline(device=device, vae_ckpt=args.vae)
    print(f"pipeline ready (device={pipe.device})")

    mean, std = load_custom138_mean_std_136()
    from types import SimpleNamespace
    dset = Custom138VAEDataset(SimpleNamespace(max_motion_length=args.max_len, unit_length=pipe.ds_rate), split=args.split)
    names = dset.name_list[:args.num]

    key_to_joints = {}
    captions = {}
    for name in names:
        raw = dset.data_dict[name]["motion"][:args.max_len]      # (T,136) raw
        gt136 = torch.tensor((raw - mean) / std, dtype=torch.float32)
        gt_joints = pipe.features136_to_joints(gt136)
        recon136 = pipe.vae_reconstruct_features(gt136)
        recon_joints = pipe.features136_to_joints(recon136)
        key_to_joints[f"{name}__gt"] = gt_joints
        key_to_joints[f"{name}__recon"] = recon_joints
        captions[name] = dset.data_dict[name]["text"][0]
        print(f"  {name}: T={gt_joints.shape[0]}  gt{gt_joints.shape} recon{recon_joints.shape}")

    out = save_joints_npz(key_to_joints, args.out)
    Path(out).with_suffix(".captions.json").write_text(json.dumps(captions, ensure_ascii=False, indent=1))
    print(f"\nsaved {len(key_to_joints)} sequences -> {out}")
    print(f"keys e.g.: {list(key_to_joints)[:4]}")


if __name__ == "__main__":
    main()
