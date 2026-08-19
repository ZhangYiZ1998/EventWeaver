"""Generate a handful of example motions with a trained MARDM Stage2 model
and produce a joints npz for visual inspection via
common/event_processing/trainfile/tools/serve_motion12_npz_viewer.py.

Run (GPU node):
  python gen_mardm_demo.py \
    --cfg configs/config_mardm_custom138_text_fullseq_randsample_2gpu.yaml \
    --ckpt experiments/mardm/debug--mardm_custom138_text_fullseq_randsample_2gpu/checkpoints/epoch=509.ckpt \
    --out experiments/mardm/debug--mardm_custom138_text_fullseq_randsample_2gpu/demo_gen/results.npz

Determinism: MARDM generation is stochastic. By default the global RNGs are left unseeded,
which is how the reported comparison numbers were produced -- they are averaged over several
runs rather than taken from one seeded run. Pass --seed to make a single invocation
reproducible instead.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from mardm_decode_pipeline import MARDMDecodePipeline, save_joints_npz

DEMO_PROMPTS = [
    ("walk_forward", "a person walks forward", 100),
    ("wave_both_arms", "a person waves both arms above their head", 100),
    ("walk_then_sit", "a person walks forward and then sits down on the ground", 150),
    ("jump_up_down", "a person jumps up and down repeatedly", 100),
    ("kick_right_leg", "a person kicks forward with their right leg", 90),
    ("walk_circle", "a person walks in a circle", 130),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--cfg_scale", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None,
                    help="Seed the RNGs before generating. MARDM sampling is stochastic; "
                         "without this each run differs. Omit to keep the unseeded behaviour "
                         "the reported numbers were averaged over.")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    pipe = MARDMDecodePipeline(cfg_path=args.cfg, ckpt_path=args.ckpt)
    print(f"pipeline ready (device={pipe.device})")

    keys = [k for k, _, _ in DEMO_PROMPTS]
    texts = [t for _, t, _ in DEMO_PROMPTS]
    lengths = [l for _, _, l in DEMO_PROMPTS]

    joints_list = pipe.generate_joints(texts=texts, target_lengths=lengths,
                                        timesteps=args.timesteps, cfg_scale=args.cfg_scale)

    key_to_joints = {}
    captions = {}
    for key, text, joints in zip(keys, texts, joints_list):
        key_to_joints[key] = joints
        captions[key] = text
        finite = joints[joints == joints]  # filter out NaN for the sanity print
        print(f"  {key}: T={joints.shape[0]} text={text!r} "
              f"range=[{joints.min():.3f}, {joints.max():.3f}] any_nan={not (joints == joints).all()}")

    out = save_joints_npz(key_to_joints, args.out)
    Path(out).with_suffix(".captions.json").write_text(json.dumps(captions, ensure_ascii=False, indent=1))
    print(f"\nsaved {len(key_to_joints)} sequences -> {out}")


if __name__ == "__main__":
    main()
