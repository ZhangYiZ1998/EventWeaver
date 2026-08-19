"""Compute Mean.npy and Std.npy for 242D custom training features.

Reads 16D single_motionnew features and keeps the 11D subset expected by Custom242.

242D = 22 joints * 11D:
  - 0:3   global 3D position/displacement
  - 6:12  6D rotation
  - 12:14 xz relative position

Stored cache segments originate with inclusive end semantics, while this script
passes the converted end directly to Python's half-open ``motion[start:end]``
slice. Statistics therefore preserve the current training crop convention.

Inputs: The raw-30-fps train event-cache JSON and float32-compatible motion16
    files shaped ``[T,>=22,16]``.
Outputs: Float32 ``Mean.npy`` and ``Std.npy``, each shaped ``[242]``, under
    ``motionlab/datasets/custom242``.

Example:
    python norm_stats/custom242/compute_stats.py
"""
import sys
import numpy as np
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]  # MotionLab/
DATASETS_ROOT = WORKSPACE.parent / "datasets"
sys.path.insert(0, str(DATASETS_ROOT))

from newproj.data.motion_event_cache import event_seg_to_frame_bounds, load_motion_event_cache  # noqa

EVENT_CACHE_TRAIN = DATASETS_ROOT / "animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_train.json"
MOTION_ROOT = DATASETS_ROOT / "HumanML3D/single_motionnew"
OUT_DIR = WORKSPACE / "datasets/custom242"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    """Aggregate all eligible train-event frames into CUSTOM242 statistics.

    Motion16 slices ``0:3``, ``6:12``, and ``12:14`` are concatenated per joint
    into 11 features, then flattened to float32 ``[frames,242]``. Events without
    text, valid two-index segments, or source motion files are skipped.

    Returns:
        None. Writes float32 ``Mean.npy`` and ``Std.npy`` arrays of shape 242.

    Raises:
        ValueError: If a loaded motion is not ``[T,>=22,16]``.
    """
    print(f"Loading event cache: {EVENT_CACHE_TRAIN}")
    payload = load_motion_event_cache(str(EVENT_CACHE_TRAIN), split="train")
    raw_items = list(dict(payload.get("items", {})).values())
    print(f"Total items: {len(raw_items)}")

    all_feats = []
    skipped = 0
    for item in raw_items:
        event = dict(item.get("event", {}) or {})
        text = str(event.get("local_text", "") or "").strip()
        if not text:
            skipped += 1
            continue
        seg = item.get("seg")
        if not isinstance(seg, (list, tuple)) or len(seg) != 2:
            skipped += 1
            continue
        name = str(item.get("name", ""))
        motion_path = MOTION_ROOT / f"{name}.npy"
        if not motion_path.is_file():
            skipped += 1
            continue
        motion = np.load(motion_path).astype(np.float32)
        if motion.ndim != 3 or motion.shape[1] < 22:
            raise ValueError(f"Expected motion shape (T,>=22,16), got {motion.shape} for {motion_path}")
        if motion.shape[2] != 16:
            raise ValueError(
                f"custom242 stats require single_motionnew 16D input, got {motion.shape} for {motion_path}"
            )
        start, end = event_seg_to_frame_bounds(seg, seg_scale=1)
        total = int(motion.shape[0])
        start = min(max(int(start), 0), max(total - 1, 0))
        end = min(max(int(end), start + 1), total)
        motion_crop = motion[start:end, :22, :16]
        # 242D: (T, 22, 3+6+2) -> (T, 242)
        feat = np.concatenate(
            [motion_crop[:, :, 0:3], motion_crop[:, :, 6:12], motion_crop[:, :, 12:14]], axis=-1
        )
        feat = feat.reshape(motion_crop.shape[0], 22 * 11)
        all_feats.append(feat)

    print(f"Loaded {len(all_feats)} clips, skipped {skipped}")
    all_feats_cat = np.concatenate(all_feats, axis=0)  # (N_total_frames, 242)
    print(f"Total frames: {all_feats_cat.shape}")

    mean242 = all_feats_cat.mean(axis=0).astype(np.float32)
    std242 = all_feats_cat.std(axis=0).astype(np.float32)
    print(f"Mean shape: {mean242.shape}, range: [{mean242.min():.4f}, {mean242.max():.4f}]")
    print(f"Std  shape: {std242.shape}, range: [{std242.min():.6f}, {std242.max():.4f}]")

    np.save(str(OUT_DIR / "Mean.npy"), mean242)
    np.save(str(OUT_DIR / "Std.npy"), std242)
    print(f"Saved Mean.npy and Std.npy to {OUT_DIR}")


if __name__ == "__main__":
    main()
