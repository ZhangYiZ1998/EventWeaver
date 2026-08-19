"""Extract paired text and motion embeddings from generated chain motions.

This command-line entry point is the embedding-export stage between chain motion
generation and retrieval/FID evaluation.  It reads a generation manifest and
per-record motion NPZ files, converts them to the selected 75D or 138D evaluator
feature layout, and runs a configured :class:`FlexibleTextMotionEvaluator`.

Inputs: A JSON manifest with a ``records`` list, generated NPZ files referenced by
    each record's ``out_npz``, a YAML evaluator config, a PyTorch checkpoint, and
    optional 75D normalization statistics stored as ``.npy`` arrays.
Outputs: An NPZ containing ``text_emb`` and ``motion_emb`` as ``float32[N, 512]``,
    plus object arrays ``names``, ``texts``, and ``npz_paths`` and ``int64[N]``
    frame ``lengths``.  An optional JSON file records paths, shapes, record count,
    device, evaluator kind, and permissive checkpoint-loading diagnostics.

Example:
    python datasets/event138_eval_pkg/lib/extract_chain_embeddings.py \
        --manifest path/to/chain_manifest.json \
        --evaluator_kind flexible138 \
        --config datasets/event138_eval_pkg/configs/flexible_eval_singleevent138_norm_flat_textdedup.yaml \
        --ckpt datasets/event138_eval_pkg/checkpoints/event138_singleevent/eventpair_eval.ckpt \
        --out_npz path/to/chain_embeddings.npz
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

THIS_DIR = Path(__file__).resolve().parent
DATASETS_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(DATASETS_ROOT) not in sys.path:
    sys.path.insert(0, str(DATASETS_ROOT))

from common.datautil import get_config
from common.rotation_conversions import rotation_6d_to_matrix, matrix_to_axis_angle
from evalutil.flexible_clip_evaluator import FlexibleTextMotionEvaluator
from models.smpl_joint import SMPLJoint


def resolve_device(device_arg: str) -> str:
    if device_arg == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device_arg


def build_model(config_path: Path, ckpt_path: Path, device: str):
    """Build an evaluator and load a checkpoint permissively.

    The YAML config is passed to ``FlexibleTextMotionEvaluator``.  Checkpoint
    tensors may be stored directly or below ``state_dict``; one leading
    ``evaluator.``, ``model.``, or ``module.`` prefix is removed before loading.
    ``strict=False`` is intentional so callers can inspect compatibility without
    rejecting checkpoints that contain extra training state or omit optional
    branches.

    Args:
        config_path: Path to the evaluator YAML configuration.
        ckpt_path: Path to a PyTorch checkpoint containing a state dictionary.
        device: Torch device string on which to place the constructed model.

    Returns:
        A pair ``(model, load_report)``.  ``model`` is in evaluation mode on
        ``device``.  ``load_report`` contains ``ckpt_loaded=True`` and lists of
        missing and unexpected state-dict keys.

    Raises:
        OSError: If the config or checkpoint cannot be read.
        RuntimeError: If a checkpoint tensor is incompatible with the model even
            under permissive loading.
    """
    cfg = get_config(str(config_path))
    model = FlexibleTextMotionEvaluator(cfg).to(device)
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in ('evaluator.', 'model.', 'module.'):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
                break
        cleaned[new_key] = value
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    model.eval()
    load_report = {
        'ckpt_loaded': True,
        'missing_keys': list(missing),
        'unexpected_keys': list(unexpected),
    }
    return model, load_report


def npz_to_eval138(npz_path: Path) -> tuple[str, np.ndarray]:
    """Convert a generated rotroot135 NPZ to the evaluator's 138D layout.

    Args:
        npz_path: NPZ containing ``rot_final`` as ``float[T, 22, 6]`` and
            ``root_pos`` as ``float[T, 3]``.  The optional ``text`` entry is
            flattened and its first value is used.

    Returns:
        A pair ``(text, features)``.  ``text`` is empty when no usable text value
        exists.  ``features`` is ``float32[T, 138]`` ordered as flattened joint
        rot6d ``[0:132]``, root XYZ position ``[132:135]``, and forward-difference
        root XYZ velocity ``[135:138]``.  Position units are inherited from the
        NPZ, velocity is position units per frame, and the final velocity is zero.

    Raises:
        KeyError: If ``rot_final`` or ``root_pos`` is absent.
        ValueError: If stored shapes cannot be concatenated into the 138D layout.

    Note:
        This conversion does not normalize or ALIGN_START the features; the
        caller must select a checkpoint/config compatible with the stored values.
    """
    arr = np.load(npz_path, allow_pickle=True)
    rot_final = arr['rot_final'].astype(np.float32)
    root_pos = arr['root_pos'].astype(np.float32)
    root_vel = np.zeros_like(root_pos, dtype=np.float32)
    if root_pos.shape[0] > 1:
        root_vel[:-1] = root_pos[1:] - root_pos[:-1]
        root_vel[-1] = 0.0
    feat138 = np.concatenate([
        rot_final.reshape(rot_final.shape[0], 22 * 6),
        root_pos,
        root_vel,
    ], axis=-1).astype(np.float32)
    text = ''
    if 'text' in arr.files:
        raw = np.asarray(arr['text'])
        if raw.size > 0:
            text = str(raw.reshape(-1)[0])
    return text, feat138


def build_alignment_rotation(root_rot6d: torch.Tensor) -> torch.Tensor:
    """Construct per-frame rotations that align root facing to the target plane.

    Args:
        root_rot6d: Floating tensor of shape ``[T, 6]`` containing continuous 6D
            root rotations on any torch device.

    Returns:
        Floating rotation matrices of shape ``[T, 3, 3]`` on the input device.
        Each matrix maps the current root frame to an upright target frame whose
        X axis is fixed and whose Z direction preserves the current vertical
        component and horizontal magnitude.

    Note:
        The sign correction keeps the constructed target Y axis non-negative.
        This is the orientation convention used by the legacy 75D feature path.
    """
    r_current = rotation_6d_to_matrix(root_rot6d)  # (T,3,3)
    xznorm = torch.norm(r_current[:, [0, 2], 2], dim=-1)
    target_z = torch.stack([
        torch.zeros_like(xznorm),
        r_current[:, 1, 2],
        xznorm,
    ], dim=-1)
    target_x = torch.zeros_like(target_z)
    target_x[:, 0] = 1.0
    target_y = torch.cross(target_z, target_x, dim=-1)
    flip_mask = target_y[:, 1] < 0
    target_y[flip_mask] = -target_y[flip_mask]
    target_z[flip_mask] = -target_z[flip_mask]
    r_target = torch.stack([target_x, target_y, target_z], dim=-1)
    r_align = torch.matmul(r_target, r_current.transpose(-1, -2))
    return r_align


def joints_to_eval75_from_root_rot(joints_xyz: np.ndarray, root_rot6d: np.ndarray) -> np.ndarray:
    """Assemble the legacy 75D evaluator features from joints and root rotation.

    Args:
        joints_xyz: Floating array of shape ``[T, J, 3]`` with ``J >= 22``.
            Coordinates retain the source spatial unit.
        root_rot6d: Floating array of shape ``[T, 6]`` in the same frame order.

    Returns:
        ``float32[T, 75]`` ordered as aligned root-relative XZ for joints 1--21
        (42 values), absolute Y for joints 1--21 (21), root rot6d (6), root XYZ
        position (3), and forward-difference root velocity (3).  Velocity is in
        source position units per frame and is zero in the final frame.

    Raises:
        RuntimeError: If tensor shapes are incompatible with the alignment or
            concatenation operations.
    """
    joints_t = torch.from_numpy(joints_xyz).float()
    root_rot_t = torch.from_numpy(root_rot6d).float()
    r_align = build_alignment_rotation(root_rot_t)
    rel_xyz = joints_t - joints_t[:, 0:1, :]
    aligned_xyz = torch.einsum('tij,tkj->tki', r_align, rel_xyz)
    aligned_xz = aligned_xyz[..., [0, 2]]
    root_joint = joints_t[:, 0, :]
    root_vel = torch.zeros_like(root_joint)
    if root_joint.shape[0] > 1:
        root_vel[:-1] = root_joint[1:] - root_joint[:-1]
        root_vel[-1] = 0.0
    feat75 = torch.cat([
        aligned_xz[:, 1:, :].reshape(joints_t.shape[0], 42),
        joints_t[:, 1:, 1],
        root_rot_t,
        root_joint,
        root_vel,
    ], dim=-1)
    return feat75.cpu().numpy().astype(np.float32)


def extract_75_from_single_motion_layout(frame_jd: np.ndarray) -> np.ndarray:
    """Select a 75D statistics vector from the stored single-motion layout.

    Args:
        frame_jd: Floating array with exact shape ``[52, 16]``.  For each joint,
            channels are position ``[0:3]``, velocity ``[3:6]``, rot6d ``[6:12]``,
            aligned relative XZ ``[12:14]``, and aligned XZ velocity ``[14:16]``.

    Returns:
        ``float32[75]`` in the same order produced by
        :func:`joints_to_eval75_from_root_rot`, using only the first 22 joints.

    Raises:
        ValueError: If ``frame_jd`` is not exactly ``[52, 16]``.
    """
    frame_jd = np.asarray(frame_jd, dtype=np.float32)
    if frame_jd.ndim != 2 or frame_jd.shape != (52, 16):
        raise ValueError(f"Expected stats layout (52,16), got {frame_jd.shape}")
    frame_jd = frame_jd[:22]
    non_root_xz = frame_jd[1:, 12:14].reshape(-1)
    non_root_y = frame_jd[1:, 1]
    root_rot6d = frame_jd[0, 6:12]
    root_pos = frame_jd[0, 0:3]
    root_vel = frame_jd[0, 3:6]
    return np.concatenate([non_root_xz, non_root_y, root_rot6d, root_pos, root_vel], axis=-1).astype(np.float32)


def load_feature_stats_75(mean_path: Path, std_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and project single-motion normalization statistics to 75D.

    Args:
        mean_path: ``.npy`` file containing a floating ``[52, 16]`` mean array.
        std_path: ``.npy`` file containing a floating ``[52, 16]`` standard-
            deviation array.

    Returns:
        ``(mean_75, std_75)`` as ``float32[75]`` arrays.  Standard deviations
        whose absolute value is below ``1e-8`` are replaced by ``1.0`` to avoid
        unstable division while leaving those feature channels unscaled.

    Raises:
        OSError: If either statistics file cannot be loaded.
        ValueError: If either stored array does not have shape ``[52, 16]``.
    """
    mean_raw = np.load(mean_path).astype(np.float32)
    std_raw = np.load(std_path).astype(np.float32)
    mean_75 = extract_75_from_single_motion_layout(mean_raw)
    std_75_raw = extract_75_from_single_motion_layout(std_raw)
    std_75 = np.where(np.abs(std_75_raw) < 1e-8, 1.0, std_75_raw).astype(np.float32)
    return mean_75, std_75


def npz_to_eval75(npz_path: Path, normalize_features: bool, mean_75: np.ndarray | None, std_75: np.ndarray | None) -> tuple[str, np.ndarray]:
    """Convert a generated motion NPZ to legacy 75D evaluator features.

    Args:
        npz_path: NPZ containing ``rot_final`` as ``float[T, 22, 6]`` and
            ``joints`` as ``float[T, J, 3]`` with ``J >= 22``.  Optional ``text``
            is flattened and its first value is used.
        normalize_features: Whether to apply elementwise z-score normalization.
        mean_75: Floating ``[75]`` mean, required when normalization is enabled.
        std_75: Floating ``[75]`` safe standard deviation, required when
            normalization is enabled.

    Returns:
        A pair ``(text, features)`` with text possibly empty and features as
        ``float32[T, 75]``.  The feature order and units before normalization are
        documented by :func:`joints_to_eval75_from_root_rot`.

    Raises:
        KeyError: If ``rot_final`` or ``joints`` is absent.
        ValueError: If normalization is requested without both statistics.
    """
    arr = np.load(npz_path, allow_pickle=True)
    rot_final = arr['rot_final'].astype(np.float32)
    joints = arr['joints'].astype(np.float32)
    text = ''
    if 'text' in arr.files:
        raw = np.asarray(arr['text'])
        if raw.size > 0:
            text = str(raw.reshape(-1)[0])
    feat75 = joints_to_eval75_from_root_rot(joints, rot_final[:, 0, :])
    if normalize_features:
        if mean_75 is None or std_75 is None:
            raise ValueError('mean_75/std_75 are required when normalize_features=True')
        feat75 = ((feat75 - mean_75) / std_75).astype(np.float32)
    return text, feat75


def load_manifest(manifest_path: Path) -> dict:
    """Load a chain-generation manifest from JSON.

    Args:
        manifest_path: UTF-8-compatible JSON file expected to contain a top-level
            object, normally with a ``records`` list.

    Returns:
        The decoded JSON object as a dictionary.

    Raises:
        OSError: If the file cannot be opened.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    with open(manifest_path, 'r') as f:
        return json.load(f)


def collect_records_from_manifest(manifest: dict, datasets_root: Path) -> list[dict]:
    """Resolve existing generated-motion records from a manifest.

    Args:
        manifest: Decoded manifest whose optional ``records`` list contains
            ``out_npz``, ``index``, ``name``, ``text``, and ``total_frames``.
        datasets_root: Base directory against which each ``out_npz`` path is
            resolved.

    Returns:
        Record dictionaries in manifest order.  Each result includes an absolute
        ``npz_path`` plus the copied metadata fields.  Entries without
        ``out_npz`` or whose resolved file does not exist are silently skipped.
    """
    records = []
    for rec in manifest.get('records', []):
        npz_rel = rec.get('out_npz')
        if not npz_rel:
            continue
        npz_path = datasets_root / npz_rel
        if not npz_path.is_file():
            continue
        records.append({
            'index': rec.get('index'),
            'name': rec.get('name'),
            'text': rec.get('text', ''),
            'npz_path': npz_path.resolve(),
            'total_frames': rec.get('total_frames'),
        })
    return records


def batched_encode(model, device: str, records: list[dict], evaluator_kind: str, batch_size: int, mean_75=None, std_75=None):
    """Convert manifest records and encode paired text and motion batches.

    Args:
        model: Evaluator exposing ``encode_text`` and ``encode_motion``.  Both
            methods must return L2-normalized embeddings of width 512.
        device: Torch device string used for padded motions and frame lengths.
        records: Record dictionaries containing ``npz_path`` and optional
            manifest ``text``.  Embedded NPZ text takes precedence; ``<empty>``
            is sent to the text encoder only when both sources are empty.
        evaluator_kind: ``flexible138``, ``flexible75``, or ``flexible75_norm``.
        batch_size: Positive number of records encoded per batch.
        mean_75: Optional floating ``[75]`` normalization mean.
        std_75: Optional floating ``[75]`` normalization standard deviation.

    Returns:
        ``(items, text_emb, motion_emb)`` where ``items`` augments records with
        ``text_final`` and a variable-length ``float32[T, D]`` feature array, and
        both embedding arrays are ``float32[N, 512]`` on CPU.  Empty input yields
        arrays of shape ``[0, 512]``.

    Raises:
        ValueError: If ``evaluator_kind`` is unsupported, normalized 75D stats are
            missing, or ``batch_size`` is zero.

    Note:
        ``motion_lens`` is measured in source frames before padding.  Padding is
        batch-first and the evaluator's valid-frame mask uses ``True`` for frames
        strictly before each length.
    """
    all_items = []
    for rec in records:
        if evaluator_kind == 'flexible138':
            text, feat = npz_to_eval138(rec['npz_path'])
        elif evaluator_kind in ('flexible75', 'flexible75_norm'):
            text, feat = npz_to_eval75(
                rec['npz_path'],
                normalize_features=(evaluator_kind == 'flexible75_norm'),
                mean_75=mean_75,
                std_75=std_75,
            )
        else:
            raise ValueError(f'Unsupported evaluator_kind: {evaluator_kind}')
        final_text = text if text else rec.get('text', '')
        all_items.append({**rec, 'text_final': final_text, 'feature': feat})

    text_emb_list = []
    motion_emb_list = []
    for start in range(0, len(all_items), batch_size):
        chunk = all_items[start:start+batch_size]
        texts = [item['text_final'] if item['text_final'] else '<empty>' for item in chunk]
        motions = [torch.from_numpy(item['feature']).float() for item in chunk]
        motion_lens = torch.tensor([m.shape[0] for m in motions], dtype=torch.long, device=device)
        padded = pad_sequence(motions, batch_first=True).to(device)
        with torch.no_grad():
            text_emb = model.encode_text(texts).detach().cpu().numpy()
            motion_emb = model.encode_motion(padded, motion_lens).detach().cpu().numpy()
        text_emb_list.append(text_emb)
        motion_emb_list.append(motion_emb)

    text_emb_all = np.concatenate(text_emb_list, axis=0) if text_emb_list else np.zeros((0, 512), dtype=np.float32)
    motion_emb_all = np.concatenate(motion_emb_list, axis=0) if motion_emb_list else np.zeros((0, 512), dtype=np.float32)
    return all_items, text_emb_all.astype(np.float32), motion_emb_all.astype(np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description='Batch extract text/motion embeddings from chain manifest outputs.')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--evaluator_kind', required=True, choices=['flexible138', 'flexible75', 'flexible75_norm'])
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--config', default='')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--max_records', type=int, default=0)
    parser.add_argument('--out_npz', required=True)
    parser.add_argument('--out_json', default='')
    parser.add_argument('--mean_path', default=str(DATASETS_ROOT / 'HumanML3D' / 'split_new' / 'mean.npy'))
    parser.add_argument('--std_path', default=str(DATASETS_ROOT / 'HumanML3D' / 'split_new' / 'std.npy'))
    return parser.parse_args()


def main():
    """Run the manifest-to-embedding export and write NPZ/JSON outputs.

    The output NPZ keys and dtypes are described in the module docstring.  Parent
    directories are created for both outputs.  When ``--out_json`` is omitted,
    the same summary object is still printed to stdout as indented JSON.
    """
    args = parse_args()
    device = resolve_device(args.device)
    manifest_path = Path(args.manifest).resolve()
    ckpt_path = Path(args.ckpt).resolve()
    if args.config:
        config_path = Path(args.config).resolve()
    else:
        if args.evaluator_kind == 'flexible138':
            config_path = (DATASETS_ROOT / 'configs' / 'flexible_eval_single.yaml').resolve()
        else:
            config_path = (DATASETS_ROOT / 'configs' / 'flexible_eval_single75.yaml').resolve()

    mean_75 = std_75 = None
    if args.evaluator_kind == 'flexible75_norm':
        mean_75, std_75 = load_feature_stats_75(Path(args.mean_path).resolve(), Path(args.std_path).resolve())

    model, load_report = build_model(config_path, ckpt_path, device)
    manifest = load_manifest(manifest_path)
    records = collect_records_from_manifest(manifest, DATASETS_ROOT)
    if args.max_records > 0:
        records = records[:args.max_records]

    items, text_emb, motion_emb = batched_encode(
        model=model,
        device=device,
        records=records,
        evaluator_kind=args.evaluator_kind,
        batch_size=args.batch_size,
        mean_75=mean_75,
        std_75=std_75,
    )

    out_npz = Path(args.out_npz).resolve()
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        text_emb=text_emb,
        motion_emb=motion_emb,
        names=np.array([item['name'] for item in items], dtype=object),
        texts=np.array([item['text_final'] for item in items], dtype=object),
        npz_paths=np.array([str(item['npz_path']) for item in items], dtype=object),
        lengths=np.array([item['feature'].shape[0] for item in items], dtype=np.int64),
    )

    summary = {
        'manifest': str(manifest_path),
        'evaluator_kind': args.evaluator_kind,
        'ckpt': str(ckpt_path),
        'config': str(config_path),
        'device': device,
        'num_records': len(items),
        'text_emb_shape': list(text_emb.shape),
        'motion_emb_shape': list(motion_emb.shape),
        'load_report': load_report,
        'output_npz': str(out_npz),
    }
    if args.out_json:
        out_json = Path(args.out_json).resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
