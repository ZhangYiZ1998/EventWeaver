#!/usr/bin/env python3
"""Serve a local comparison viewer for GT plus multiple rotroot135 result banks.

The page supports two run-indexed banks, fixed single-run banks, and per-bank
checkboxes so only selected result versions are rendered.

Example:
    python common/event_processing/trainfile/tools/serve_rotroot135_compare.py \
        --motionlab_npz /path/to/results_rotroot135.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import torch

DATASETS_ROOT = Path(__file__).resolve().parents[4] / "datasets"
if str(DATASETS_ROOT) not in sys.path:
    sys.path.insert(0, str(DATASETS_ROOT))

from common.datautil import split_motion
from common.rawdatautil import get_config
from data.datasetutil import MotionNormalizer
from models.smpl_joint import SMPLJoint
from newproj.models.root_predictor import RootMotionPredictorV3
DEFAULT_EVENT_CACHE = "animation/newproj/motion_event_cache_raw30_v3_partassign6_20260513_oldmotionsplit/motion_event_cache_test.json"
DEFAULT_SINGLE_MOTION_DIR = "HumanML3D/single_motionnew"
DEFAULT_ROLLOUT_RUNS_DIR = "checkpoints/newproj/ab_chain_test_k4_broll_rollout_final_bs64"
DEFAULT_NOROLL_RUNS_DIR = "checkpoints/newproj/ab_chain_test_k4_broll_noroll_final_bs64"
DEFAULT_END2END_SINGLE_DIR = "checkpoints/newproj/ab_chain_test_k4_broll_end2end_best_bs64_single"
DEFAULT_MOTIONLAB_EXPORT_NPZ = ""
DEFAULT_MOTIONLAB_EXPORT_SCALE15_NPZ = "../motionlab/experiments/rfmotion_seperate/custom138_text_stage2_separated_allverbs_claim_epoch179_20260525_1601/exports/merged_last_test_rotroot135_rootsmooth_w9_p1_scale2_1p5.npz"
DEFAULT_ROOTPRED_CFG = "newproj/configs/root_predictor.yaml"
MOTIONLAB_TARGET_MAX_FRAMES = 196
CHAINS = [
    [0, 2, 5, 8, 11],
    [0, 1, 4, 7, 10],
    [0, 3, 6, 9, 12, 15],
    [9, 14, 17, 19, 21],
    [9, 13, 16, 18, 20],
]
CHAIN_COLORS = ["#2456a6", "#5d7fbd", "#18211f", "#d45113", "#117c72"]
PANEL_KEYS = ["gt", "noroll_b_rollout", "rollout_b_rollout", "end2end_b_rollout"]


def _resolve_path(path: str, *, must_exist: bool = False) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = DATASETS_ROOT / p
    p = p.resolve()
    if must_exist and not p.exists():
        raise FileNotFoundError(str(p))
    return p


def _read_json(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _load_event_items(path: Optional[Path], split: str) -> Dict[str, Dict[str, Any]]:
    data = _read_json(path)
    items = data.get("items", data)
    if not isinstance(items, dict):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in items.items():
        if not isinstance(v, dict):
            continue
        split_v = str(v.get("split", split)).strip()
        if split and split_v != str(split):
            continue
        out[str(k)] = dict(v)
    return out


def _parse_event_key(key: str) -> Tuple[str, str, List[int]]:
    parts = str(key).split("|")
    verb = parts[0] if parts else ""
    name = parts[1] if len(parts) > 1 else ""
    seg: List[int] = []
    if len(parts) >= 4:
        try:
            seg = [int(parts[2]), int(parts[3])]
        except Exception:
            seg = []
    return verb, name, seg


def _seg_length(seg: Any) -> int:
    if isinstance(seg, (list, tuple)) and len(seg) >= 2:
        try:
            return max(1, int(seg[1]) - int(seg[0]))
        except Exception:
            return 1
    return 1


def _crop_bounds(seg: Any, total_len: int) -> Tuple[int, int]:
    if not isinstance(seg, (list, tuple)) or len(seg) < 2:
        return 0, max(1, int(total_len))
    try:
        s0 = max(0, min(int(total_len) - 1, int(seg[0])))
        s1 = max(s0 + 1, min(int(total_len), int(seg[1])))
        s1 = min(s1, s0 + MOTIONLAB_TARGET_MAX_FRAMES)
        return s0, s1
    except Exception:
        s0 = max(0, min(int(total_len) - 1, int(seg[0])))
        s1 = max(s0 + 1, min(int(total_len), int(seg[1])))
        s1 = min(s1, s0 + MOTIONLAB_TARGET_MAX_FRAMES)
        return s0, s1


def _event_texts(item: Dict[str, Any]) -> Tuple[str, str, str, List[str]]:
    event = item.get("event", {}) if isinstance(item, dict) else {}
    if not isinstance(event, dict):
        event = {}
    local_text = str(event.get("local_text", "") or item.get("caption", "") or "")
    modifier_text = str(event.get("modifier_text", "") or "")
    caption = str(item.get("caption", "") or "")
    parts_hint = event.get("parts_hint", [])
    if not isinstance(parts_hint, list):
        parts_hint = []
    return local_text, modifier_text, caption, [str(x) for x in parts_hint]


def _unpack_rotroot135(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 135:
        raise ValueError(f"Expected [T,135], got {tuple(arr.shape)}")
    rot = arr[:, : 22 * 6].reshape(arr.shape[0], 22, 6)
    root = arr[:, 22 * 6 : 22 * 6 + 3]
    return rot, root


def _pack_rotroot135(rot: np.ndarray, root: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot, dtype=np.float32)
    root = np.asarray(root, dtype=np.float32)
    if rot.ndim != 3 or rot.shape[1:] != (22, 6):
        raise ValueError(f"Expected rot [T,22,6], got {tuple(rot.shape)}")
    if root.ndim != 2 or root.shape != (rot.shape[0], 3):
        raise ValueError(f"Expected root [T,3], got {tuple(root.shape)} for T={rot.shape[0]}")
    return np.concatenate([rot.reshape(rot.shape[0], 22 * 6), root], axis=-1).astype(np.float32, copy=False)


def _strip_module_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    if not any(str(k).startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k[7:] if str(k).startswith("module.") else k: v for k, v in state_dict.items()}


class RootPredictorV3Runtime:
    def __init__(
        self,
        *,
        root_ckpt: Path,
        root_cfg: Path,
        device: str,
        init_mode: str,
        preserve_source_y: bool,
        human_mean_path: Optional[Path] = None,
        human_std_path: Optional[Path] = None,
        human_stats_mode: str = 'default',
    ):
        self.root_ckpt = root_ckpt
        self.root_cfg = root_cfg
        self.device = torch.device(device)
        self.init_mode = str(init_mode)
        self.preserve_source_y = bool(preserve_source_y)
        self.human_mean_path = human_mean_path
        self.human_std_path = human_std_path
        self.human_stats_mode = str(human_stats_mode)
        if (self.human_mean_path is None) != (self.human_std_path is None):
            raise ValueError('human_mean_path and human_std_path must be provided together.')

        cfg = get_config(str(root_cfg), merge=False)
        model_cfg = cfg.MODEL
        if self.human_mean_path is not None:
            self.motion_normer = MotionNormalizer(
                'human3d',
                mean_path=str(self.human_mean_path),
                std_path=str(self.human_std_path),
            )
        else:
            self.motion_normer = MotionNormalizer('human3d')
        self.net = RootMotionPredictorV3(
            d_model=int(model_cfg.D_MODEL),
            n_heads=int(model_cfg.N_HEADS),
            n_layers=int(model_cfg.N_LAYERS),
            d_ff=int(model_cfg.D_FF),
            dropout=float(model_cfg.DROPOUT),
            root_vel_is_normalized=bool(model_cfg.ROOT_VEL_IS_NORMALIZED),
            include_root_rot6d_input=bool(model_cfg.INCLUDE_ROOT_ROT6D_INPUT),
            contact_y_th=float(model_cfg.CONTACT_Y_TH),
            contact_v_th=float(model_cfg.CONTACT_V_TH),
            contact_tau_y=float(model_cfg.CONTACT_TAU_Y),
            contact_tau_v=float(model_cfg.CONTACT_TAU_V),
            foot_loss_floor=float(model_cfg.FOOT_LOSS_FLOOR),
            smpl_model_path=str(model_cfg.SMPL_MODEL_PATH),
        ).to(self.device)
        self.net.eval()

        ckpt = torch.load(str(root_ckpt), map_location="cpu")
        state = ckpt.get("state_dict", ckpt)
        if not isinstance(state, dict):
            raise ValueError(f"Invalid root predictor checkpoint format: {root_ckpt}")
        state = _strip_module_prefix(state)
        if any(str(k).startswith("net.") for k in state.keys()):
            state = {k[len("net.") :]: v for k, v in state.items() if str(k).startswith("net.")}
        matched = len(set(state.keys()) & set(self.net.state_dict().keys()))
        missing, unexpected = self.net.load_state_dict(state, strict=False)
        if matched <= 0:
            raise RuntimeError(f"No matched keys when loading root predictor checkpoint: {root_ckpt}")
        print(
            f"[rr135-compare] root predictor load: ckpt={root_ckpt} matched={matched} "
            f"missing={len(missing)} unexpected={len(unexpected)} device={self.device} "
            f"human_stats_mode={self.human_stats_mode} human_mean={self.human_mean_path or 'default'}",
            flush=True,
        )

    def _normalize_rot6d(self, rot: np.ndarray) -> torch.Tensor:
        rot_t = torch.from_numpy(np.asarray(rot, dtype=np.float32)).to(device=self.device)
        mean = self.motion_normer.motion_mean.to(device=self.device, dtype=rot_t.dtype)[:, 6:12]
        std = self.motion_normer.motion_std.to(device=self.device, dtype=rot_t.dtype)[:, 6:12].clamp_min(1e-8)
        return (rot_t - mean.unsqueeze(0)) / std.unsqueeze(0)

    def predict_rotroot135(self, arr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        rot_raw, root_src = _unpack_rotroot135(arr)
        t0 = time.perf_counter()
        with torch.no_grad():
            rot_norm = self._normalize_rot6d(rot_raw)
            motion_norm = torch.zeros((1, rot_norm.shape[0], 22, 12), device=self.device, dtype=rot_norm.dtype)
            motion_norm[0, :, :, 6:12] = rot_norm
            spine_rot6d, leg_rot6d, root_rot6d = RootMotionPredictorV3.extract_inputs_from_motion_norm(motion_norm)
            key_padding_mask = torch.ones((1, rot_norm.shape[0]), device=self.device, dtype=torch.bool)
            if self.init_mode == "source_first":
                init_root_pos = torch.from_numpy(np.asarray(root_src[0], dtype=np.float32)).to(device=self.device, dtype=rot_norm.dtype).view(1, 3)
            else:
                init_root_pos = torch.zeros((1, 3), device=self.device, dtype=rot_norm.dtype)
            pred = self.net(
                leg_rot6d=leg_rot6d,
                spine_rot6d=spine_rot6d,
                root_rot6d=root_rot6d,
                key_padding_mask=key_padding_mask,
                init_root_pos=init_root_pos,
            )
            pred_root = pred["root_pos"][0].detach().cpu().numpy().astype(np.float32, copy=False)
        if self.preserve_source_y:
            pred_root = pred_root.copy()
            pred_root[:, 1] = root_src[:, 1]
        elapsed_ms = float((time.perf_counter() - t0) * 1000.0)
        pred_arr = _pack_rotroot135(rot_raw, pred_root)
        return pred_arr, {
            "predict_ms": elapsed_ms,
            "frames": int(rot_raw.shape[0]),
            "device": str(self.device),
            "init_mode": self.init_mode,
            "preserve_source_y": bool(self.preserve_source_y),
            "human_stats_mode": self.human_stats_mode,
            "human_mean_file": self.human_mean_path.name if self.human_mean_path is not None else '',
        }


class MultiRunCompareBank:
    def __init__(self, base_dir: Path, label: str, short_label: str, default_visible: bool = False):
        self.base_dir = base_dir
        self.label = label
        self.short_label = short_label
        self.kind = 'multi'
        self.default_visible = bool(default_visible)
        self._npz_cache: Dict[str, Any] = {}
        self._joints_cache: Dict[Tuple[str, str], np.ndarray] = {}
        self._score_cache: Dict[str, Dict[str, Any]] = {}
        self.runs = self._discover_runs()
        if not self.runs:
            raise FileNotFoundError(f"No runs found under {self.base_dir}")

    def _discover_runs(self) -> List[str]:
        runs = []
        for d in sorted(self.base_dir.glob('run_*')):
            if (d / 'results_b_rollout_rotroot135.npz').exists():
                runs.append(d.name)
        return runs

    def _npz_for_run(self, run: str):
        if run not in self._npz_cache:
            path = self.base_dir / run / 'results_b_rollout_rotroot135.npz'
            self._npz_cache[run] = np.load(path, allow_pickle=False)
        return self._npz_cache[run]

    def keys_for_run(self, run: str) -> List[str]:
        return list(self._npz_for_run(run).files)

    def score_json_for_run(self, run: str) -> Dict[str, Any]:
        if run not in self._score_cache:
            path = self.base_dir / run / 'candidate_scores_by_event.json'
            self._score_cache[run] = _read_json(path)
        return self._score_cache[run]

    def sample_arr(self, run: str, key: str) -> np.ndarray:
        return np.asarray(self._npz_for_run(run)[key], dtype=np.float32)

    def sample_joints(self, run: str, key: str, smpl_model: SMPLJoint) -> np.ndarray:
        ck = (run, key)
        cached = self._joints_cache.get(ck)
        if cached is not None:
            return cached
        arr = self.sample_arr(run, key)
        rot, root = _unpack_rotroot135(arr)
        root_t = torch.from_numpy(root).unsqueeze(0)
        rot_t = torch.from_numpy(rot).unsqueeze(0)
        d18 = split_motion(root_t, rot_t, smpl_model, 22)
        joints = np.asarray(d18[0, :, :, :3], dtype=np.float32)
        joints = np.nan_to_num(joints, nan=0.0, posinf=0.0, neginf=0.0)
        self._joints_cache[ck] = joints
        return joints


class SingleRunCompareBank:
    def __init__(
        self,
        path: Path,
        label: str,
        short_label: str,
        *,
        score_json_path: Optional[Path] = None,
        default_visible: bool = False,
    ):
        if path.is_dir():
            self.base_dir = path
            self.npz_path = self.base_dir / 'results_b_rollout_rotroot135.npz'
            self.score_path = score_json_path if score_json_path is not None else self.base_dir / 'candidate_scores_by_event.json'
        else:
            self.npz_path = path
            self.base_dir = path.parent
            self.score_path = score_json_path if score_json_path is not None else self.base_dir / 'candidate_scores_by_event.json'
        self.label = label
        self.short_label = short_label
        self.kind = 'single'
        self.default_visible = bool(default_visible)
        self._npz_cache = None
        self._joints_cache: Dict[str, np.ndarray] = {}
        self._score_cache: Optional[Dict[str, Any]] = None
        if not self.npz_path.exists():
            raise FileNotFoundError(str(self.npz_path))

    def _npz(self):
        if self._npz_cache is None:
            self._npz_cache = np.load(self.npz_path, allow_pickle=False)
        return self._npz_cache

    def keys(self) -> List[str]:
        return list(self._npz().files)

    def score_json(self) -> Dict[str, Any]:
        if self._score_cache is None:
            self._score_cache = _read_json(self.score_path)
        return self._score_cache

    def sample_arr(self, key: str) -> np.ndarray:
        return np.asarray(self._npz()[key], dtype=np.float32)

    def sample_joints(self, key: str, smpl_model: SMPLJoint) -> np.ndarray:
        cached = self._joints_cache.get(key)
        if cached is not None:
            return cached
        arr = self.sample_arr(key)
        rot, root = _unpack_rotroot135(arr)
        root_t = torch.from_numpy(root).unsqueeze(0)
        rot_t = torch.from_numpy(rot).unsqueeze(0)
        d18 = split_motion(root_t, rot_t, smpl_model, 22)
        joints = np.asarray(d18[0, :, :, :3], dtype=np.float32)
        joints = np.nan_to_num(joints, nan=0.0, posinf=0.0, neginf=0.0)
        self._joints_cache[key] = joints
        return joints


class RootPredictorDerivedSingleRunBank:
    def __init__(
        self,
        source_bank: SingleRunCompareBank,
        predictor: RootPredictorV3Runtime,
        label: str,
        short_label: str,
        *,
        default_visible: bool = False,
    ):
        self.source_bank = source_bank
        self.predictor = predictor
        self.label = label
        self.short_label = short_label
        self.kind = 'single'
        self.base_dir = source_bank.base_dir
        self.default_visible = bool(default_visible)
        self._arr_cache: Dict[str, np.ndarray] = {}
        self._joints_cache: Dict[str, np.ndarray] = {}
        self._meta_cache: Dict[str, Dict[str, Any]] = {}

    def keys(self) -> List[str]:
        return self.source_bank.keys()

    def score_json(self) -> Dict[str, Any]:
        return self.source_bank.score_json()

    def sample_meta(self, key: str) -> Dict[str, Any]:
        return dict(self._meta_cache.get(key, {}) or {})

    def sample_arr(self, key: str) -> np.ndarray:
        cached = self._arr_cache.get(key)
        if cached is not None:
            return cached
        pred_arr, meta = self.predictor.predict_rotroot135(self.source_bank.sample_arr(key))
        self._arr_cache[key] = pred_arr
        self._meta_cache[key] = meta
        return pred_arr

    def sample_joints(self, key: str, smpl_model: SMPLJoint) -> np.ndarray:
        cached = self._joints_cache.get(key)
        if cached is not None:
            return cached
        arr = self.sample_arr(key)
        rot, root = _unpack_rotroot135(arr)
        root_t = torch.from_numpy(root).unsqueeze(0)
        rot_t = torch.from_numpy(rot).unsqueeze(0)
        d18 = split_motion(root_t, rot_t, smpl_model, 22)
        joints = np.asarray(d18[0, :, :, :3], dtype=np.float32)
        joints = np.nan_to_num(joints, nan=0.0, posinf=0.0, neginf=0.0)
        self._joints_cache[key] = joints
        return joints


class RootPredictorDerivedMultiRunBank:
    def __init__(
        self,
        source_bank: MultiRunCompareBank,
        predictor: RootPredictorV3Runtime,
        label: str,
        short_label: str,
        *,
        default_visible: bool = False,
    ):
        self.source_bank = source_bank
        self.predictor = predictor
        self.label = label
        self.short_label = short_label
        self.kind = 'multi'
        self.base_dir = source_bank.base_dir
        self.default_visible = bool(default_visible)
        self.runs = list(source_bank.runs)
        self._arr_cache: Dict[Tuple[str, str], np.ndarray] = {}
        self._joints_cache: Dict[Tuple[str, str], np.ndarray] = {}
        self._meta_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def keys_for_run(self, run: str) -> List[str]:
        return self.source_bank.keys_for_run(run)

    def score_json_for_run(self, run: str) -> Dict[str, Any]:
        return self.source_bank.score_json_for_run(run)

    def sample_meta(self, run: str, key: str) -> Dict[str, Any]:
        return dict(self._meta_cache.get((run, key), {}) or {})

    def sample_arr(self, run: str, key: str) -> np.ndarray:
        ck = (run, key)
        cached = self._arr_cache.get(ck)
        if cached is not None:
            return cached
        pred_arr, meta = self.predictor.predict_rotroot135(self.source_bank.sample_arr(run, key))
        self._arr_cache[ck] = pred_arr
        self._meta_cache[ck] = meta
        return pred_arr

    def sample_joints(self, run: str, key: str, smpl_model: SMPLJoint) -> np.ndarray:
        ck = (run, key)
        cached = self._joints_cache.get(ck)
        if cached is not None:
            return cached
        arr = self.sample_arr(run, key)
        rot, root = _unpack_rotroot135(arr)
        root_t = torch.from_numpy(root).unsqueeze(0)
        rot_t = torch.from_numpy(rot).unsqueeze(0)
        d18 = split_motion(root_t, rot_t, smpl_model, 22)
        joints = np.asarray(d18[0, :, :, :3], dtype=np.float32)
        joints = np.nan_to_num(joints, nan=0.0, posinf=0.0, neginf=0.0)
        self._joints_cache[ck] = joints
        return joints


class GTBank:
    def __init__(self, event_items: Dict[str, Dict[str, Any]], motion_dir: Path, label: str):
        self.event_items = event_items
        self.motion_dir = motion_dir
        self.label = label
        self.cache: Dict[str, np.ndarray] = {}

    def sample_joints(self, key: str, smpl_model: SMPLJoint) -> np.ndarray:
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        item = dict(self.event_items.get(key, {}) or {})
        name = str(item.get("name", "") or "")
        seg = item.get("seg", None)
        if not name:
            raise KeyError(f"Missing motion name for event {key}")
        if not isinstance(seg, (list, tuple)) or len(seg) < 2:
            raise ValueError(f"Invalid seg for event {key}: {seg!r}")
        path = self.motion_dir / f"{name}.npy"
        if not path.exists():
            raise FileNotFoundError(f"GT motion not found: {path}")
        file = np.load(path, allow_pickle=True)
        file = np.asarray(file[:, :22, :], dtype=np.float32)
        total = int(file.shape[0])
        s0, s1 = _crop_bounds(seg, total)
        s0 = max(0, min(total - 1, int(s0)))
        s1 = max(s0 + 1, min(total, int(s1)))
        crop = file[s0:s1].copy()
        root = torch.from_numpy(np.asarray(crop[:, 0, :3], dtype=np.float32)).unsqueeze(0)
        rot = torch.from_numpy(np.asarray(crop[:, :, 6:12], dtype=np.float32)).unsqueeze(0)
        d18 = split_motion(root, rot, smpl_model, 22)
        joints = np.asarray(d18[0, :, :, :3], dtype=np.float32)
        joints = np.nan_to_num(joints, nan=0.0, posinf=0.0, neginf=0.0)
        self.cache[key] = joints
        return joints


class CompareApp:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.event_items = _load_event_items(_resolve_path(args.event_cache, must_exist=False), args.event_split)
        self._smpl_model: Optional[SMPLJoint] = None
        self.gt = GTBank(self.event_items, _resolve_path(args.single_motion_dir, must_exist=True), "GT")
        self.banks: Dict[str, Any] = {
            'noroll_b_rollout': MultiRunCompareBank(
                _resolve_path(args.noroll_runs_dir, must_exist=True),
                args.noroll_label,
                'NR',
            ),
            'rollout_b_rollout': MultiRunCompareBank(
                _resolve_path(args.rollout_runs_dir, must_exist=True),
                args.rollout_label,
                'RO',
            ),
            'end2end_b_rollout': SingleRunCompareBank(
                _resolve_path(args.end2end_single_dir, must_exist=True),
                args.end2end_label,
                'E2E',
            ),
        }
        motionlab_npz = _resolve_path(args.motionlab_npz, must_exist=False) if str(args.motionlab_npz or '').strip() else None
        if motionlab_npz is not None and motionlab_npz.exists():
            self.banks['motionlab_stage2_refine'] = SingleRunCompareBank(
                motionlab_npz,
                args.motionlab_label,
                'ML2.5',
                default_visible=bool(args.motionlab_default_visible),
            )
        elif motionlab_npz is not None:
            print(f'[rr135-compare] warning: motionlab_npz not found: {motionlab_npz}', flush=True)
        motionlab_scale15_npz = _resolve_path(args.motionlab_scale15_npz, must_exist=False) if str(args.motionlab_scale15_npz or '').strip() else None
        if motionlab_scale15_npz is not None and motionlab_scale15_npz.exists():
            self.banks['motionlab_stage2_refine_scale15'] = SingleRunCompareBank(
                motionlab_scale15_npz,
                args.motionlab_scale15_label,
                'ML1.5',
                default_visible=True,
            )
        elif motionlab_scale15_npz is not None:
            print(f'[rr135-compare] warning: motionlab_scale15_npz not found: {motionlab_scale15_npz}', flush=True)
        rootpred_source_keys = [str(x).strip() for x in list(args.rootpred_source_bank or []) if str(x).strip()]
        if str(args.rootpred_ckpt or '').strip() and rootpred_source_keys:
            rootpred_ckpt = _resolve_path(args.rootpred_ckpt, must_exist=True)
            rootpred_human_mean = _resolve_path(args.rootpred_human_mean, must_exist=True) if str(args.rootpred_human_mean or '').strip() else None
            rootpred_human_std = _resolve_path(args.rootpred_human_std, must_exist=True) if str(args.rootpred_human_std or '').strip() else None
            if (rootpred_human_mean is None) != (rootpred_human_std is None):
                raise ValueError('rootpred_human_mean and rootpred_human_std must be provided together.')
            rootpred_human_stats_mode = 'default'
            if rootpred_human_mean is None and 'legacy16' in str(rootpred_ckpt).lower():
                auto_mean = _resolve_path('HumanML3D/mean_b_legacy16.npy', must_exist=False)
                auto_std = _resolve_path('HumanML3D/std_b_legacy16.npy', must_exist=False)
                if auto_mean.exists() and auto_std.exists():
                    rootpred_human_mean = auto_mean
                    rootpred_human_std = auto_std
                    rootpred_human_stats_mode = 'auto-legacy16'
            predictor = RootPredictorV3Runtime(
                root_ckpt=rootpred_ckpt,
                root_cfg=_resolve_path(args.rootpred_cfg, must_exist=True),
                device=str(args.rootpred_device),
                init_mode=str(args.rootpred_init_mode),
                preserve_source_y=bool(args.rootpred_preserve_source_y),
                human_mean_path=rootpred_human_mean,
                human_std_path=rootpred_human_std,
                human_stats_mode=rootpred_human_stats_mode,
            )
            for source_key in rootpred_source_keys:
                source_bank = self.banks.get(source_key)
                if source_bank is None:
                    print(f'[rr135-compare] warning: rootpred source bank not found: {source_key}', flush=True)
                    continue
                derived_key = f'{source_key}_rootpred'
                label = f'{source_bank.label} + root predictor'
                short_label = f'{getattr(source_bank, "short_label", source_key)}+RP'
                if str(getattr(source_bank, 'kind', 'single')) == 'multi':
                    self.banks[derived_key] = RootPredictorDerivedMultiRunBank(
                        source_bank,
                        predictor,
                        label,
                        short_label,
                        default_visible=bool(args.rootpred_default_visible),
                    )
                else:
                    self.banks[derived_key] = RootPredictorDerivedSingleRunBank(
                        source_bank,
                        predictor,
                        label,
                        short_label,
                        default_visible=bool(args.rootpred_default_visible),
                    )
                print(f'[rr135-compare] rootpred bank added: {derived_key} <- {source_key}', flush=True)
        multi_banks = {k: b for k, b in self.banks.items() if str(getattr(b, 'kind', 'single')) == 'multi'}
        shared_runs = None
        for bank in multi_banks.values():
            bank_runs = set(bank.runs)
            shared_runs = bank_runs if shared_runs is None else (shared_runs & bank_runs)
        shared_runs = sorted(shared_runs or [])
        if not shared_runs:
            raise RuntimeError('No shared runs between noroll and rollout banks')
        self.runs = shared_runs
        self.default_run = args.default_run if args.default_run in self.runs else self.runs[0]
        shared = None
        for bank in self.banks.values():
            if str(getattr(bank, 'kind', 'single')) == 'multi':
                ks = set(bank.keys_for_run(self.default_run))
            else:
                ks = set(bank.keys())
            shared = ks if shared is None else (shared & ks)
        self.keys = sorted(shared)
        self._base_rows = self._build_base_rows()
        self.rows = self._annotate_rows_for_run(self.default_run, self._base_rows)
        self.verbs = sorted({r['verb'] for r in self._base_rows if r['verb']})
        self.verb_counts = Counter(r['verb'] for r in self._base_rows if r['verb'])
        self.default_visible_bank_keys = [k for k, b in self.banks.items() if bool(getattr(b, 'default_visible', False))]
        if not self.default_visible_bank_keys and self.banks:
            self.default_visible_bank_keys = [next(iter(self.banks))]

    @property
    def smpl_model(self) -> SMPLJoint:
        if self._smpl_model is None:
            self._smpl_model = SMPLJoint("models/SMPLX_NEUTRAL.npz")
        return self._smpl_model

    def _build_base_rows(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for key in self.keys:
            verb, name, seg_from_key = _parse_event_key(key)
            item = dict(self.event_items.get(key, {}) or {})
            seg = item.get('seg', seg_from_key)
            if not name:
                name = str(item.get('name', ''))
            crop_bounds = list(seg) if isinstance(seg, (list, tuple)) else []
            crop_len = _seg_length(seg)
            if not verb:
                event = item.get('event', {}) if isinstance(item.get('event', {}), dict) else {}
                verb = str(event.get('verb', ''))
            local_text, modifier_text, caption, parts_hint = _event_texts(item)
            rows.append({
                'key': key,
                'verb': str(verb),
                'name': str(name),
                'seg': list(seg) if isinstance(seg, (list, tuple)) else [],
                'crop': crop_bounds,
                'length': int(crop_len),
                'local_text': local_text,
                'modifier_text': modifier_text,
                'caption': caption,
                'parts_hint': parts_hint,
                'bank_scores': {},
                'k_candidates': 0,
            })
        rows.sort(key=lambda r: (r['verb'], r['key']))
        return rows

    def _annotate_rows_for_run(self, run: str, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        score_maps: Dict[str, Dict[str, Any]] = {}
        for bank_key, bank in self.banks.items():
            if str(getattr(bank, 'kind', 'single')) == 'multi':
                score_maps[bank_key] = bank.score_json_for_run(run)
            else:
                score_maps[bank_key] = bank.score_json()
        out: List[Dict[str, Any]] = []
        for base in rows:
            key = base['key']
            row = dict(base)
            bank_scores: Dict[str, Dict[str, Any]] = {}
            max_k = 0
            for bank_key, score_map in score_maps.items():
                score = dict(score_map.get(key, {}) or {})
                bank_scores[bank_key] = {
                    'selected_score_prob': score.get('selected_score_prob', None),
                    'selected_candidate_index': score.get('selected_candidate_index', None),
                    'k_candidates': int(score.get('k_candidates', 0) or 0),
                }
                max_k = max(max_k, int(bank_scores[bank_key]['k_candidates']))
            row['bank_scores'] = bank_scores
            row['k_candidates'] = max_k
            out.append(row)
        return out

    def info(self) -> Dict[str, Any]:
        bank_list = [
            {
                'key': key,
                'label': bank.label,
                'short_label': getattr(bank, 'short_label', key),
                'kind': str(getattr(bank, 'kind', 'single')),
                'default_visible': key in self.default_visible_bank_keys,
                'base_dir': str(bank.base_dir),
            }
            for key, bank in self.banks.items()
        ]
        return {
            'event_cache': str(_resolve_path(self.args.event_cache, must_exist=False)),
            'count': len(self._base_rows),
            'verbs': len(self.verbs),
            'runs': self.runs,
            'default_run': self.default_run,
            'banks': {b['key']: {'label': b['label'], 'short_label': b['short_label'], 'kind': b['kind'], 'base_dir': b['base_dir']} for b in bank_list},
            'bank_list': bank_list,
            'default_visible_bank_keys': list(self.default_visible_bank_keys),
        }

    def list_rows(self, params: Dict[str, List[str]]) -> Dict[str, Any]:
        verb = (params.get('verb', [''])[0] or '').strip()
        q = (params.get('q', [''])[0] or '').strip().lower()
        run = (params.get('run', [self.default_run])[0] or self.default_run).strip()
        if run not in self.runs:
            run = self.default_run
        base_rows = self._base_rows
        if verb:
            base_rows = [r for r in base_rows if r['verb'] == verb]
        if q:
            def hit(r: Dict[str, Any]) -> bool:
                text = ' '.join([
                    r.get('key', ''), r.get('verb', ''), r.get('local_text', ''), r.get('modifier_text', ''), r.get('caption', ''), ' '.join(r.get('parts_hint', [])),
                ]).lower()
                return q in text
            base_rows = [r for r in base_rows if hit(r)]
        rows = self._annotate_rows_for_run(run, base_rows)
        offset = max(0, int(params.get('offset', [0])[0]))
        limit = max(1, min(500, int(params.get('limit', [80])[0])))
        page = rows[offset: offset + limit]
        verb_counts = Counter(r['verb'] for r in base_rows if r['verb'])
        return {
            'rows': page,
            'total': len(rows),
            'offset': offset,
            'limit': limit,
            'verbs': [{'verb': v, 'count': int(verb_counts[v])} for v in sorted(verb_counts)],
            'all_count': len(self._base_rows),
            'run': run,
        }

    def sample(self, key: str, run: str, stride: int = 1) -> Dict[str, Any]:
        if run not in self.runs:
            raise KeyError(f'Unknown run: {run}')
        stride = max(1, int(stride))
        row = next((r for r in self._annotate_rows_for_run(run, self._base_rows) if r['key'] == key), None)
        if row is None:
            raise KeyError(key)
        item = dict(self.event_items.get(key, {}) or {})
        gt_j = self.gt.sample_joints(key, self.smpl_model)[::stride]
        banks_out = {}
        scores_out = {}
        for bank_key, bank in self.banks.items():
            if str(getattr(bank, 'kind', 'single')) == 'multi':
                joints = bank.sample_joints(run, key, self.smpl_model)[::stride]
                scores_out[bank_key] = dict(bank.score_json_for_run(run).get(key, {}) or {})
                bank_meta = bank.sample_meta(run, key) if hasattr(bank, 'sample_meta') else {}
            else:
                joints = bank.sample_joints(key, self.smpl_model)[::stride]
                scores_out[bank_key] = dict(bank.score_json().get(key, {}) or {})
                bank_meta = bank.sample_meta(key) if hasattr(bank, 'sample_meta') else {}
            banks_out[bank_key] = {
                'label': bank.label,
                'short_label': getattr(bank, 'short_label', bank_key),
                'shape': list(joints.shape),
                'meta': dict(bank_meta or {}),
                'joints': np.round(joints, 5).tolist(),
            }
        return {
            'key': key,
            'run': run,
            'stride': int(stride),
            'row': row,
            'event_item': item,
            'scores': scores_out,
            'gt': {'label': self.gt.label, 'shape': list(gt_j.shape), 'joints': np.round(gt_j, 5).tolist()},
            'banks': banks_out,
        }

    def random_key(self, params: Dict[str, List[str]]) -> str:
        rows = self.list_rows({**params, 'offset': ['0'], 'limit': ['500']}).get('rows', [])
        if not rows:
            raise KeyError('No matching samples')
        idx = int(np.random.randint(0, len(rows)))
        return str(rows[idx]['key'])


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Rotroot135 Compare</title>
<style>
:root{--ink:#18211f;--muted:#63716d;--line:rgba(24,33,31,.14);--panel:rgba(255,252,242,.82);--paper:#f8f2df;--accent:#d45113;--accent2:#117c72;--shadow:0 18px 55px rgba(38,33,22,.18)}
*{box-sizing:border-box}html,body{height:100%}body{margin:0;color:var(--ink);font-family:"Trebuchet MS",Verdana,sans-serif;background:radial-gradient(circle at 15% 12%, rgba(212,81,19,.18), transparent 30%),radial-gradient(circle at 90% 5%, rgba(17,124,114,.14), transparent 28%),linear-gradient(135deg,#f4ecd1 0%,#fbf8ea 46%,#e7f0e8 100%);overflow:hidden}
.app{height:100vh;display:grid;grid-template-columns:380px 1fr;gap:18px;padding:18px}.sidebar,.stageWrap{min-height:0;border:1px solid var(--line);background:var(--panel);box-shadow:var(--shadow);backdrop-filter:blur(12px)}.sidebar{border-radius:28px;display:flex;flex-direction:column;overflow:hidden}.brand{padding:22px 22px 14px;border-bottom:1px solid var(--line)}.brand h1{margin:0;font-family:Georgia,"Times New Roman",serif;font-size:31px;letter-spacing:-.04em;line-height:.95}.brand .sub{margin-top:10px;color:var(--muted);font-size:12px;line-height:1.45;word-break:break-all}.filters{padding:14px 16px 10px;display:grid;gap:10px;border-bottom:1px solid var(--line)}.row{display:flex;gap:8px;align-items:center}input,select,button{font:inherit;border:1px solid var(--line);border-radius:13px;padding:9px 10px;background:rgba(255,255,255,.62);color:var(--ink)}input{width:100%}select{min-width:0;width:100%}button{cursor:pointer}.primary{background:var(--ink);color:#fff7df;border-color:var(--ink)}.metaBar{font-size:12px;color:var(--muted);display:flex;justify-content:space-between}.list{overflow:auto;padding:10px;display:grid;gap:8px}.card{border:1px solid var(--line);border-radius:18px;padding:11px;background:rgba(255,255,255,.56);cursor:pointer}.card.active{border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent);background:rgba(255,244,222,.9)}.cardTop{display:flex;justify-content:space-between;gap:10px;align-items:baseline}.verb{font-weight:800;letter-spacing:.02em;color:var(--accent)}.score{font-family:"Courier New",monospace;font-size:12px;color:var(--accent2)}.key{color:var(--muted);font-family:"Courier New",monospace;font-size:11px;overflow-wrap:anywhere;margin-top:4px}.local{margin-top:6px;font-size:13px;line-height:1.3}.tags{display:flex;gap:5px;flex-wrap:wrap;margin-top:7px}.tag{font-size:11px;color:#3d4b48;background:rgba(17,124,114,.10);border:1px solid rgba(17,124,114,.16);border-radius:999px;padding:2px 7px}
.stageWrap{border-radius:34px;padding:16px;display:grid;grid-template-rows:auto auto auto 1fr auto;gap:12px;overflow:auto}.topline{display:flex;justify-content:space-between;align-items:start;gap:16px;padding:3px 4px 0}.title h2{margin:0;font-family:Georgia,"Times New Roman",serif;font-size:31px;letter-spacing:-.04em}.title .details{color:var(--muted);margin-top:5px;font-size:13px;overflow-wrap:anywhere}.pills{display:flex;flex-wrap:wrap;justify-content:flex-end;gap:7px}.pill{border:1px solid var(--line);border-radius:999px;padding:6px 10px;background:rgba(255,255,255,.58);font-size:12px}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.controls input[type=range]{width:180px}.togglesWrap{display:grid;gap:8px}.toggleTitle{font-size:12px;color:var(--muted)}.toggles{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.toggle{display:inline-flex;gap:8px;align-items:center;border:1px solid var(--line);border-radius:999px;padding:6px 10px;background:rgba(255,255,255,.58);font-size:12px}.toggle input{width:auto;margin:0}
.compareGrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;min-height:0}.panel{display:grid;grid-template-rows:auto 1fr auto;gap:8px;border:1px solid var(--line);border-radius:22px;background:rgba(255,255,255,.48);padding:10px;min-height:0}.panel.hidden{display:none}.panelTitle{display:flex;justify-content:space-between;gap:10px;align-items:baseline}.panelTitle h3{margin:0;font-size:20px}.panelTitle .meta{color:var(--muted);font-size:11px}.canvasBox{position:relative;min-height:0;border-radius:18px;overflow:hidden;background:linear-gradient(rgba(24,33,31,.05) 1px, transparent 1px),linear-gradient(90deg, rgba(24,33,31,.05) 1px, transparent 1px),radial-gradient(circle at 50% 50%, rgba(255,255,255,.8), rgba(230,225,205,.52));background-size:44px 44px,44px 44px,cover;border:1px solid var(--line);aspect-ratio:1/1}canvas{width:100%;height:100%;display:block}.overlay{position:absolute;left:12px;bottom:12px;color:rgba(24,33,31,.72);font-family:"Courier New",monospace;font-size:13px;padding:8px 11px;border-radius:999px;background:rgba(255,248,231,.76);border:1px solid rgba(24,33,31,.10)}
.infoCard{border:1px solid var(--line);border-radius:22px;background:rgba(255,255,255,.46);padding:14px 16px}.infoGrid{display:grid;grid-template-columns:2fr 1fr;gap:16px}.mono{font-family:"Courier New",monospace}.small{font-size:12px;color:var(--muted)}.scoreBox{display:grid;gap:8px}.scoreRow{display:flex;justify-content:space-between;gap:12px;border-bottom:1px dashed rgba(24,33,31,.10);padding-bottom:6px}
@media (max-width:1450px){.app{grid-template-columns:340px 1fr}} @media (max-width:1100px){.compareGrid{grid-template-columns:1fr}}
</style></head>
<body><div class="app">
<aside class="sidebar">
    <div class="brand"><h1>Run Compare</h1><div class="sub" id="subline"></div></div>
    <div class="filters">
        <div class="row"><select id="run"></select></div>
        <div class="row"><select id="verb"><option value="">All verbs</option></select></div>
        <div class="row"><input id="search" placeholder="Search event key / text / parts"/></div>
        <div class="row"><button class="primary" id="randomBtn">Random</button><button id="prevBtn">Prev</button><button id="nextBtn">Next</button></div>
        <div class="metaBar"><span id="countLabel">0 items</span><span id="rangeLabel">0-0</span></div>
    </div>
    <div class="list" id="list"></div>
</aside>
<main class="stageWrap">
    <div class="topline">
        <div class="title"><h2 id="title">Select an event</h2><div class="details" id="details"></div></div>
        <div class="pills" id="pills"></div>
    </div>
    <div class="controls">
        <button id="playBtn">Play</button>
        <label>Frame <input id="frame" type="range" min="0" max="0" value="0"/></label>
        <label>FPS <select id="fps"><option>12</option><option selected>20</option><option>30</option><option>48</option></select></label>
        <label>View <select id="view"><option value="xz" selected>XZ</option><option value="xy">XY</option><option value="zy">ZY</option></select></label>
    </div>
    <div class="togglesWrap">
        <div class="toggleTitle">Visible result versions</div>
        <div class="toggles" id="bankToggles"></div>
    </div>
    <section class="compareGrid" id="compareGrid"></section>
    <section class="infoCard"><div class="infoGrid"><div><div id="infoMain"></div></div><div class="scoreBox" id="scoreBox"></div></div></section>
</main></div>
<script>
const chains=%CHAINS%; const chainColors=%CHAIN_COLORS%; const GT_PANEL={key:'gt',label:'GT',short_label:'GT'};
const state={rows:[],sample:null,key:null,offset:0,limit:80,total:0,playing:false,frame:0,lastTs:0,accum:0,info:null,visibleBankKeys:new Set()};
const el=id=>document.getElementById(id); const esc=s=>String(s??'').replace(/[&<>\"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]));
async function api(url){ const r=await fetch(url); const j=await r.json(); if(!r.ok) throw new Error(j.error||('HTTP '+r.status)); return j; }
function bankDefs(){ return state.info?.bank_list || []; }
function allPanelDefs(){ return [GT_PANEL, ...bankDefs()]; }
function currentRun(){ return el('run').value || (state.info?.default_run||''); }
function currentVerb(){ return el('verb').value||''; }
function currentQuery(){ return el('search').value||''; }
function panelData(key){ if(!state.sample) return null; return key==='gt' ? state.sample.gt : state.sample.banks[key]; }
function formatScore(v){ return v==null || Number.isNaN(Number(v)) ? '—' : Number(v).toFixed(3); }
function formatIndex(v){ return v==null ? '—' : String(v); }
function sampleMaxFrames(){ if(!state.sample) return 1; let maxT=0; for(const panel of allPanelDefs()){ const data=panelData(panel.key); if(data && Array.isArray(data.joints)){ maxT=Math.max(maxT, data.joints.length); } } return Math.max(1,maxT); }
function syncFrameRange(){ const maxT=sampleMaxFrames(); state.frame=Math.min(state.frame, Math.max(0,maxT-1)); el('frame').max=String(Math.max(0,maxT-1)); el('frame').value=String(state.frame); }
function buildPanelShell(){ const grid=el('compareGrid'); grid.innerHTML=''; for(const panel of allPanelDefs()){ const card=document.createElement('div'); card.className='panel'; card.id=`${panel.key}_panel`; card.innerHTML=`<div class="panelTitle"><h3>${esc(panel.label)}</h3><div class="meta" id="${panel.key}_meta"></div></div><div class="canvasBox"><canvas id="${panel.key}_canvas"></canvas><div class="overlay" id="${panel.key}_overlay"></div></div>`; grid.appendChild(card); } applyPanelVisibility(); }
function buildBankToggles(){ const wrap=el('bankToggles'); wrap.innerHTML=''; for(const bank of bankDefs()){ const label=document.createElement('label'); label.className='toggle'; const input=document.createElement('input'); input.type='checkbox'; input.checked=state.visibleBankKeys.has(bank.key); input.onchange=()=>{ if(input.checked) state.visibleBankKeys.add(bank.key); else state.visibleBankKeys.delete(bank.key); applyPanelVisibility(); syncFrameRange(); draw(); }; const text=document.createElement('span'); text.textContent=bank.label; label.appendChild(input); label.appendChild(text); wrap.appendChild(label); } }
function applyPanelVisibility(){ for(const panel of allPanelDefs()){ const node=el(panel.key+'_panel'); if(!node) continue; const visible=panel.key==='gt' || state.visibleBankKeys.has(panel.key); node.classList.toggle('hidden', !visible); } }
async function init(){ state.info=await api('/api/info'); state.visibleBankKeys=new Set(state.info.default_visible_bank_keys || []); el('subline').textContent=`${state.info.count} shared events · ${state.info.verbs} verbs`; const runSel=el('run'); runSel.innerHTML=''; for(const r of state.info.runs){ const o=document.createElement('option'); o.value=r; o.textContent=r; if(r===state.info.default_run) o.selected=true; runSel.appendChild(o); } buildPanelShell(); buildBankToggles(); await loadList(); requestAnimationFrame(loop); }
async function loadList(){ const qs=new URLSearchParams({run:currentRun(),verb:currentVerb(),q:currentQuery(),offset:String(state.offset),limit:String(state.limit)}); const data=await api('/api/list?'+qs.toString()); state.rows=data.rows; state.total=data.total; el('countLabel').textContent=`${data.total} items`; el('rangeLabel').textContent=`${Math.min(data.total,data.offset+1)}-${Math.min(data.total,data.offset+data.limit)}`; const verbSel=el('verb'); const cur=verbSel.value; verbSel.innerHTML='<option value="">All verbs</option>'; for(const v of data.verbs){ const o=document.createElement('option'); o.value=v.verb; o.textContent=`${v.verb} (${v.count})`; if(v.verb===cur) o.selected=true; verbSel.appendChild(o); } const list=el('list'); list.innerHTML=''; state.rows.forEach(r=>{ const card=document.createElement('div'); card.className='card'+(r.key===state.key?' active':''); const scoreLine=bankDefs().map(bank=>`${esc(bank.short_label)} ${formatScore(r.bank_scores?.[bank.key]?.selected_score_prob)}`).join(' | '); card.innerHTML=`<div class="cardTop"><div class="verb">${esc(r.verb)}</div><div class="score">${scoreLine}</div></div><div class="key">${esc(r.key)}</div><div class="local">${esc(r.local_text||r.caption||'')}</div><div class="tags"><span class="tag">T=${r.length}</span>${(r.parts_hint||[]).slice(0,4).map(t=>`<span class="tag">${esc(t)}</span>`).join('')}</div>`; card.onclick=()=>loadSample(r.key); list.appendChild(card); }); if(!state.key && state.rows.length) loadSample(state.rows[0].key); }
async function loadSample(key){ const qs=new URLSearchParams({key,run:currentRun(),stride:'1'}); const data=await api('/api/sample?'+qs.toString()); state.sample=data; state.key=key; state.frame=0; state.playing=false; el('playBtn').textContent='Play'; syncFrameRange(); renderMeta(); draw(); document.querySelectorAll('.card').forEach(n=>n.classList.toggle('active', n.querySelector('.key')?.textContent===key)); }
function renderMeta(){ const s=state.sample; if(!s) return; el('title').textContent=`${s.row.verb} · ${s.run}`; el('details').innerHTML=`<span class="mono">${esc(s.key)}</span><br/>seg=${esc(JSON.stringify(s.row.seg))} · crop=${esc(JSON.stringify(s.row.crop))} · T=${s.row.length}`; const pills=el('pills'); pills.innerHTML=''; [s.row.local_text,s.row.modifier_text,s.row.caption].filter(Boolean).forEach(t=>{ const d=document.createElement('div'); d.className='pill'; d.textContent=t; pills.appendChild(d); }); el('gt_meta').textContent=`${s.gt.shape.join('×')}`; for(const bank of bankDefs()){ const metaNode=el(bank.key+'_meta'); if(metaNode){ const bankData=s.banks[bank.key]; const meta=bankData?.meta || {}; const parts=[bankData ? bankData.shape.join('×') : '']; if(meta.predict_ms!=null) parts.push(`rp ${Number(meta.predict_ms).toFixed(1)} ms`); if(meta.device) parts.push(String(meta.device)); if(meta.preserve_source_y) parts.push('srcY'); metaNode.textContent=parts.filter(Boolean).join(' · '); } } el('infoMain').innerHTML=`<div><strong>Motion</strong>: <span class="mono">${esc(s.row.name)}</span></div><div><strong>Verb</strong>: ${esc(s.row.verb)}</div><div><strong>Run</strong>: ${esc(s.run)}</div><div><strong>Local text</strong>: ${esc(s.row.local_text||'')}</div><div><strong>Modifier text</strong>: ${esc(s.row.modifier_text||'')}</div><div><strong>Caption</strong>: ${esc(s.row.caption||'')}</div><div class="small">parts_hint: ${esc((s.row.parts_hint||[]).join(', '))}</div>`; const rows=[]; for(const bank of bankDefs()){ const score=s.scores?.[bank.key] || {}; rows.push(`<div class="scoreRow"><span>${esc(bank.label)} prob</span><strong>${formatScore(score.selected_score_prob)}</strong></div>`); rows.push(`<div class="scoreRow"><span>${esc(bank.label)} idx</span><strong>${formatIndex(score.selected_candidate_index)}</strong></div>`); } el('scoreBox').innerHTML=rows.join('') || '<div class="small">No candidate scores.</div>'; }
function projectedPoints(joints, frameIdx){ const view=el('view').value; const frame=joints[frameIdx]; return frame.map(p=> view==='xz'?[p[0],p[2]]:view==='xy'?[p[0],p[1]]:[p[2],p[1]] ); }
function fitScale(joints){ let minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity; const stride=Math.max(1,Math.floor(joints.length/40)); for(let f=0; f<joints.length; f+=stride){ for(const p of projectedPoints(joints,f)){ minX=Math.min(minX,p[0]); maxX=Math.max(maxX,p[0]); minY=Math.min(minY,p[1]); maxY=Math.max(maxY,p[1]); } } if(!isFinite(minX)){minX=-1;maxX=1;minY=-1;maxY=1} if(maxX-minX<.01){minX-=1;maxX+=1} if(maxY-minY<.01){minY-=1;maxY+=1} return {minX,maxX,minY,maxY}; }
function drawPanel(canvasId, overlayId, joints){ const canvas=el(canvasId); if(!canvas) return; const rect=canvas.getBoundingClientRect(); const dpr=window.devicePixelRatio||1; canvas.width=Math.max(1,Math.floor(rect.width*dpr)); canvas.height=Math.max(1,Math.floor(rect.height*dpr)); const ctx=canvas.getContext('2d'); ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,rect.width,rect.height); if(!joints||!joints.length) return; const frameIdx=Math.min(state.frame,joints.length-1); const pts=projectedPoints(joints,frameIdx); const fit=fitScale(joints); const pad=30; const sx=(rect.width-pad*2)/(fit.maxX-fit.minX), sy=(rect.height-pad*2)/(fit.maxY-fit.minY); const scale=Math.max(24,Math.min(sx,sy)); const cx=rect.width/2-(fit.minX+fit.maxX)*0.5*scale; const cy=rect.height/2+(fit.minY+fit.maxY)*0.5*scale; const P=p=>[cx+p[0]*scale, cy-p[1]*scale]; ctx.fillStyle='rgba(96,96,96,.16)'; ctx.strokeStyle='rgba(96,96,96,.20)'; ctx.lineWidth=1; ctx.beginPath(); ctx.ellipse(rect.width*.52, rect.height*.68, rect.width*.34, rect.height*.10, -.10, 0, Math.PI*2); ctx.fill(); ctx.stroke(); ctx.strokeStyle='rgba(212,81,19,.44)'; ctx.lineWidth=2.5; ctx.beginPath(); const stride=Math.max(1,Math.floor(joints.length/100)); for(let f=0; f<joints.length; f+=stride){ const root=projectedPoints(joints,f)[0]; const q=P(root); if(f===0) ctx.moveTo(q[0],q[1]); else ctx.lineTo(q[0],q[1]); } ctx.stroke(); chains.forEach((chain,i)=>{ ctx.strokeStyle=chainColors[i%chainColors.length]; ctx.lineWidth=4; ctx.beginPath(); chain.forEach((jid,j)=>{ const q=P(pts[jid]); if(j===0) ctx.moveTo(q[0],q[1]); else ctx.lineTo(q[0],q[1]); }); ctx.stroke(); }); pts.forEach((p,jid)=>{ const q=P(p); ctx.beginPath(); ctx.fillStyle=jid===0?'#d45113':'#18211f'; ctx.arc(q[0],q[1],jid===0?5:3.2,0,Math.PI*2); ctx.fill(); }); el(overlayId).textContent=`frame ${frameIdx+1}/${joints.length}`; }
function draw(){ if(!state.sample) return; drawPanel('gt_canvas','gt_overlay',state.sample.gt.joints); for(const bank of bankDefs()){ if(!state.visibleBankKeys.has(bank.key)) continue; const bankData=state.sample.banks[bank.key]; if(bankData){ drawPanel(bank.key+'_canvas',bank.key+'_overlay',bankData.joints); } } }
function loop(ts){ if(state.playing&&state.sample){ const fps=Math.max(1,Math.min(90,Number(el('fps').value)||20)); if(!state.lastTs) state.lastTs=ts; state.accum+=ts-state.lastTs; state.lastTs=ts; const stepMs=1000/fps; const maxT=sampleMaxFrames(); while(state.accum>=stepMs){ state.frame=(state.frame+1)%maxT; state.accum-=stepMs; } el('frame').value=state.frame; draw(); } else { state.lastTs=ts; } requestAnimationFrame(loop); }
el('search').addEventListener('keydown',e=>{ if(e.key==='Enter'){ state.offset=0; loadList(); }}); el('verb').onchange=()=>{ state.offset=0; loadList(); }; el('run').onchange=()=>{ state.offset=0; state.key=null; loadList(); }; el('prevBtn').onclick=()=>{ state.offset=Math.max(0,state.offset-state.limit); loadList(); }; el('nextBtn').onclick=()=>{ if(state.offset+state.limit<state.total){ state.offset+=state.limit; loadList(); } }; el('randomBtn').onclick=async()=>{ const qs=new URLSearchParams({run:currentRun(),verb:currentVerb(),q:currentQuery()}); const r=await api('/api/random?'+qs.toString()); loadSample(r.key); }; el('playBtn').onclick=()=>{ state.playing=!state.playing; el('playBtn').textContent=state.playing?'Pause':'Play'; }; el('frame').oninput=()=>{ state.frame=Number(el('frame').value); draw(); }; el('view').onchange=draw; window.addEventListener('resize',draw); window.addEventListener('keydown',e=>{ if(e.code==='Space'){ e.preventDefault(); el('playBtn').click(); } if(e.key==='ArrowRight'&&state.sample){ const maxT=sampleMaxFrames(); state.frame=(state.frame+1)%maxT; el('frame').value=state.frame; draw(); } if(e.key==='ArrowLeft'&&state.sample){ const maxT=sampleMaxFrames(); state.frame=(state.frame-1+maxT)%maxT; el('frame').value=state.frame; draw(); } }); init().catch(err=>{ console.error(err); document.body.innerHTML='<pre style="padding:30px">'+esc(err.stack||err)+'</pre>'; });
</script></body></html>'''.replace('%CHAINS%', json.dumps(CHAINS)).replace('%CHAIN_COLORS%', json.dumps(CHAIN_COLORS))


class Handler(BaseHTTPRequestHandler):
    app: CompareApp
    def log_message(self, fmt: str, *args: Any) -> None:
        print('[rr135-compare] ' + fmt % args)
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status); self.send_header('Content-Type', content_type); self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(body)
    def _json(self, obj: Any, status: int = 200) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')
    def do_GET(self) -> None:
        parsed = urlparse(self.path); path = parsed.path; params = parse_qs(parsed.query)
        try:
            if path in ['/', '/index.html']:
                self._send(200, HTML.encode('utf-8'), 'text/html; charset=utf-8')
            elif path == '/api/info':
                self._json(self.app.info())
            elif path == '/api/list':
                self._json(self.app.list_rows(params))
            elif path == '/api/sample':
                key = unquote(params.get('key', [''])[0]); run = unquote(params.get('run', [self.app.default_run])[0]); stride = int(params.get('stride', [1])[0]); self._json(self.app.sample(key, run, stride=stride))
            elif path == '/api/random':
                self._json({'key': self.app.random_key(params)})
            else:
                self._json({'error': f'not found: {path}'}, status=404)
        except Exception as exc:
            self._json({'error': str(exc), 'type': exc.__class__.__name__}, status=500)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser('Serve a local comparison page for GT + 2 multi-run banks + multiple single-run banks.')
    p.add_argument('--noroll_runs_dir', type=str, default=DEFAULT_NOROLL_RUNS_DIR)
    p.add_argument('--rollout_runs_dir', type=str, default=DEFAULT_ROLLOUT_RUNS_DIR)
    p.add_argument('--end2end_single_dir', type=str, default=DEFAULT_END2END_SINGLE_DIR)
    p.add_argument('--motionlab_npz', type=str, default=DEFAULT_MOTIONLAB_EXPORT_NPZ)
    p.add_argument('--motionlab_scale15_npz', type=str, default=DEFAULT_MOTIONLAB_EXPORT_SCALE15_NPZ)
    p.add_argument('--noroll_label', type=str, default='No-rollout → B rollout')
    p.add_argument('--rollout_label', type=str, default='Rollout → B rollout')
    p.add_argument('--end2end_label', type=str, default='End2End → B rollout')
    p.add_argument('--motionlab_label', type=str, default='MotionLab stage2 export')
    p.add_argument('--motionlab_scale15_label', type=str, default='MotionLab separated stage2 test export (root smooth, scale2=1.5)')
    p.add_argument('--motionlab_default_visible', action='store_true', help='Show the extra MotionLab single-run bank on initial page load.')
    p.add_argument('--rootpred_ckpt', type=str, default='')
    p.add_argument('--rootpred_cfg', type=str, default=DEFAULT_ROOTPRED_CFG)
    p.add_argument('--rootpred_device', type=str, default='cpu')
    p.add_argument('--rootpred_human_mean', type=str, default='')
    p.add_argument('--rootpred_human_std', type=str, default='')
    p.add_argument('--rootpred_init_mode', type=str, default='source_first', choices=['source_first', 'zero'])
    p.add_argument('--rootpred_preserve_source_y', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--rootpred_source_bank', action='append', default=[], help='Existing bank key to derive a root-predicted bank from. May be repeated.')
    p.add_argument('--rootpred_default_visible', action='store_true', help='Show derived root-predictor banks on initial page load.')
    p.add_argument('--default_run', type=str, default='run_01')
    p.add_argument('--event_cache', type=str, default=DEFAULT_EVENT_CACHE)
    p.add_argument('--single_motion_dir', type=str, default=DEFAULT_SINGLE_MOTION_DIR)
    p.add_argument('--event_split', type=str, default='test')
    p.add_argument('--host', type=str, default='127.0.0.1')
    p.add_argument('--port', type=int, default=8796)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    app = CompareApp(args)
    Handler.app = app
    server = ThreadingHTTPServer((args.host, int(args.port)), Handler)
    print(f'[rr135-compare] noroll_runs_dir={app.banks["noroll_b_rollout"].base_dir}', flush=True)
    print(f'[rr135-compare] rollout_runs_dir={app.banks["rollout_b_rollout"].base_dir}', flush=True)
    print(f'[rr135-compare] end2end_single_dir={app.banks["end2end_b_rollout"].base_dir}', flush=True)
    if 'motionlab_stage2_refine' in app.banks:
        print(f'[rr135-compare] motionlab_npz={app.banks["motionlab_stage2_refine"].npz_path}', flush=True)
    if 'motionlab_stage2_refine_scale15' in app.banks:
        print(f'[rr135-compare] motionlab_scale15_npz={app.banks["motionlab_stage2_refine_scale15"].npz_path}', flush=True)
    rootpred_keys = [k for k in app.banks.keys() if k.endswith('_rootpred')]
    if rootpred_keys:
        print(f'[rr135-compare] rootpred_banks={rootpred_keys}', flush=True)
    print(f'[rr135-compare] runs={app.runs}', flush=True)
    print(f'[rr135-compare] shared_events={len(app.rows)} verbs={len(app.verbs)}', flush=True)
    print(f'[rr135-compare] open http://{args.host}:{int(args.port)}/', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n[rr135-compare] stopped')
    finally:
        server.server_close()

if __name__ == '__main__':
    main()
