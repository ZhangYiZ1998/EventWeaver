"""Evaluate temporally overlapping lower- and upper-body event pairs.

This shared core implements the parallel-event protocol used by the 18-pair
evaluation entry point: convert ``rotroot135`` samples to Motion12, localize each
verb, score their temporal intersection, apply the upper-body part-match rule,
and aggregate repeated NPZ runs.

Input NPZ arrays are ``float32[T, 135]`` with joint rot6d in columns ``0:132``
and root position in ``132:135``. Per-run and aggregate results are plain mappings
that are JSON serializable after NumPy scalar conversion by the functions below.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

# Repository paths.
_ROOT       = Path(__file__).resolve().parents[4]
_DATA_ROOT  = _ROOT / "datasets"

os.environ.setdefault("NEWPROJ_HUMAN3D_MEAN_PATH",
                      str(_DATA_ROOT / "HumanML3D/mean_new.npy"))
os.environ.setdefault("NEWPROJ_HUMAN3D_STD_PATH",
                      str(_DATA_ROOT / "HumanML3D/std_new.npy"))
os.environ.setdefault("NEWPROJ_HUMAN3D_MOTION12D_PATH",
                      str(_DATA_ROOT / "HumanML3D/single_motionnew"))

sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_DATA_ROOT))
sys.path.insert(0, str(_ROOT / "motionlab"))

# Default protocol assets.
DEFAULT_JUDGE_CFG  = _DATA_ROOT / "configs/dis.yaml"
DEFAULT_JUDGE_CKPT = _DATA_ROOT / "checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt"
DEFAULT_SUBLIB     = _DATA_ROOT / "thesis/parallel_eval_sublibrary_raw30v3.json"
DEFAULT_GT_JSON    = _DATA_ROOT / "thesis/parallel_gt_baseline_official.json"

# The official subset is all 15 validation pairs plus three test pairs.
OFFICIAL_N_PAIRS = 18

# Delay judge imports because they require the dedicated judge environment.
_judge_helpers_loaded = False

def _ensure_judge_helpers():
    global _judge_helpers_loaded
    if _judge_helpers_loaded:
        return
    global _score_event, _judge_part6_result, _refresh_judge_head_masks
    global _load_judge_for_guidance
    global _extended_target_from_local_text, _target_part_compatible_with_verb, _passes_limb_verb_filter
    global extract_action_segments_from_motion, seg_to_crop_bounds, TRAINDIS5_EXTRACTION_DEFAULTS

    from newproj.trainfile.tools.build_judge_user_study_blockBC_candidate_scores import (
        _score_event, _judge_part6_result, _refresh_judge_head_masks,
    )
    from newproj.trainfile.infer.judge_guidance_loader import _load_judge_for_guidance
    from newproj.trainfile.tools.export_judge_partmatch_fulltest_events import (
        _extended_target_from_local_text,
        _target_part_compatible_with_verb,
        _passes_limb_verb_filter,
    )
    from common.action_segment_extract import extract_action_segments_from_motion
    from newproj.data.traindis_utils import TRAINDIS5_EXTRACTION_DEFAULTS, seg_to_crop_bounds
    _judge_helpers_loaded = True


# Format conversion.

def rotroot135_to_motion12(arr: np.ndarray) -> np.ndarray:
    """Convert a ``rotroot135`` sequence to the judge's Motion12 layout.

    Args:
        arr: Array of shape ``[T, 135]``. Columns ``0:132`` are 22 joint
            rotations in 6D representation and columns ``132:135`` are root
            positions relative to the first frame. Values are interpreted as
            ``float32``; positions and frame-to-frame displacements share the
            dataset's motion units.

    Returns:
        A ``float32`` array of shape ``[T, 22, 12]``. Channels ``6:12`` contain
        joint rot6d. For root joint 0, channels ``0:3`` contain root position and
        ``3:6`` contain the backward frame difference, with a zero first frame.
        Channels ``0:6`` of non-root joints remain zero placeholders because the
        judge consumes the angular features.
    """
    T = arr.shape[0]
    m = np.zeros((T, 22, 12), dtype=np.float32)
    m[:, :, 6:12] = arr[:, :22 * 6].reshape(T, 22, 6)
    rp = arr[:, 132:135].copy()
    m[:, 0, 0:3] = rp
    if T > 1:
        m[1:, 0, 3:6] = rp[1:] - rp[:-1]
    return m


# Segment extraction.

def segment_decode_kwargs() -> dict:
    """Return the fixed segment-decoding parameters used by evaluation.

    Returns:
        A mapping accepted by ``extract_action_segments_from_motion``. Values
        come from ``TRAINDIS5_EXTRACTION_DEFAULTS`` when present, otherwise the
        protocol fallbacks are used: part threshold 0.4, minimum segment length
        10 frames, gap merge 10 frames, and the documented smoothing and macro
        merge settings.

    Notes:
        Reusing the long-text defaults keeps judge localization comparable across
        the parallel-event and long-text protocols.
    """
    _ensure_judge_helpers()
    d = dict(TRAINDIS5_EXTRACTION_DEFAULTS or {})
    return {
        "thr_part":              float(d.get("thr_part",              0.4)),
        "thr_global":            d.get("thr_global",                 None),
        "global_mode":           str(d.get("global_mode",            "any")),
        "min_len":               int(d.get("min_len",                 10)),
        "gap_merge":             int(d.get("gap_merge",               10)),
        "time_smooth":           bool(d.get("time_smooth",            True)),
        "time_smooth_window":    int(d.get("time_smooth_window",      7)),
        "time_smooth_mode":      str(d.get("time_smooth_mode",        "avg")),
        "macro_merge":           bool(d.get("macro_merge",            True)),
        "macro_max_gap":         int(d.get("macro_max_gap",           20)),
        "macro_max_pause_ratio": float(d.get("macro_max_pause_ratio", 0.35)),
        "macro_min_coverage":    float(d.get("macro_min_coverage",    0.45)),
        "macro_min_part_iou":    float(d.get("macro_min_part_iou",    0.5)),
        "macro_part_keep_ratio": float(d.get("macro_part_keep_ratio", 0.7)),
        "macro_min_part_score":  float(d.get("macro_min_part_score",  0.2)),
        "macro_focus_reduce":    str(d.get("macro_focus_reduce",      "max")),
        "macro_smooth_window":   int(d.get("macro_smooth_window",     9)),
    }


def find_first_segment(judge, motion12: np.ndarray, verb: str) -> Optional[list]:
    """Locate the earliest decoded segment for a verb.

    Args:
        judge: Loaded action judge used by the segment extractor.
        motion12: ``float32`` array of shape ``[T, 22, 12]``.
        verb: Judge action-head name.

    Returns:
        ``[start, end]`` as clamped, half-open frame bounds, or ``None`` when
        extraction fails, no segment is found, or the record lacks valid bounds.
        The extractor's inclusive core bounds are expanded by 20 frames on each
        side before conversion to half-open bounds for Python slicing.

    Notes:
        The 20-frame context is the fixed long-text evaluation convention.
        Extraction exceptions are intentionally represented as ``None`` so a
        missing segment becomes a failed evaluation run rather than aborting a
        complete model comparison.
    """
    _ensure_judge_helpers()
    try:
        result = extract_action_segments_from_motion(
            judge, motion12, verb, **segment_decode_kwargs()
        )
        segs = list(result.get("segments") or [])
    except Exception:
        return None
    if not segs:
        return None
    segs.sort(key=lambda r: int((r.get("segment") or [10 ** 9])[0]))
    seg = segs[0].get("segment") or segs[0].get("seg")
    if seg and len(seg) >= 2:
        s, e = seg_to_crop_bounds(seg, motion12.shape[0], context_frames=20)
        return [int(s), int(e)]
    return None


# Upper-event part match.

def compute_P_upper(p6_mean: dict, target_key: str) -> int:
    """Compute the binary upper-event part-match score.

    Args:
        p6_mean: Mean judge probabilities keyed in the fixed mask6 order
            ``[spine, lhand, rhand, lleg, rleg, root]``. Extra keys are ignored.
        target_key: ``"lhand"``, ``"rhand"``, or ``"both_hands"``.

    Returns:
        ``1`` for a match and ``0`` otherwise. A single-hand target must be the
        global argmax. ``both_hands`` requires the weaker hand probability to be
        at least 0.30 and strictly greater than every non-hand probability.
        Unsupported target keys return ``0``.

    Notes:
        The 0.30 threshold is the frozen parallel-event protocol rule; it prevents
        a nominal two-hand win caused only by uniformly weak part activations.
    """
    if target_key in ("lhand", "rhand"):
        return 1 if max(p6_mean, key=p6_mean.get) == target_key else 0
    if target_key == "both_hands":
        mn = min(p6_mean.get("lhand", 0), p6_mean.get("rhand", 0))
        mx = max(
            p6_mean.get("spine", 0), p6_mean.get("lleg", 0),
            p6_mean.get("rleg", 0),  p6_mean.get("root", 0),
        )
        return 1 if (mn >= 0.30 and mn > mx) else 0
    return 0


# Single-generation evaluation.

def eval_pair_on_generated(judge, pair: dict, motion12: np.ndarray, device) -> dict:
    """Evaluate one generated motion against a parallel event pair.

    Args:
        judge: Loaded action and part judge.
        pair: Parallel-pair record containing ``lower.act``, ``upper.act``, and
            optional ``upper.local_text`` used to infer the part target.
        motion12: ``float32`` array of shape ``[T, 22, 12]``.
        device: Torch device on which judge inference runs.

    Returns:
        On success, a mapping with half-open ``lower_seg``, ``upper_seg``, and
        ``intersection`` bounds; ``intersection_len`` in frames; ``overlap_ratio``
        normalized by the shorter localized segment; ``A_lower`` and ``A_upper``
        top-1%-pool probabilities; and upper-part fields ``upper_eligible``,
        ``upper_target_key``, ``pred_upper``, and binary ``P_upper``. Part fields
        are ``None`` when the upper event lacks a compatible explicit target.

        On failure, returns ``error`` plus any available ``lower_seg`` and
        ``upper_seg``. Localization succeeds only when the half-open intersection
        contains at least two frames; a one-frame overlap is rejected by the
        frozen parallel-event protocol.
    """
    _ensure_judge_helpers()

    lower_verb = pair["lower"]["act"]
    upper_verb = pair["upper"]["act"]
    upper_text = pair["upper"].get("local_text", "") or ""

    # A part score is valid only for an explicit target compatible with the verb.
    u_target     = _extended_target_from_local_text(upper_text)
    u_eligible   = False
    u_target_key = None
    if u_target:
        u_target_key = u_target.get("target_key", "")
        row = {"verb": upper_verb, "target_key": u_target_key}
        if (_target_part_compatible_with_verb(upper_verb, u_target_key)
                and _passes_limb_verb_filter(row)):
            u_eligible = True

    # Localize both verbs independently on the complete motion.
    lower_seg = find_first_segment(judge, motion12, lower_verb)
    upper_seg = find_first_segment(judge, motion12, upper_verb)

    if lower_seg is None:
        return {"error": f"no segment: lower={lower_verb}",
                "lower_seg": None, "upper_seg": upper_seg}
    if upper_seg is None:
        return {"error": f"no segment: upper={upper_verb}",
                "lower_seg": lower_seg, "upper_seg": None}

    # Score only the shared half-open interval, requiring at least two frames.
    inter_s = max(lower_seg[0], upper_seg[0])
    inter_e = min(lower_seg[1], upper_seg[1])
    if inter_e - inter_s < 2:
        return {"error": f"no overlap: l={lower_seg} u={upper_seg}",
                "lower_seg": lower_seg, "upper_seg": upper_seg}

    inter_len     = inter_e - inter_s
    lower_len     = lower_seg[1] - lower_seg[0]
    upper_len     = upper_seg[1] - upper_seg[0]
    overlap_ratio = inter_len / max(min(lower_len, upper_len), 1)
    seg_clip      = motion12[inter_s:inter_e]

    # ── A_lower / A_upper ─────────────────────────────────────────────────────
    A_lower = float(_score_event(judge, lower_verb, seg_clip, device=device)["topk_010_prob"])
    A_upper = float(_score_event(judge, upper_verb, seg_clip, device=device)["topk_010_prob"])

    # Part-match is reported only for eligible upper-body descriptions.
    P_upper = None
    pred_upper = None
    if u_eligible:
        p6      = _judge_part6_result(judge, upper_verb, seg_clip, device=device)["part6_mean_prob"]
        pred_upper = max(p6, key=p6.get)
        P_upper    = compute_P_upper(p6, u_target_key)

    return {
        "lower_seg":      lower_seg,
        "upper_seg":      upper_seg,
        "intersection":   [inter_s, inter_e],
        "intersection_len": inter_len,
        "overlap_ratio":  overlap_ratio,
        "A_lower":        A_lower,
        "A_upper":        A_upper,
        "upper_eligible": u_eligible,
        "upper_target_key": u_target_key,
        "pred_upper":     pred_upper,
        "P_upper":        P_upper,
    }


# ── ModelSpec ─────────────────────────────────────────────────────────────────

class ModelSpec:
    """Describe the NPZ files for one model under evaluation.

    Args:
        label: Human-readable model label used in reports.
        npz_dir: Directory containing repeated-run NPZ files.
        npz_glob: Glob shared by validation and test data in a unified layout.
        val_npz_glob: Validation-only glob for a split layout.
        test_npz_glob: Test-only glob for a split layout.

    Notes:
        Event-chain exports commonly use one ``npz_glob`` for both splits, while
        full-sequence exports commonly provide both split-specific globs.
    """

    def __init__(
        self,
        label:         str,
        npz_dir:       Path,
        npz_glob:      Optional[str] = None,
        val_npz_glob:  Optional[str] = None,
        test_npz_glob: Optional[str] = None,
    ):
        self.label         = label
        self.npz_dir       = Path(npz_dir)
        self._npz_glob     = npz_glob
        self._val_glob     = val_npz_glob
        self._test_glob    = test_npz_glob

    def get_npz_files(self, split: str) -> list:
        """Resolve sorted NPZ paths for a dataset split.

        Args:
            split: Dataset split, normally ``"val"`` or ``"test"``.

        Returns:
            Sorted list of paths matching the selected glob under ``npz_dir``.

        Raises:
            ValueError: If neither a split-specific nor shared glob is configured.
        """
        if split == "val" and self._val_glob:
            pattern = self._val_glob
        elif split == "test" and self._test_glob:
            pattern = self._test_glob
        elif self._npz_glob:
            pattern = self._npz_glob
        else:
            raise ValueError(f"ModelSpec '{self.label}': no glob defined for split='{split}'")
        return sorted(self.npz_dir.glob(pattern))


# Batch evaluation.

def score_model_on_pairs(
    judge,
    pairs:      list,
    model_spec: ModelSpec,
    device,
) -> list:
    """Score all available runs for each requested parallel pair.

    Args:
        judge: Loaded action and part judge.
        pairs: Pair records with ``motion_id``, ``split``, ``lower``, and ``upper``.
        model_spec: NPZ directory and split-glob specification.
        device: Torch device used for judge inference.

    Returns:
        One mapping per input pair. Each contains ``motion_id``, ``split``, the
        ``lower+upper`` pair label, ``n_ok``, ``n_runs``, and per-run ``runs``.
        Pair-level ``A_lower``, ``A_upper``, ``overlap``, and ``P_upper`` are means
        over successful or eligible runs and are ``None`` when no such run exists;
        ``n_eligible`` records the part-score denominator. A missing
        ``{motion_id}::txt00`` NPZ key is retained as a run-level error.
    """
    results = []
    for pair in pairs:
        mid  = pair["motion_id"]
        key  = f"{mid}::txt00"
        npzs = model_spec.get_npz_files(pair["split"])

        runs = []
        for npz_path in npzs:
            d = np.load(str(npz_path))
            if key not in d:
                runs.append({"npz": npz_path.name, "error": "key_not_found"})
                continue
            motion12 = rotroot135_to_motion12(d[key].astype(np.float32))
            eval_res = eval_pair_on_generated(judge, pair, motion12, device)
            runs.append({"npz": npz_path.name, "eval": eval_res})

        ok_evals = [r["eval"] for r in runs
                    if "error" not in r and "error" not in r.get("eval", {})]
        elig     = [e for e in ok_evals if e.get("P_upper") is not None]

        results.append({
            "motion_id":  mid,
            "split":      pair["split"],
            "pair":       f"{pair['lower']['act']}+{pair['upper']['act']}",
            "n_ok":       len(ok_evals),
            "n_runs":     len(runs),
            "runs":       runs,
            "A_lower":    float(np.mean([e["A_lower"] for e in ok_evals])) if ok_evals else None,
            "A_upper":    float(np.mean([e["A_upper"] for e in ok_evals])) if ok_evals else None,
            "overlap":    float(np.mean([e["overlap_ratio"] for e in ok_evals])) if ok_evals else None,
            "P_upper":    float(np.mean([e["P_upper"] for e in elig])) if elig else None,
            "n_eligible": len(elig),
        })
    return results


# Aggregate statistics.

def aggregate_results(results: list) -> dict:
    """Aggregate run-weighted metrics over pair results.

    Args:
        results: Output records from ``score_model_on_pairs``.

    Returns:
        Mapping with ``total_runs``, ``n_ok_runs``, ``seg_success_rate`` in
        ``[0, 1]``, and ``n_ok_pairs``. ``A_lower``, ``A_upper``, ``A_parallel``,
        and ``overlap`` are means over every successful run, not means of pair
        means. ``P_upper_pct`` is the percentage in ``[0, 100]`` over the
        ``n_eligible`` successful runs. Metrics with no valid observations are
        ``None``; counts and success rate remain numeric.
    """
    ok_evals = [r["eval"] for res in results for r in res["runs"]
                if "error" not in r and "error" not in r.get("eval", {})]
    elig     = [e for e in ok_evals if e.get("P_upper") is not None]
    total    = sum(r["n_runs"] for r in results)
    n_ok_p   = sum(1 for r in results if r["n_ok"] > 0)

    if not ok_evals:
        return {"total_runs": total, "n_ok_runs": 0, "seg_success_rate": 0,
                "n_ok_pairs": n_ok_p, "A_lower": None, "A_upper": None,
                "A_parallel": None, "overlap": None,
                "n_eligible": 0, "P_upper_pct": None}

    al = float(np.mean([e["A_lower"] for e in ok_evals]))
    au = float(np.mean([e["A_upper"] for e in ok_evals]))
    ov = float(np.mean([e["overlap_ratio"] for e in ok_evals]))
    p  = float(np.mean([e["P_upper"] for e in elig])) * 100 if elig else None

    return {
        "total_runs":       total,
        "n_ok_runs":        len(ok_evals),
        "seg_success_rate": round(len(ok_evals) / total, 4) if total else 0,
        "n_ok_pairs":       n_ok_p,
        "A_lower":          round(al, 4),
        "A_upper":          round(au, 4),
        "A_parallel":       round(0.5 * (al + au), 4),
        "overlap":          round(ov, 4),
        "n_eligible":       len(elig),
        "P_upper_pct":      round(p, 1) if p is not None else None,
    }


# Judge loading.

def load_judge(
    judge_cfg:  Path = DEFAULT_JUDGE_CFG,
    judge_ckpt: Path = DEFAULT_JUDGE_CKPT,
    device:     torch.device = torch.device("cpu"),
):
    """Load the action judge and refresh its per-head part masks.

    Args:
        judge_cfg: Judge YAML configuration path.
        judge_ckpt: Consolidated stage-2 checkpoint path.
        device: Torch device on which to load the model.

    Returns:
        Judge model in evaluation mode with refreshed head masks.

    Notes:
        Callers must change the working directory to the repository's
        ``datasets`` directory first because the judge stack resolves some asset
        paths relative to the current working directory.
    """
    _ensure_judge_helpers()
    judge = _load_judge_for_guidance(
        device=device,
        judge_cfg_path=str(judge_cfg),
        judge_ckpt_path=str(judge_ckpt),
    )
    _refresh_judge_head_masks(judge)
    judge.eval()
    return judge


# Frozen 18-pair subset.

def load_official_18pairs(sublib_path: Path = DEFAULT_SUBLIB) -> list:
    """Load the frozen 18-pair parallel-event subset.

    Args:
        sublib_path: JSON sublibrary containing a top-level ``pairs`` list.

    Returns:
        Pair records in source order: all 15 ``val`` records followed by the
        three ``test`` records whose ``source_line_idx`` is zero.

    Raises:
        OSError: If the JSON file cannot be read.
        KeyError: If the required ``pairs`` or ``split`` fields are absent.
    """
    sublib = json.loads(sublib_path.read_text())
    val   = [p for p in sublib["pairs"] if p["split"] == "val"]
    test3 = [p for p in sublib["pairs"]
             if p["split"] == "test" and p.get("source_line_idx") == 0]
    return val + test3


def load_gt_map(gt_json_path: Path = DEFAULT_GT_JSON) -> dict:
    """Index parallel-event ground-truth baseline records by motion ID.

    Args:
        gt_json_path: JSON path containing a top-level ``records`` list.

    Returns:
        Mapping from each record's ``motion_id`` to the complete record. Records
        normally include ``A_lower``, ``A_upper``, ``upper_eligible``, and
        ``P_upper`` alongside localization details.

    Raises:
        OSError: If the JSON file cannot be read.
        KeyError: If ``records`` or a record's ``motion_id`` is absent.
    """
    gt = json.loads(gt_json_path.read_text())
    return {r["motion_id"]: r for r in gt["records"]}
