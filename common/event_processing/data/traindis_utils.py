"""Load traindis annotations and convert their segment and part-mask layouts.

Traindis segment endpoints are inclusive raw 30-fps frame indices. The newer
five-part masks use ``[spine,lhand,rhand,lower,root_or_turn]``; legacy consumers
expect ``[spine,lhand,rhand,lleg,rleg,root]``.
"""

from __future__ import annotations

import pickle
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch

TRAINDIS5_EXTRACTION_DEFAULTS: Dict[str, object] = {
    'judge_ckpt': 'checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt',
    'judge_cfg': 'configs/dis.yaml',
    'thr_part': 0.4,
    'thr_global': None,
    'global_mode': 'any',
    'min_len': 10,
    'gap_merge': 10,
    'time_smooth': True,
    'time_smooth_window': 7,
    'time_smooth_mode': 'avg',
    'macro_merge': True,
    'macro_max_gap': 20,
    'macro_max_pause_ratio': 0.35,
    'macro_min_coverage': 0.45,
    'macro_min_part_iou': 0.5,
    'macro_part_keep_ratio': 0.7,
    'macro_min_part_score': 0.2,
    'macro_focus_reduce': 'max',
    'macro_smooth_window': 9,
}


DEFAULT_TRAINDIS_BASENAMES: Tuple[str, ...] = (
    'traindis5_dic.pkl',
    'traindis_dic.pkl',
)


def resolve_traindis_path(prefer_new: bool = True) -> Path:
    """Locate the preferred traindis pickle in conventional dataset roots.

    Args:
        prefer_new: Search ``traindis5_dic.pkl`` before ``traindis_dic.pkl`` when
            true; reverse that basename order when false.

    Returns:
        The first existing relative or repository-derived ``HumanML3D`` path.

    Raises:
        FileNotFoundError: If neither basename exists in either search root. The
            error lists every attempted path.
    """

    basenames: Tuple[str, ...]
    if prefer_new:
        basenames = DEFAULT_TRAINDIS_BASENAMES
    else:
        basenames = tuple(reversed(DEFAULT_TRAINDIS_BASENAMES))
    candidates: List[Path] = []
    roots = [
        Path('HumanML3D'),
        Path(__file__).resolve().parents[2] / 'HumanML3D',
    ]
    for root in roots:
        for base in basenames:
            candidates.append(root / base)
    for path in candidates:
        if path.exists():
            return path
    tried = ', '.join(str(p) for p in candidates)
    raise FileNotFoundError(f'Cannot find traindis pickle. Tried: {tried}')


def load_traindis_dict(path: str | Path | None = None, prefer_new: bool = True):
    """Deserialize a traindis annotation dictionary from pickle.

    Args:
        path: Explicit pickle path, or ``None`` to call
            :func:`resolve_traindis_path`.
        prefer_new: Basename preference used only when ``path`` is omitted.

    Returns:
        The pickle payload without copying or schema validation. Conventionally it
        maps verbs to rows containing ``name``, inclusive raw-30-fps ``seg``
        endpoints, and a ``gp`` part mask.

    Raises:
        FileNotFoundError: If the selected path does not exist.
        pickle.UnpicklingError: If the file is not a valid pickle payload.

    Notes:
        Pickle loading can execute code; only trusted dataset artifacts are safe.
    """

    p = Path(path) if path is not None else resolve_traindis_path(prefer_new=prefer_new)
    with p.open('rb') as f:
        return pickle.load(f)


def ensure_human3d_motion12_stats_env() -> None:
    """Populate missing HumanML3D motion/statistics environment variables.

    Three paths under the repository's conventional ``HumanML3D`` directory are
    installed only when the corresponding variable is absent or blank. Existing
    nonblank values are preserved. The function mutates ``os.environ`` and does not
    verify that the default paths exist.
    """

    base = Path(__file__).resolve().parents[2] / 'HumanML3D'
    defaults = {
        'NEWPROJ_HUMAN3D_MOTION12D_PATH': str((base / 'single_motionnew').resolve()),
        'NEWPROJ_HUMAN3D_MEAN_PATH': str((base / 'mean_new.npy').resolve()),
        'NEWPROJ_HUMAN3D_STD_PATH': str((base / 'std_new.npy').resolve()),
    }
    for key, value in defaults.items():
        if not str(os.environ.get(key, '') or '').strip():
            os.environ[key] = value


def merge_segments_with_gap(
    seg_entries: Iterable[Tuple[Sequence[int], Sequence[int] | torch.Tensor]],
    gap_threshold: int = 30,
) -> List[Dict[str, object]]:
    """Merge overlapping or nearby inclusive traindis segments.

    Args:
        seg_entries: Pairs of inclusive raw-30-fps ``(start, end)`` endpoints and
            one-dimensional part masks. ``None``, wrong-length, and reversed
            segments are skipped; retained endpoints must be integer-convertible.
        gap_threshold: Merge when ``next_start - current_end <= gap_threshold``.
            Thus the comparison is on inclusive endpoint distance, not the count of
            missing frames. The default is 30 raw frames (about one second at the
            assumed 30 fps).

    Returns:
        Sorted dictionaries with inclusive ``seg``, boolean-tensor ``gp``, and the
        original valid ``members``. Merged masks are OR-reduced after shorter masks
        are right-padded with false values. Returned tensors and member lists are
        newly allocated; inputs are not mutated.
    """

    items: List[Tuple[int, int, torch.Tensor]] = []
    for seg, gp in seg_entries:
        if seg is None or len(seg) != 2:
            continue
        s = int(seg[0])
        e = int(seg[1])
        if e < s:
            continue
        gp_t = torch.as_tensor(gp, dtype=torch.bool).view(-1)
        items.append((s, e, gp_t))
    if not items:
        return []
    items.sort(key=lambda x: (x[0], x[1]))

    merged: List[Dict[str, object]] = []
    cur_s, cur_e, cur_gp = items[0]
    members: List[Tuple[int, int]] = [(cur_s, cur_e)]
    for s, e, gp_t in items[1:]:
        if s - cur_e <= int(gap_threshold):
            cur_e = max(cur_e, e)
            if gp_t.numel() > cur_gp.numel():
                pad = torch.zeros(gp_t.numel() - cur_gp.numel(), dtype=torch.bool)
                cur_gp = torch.cat([cur_gp, pad], dim=0)
            elif gp_t.numel() < cur_gp.numel():
                gp_t = torch.cat([gp_t, torch.zeros(cur_gp.numel() - gp_t.numel(), dtype=torch.bool)], dim=0)
            cur_gp = cur_gp | gp_t
            members.append((s, e))
            continue
        merged.append({'seg': (int(cur_s), int(cur_e)), 'gp': cur_gp.clone(), 'members': list(members)})
        cur_s, cur_e, cur_gp = s, e, gp_t.clone()
        members = [(cur_s, cur_e)]
    merged.append({'seg': (int(cur_s), int(cur_e)), 'gp': cur_gp.clone(), 'members': list(members)})
    return merged


def gp_to_legacy6(gp) -> torch.Tensor:
    """Convert a part mask to the legacy six-part conditioning layout.

    Args:
        gp: Array-like mask. Five-element inputs are interpreted as
            ``[spine,lhand,rhand,lower,root_or_turn]`` and ``lower`` is duplicated
            into both leg slots.

    Returns:
        A newly allocated boolean tensor with
        ``mask6=[spine,lhand,rhand,lleg,rleg,root]``. Six-element inputs are cloned;
        inputs longer than six use only their first five values; shorter inputs are
        copied into the leading slots and padded with false.
    """
    gp_t = torch.as_tensor(gp, dtype=torch.bool).view(-1)
    if gp_t.numel() == 6:
        return gp_t.clone()
    if gp_t.numel() >= 5:
        out = torch.zeros(6, dtype=torch.bool)
        out[0] = gp_t[0]
        out[1] = gp_t[1]
        out[2] = gp_t[2]
        out[3] = gp_t[3]
        out[4] = gp_t[3]
        out[5] = gp_t[4]
        return out
    out = torch.zeros(6, dtype=torch.bool)
    out[: gp_t.numel()] = gp_t
    return out


def seg_to_crop_bounds(
    seg: Sequence[int],
    total_len: int,
    context_frames: int | Sequence[int] = 20,
) -> Tuple[int, int]:
    """Expand an inclusive traindis segment into clipped Python slice bounds.

    Args:
        seg: Inclusive raw-30-fps ``(start, end)`` indices.
        total_len: Motion length in frames. Nonpositive values return ``(0, 0)``.
        context_frames: Context in raw frame units, either one value for both sides
            or ``(pre, post)``. Values are applied literally and are normally
            nonnegative. The default 20 is about 0.67 seconds per side under the
            30-fps assumption.

    Returns:
        ``(start, end)`` clipped to ``[0, total_len]``, with ``end`` suitable as a
        Python-exclusive slice bound. The inclusive annotation end is converted via
        ``end + 1`` before adding post-context.

    Raises:
        ValueError: If ``seg`` is not length two or ``context_frames`` is a sequence
            whose length is not two.
    """

    if seg is None or len(seg) != 2:
        raise ValueError(f'Invalid seg: {seg}')
    total_len = int(total_len)
    if total_len <= 0:
        return 0, 0
    if isinstance(context_frames, (tuple, list)):
        if len(context_frames) != 2:
            raise ValueError(f'context_frames must be int or length-2 sequence, got {context_frames}')
        context_pre = int(context_frames[0])
        context_post = int(context_frames[1])
    else:
        context_pre = int(context_frames)
        context_post = int(context_frames)
    s = max(int(seg[0]), 0)
    e = max(int(seg[1]), s)
    start = max(s - context_pre, 0)
    end = min(e + 1 + context_post, total_len)
    if end <= start:
        end = min(start + 1, total_len)
    return start, end
