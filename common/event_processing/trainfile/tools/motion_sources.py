#!/usr/bin/env python3
"""Motion sources: locate the per-joint motion caches and load one clip.

``_resolve_motion_dirs`` returns the motion cache directories in the order the
evaluation path expects, and ``_load_motion12`` loads one motion by name and
returns it in the judge's ``motion12`` layout together with the directory it came
from.

This is a library module: it has no command-line interface, and the evaluation
entry points under this directory import from it.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import animation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

TOOLS_DIR = Path(__file__).resolve().parent
DATASETS_ROOT = TOOLS_DIR.parents[2]

from common.datautil import T2M_KINEMATIC_CHAIN, split_motion
from common.rawdatautil import get_config
from models.smpl_joint import SMPLJoint


def _resolve_motion_dirs() -> List[Path]:
    """Resolve unique motion12 search directories in fallback order.

    The optional ``NEWPROJ_HUMAN3D_MOTION12D_PATH`` takes precedence, followed
    by the dataset configuration and two repository-relative compatibility
    locations. This function only resolves paths and does not create them.
    """
    dirs: List[Path] = []
    env_primary = os.environ.get("NEWPROJ_HUMAN3D_MOTION12D_PATH", "").strip()
    if env_primary:
        dirs.append(Path(env_primary))
    cfg = get_config(str(DATASETS_ROOT / "configs" / "datasets.yaml"))
    default_12d = str(cfg["human3d_path"]["12d"])
    dirs.append(Path("datasets") / default_12d if not default_12d.startswith("/") else Path(default_12d))
    dirs.append(Path("datasets/HumanML3D/single_motionnew"))
    dirs.append(Path("datasets/HumanML3D/single_motion"))
    out: List[Path] = []
    seen = set()
    for d in dirs:
        d = d.resolve()
        if str(d) in seen:
            continue
        seen.add(str(d))
        out.append(d)
    return out


def _load_motion12(name: str, motion_dirs: Sequence[Path]) -> Tuple[np.ndarray, str]:
    """Load one motion12 array from the first matching search directory.

    Returns:
        A float32 array of shape ``[T, 22, 12]`` and its source path. Channels
        ``0:3`` of joint zero hold the root translation in metres and channels
        ``6:12`` hold each joint's local 6D rotation.
    """
    for d in motion_dirs:
        p = d / f"{name}.npy"
        if p.exists():
            arr = np.load(p, allow_pickle=True)
            return arr[:, :22, :12].astype(np.float32), str(p)
    raise FileNotFoundError(f"Could not find motion for {name!r} in {[str(x) for x in motion_dirs]}")


