#!/usr/bin/env python3
"""Local web viewer for `motion12` result banks.

This is the only viewer for the judge's `motion12` representation; every other viewer in
this repository reads `rotroot135`. Serves a small HTML app plus JSON APIs over localhost.
The viewer reads:
- results_motion12.npz: key-value npz, event_key -> [T,22,12] motion12
- scores_all.jsonl: optional K-candidate judge scores
- motion_event_cache_*.json: optional event metadata

Run from the datasets project directory. Selected samples are rendered on demand
with the same matplotlib/FFMpeg skeleton animation style used by the project.

Example:
    python common/event_processing/trainfile/tools/serve_motion12_npz_viewer.py \
        --results_npz /path/to/results_motion12.npz \
        --event_cache datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json
"""

import argparse
import hashlib
import json
import mimetypes
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlparse

import numpy as np

DEFAULT_EVENT_CACHE = "animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json"
CHAINS = [
    [0, 2, 5, 8, 11],
    [0, 1, 4, 7, 10],
    [0, 3, 6, 9, 12, 15],
    [9, 14, 17, 19, 21],
    [9, 13, 16, 18, 20],
]
JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]


def _resolve_path(path: str, *, must_exist: bool = False) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = Path.cwd() / p
    p = p.resolve()
    if must_exist and not p.exists():
        raise FileNotFoundError(str(p))
    return p


def _latest_results_path() -> Path:
    """Fail with an explicit message rather than guessing where a result bank lives.

    This viewer used to default to whichever result bank was newest under a hard-coded
    experiment directory. That directory is not part of this release, so the path is now
    always supplied by the caller.
    """
    raise SystemExit(
        "--results_npz is required: pass the path to a results_motion12.npz bank."
    )


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _load_event_items(path: Optional[Path], split: str) -> Dict[str, Dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    items = payload.get("items", payload)
    if not isinstance(items, dict):
        return {}
    split_name = str(split or "").strip()
    if split_name:
        items = {
            str(k): dict(v)
            for k, v in items.items()
            if not isinstance(v, dict) or str(v.get("split", split_name)) == split_name
        }
    return dict(items)


def _parse_scores(path: Optional[Path]) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    all_scores: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    selected: Dict[str, Dict[str, Any]] = {}
    if path is None or not path.exists():
        return {}, {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(rec.get("event_key", ""))
            if not key:
                continue
            slim = {
                "candidate_index": int(rec.get("candidate_index", -1)),
                "score_prob": float(rec.get("score_prob", float("nan"))),
                "score_logit": float(rec.get("score_logit", float("nan"))),
                "selected": bool(rec.get("selected", False)),
                "batch_seed": int(rec.get("batch_seed", 0)),
                "judge_focus_mask6": list(rec.get("judge_focus_mask6", [])),
            }
            all_scores[key].append(slim)
            if slim["selected"]:
                selected[key] = slim
    for rows in all_scores.values():
        rows.sort(key=lambda x: int(x.get("candidate_index", 0)))
    return dict(all_scores), selected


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


class ResultBank:
    def __init__(self, args: argparse.Namespace):
        if args.results_npz:
            self.results_path = _resolve_path(args.results_npz, must_exist=True)
        else:
            self.results_path = _latest_results_path()
        self.root_dir = self.results_path.parent
        self.render_dir = self.root_dir / "viewer_project_mp4"
        self.render_dir.mkdir(parents=True, exist_ok=True)
        self.scores_path = _resolve_path(args.scores_jsonl, must_exist=False) if args.scores_jsonl else self.root_dir / "scores_all.jsonl"
        self.summary_path = _resolve_path(args.summary_json, must_exist=False) if args.summary_json else self.root_dir / "summary.json"
        self.event_cache_path = _resolve_path(args.event_cache, must_exist=False) if args.event_cache else None
        self.summary = _read_json(self.summary_path)
        self.event_items = _load_event_items(self.event_cache_path, args.event_split)
        self.scores_by_key, self.selected_score = _parse_scores(self.scores_path)
        self.npz = np.load(self.results_path, allow_pickle=False)
        self.keys = list(self.npz.files)
        self.rows = self._build_rows()
        self.verbs = sorted({r["verb"] for r in self.rows if r["verb"]})
        self.verb_counts = Counter(r["verb"] for r in self.rows if r["verb"])

    def _build_rows(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for key in self.keys:
            verb, name, seg_from_key = _parse_event_key(key)
            item = dict(self.event_items.get(key, {}) or {})
            seg = item.get("seg", seg_from_key)
            if not name:
                name = str(item.get("name", ""))
            event = item.get("event", {}) if isinstance(item.get("event", {}), dict) else {}
            if not verb:
                verb = str(event.get("verb", ""))
            local_text, modifier_text, caption, parts_hint = _event_texts(item)
            selected = self.selected_score.get(key, {})
            scores = self.scores_by_key.get(key, [])
            score_prob = selected.get("score_prob", None)
            if score_prob is None and scores:
                score_prob = max(float(s.get("score_prob", float("nan"))) for s in scores)
            rows.append(
                {
                    "key": key,
                    "verb": str(verb),
                    "name": str(name),
                    "seg": list(seg) if isinstance(seg, (list, tuple)) else [],
                    "length": int(selected.get("length", _seg_length(seg))),
                    "local_text": local_text,
                    "modifier_text": modifier_text,
                    "caption": caption,
                    "parts_hint": parts_hint,
                    "score_prob": score_prob,
                    "score_logit": selected.get("score_logit", None),
                    "selected_candidate": selected.get("candidate_index", None),
                    "num_candidates": len(scores),
                }
            )
        rows.sort(key=lambda r: (r["verb"], r["key"]))
        return rows

    def list_rows(self, params: Dict[str, List[str]]) -> Dict[str, Any]:
        verb = (params.get("verb", [""])[0] or "").strip()
        q = (params.get("q", [""])[0] or "").strip().lower()
        sort = (params.get("sort", ["key"])[0] or "key").strip()
        try:
            offset = max(0, int(params.get("offset", [0])[0]))
        except Exception:
            offset = 0
        try:
            limit = max(1, min(500, int(params.get("limit", [80])[0])))
        except Exception:
            limit = 80
        rows = self.rows
        if verb:
            rows = [r for r in rows if r["verb"] == verb]
        if q:
            def hit(r: Dict[str, Any]) -> bool:
                text = " ".join(
                    [
                        r.get("key", ""),
                        r.get("verb", ""),
                        r.get("local_text", ""),
                        r.get("modifier_text", ""),
                        r.get("caption", ""),
                        " ".join(r.get("parts_hint", [])),
                    ]
                ).lower()
                return q in text
            rows = [r for r in rows if hit(r)]
        if sort == "score_desc":
            rows = sorted(rows, key=lambda r: (-1e9 if r.get("score_prob") is None else -float(r.get("score_prob")), r["key"]))
        elif sort == "score_asc":
            rows = sorted(rows, key=lambda r: (1e9 if r.get("score_prob") is None else float(r.get("score_prob")), r["key"]))
        elif sort == "length_desc":
            rows = sorted(rows, key=lambda r: (-int(r.get("length", 0)), r["key"]))
        elif sort == "length_asc":
            rows = sorted(rows, key=lambda r: (int(r.get("length", 0)), r["key"]))
        else:
            rows = sorted(rows, key=lambda r: r["key"])
        page = rows[offset : offset + limit]
        return {
            "total": len(rows),
            "offset": offset,
            "limit": limit,
            "rows": page,
            "verbs": [{"verb": v, "count": int(self.verb_counts[v])} for v in self.verbs],
            "all_count": len(self.rows),
        }

    def sample(self, key: str, stride: int = 1) -> Dict[str, Any]:
        if key not in self.npz.files:
            raise KeyError(key)
        arr = self.npz[key]
        if arr.ndim != 3 or arr.shape[1] != 22 or arr.shape[2] < 3:
            raise ValueError(f"Expected motion12 shape [T,22,>=3], got {tuple(arr.shape)} for key={key}")
        stride = max(1, int(stride))
        joints = np.asarray(arr[::stride, :, :3], dtype=np.float32)
        finite = np.isfinite(joints)
        if not bool(finite.all()):
            joints = np.nan_to_num(joints, nan=0.0, posinf=0.0, neginf=0.0)
        row = next((r for r in self.rows if r["key"] == key), None)
        item = dict(self.event_items.get(key, {}) or {})
        return {
            "key": key,
            "stride": int(stride),
            "shape": list(arr.shape),
            "joints": np.round(joints, 5).tolist(),
            "bbox": {
                "min": np.round(joints.reshape(-1, 3).min(axis=0), 5).tolist(),
                "max": np.round(joints.reshape(-1, 3).max(axis=0), 5).tolist(),
            },
            "row": row,
            "event_item": item,
            "scores": self.scores_by_key.get(key, []),
            "chains": CHAINS,
            "joint_names": JOINT_NAMES,
        }

    def render_mp4(self, key: str, fps: int = 30, overwrite: bool = False) -> Dict[str, Any]:
        if key not in self.npz.files:
            raise KeyError(key)
        fps = max(1, min(90, int(fps)))
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:14]
        verb, name, _seg = _parse_event_key(key)
        safe_verb = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (verb or "event"))[:40]
        safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (name or "sample"))[:40]
        out_mp4 = self.render_dir / f"{safe_verb}_{safe_name}_{digest}_fps{fps}.mp4"
        if out_mp4.exists() and out_mp4.stat().st_size > 0 and not overwrite:
            return {
                "key": key,
                "mp4": f"/media/{out_mp4.name}",
                "path": str(out_mp4),
                "cached": True,
            }

        arr = self.npz[key]
        if arr.ndim != 3 or arr.shape[1] != 22 or arr.shape[2] < 3:
            raise ValueError(f"Expected motion12 shape [T,22,>=3], got {tuple(arr.shape)} for key={key}")
        joints = np.asarray(arr[:, :, :3], dtype=np.float32)
        joints = np.nan_to_num(joints, nan=0.0, posinf=0.0, neginf=0.0)

        row = next((r for r in self.rows if r["key"] == key), None) or {}
        local_text = str(row.get("local_text", "") or row.get("caption", "") or "").strip()
        title = f"verb: {row.get('verb', verb)} | {row.get('name', name)} | T={joints.shape[0]}"
        if local_text:
            title += f"\nlocal_text: {local_text}"
        title += f"\nkey: {key}"

        os.environ.setdefault("MPLBACKEND", "Agg")
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            py_ffmpeg = Path(sys.executable).resolve().parent / "ffmpeg"
            if py_ffmpeg.exists():
                ffmpeg_bin = str(py_ffmpeg)
        if ffmpeg_bin is not None:
            os.environ["PATH"] = str(Path(ffmpeg_bin).resolve().parent) + os.pathsep + os.environ.get("PATH", "")
            import matplotlib as mpl

            mpl.rcParams["animation.ffmpeg_path"] = str(ffmpeg_bin)
        from common.datautil import animation_multi

        animation_multi(
            [joints],
            str(out_mp4),
            title=title,
            figsize=(10, 10),
            fps=fps,
            hand=False,
        )
        return {
            "key": key,
            "mp4": f"/media/{out_mp4.name}",
            "path": str(out_mp4),
            "cached": False,
        }

    def random_key(self, params: Dict[str, List[str]]) -> str:
        rows = self.list_rows({**params, "offset": ["0"], "limit": ["500"]}).get("rows", [])
        if not rows:
            raise KeyError("No matching samples")
        return random.choice(rows)["key"]

    def info(self) -> Dict[str, Any]:
        return {
            "results_npz": str(self.results_path),
            "scores_jsonl": str(self.scores_path),
            "summary_json": str(self.summary_path),
            "event_cache": str(self.event_cache_path) if self.event_cache_path else "",
            "count": len(self.rows),
            "verbs": len(self.verbs),
            "summary": self.summary,
            "chains": CHAINS,
            "joint_names": JOINT_NAMES,
        }


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>A-Route Motion Bank Viewer</title>
<style>
:root {
  --ink: #18211f;
  --muted: #63716d;
  --line: rgba(24, 33, 31, 0.14);
  --panel: rgba(255, 252, 242, 0.82);
  --paper: #f8f2df;
  --accent: #d45113;
  --accent2: #117c72;
  --blue: #2456a6;
  --shadow: 0 18px 55px rgba(38, 33, 22, 0.18);
}
* { box-sizing: border-box; }
html, body { height: 100%; }
body {
  margin: 0;
  color: var(--ink);
  font-family: "Trebuchet MS", Verdana, sans-serif;
  background:
    radial-gradient(circle at 15% 12%, rgba(212, 81, 19, 0.18), transparent 30%),
    radial-gradient(circle at 90% 5%, rgba(17, 124, 114, 0.14), transparent 28%),
    linear-gradient(135deg, #f4ecd1 0%, #fbf8ea 46%, #e7f0e8 100%);
  overflow: hidden;
}
.app { height: 100vh; display: grid; grid-template-columns: 390px 1fr; gap: 18px; padding: 18px; }
.sidebar, .stageWrap { min-height: 0; border: 1px solid var(--line); background: var(--panel); box-shadow: var(--shadow); backdrop-filter: blur(12px); }
.sidebar { border-radius: 28px; display: flex; flex-direction: column; overflow: hidden; }
.brand { padding: 22px 22px 14px; border-bottom: 1px solid var(--line); }
.brand h1 { margin: 0; font-family: Georgia, "Times New Roman", serif; font-size: 31px; letter-spacing: -0.04em; line-height: 0.95; }
.brand .sub { margin-top: 10px; color: var(--muted); font-size: 12px; line-height: 1.45; word-break: break-all; }
.filters { padding: 14px 16px 10px; display: grid; gap: 10px; border-bottom: 1px solid var(--line); }
.row { display: flex; gap: 8px; align-items: center; }
input, select, button { font: inherit; border: 1px solid var(--line); border-radius: 13px; padding: 9px 10px; background: rgba(255,255,255,0.62); color: var(--ink); }
input { width: 100%; }
select { min-width: 0; width: 100%; }
button { cursor: pointer; transition: transform .12s ease, background .12s ease; }
button:hover { transform: translateY(-1px); background: #fff; }
button.primary { background: var(--ink); color: #fff7df; border-color: var(--ink); }
button.ghost { background: transparent; }
.metaBar { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
.list { overflow: auto; padding: 10px; display: grid; gap: 8px; }
.card { border: 1px solid var(--line); border-radius: 18px; padding: 11px; background: rgba(255,255,255,0.56); cursor: pointer; }
.card:hover { border-color: rgba(212,81,19,.45); }
.card.active { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); background: rgba(255, 244, 222, 0.9); }
.cardTop { display: flex; justify-content: space-between; gap: 10px; align-items: baseline; }
.verb { font-weight: 800; letter-spacing: .02em; color: var(--accent); }
.score { font-family: "Courier New", monospace; font-size: 12px; color: var(--accent2); }
.key { color: var(--muted); font-family: "Courier New", monospace; font-size: 11px; overflow-wrap: anywhere; margin-top: 4px; }
.local { margin-top: 6px; font-size: 13px; line-height: 1.3; }
.tags { display: flex; gap: 5px; flex-wrap: wrap; margin-top: 7px; }
.tag { font-size: 11px; color: #3d4b48; background: rgba(17,124,114,.10); border: 1px solid rgba(17,124,114,.16); border-radius: 999px; padding: 2px 7px; }
.stageWrap { border-radius: 34px; padding: 16px; display: grid; grid-template-rows: auto 1fr auto; gap: 12px; overflow: hidden; }
.topline { display: flex; justify-content: space-between; align-items: start; gap: 16px; padding: 3px 4px 0; }
.title h2 { margin: 0; font-family: Georgia, "Times New Roman", serif; font-size: 31px; letter-spacing: -0.04em; }
.title .details { color: var(--muted); margin-top: 5px; font-size: 13px; overflow-wrap: anywhere; }
.pills { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 7px; }
.pill { border: 1px solid var(--line); border-radius: 999px; padding: 6px 10px; background: rgba(255,255,255,.58); font-size: 12px; }
.videoBox { position: relative; min-height: 0; border-radius: 26px; overflow: hidden; border: 1px solid var(--line); background: #191919; display: none; place-items: center; }
.videoBox video { width: 100%; height: 100%; object-fit: contain; background: #191919; }
.videoStatus { position: absolute; left: 16px; bottom: 14px; color: rgba(24,33,31,.76); font-family: "Courier New", monospace; font-size: 12px; background: rgba(255,252,242,.86); border: 1px solid var(--line); border-radius: 14px; padding: 7px 9px; }
.canvasBox { position: relative; min-height: 0; border-radius: 26px; overflow: hidden; background:
  linear-gradient(rgba(24,33,31,.05) 1px, transparent 1px),
  linear-gradient(90deg, rgba(24,33,31,.05) 1px, transparent 1px),
  radial-gradient(circle at 50% 50%, rgba(255,255,255,.8), rgba(230,225,205,.52));
  background-size: 44px 44px, 44px 44px, cover;
  border: 1px solid var(--line);
}
canvas { width: 100%; height: 100%; display: block; }
.overlay { position: absolute; left: 16px; bottom: 14px; color: rgba(24,33,31,.72); font-family: "Courier New", monospace; font-size: 12px; background: rgba(255,252,242,.78); border: 1px solid var(--line); border-radius: 14px; padding: 7px 9px; }
.controls { display: grid; grid-template-columns: auto 1fr auto auto auto; gap: 10px; align-items: center; }
.renderControls { display: grid; grid-template-columns: auto auto auto 1fr; gap: 10px; align-items: center; }
.legacyCanvasControls { display: grid; }
input[type="range"] { padding: 0; accent-color: var(--accent); }
.scorePanel { border-top: 1px solid var(--line); padding: 12px 4px 2px; display: grid; grid-template-columns: 1fr 260px; gap: 12px; }
.bars { display: grid; gap: 6px; align-content: start; }
.barRow { display: grid; grid-template-columns: 58px 1fr 64px; gap: 8px; align-items: center; font-size: 12px; }
.barTrack { height: 12px; background: rgba(24,33,31,.10); border-radius: 999px; overflow: hidden; }
.barFill { height: 100%; background: linear-gradient(90deg, var(--accent2), #b7a63a); border-radius: 999px; }
.barRow.selected .barFill { background: linear-gradient(90deg, var(--accent), #efb044); }
.eventBox { font-size: 12px; color: var(--muted); line-height: 1.4; overflow: auto; max-height: 118px; }
.empty { padding: 28px; color: var(--muted); text-align: center; }
@media (max-width: 980px) { .app { grid-template-columns: 1fr; grid-template-rows: 45vh 1fr; overflow: auto; } body { overflow: auto; } }
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <h1>A-Route<br/>Motion Bank</h1>
      <div class="sub" id="dataPath">loading...</div>
    </div>
    <div class="filters">
      <div class="row"><input id="search" placeholder="search key / text / parts" /></div>
      <div class="row">
        <select id="verb"></select>
        <select id="sort">
          <option value="key">key</option>
          <option value="score_desc">score high</option>
          <option value="score_asc">score low</option>
          <option value="length_desc">long first</option>
          <option value="length_asc">short first</option>
        </select>
      </div>
      <div class="row">
        <button id="prevBtn" class="ghost">Prev</button>
        <button id="nextBtn" class="ghost">Next</button>
        <button id="randomBtn" class="primary">Random</button>
      </div>
      <div class="metaBar"><span id="countLabel">0 samples</span><span id="pageLabel">0-0</span></div>
    </div>
    <div class="list" id="list"><div class="empty">Loading samples...</div></div>
  </aside>
  <main class="stageWrap">
    <div class="topline">
      <div class="title">
        <h2 id="sampleTitle">Select a sample</h2>
        <div class="details" id="sampleDetails">Use search, verb filters, or random selection.</div>
      </div>
      <div class="pills" id="pills"></div>
    </div>
    <div class="canvasBox">
      <canvas id="stage"></canvas>
      <div class="overlay" id="overlay">frame 0 / 0</div>
    </div>
    <div class="videoBox" id="videoBox">
      <video id="projectVideo" controls playsinline></video>
      <div class="videoStatus" id="videoStatus">Optional MP4 preview.</div>
    </div>
    <div>
      <div class="renderControls">
        <button id="renderBtn" class="ghost">Optional MP4</button>
        <button id="rerenderBtn" class="ghost">Re-render</button>
        <label class="pill"><input id="autoRender" type="checkbox" /> auto</label>
        <label class="pill">fps <input id="renderFps" style="width:64px" type="number" value="30" min="1" max="90" /></label>
      </div>
      <div class="controls legacyCanvasControls">
        <button id="playBtn" class="primary">Play</button>
        <input id="frame" type="range" min="0" max="0" value="0" />
        <select id="view">
          <option value="project" selected>project view</option>
          <option value="front">front</option>
          <option value="side">side</option>
          <option value="threeq">3/4</option>
          <option value="top">top</option>
        </select>
        <label class="pill"><input id="centerRoot" type="checkbox" /> follow root</label>
        <label class="pill">fps <input id="fps" style="width:64px" type="number" value="30" min="1" max="90" /></label>
      </div>
      <div class="scorePanel">
        <div class="bars" id="scoreBars"></div>
        <div class="eventBox" id="eventBox"></div>
      </div>
    </div>
  </main>
</div>
<script>
const state = {offset: 0, limit: 80, rows: [], total: 0, info: null, sample: null, frame: 0, playing: false, lastTs: 0, accum: 0};
const el = id => document.getElementById(id);
const chains = [[0,2,5,8,11],[0,1,4,7,10],[0,3,6,9,12,15],[9,14,17,19,21],[9,13,16,18,20]];
const chainColors = ['#2456a6','#5d7fbd','#18211f','#d45113','#117c72'];
const oldView = {elev: 30 * Math.PI / 180, azim: -120 * Math.PI / 180};
function esc(s){return String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
function fmtScore(x){return x === null || x === undefined || Number.isNaN(Number(x)) ? '-' : Number(x).toFixed(3);}
async function api(path){const r = await fetch(path); if(!r.ok) throw new Error(await r.text()); return r.json();}
async function init(){
  state.info = await api('/api/info');
  el('dataPath').textContent = state.info.results_npz;
  await loadList();
  if(state.rows.length) loadSample(state.rows[0].key);
  requestAnimationFrame(loop);
}
async function loadList(){
  const qs = new URLSearchParams({offset: state.offset, limit: state.limit, verb: el('verb').value, q: el('search').value, sort: el('sort').value});
  const data = await api('/api/list?' + qs.toString());
  state.rows = data.rows; state.total = data.total;
  const verbSel = el('verb');
  if(verbSel.options.length <= 1){
    verbSel.innerHTML = '<option value="">all verbs ('+data.all_count+')</option>' + data.verbs.map(v => `<option value="${esc(v.verb)}">${esc(v.verb)} (${v.count})</option>`).join('');
  }
  el('countLabel').textContent = `${data.total} shown / ${data.all_count} generated`;
  el('pageLabel').textContent = data.total ? `${data.offset+1}-${Math.min(data.offset+data.limit,data.total)}` : '0-0';
  renderList();
}
function renderList(){
  const box = el('list');
  if(!state.rows.length){ box.innerHTML = '<div class="empty">No matching samples.</div>'; return; }
  box.innerHTML = state.rows.map(r => `
    <div class="card ${state.sample && state.sample.key===r.key ? 'active':''}" data-key="${esc(r.key)}">
      <div class="cardTop"><span class="verb">${esc(r.verb)}</span><span class="score">score ${fmtScore(r.score_prob)}</span></div>
      <div class="key">${esc(r.key)}</div>
      <div class="local">${esc(r.local_text || r.caption || '(no text)')}</div>
      <div class="tags"><span class="tag">T ${r.length}</span><span class="tag">cand ${r.num_candidates}</span>${(r.parts_hint||[]).map(p=>`<span class="tag">${esc(p)}</span>`).join('')}</div>
    </div>`).join('');
  box.querySelectorAll('.card').forEach(c => c.onclick = () => loadSample(c.dataset.key));
}
async function loadSample(key){
  state.sample = await api('/api/sample?key=' + encodeURIComponent(key));
  state.frame = 0; state.playing = true;
  el('frame').max = Math.max(0, state.sample.joints.length - 1); el('frame').value = 0;
  const row = state.sample.row || {};
  el('sampleTitle').textContent = `${row.verb || ''} / ${row.name || ''}`;
  el('sampleDetails').textContent = key + ' | ' + (row.local_text || row.caption || '');
  el('pills').innerHTML = `<span class="pill">T ${state.sample.joints.length}</span><span class="pill">score ${fmtScore(row.score_prob)}</span><span class="pill">selected ${row.selected_candidate ?? '-'}</span>`;
  el('videoBox').style.display = 'none';
  el('projectVideo').removeAttribute('src');
  el('projectVideo').load();
  el('videoStatus').textContent = 'Optional MP4 preview.';
  renderScores(); renderEvent(); renderList(); draw();
  if(el('autoRender').checked) renderProjectMp4(false);
}
function renderScores(){
  const scores = (state.sample && state.sample.scores) || [];
  if(!scores.length){ el('scoreBars').innerHTML = '<div class="empty">No judge scores.</div>'; return; }
  el('scoreBars').innerHTML = scores.map(s => {
    const v = Math.max(0, Math.min(1, Number(s.score_prob)||0));
    return `<div class="barRow ${s.selected?'selected':''}"><div>cand ${s.candidate_index}</div><div class="barTrack"><div class="barFill" style="width:${v*100}%"></div></div><div>${fmtScore(s.score_prob)}</div></div>`;
  }).join('');
}
function renderEvent(){
  const row = (state.sample && state.sample.row) || {};
  const item = (state.sample && state.sample.event_item) || {};
  const event = item.event || {};
  el('eventBox').innerHTML = `<b>local</b>: ${esc(row.local_text || '')}<br/><b>modifier</b>: ${esc(row.modifier_text || '')}<br/><b>caption</b>: ${esc(row.caption || item.caption || '')}<br/><b>parts_hint</b>: ${esc((row.parts_hint||[]).join(', '))}<br/><b>seg</b>: ${esc(JSON.stringify(row.seg || []))}`;
}
async function renderProjectMp4(overwrite=false){
  if(!state.sample){ return; }
  el('videoBox').style.display = 'grid';
  const key = state.sample.key;
  const fps = Math.max(1, Math.min(90, Number(el('renderFps').value)||30));
  el('videoStatus').textContent = overwrite ? 'Re-rendering project MP4...' : 'Rendering/loading project MP4...';
  el('renderBtn').disabled = true;
  el('rerenderBtn').disabled = true;
  try {
    const qs = new URLSearchParams({key, fps, overwrite: overwrite ? '1' : '0'});
    const rec = await api('/api/render?' + qs.toString());
    const url = rec.mp4 + '?t=' + Date.now();
    const video = el('projectVideo');
    video.src = url;
    video.load();
    video.play().catch(() => {});
    el('videoStatus').textContent = (rec.cached ? 'Cached project MP4' : 'Rendered project MP4') + ' | ' + key;
  } catch(err) {
    console.error(err);
    el('videoStatus').textContent = 'Render failed: ' + (err.message || err);
  } finally {
    el('renderBtn').disabled = false;
    el('rerenderBtn').disabled = false;
  }
}
function projectedPoints(frame){
  const joints = state.sample.joints[frame];
  const center = el('centerRoot').checked ? joints[0] : [0,0,0];
  const view = el('view').value;
  return joints.map(p => {
    // Match the old matplotlib animation setup: joints[..., [0,2,1]]
    // then view_init(elev=30, azim=-120) for the default project view.
    const x = p[0] - center[0];
    const y = p[2] - center[2];
    const z = p[1] - center[1];
    if(view === 'project'){
      const ca = Math.cos(oldView.azim), sa = Math.sin(oldView.azim);
      const ce = Math.cos(oldView.elev), se = Math.sin(oldView.elev);
      const xr = ca * x - sa * y;
      const yr = sa * x + ca * y;
      const sx = xr;
      const sy = ce * z - se * yr;
      const depth = se * z + ce * yr;
      return [sx, sy, depth];
    }
    if(view === 'side') return [y, z, x];
    if(view === 'threeq') return [0.72 * x - 0.72 * y, z, 0.72 * x + 0.72 * y];
    if(view === 'top') return [x, y, z];
    return [x, z, y];
  });
}
function fitScale(){
  if(!state.sample) return {minX:-1,maxX:1,minY:-1,maxY:1};
  let minX=1e9, minY=1e9, maxX=-1e9, maxY=-1e9;
  const step = Math.max(1, Math.floor(state.sample.joints.length / 60));
  for(let f=0; f<state.sample.joints.length; f+=step){
    for(const p of projectedPoints(f)){ minX=Math.min(minX,p[0]); maxX=Math.max(maxX,p[0]); minY=Math.min(minY,p[1]); maxY=Math.max(maxY,p[1]); }
  }
  if(maxX-minX < .01){minX-=1; maxX+=1;} if(maxY-minY < .01){minY-=1; maxY+=1;}
  return {minX,maxX,minY,maxY};
}
function draw(){
  const canvas = el('stage');
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width*dpr)); canvas.height = Math.max(1, Math.floor(rect.height*dpr));
  const ctx = canvas.getContext('2d'); ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,rect.width,rect.height);
  if(!state.sample){ return; }
  const pts = projectedPoints(state.frame);
  const fit = fitScale();
  const pad = 46;
  const sx = (rect.width-pad*2)/(fit.maxX-fit.minX), sy = (rect.height-pad*2)/(fit.maxY-fit.minY);
  const scale = Math.max(30, Math.min(sx,sy));
  const cx = rect.width/2 - (fit.minX+fit.maxX)*0.5*scale;
  const cy = rect.height/2 + (fit.minY+fit.maxY)*0.5*scale;
  const P = p => [cx + p[0]*scale, cy - p[1]*scale];
  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  // Approximate the old gray floor plane, but keep it cheap and interactive.
  ctx.fillStyle = 'rgba(96, 96, 96, 0.16)';
  ctx.strokeStyle = 'rgba(96, 96, 96, 0.20)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.ellipse(rect.width * 0.52, rect.height * 0.68, rect.width * 0.34, rect.height * 0.10, -0.10, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  // Root trail. With follow-root off (default), this shows global displacement.
  ctx.strokeStyle = 'rgba(212,81,19,.44)'; ctx.lineWidth = 2.5;
  ctx.beginPath();
  const stride = Math.max(1, Math.floor(state.sample.joints.length/100));
  for(let f=0; f<state.sample.joints.length; f+=stride){
    const root = projectedPoints(f)[0]; const q = P(root);
    if(f===0) ctx.moveTo(q[0],q[1]); else ctx.lineTo(q[0],q[1]);
  }
  ctx.stroke();
  chains.forEach((chain, i) => {
    ctx.strokeStyle = chainColors[i % chainColors.length]; ctx.lineWidth = 4;
    ctx.beginPath();
    chain.forEach((jid, j) => { const q = P(pts[jid]); if(j===0) ctx.moveTo(q[0], q[1]); else ctx.lineTo(q[0], q[1]); });
    ctx.stroke();
  });
  pts.forEach((p, jid) => { const q=P(p); ctx.beginPath(); ctx.fillStyle = jid===0 ? '#d45113' : '#18211f'; ctx.arc(q[0], q[1], jid===0 ? 5 : 3.2, 0, Math.PI*2); ctx.fill(); });
  const row = state.sample.row || {};
  const follow = el('centerRoot').checked ? 'follow-root' : 'global';
  el('overlay').textContent = `frame ${state.frame+1}/${state.sample.joints.length} | ${row.verb || ''} | ${follow} | old-view`;
}
function loop(ts){
  if(state.playing && state.sample){
    const fps = Math.max(1, Math.min(90, Number(el('fps').value)||30));
    if(!state.lastTs) state.lastTs = ts;
    state.accum += ts - state.lastTs; state.lastTs = ts;
    const stepMs = 1000 / fps;
    while(state.accum >= stepMs){ state.frame = (state.frame + 1) % state.sample.joints.length; state.accum -= stepMs; }
    el('frame').value = state.frame; draw();
  } else { state.lastTs = ts; }
  requestAnimationFrame(loop);
}
el('search').addEventListener('keydown', e => { if(e.key==='Enter'){state.offset=0; loadList();} });
el('verb').onchange = () => {state.offset=0; loadList();};
el('sort').onchange = () => {state.offset=0; loadList();};
el('prevBtn').onclick = () => {state.offset=Math.max(0,state.offset-state.limit); loadList();};
el('nextBtn').onclick = () => {if(state.offset+state.limit<state.total){state.offset+=state.limit; loadList();}};
el('randomBtn').onclick = async () => { const qs = new URLSearchParams({verb: el('verb').value, q: el('search').value, sort: el('sort').value}); const r = await api('/api/random?' + qs.toString()); loadSample(r.key); };
el('renderBtn').onclick = () => renderProjectMp4(false);
el('rerenderBtn').onclick = () => renderProjectMp4(true);
el('playBtn').onclick = () => {state.playing=!state.playing; el('playBtn').textContent=state.playing?'Pause':'Play';};
el('frame').oninput = () => {state.frame=Number(el('frame').value); draw();};
el('view').onchange = draw; el('centerRoot').onchange = draw;
window.addEventListener('resize', draw);
window.addEventListener('keydown', e => { if(e.code==='Space'){e.preventDefault(); el('playBtn').click();} if(e.key==='ArrowRight' && state.sample){state.frame=(state.frame+1)%state.sample.joints.length; el('frame').value=state.frame; draw();} if(e.key==='ArrowLeft' && state.sample){state.frame=(state.frame-1+state.sample.joints.length)%state.sample.joints.length; el('frame').value=state.frame; draw();} });
init().catch(err => { console.error(err); document.body.innerHTML = '<pre style="padding:30px">'+esc(err.stack||err)+'</pre>'; });
</script>
</body>
</html>
"""


class ViewerHandler(BaseHTTPRequestHandler):
    bank: ResultBank

    def log_message(self, fmt: str, *args: Any) -> None:
        print("[viewer] " + fmt % args)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, status: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(status, data, "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)
        try:
            if path == "/" or path == "/index.html":
                self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/info":
                self._json(self.bank.info())
            elif path == "/api/list":
                self._json(self.bank.list_rows(params))
            elif path == "/api/sample":
                key = unquote(params.get("key", [""])[0])
                stride = int(params.get("stride", [1])[0])
                self._json(self.bank.sample(key, stride=stride))
            elif path == "/api/render":
                key = unquote(params.get("key", [""])[0])
                fps = int(params.get("fps", [30])[0])
                overwrite = str(params.get("overwrite", ["0"])[0]).lower() in {"1", "true", "yes"}
                self._json(self.bank.render_mp4(key, fps=fps, overwrite=overwrite))
            elif path == "/api/random":
                self._json({"key": self.bank.random_key(params)})
            elif path.startswith("/media/"):
                filename = Path(unquote(path[len("/media/") :])).name
                mp4_path = (self.bank.render_dir / filename).resolve()
                if mp4_path.parent != self.bank.render_dir.resolve() or not mp4_path.exists():
                    self._json({"error": f"media not found: {filename}"}, status=404)
                    return
                data = mp4_path.read_bytes()
                self._send(200, data, "video/mp4")
            elif path == "/api/download_npz":
                data = self.bank.results_path.read_bytes()
                ctype = mimetypes.guess_type(str(self.bank.results_path))[0] or "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(self.bank.results_path.name)}")
                self.end_headers()
                self.wfile.write(data)
            else:
                self._json({"error": f"not found: {path}"}, status=404)
        except Exception as exc:
            self._json({"error": str(exc), "type": exc.__class__.__name__}, status=500)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Serve an interactive web viewer for motion12 result npz banks.")
    parser.add_argument("--results_npz", type=str, default="", required=True, help="Path to a results_motion12.npz bank (key-value npz, event_key -> [T,22,12]).")
    parser.add_argument("--scores_jsonl", type=str, default="", help="Path to scores_all.jsonl. Defaults to sibling of results_npz.")
    parser.add_argument("--summary_json", type=str, default="", help="Path to summary.json. Defaults to sibling of results_npz.")
    parser.add_argument("--event_cache", type=str, default=DEFAULT_EVENT_CACHE)
    parser.add_argument("--event_split", type=str, default="test")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bank = ResultBank(args)
    ViewerHandler.bank = bank
    server = ThreadingHTTPServer((args.host, int(args.port)), ViewerHandler)
    url = f"http://{args.host}:{int(args.port)}/"
    print(f"[viewer] results={bank.results_path}", flush=True)
    print(f"[viewer] samples={len(bank.rows)} verbs={len(bank.verbs)}", flush=True)
    print(f"[viewer] open {url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[viewer] stopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
