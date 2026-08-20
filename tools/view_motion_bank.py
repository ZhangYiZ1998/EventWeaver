#!/usr/bin/env python3
"""Serve a browser viewer for one rotroot135 motion bank.

The sidebar lists every sample in the bank -- its verb or name, its frame count,
and its conditioning text when one is available -- and the main pane plays the
selected sample back as an animated 22-joint skeleton. This is the quickest way
to look through what a generation run actually produced, one sample at a time,
without rendering any video.

Input is a pickle-free NPZ mapping each sample key to a float-compatible
``[T, 135]`` array: 22-joint rot6d in ``0:132`` and first-frame-relative root XYZ
in ``132:135``. Keys of the form ``{name}::txt00`` are paired with a sibling
``{name}::text`` entry when the bank carries its own captions; otherwise
``--text-map`` supplies them from a JSONL file.

The server binds ``127.0.0.1`` unless ``--host`` says otherwise, and ``--port 0``
picks any free port. Working on a remote machine, forward it with the ``ssh -L``
line the tool prints on startup.

Example:
    python tools/view_motion_bank.py \\
        --bank motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/eval_npz/run_00.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

# Fixed 22-joint skeleton constants

TOOL_MANIFEST = {
    "summary": "Serves a browser viewer that plays back each sample in one rotroot135 bank as a skeleton.",
    "when_to_use": (
        "Reach for this to look through a generation run sample by sample: the sidebar lists every "
        "key with its verb, frame count and conditioning text, and selecting one animates its "
        "22-joint skeleton in the main pane. It answers 'what did this run actually produce' faster "
        "than rendering video, and it is the only tool here that needs no assets beyond the bank "
        "itself. Use render_motion instead when you want files rather than a look."
    ),
    "requires_model": False,
    "interactive": True,
    "inputs": (
        "One pickle-free NPZ mapping each sample key to a float-compatible [T,135] rotroot135 array "
        "(22-joint rot6d in 0:132, first-frame-relative root XYZ in 132:135). Keys shaped "
        "{name}::txt00 pair with a sibling {name}::text entry when the bank carries its own captions; "
        "otherwise --text-map reads them from a JSONL file."
    ),
    "outputs": (
        "Nothing is written to disk. The tool serves HTML plus JSON APIs on --host/--port until "
        "interrupted; with --json it first prints one object carrying url, bank, samples and "
        "text_map_entries so a caller can find the server it just started."
    ),
    "example": (
        "python tools/view_motion_bank.py --bank motionlab/experiments/rfmotion_seperate/"
        "custom138_text_baseline_2gpu/eval_npz/run_00.npz --port 0 --json"
    ),
}

PARENTS_22 = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]

REST_JOINTS_22 = np.array([
    [ 0.00312,  -0.35141,   0.01204],
    [ 0.06131,  -0.44417,  -0.01396],
    [-0.06014,  -0.45532,  -0.00921],
    [ 0.00036,  -0.24152,  -0.01558],
    [ 0.11601,  -0.82292,  -0.02336],
    [-0.10435,  -0.81770,  -0.02604],
    [ 0.00981,  -0.10966,  -0.02152],
    [ 0.07255,  -1.22598,  -0.05524],
    [-0.08894,  -1.22842,  -0.04623],
    [-0.00152,  -0.05743,   0.00693],
    [ 0.11981,  -1.28398,   0.06298],
    [-0.12775,  -1.28676,   0.07282],
    [-0.01369,   0.10774,  -0.02469],
    [ 0.04484,   0.02752,  -0.00029],
    [-0.04922,   0.02691,  -0.00647],
    [ 0.01110,   0.26819,  -0.00395],
    [ 0.16408,   0.08524,  -0.01576],
    [-0.15179,   0.08043,  -0.01914],
    [ 0.41820,   0.01309,  -0.05821],
    [-0.42294,   0.04394,  -0.04561],
    [ 0.67019,   0.03631,  -0.06069],
    [-0.67221,   0.03941,  -0.06093],
], dtype=np.float32)

CHAINS = [
    [0, 2, 5, 8, 11],
    [0, 1, 4, 7, 10],
    [0, 3, 6, 9, 12, 15],
    [9, 14, 17, 19, 21],
    [9, 13, 16, 18, 20],
]

JOINT_NAMES = [
    "pelvis","left_hip","right_hip","spine1","left_knee","right_knee",
    "spine2","left_ankle","right_ankle","spine3","left_foot","right_foot",
    "neck","left_collar","right_collar","head","left_shoulder","right_shoulder",
    "left_elbow","right_elbow","left_wrist","right_wrist",
]

# Forward kinematics

def rot6d_to_rotmat(d6: np.ndarray) -> np.ndarray:
    """Convert repository row-vector rot6d features into rotation matrices.

    Args:
        d6: Floating array shaped ``[...,6]``. Values are dimensionless and may
            be unnormalized.

    Returns:
        Array shaped ``[...,3,3]`` with orthonormal basis vectors stacked as
        matrix rows, matching the repository's shared conversion convention.

    Notes:
        The ``1e-8`` guard avoids division by zero but degenerate/collinear inputs
        can still produce a non-rotation matrix.
    """
    a1 = d6[..., :3]
    a2 = d6[..., 3:]
    n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    b1 = a1 / np.where(n1 > 1e-8, n1, 1.0)
    b2_ = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    n2 = np.linalg.norm(b2_, axis=-1, keepdims=True)
    b2 = b2_ / np.where(n2 > 1e-8, n2, 1.0)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack([b1, b2, b3], axis=-2)


def forward_kinematics(rot_mats: np.ndarray, root_pos: np.ndarray) -> np.ndarray:
    """Recover global joints using the fixed 22-joint rest skeleton.

    Args:
        rot_mats: Floating array shaped ``[T,22,3,3]`` using local rotations.
        root_pos: Floating array shaped ``[T,3]`` containing root XYZ in meters.

    Returns:
        Joint positions shaped ``[T,22,3]`` in meters. FK results are made
        root-relative before ``root_pos`` is added.
    """
    T, J = rot_mats.shape[:2]
    rj = REST_JOINTS_22
    local_t = np.zeros((T, J, 4, 4), dtype=np.float32)
    local_t[..., 3, 3] = 1.0
    local_t[..., :3, :3] = rot_mats
    for j in range(J):
        p = PARENTS_22[j]
        local_t[:, j, :3, 3] = rj[j] if p < 0 else rj[j] - rj[p]
    global_t = local_t.copy()
    for j in range(1, J):
        p = PARENTS_22[j]
        global_t[:, j] = global_t[:, p] @ local_t[:, j]
    joints = global_t[..., :3, 3]
    joints -= joints[:, 0:1, :]
    joints += root_pos[:, None, :]
    return joints


def features_to_joints(arr: np.ndarray) -> np.ndarray:
    """Convert a denormalized rotroot135 sequence into global joints.

    Args:
        arr: Floating array shaped ``[T,135]`` with 22-joint rot6d in ``0:132``
            and root XYZ in ``132:135``.

    Returns:
        Joint positions shaped ``[T,22,3]`` in meters.
    """
    T = arr.shape[0]
    rot6d    = arr[:, :132].reshape(T, 22, 6)
    root_pos = arr[:, 132:135]
    rot_mats = rot6d_to_rotmat(rot6d)
    return forward_kinematics(rot_mats, root_pos)


# NPZ-backed motion bank

class MotionBank:
    """Index a rotroot135 NPZ and expose JSON-serializable viewer records.

    Args:
        npz_path: Path to a pickle-free NPZ mapping keys to ``[T,135]`` arrays.
        text_map: Optional mapping from parsed motion names to caption strings.

    Attributes:
        rows: Sorted metadata dictionaries with key, verb, name, uninterpreted
            stored segment bounds, run tag, frame count, and optional text.
        verbs: Sorted distinct nonempty verbs parsed from sample keys.
    """
    def __init__(self, npz_path: str, text_map: dict | None = None):
        self.path = Path(npz_path).resolve()
        self.npz  = np.load(str(self.path), allow_pickle=False)
        self.keys = sorted(self.npz.files)
        self.text_map: dict[str, str] = text_map or {}
        self.rows = self._build_rows()
        verbs_seen: set[str] = set()
        self.verbs: list[str] = []
        for r in self.rows:
            v = r["verb"]
            if v and v not in verbs_seen:
                verbs_seen.add(v)
                self.verbs.append(v)
        self.verbs.sort()

    def _parse_key(self, key: str):
        """Parse ``verb|name|start|end[::tag]`` or ``name[::tag]`` keys.

        Returns:
            Tuple ``(verb, name, seg, run_tag)``. ``seg`` is metadata only: its
            stored end convention is preserved and never used as a Python bound.
        """
        parts = key.split("::")
        run_tag = parts[1] if len(parts) > 1 else ""
        core = parts[0]
        if "|" in core:
            fields = core.split("|")
            verb = fields[0] if fields else ""
            name = fields[1] if len(fields) > 1 else ""
            seg: list[int] = []
            if len(fields) >= 4:
                try: seg = [int(fields[2]), int(fields[3])]
                except Exception: pass
        else:
            verb = ""
            name = core
            seg = []
        return verb, name, seg, run_tag

    def _build_rows(self):
        rows = []
        for key in self.keys:
            verb, name, seg, run_tag = self._parse_key(key)
            T = int(self.npz[key].shape[0])
            rows.append({
                "key": key, "verb": verb, "name": name,
                "seg": seg, "run": run_tag, "T": T,
                "text": self.text_map.get(name, ""),
            })
        rows.sort(key=lambda r: (r["verb"], r["key"]))
        return rows

    def list_rows(self, params: dict) -> dict:
        """Filter, sort, and paginate motion metadata for ``/api/list``.

        Args:
            params: ``parse_qs``-style mapping. Supported fields are exact
                ``verb``, key substring ``q``, ``sort``, ``offset``, and ``limit``.
                Limit is clamped to ``[1,500]`` and defaults to 80.

        Returns:
            JSON-ready dictionary containing ``rows``, pagination counts, the
            complete verb list, and total unfiltered sample count.
        """
        verb  = (params.get("verb", [""])[0] or "").strip()
        q     = (params.get("q",    [""])[0] or "").strip().lower()
        sort  = (params.get("sort", ["key"])[0] or "key")
        try: offset = max(0, int(params.get("offset", [0])[0]))
        except Exception: offset = 0
        try: limit = max(1, min(500, int(params.get("limit", [80])[0])))
        except Exception: limit = 80
        rows = self.rows
        if verb:
            rows = [r for r in rows if r["verb"] == verb]
        if q:
            rows = [r for r in rows if q in r["key"].lower()]
        if sort == "length_desc":
            rows = sorted(rows, key=lambda r: (-r["T"], r["key"]))
        elif sort == "length_asc":
            rows = sorted(rows, key=lambda r: (r["T"], r["key"]))
        else:
            rows = sorted(rows, key=lambda r: r["key"])
        page = rows[offset:offset + limit]
        return {
            "total": len(rows), "offset": offset, "limit": limit, "rows": page,
            "verbs": [{"verb": v} for v in self.verbs],
            "all_count": len(self.rows),
        }

    def sample(self, key: str, stride: int = 1) -> dict:
        """Reconstruct and serialize one sample for ``/api/sample``.

        Args:
            key: Exact NPZ member name.
            stride: Positive temporal subsampling step; values below one become one.

        Returns:
            JSON-ready dictionary with rounded joints shaped
            ``[ceil(T/stride),22,3]``, skeleton metadata, parsed row metadata, and
            optional caption text. Nonfinite joints are replaced with zeros.

        Raises:
            KeyError: If ``key`` is absent from the archive.
        """
        if key not in self.npz.files:
            raise KeyError(key)
        arr = self.npz[key].astype(np.float32)
        joints = features_to_joints(arr)         # (T, 22, 3)
        stride = max(1, int(stride))
        joints = joints[::stride]
        finite = np.isfinite(joints)
        if not bool(finite.all()):
            joints = np.nan_to_num(joints, nan=0.0, posinf=0.0, neginf=0.0)
        row = next((r for r in self.rows if r["key"] == key), {})
        return {
            "key": key, "stride": stride,
            "joints": np.round(joints, 5).tolist(),
            "chains": CHAINS,
            "joint_names": JOINT_NAMES,
            "row": row,
            "text": row.get("text", ""),
        }

    def info(self) -> dict:
        return {
            "results_npz": str(self.path),
            "count": len(self.rows),
            "verbs": len(self.verbs),
            "chains": CHAINS,
            "joint_names": JOINT_NAMES,
        }


# HTTP service

class Handler(BaseHTTPRequestHandler):
    """Serve the embedded UI and read-only MotionBank JSON endpoints.

    ``bank`` is assigned once by :func:`main`. GET routes are ``/``,
    ``/api/info``, ``/api/list``, ``/api/sample``, and ``/api/random``; errors are
    returned as JSON with HTTP 404 or 500 status.
    """
    bank: MotionBank

    def log_message(self, fmt, *args):
        print("[viz] " + fmt % args)

    def _send(self, status: int, body: bytes, ct: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(status, data, "application/json; charset=utf-8")

    def do_GET(self):
        """Dispatch one HTTP GET request to the UI or MotionBank API."""
        parsed = urlparse(self.path)
        path   = parsed.path
        params = parse_qs(parsed.query)
        try:
            if path in ("/", "/index.html"):
                self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/info":
                self._json(self.bank.info())
            elif path == "/api/list":
                self._json(self.bank.list_rows(params))
            elif path == "/api/sample":
                key    = unquote(params.get("key", [""])[0])
                stride = int(params.get("stride", [1])[0])
                self._json(self.bank.sample(key, stride=stride))
            elif path == "/api/random":
                verb = (params.get("verb", [""])[0] or "")
                rows = [r for r in self.bank.rows if not verb or r["verb"] == verb]
                if not rows:
                    self._json({"error": "no rows"}, 404); return
                import random
                self._json({"key": random.choice(rows)["key"]})
            else:
                self._json({"error": f"not found: {path}"}, 404)
        except KeyError as e:
            self._json({"error": f"key not found: {e}"}, 404)
        except Exception as e:
            self._json({"error": str(e)}, 500)


# Embedded browser UI

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Motion NPZ Viewer</title>
<style>
:root {
  --ink: #18211f;
  --muted: #63716d;
  --line: rgba(24,33,31,.14);
  --panel: rgba(255,252,242,.82);
  --paper: #f8f2df;
  --accent: #d45113;
  --accent2: #117c72;
  --blue: #2456a6;
  --shadow: 0 18px 55px rgba(38,33,22,.18);
}
* { box-sizing: border-box; }
html, body { height: 100%; }
body {
  margin: 0; color: var(--ink);
  font-family: "Trebuchet MS", Verdana, sans-serif;
  background:
    radial-gradient(circle at 15% 12%, rgba(212,81,19,.18), transparent 30%),
    radial-gradient(circle at 90% 5%, rgba(17,124,114,.14), transparent 28%),
    linear-gradient(135deg, #f4ecd1 0%, #fbf8ea 46%, #e7f0e8 100%);
  overflow: hidden;
}
.app { height: 100vh; display: grid; grid-template-columns: 380px 1fr; gap: 18px; padding: 18px; }
.sidebar, .stageWrap { min-height: 0; border: 1px solid var(--line); background: var(--panel); box-shadow: var(--shadow); backdrop-filter: blur(12px); }
.sidebar { border-radius: 28px; display: flex; flex-direction: column; overflow: hidden; }
.brand { padding: 22px 22px 14px; border-bottom: 1px solid var(--line); }
.brand h1 { margin: 0; font-family: Georgia, "Times New Roman", serif; font-size: 28px; letter-spacing: -.04em; line-height: .95; }
.brand .sub { margin-top: 10px; color: var(--muted); font-size: 11px; line-height: 1.45; word-break: break-all; }
.filters { padding: 14px 16px 10px; display: grid; gap: 10px; border-bottom: 1px solid var(--line); }
.row { display: flex; gap: 8px; align-items: center; }
input, select, button { font: inherit; border: 1px solid var(--line); border-radius: 13px; padding: 8px 10px; background: rgba(255,255,255,.62); color: var(--ink); }
input { width: 100%; }
select { min-width: 0; width: 100%; }
button { cursor: pointer; transition: transform .12s ease, background .12s ease; }
button:hover { transform: translateY(-1px); background: #fff; }
button.primary { background: var(--ink); color: #fff7df; border-color: var(--ink); }
button.ghost { background: transparent; }
.metaBar { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
.list { overflow: auto; padding: 10px; display: grid; gap: 8px; flex: 1; }
.card { border: 1px solid var(--line); border-radius: 18px; padding: 11px; background: rgba(255,255,255,.56); cursor: pointer; }
.card:hover { border-color: rgba(212,81,19,.45); }
.card.active { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); background: rgba(255,244,222,.9); }
.cardTop { display: flex; justify-content: space-between; gap: 10px; align-items: baseline; }
.verb { font-weight: 800; letter-spacing: .02em; color: var(--accent); }
.tlen { font-family: "Courier New", monospace; font-size: 12px; color: var(--accent2); }
.key { color: var(--muted); font-family: "Courier New", monospace; font-size: 10px; overflow-wrap: anywhere; margin-top: 4px; }
.cardText { color: var(--ink); font-size: 11px; margin-top: 5px; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; line-height: 1.4; }
.stageWrap { border-radius: 34px; padding: 16px; display: grid; grid-template-rows: auto auto 1fr auto; gap: 12px; overflow: hidden; }
.textBox { background: rgba(255,255,255,.55); border: 1px solid var(--line); border-radius: 16px; padding: 10px 14px; font-size: 14px; line-height: 1.55; color: var(--ink); word-break: break-word; min-height: 42px; }
.topline { display: flex; justify-content: space-between; align-items: start; gap: 16px; padding: 3px 4px 0; }
.title h2 { margin: 0; font-family: Georgia, "Times New Roman", serif; font-size: 28px; letter-spacing: -.04em; }
.title .details { color: var(--muted); margin-top: 5px; font-size: 13px; overflow-wrap: anywhere; }
.pills { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 7px; }
.pill { border: 1px solid var(--line); border-radius: 999px; padding: 6px 10px; background: rgba(255,255,255,.58); font-size: 12px; }
.canvasBox {
  position: relative; min-height: 0; border-radius: 26px; overflow: hidden;
  background:
    linear-gradient(rgba(24,33,31,.05) 1px, transparent 1px),
    linear-gradient(90deg, rgba(24,33,31,.05) 1px, transparent 1px),
    radial-gradient(circle at 50% 50%, rgba(255,255,255,.8), rgba(230,225,205,.52));
  background-size: 44px 44px, 44px 44px, cover;
  border: 1px solid var(--line);
}
canvas { width: 100%; height: 100%; display: block; cursor: grab; }
canvas:active { cursor: grabbing; }
.overlay { position: absolute; left: 16px; bottom: 14px; color: rgba(24,33,31,.72); font-family: "Courier New", monospace; font-size: 12px; background: rgba(255,252,242,.78); border: 1px solid var(--line); border-radius: 14px; padding: 7px 9px; }
.controls { display: grid; grid-template-columns: auto 1fr auto auto auto auto; gap: 10px; align-items: center; }
input[type="range"] { padding: 0; accent-color: var(--accent); }
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <h1>Motion NPZ<br/>Viewer</h1>
      <div class="sub" id="dataPath">loading...</div>
    </div>
    <div class="filters">
      <div class="row">
        <input id="search" placeholder="Search key..." />
      </div>
      <div class="row">
        <select id="verb"></select>
        <select id="sort">
          <option value="key">key</option>
          <option value="length_desc">Longest first</option>
          <option value="length_asc">Shortest first</option>
        </select>
      </div>
      <div class="row">
        <button id="prevBtn" class="ghost">Prev</button>
        <button id="nextBtn" class="ghost">Next</button>
        <button id="randomBtn" class="primary">Random</button>
      </div>
      <div class="metaBar"><span id="countLabel">0 samples</span><span id="pageLabel">0–0</span></div>
    </div>
    <div class="list" id="list"><div style="padding:28px;color:var(--muted);text-align:center">Loading...</div></div>
  </aside>
  <main class="stageWrap">
    <div class="topline">
      <div class="title">
        <h2 id="sampleTitle">Select a sequence</h2>
        <div class="details" id="sampleDetails">Pick one from the list, or hit Random</div>
      </div>
      <div class="pills" id="pills"></div>
    </div>
    <div class="textBox" id="textBox" style="display:none"></div>
    <div class="canvasBox">
      <canvas id="stage"></canvas>
      <div class="overlay" id="overlay">frame 0 / 0</div>
    </div>
    <div class="controls">
      <button id="playBtn" class="primary">Play</button>
      <input id="frame" type="range" min="0" max="0" value="0" />
      <select id="view">
        <option value="project" selected>project</option>
        <option value="front">front</option>
        <option value="side">side</option>
        <option value="threeq">3/4</option>
        <option value="top">top</option>
      </select>
      <label class="pill"><input id="centerRoot" type="checkbox" /> follow root</label>
      <label class="pill">fps <input id="fps" style="width:52px" type="number" value="30" min="1" max="90" /></label>
    </div>
  </main>
</div>
<script>
const state = {offset:0, limit:80, rows:[], total:0, info:null, sample:null, frame:0, playing:false, lastTs:0, accum:0};
const el = id => document.getElementById(id);
const chains = [[0,2,5,8,11],[0,1,4,7,10],[0,3,6,9,12,15],[9,14,17,19,21],[9,13,16,18,20]];
const chainColors = ['#2456a6','#5d7fbd','#18211f','#d45113','#117c72'];
const oldView = {elev: 30*Math.PI/180, azim: -120*Math.PI/180};
function esc(s){return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
async function api(path){const r=await fetch(path); if(!r.ok) throw new Error(await r.text()); return r.json();}

async function init(){
  state.info = await api('/api/info');
  el('dataPath').textContent = state.info.results_npz;
  await loadList();
  if(state.rows.length) loadSample(state.rows[0].key);
  requestAnimationFrame(loop);
}

async function loadList(){
  const qs = new URLSearchParams({offset:state.offset, limit:state.limit, verb:el('verb').value, q:el('search').value, sort:el('sort').value});
  const data = await api('/api/list?'+qs);
  state.rows = data.rows; state.total = data.total;
  const verbSel = el('verb');
  if(verbSel.options.length <= 1){
    verbSel.innerHTML = '<option value="">All verbs ('+data.all_count+')</option>' +
      data.verbs.map(v=>`<option value="${esc(v.verb)}">${esc(v.verb)}</option>`).join('');
  }
  el('countLabel').textContent = `${data.total} / ${data.all_count}`;
  el('pageLabel').textContent = data.total ? `${data.offset+1}–${Math.min(data.offset+data.limit,data.total)}` : '0–0';
  renderList();
}

function renderList(){
  const box = el('list');
  if(!state.rows.length){box.innerHTML='<div style="padding:28px;color:var(--muted);text-align:center">No matches</div>';return;}
  box.innerHTML = state.rows.map(r=>`
    <div class="card ${state.sample&&state.sample.key===r.key?'active':''}" data-key="${esc(r.key)}">
      <div class="cardTop"><span class="verb">${esc(r.verb||r.name)}</span><span class="tlen">T ${r.T}</span></div>
      <div class="key">${esc(r.key)}</div>
      ${r.text?`<div class="cardText">${esc(r.text)}</div>`:''}
    </div>`).join('');
  box.querySelectorAll('.card').forEach(c=>c.onclick=()=>loadSample(c.dataset.key));
}

async function loadSample(key){
  state.sample = await api('/api/sample?key='+encodeURIComponent(key));
  state.frame=0; state.playing=true;
  el('frame').max = Math.max(0,state.sample.joints.length-1); el('frame').value=0;
  const row = state.sample.row||{};
  el('sampleTitle').textContent = row.verb ? `${row.verb} / ${row.name}` : row.name || key;
  el('sampleDetails').textContent = key + (row.run ? '  run: '+row.run : '');
  el('pills').innerHTML = `<span class="pill">T ${state.sample.joints.length}</span><span class="pill">${(state.sample.joints.length/30).toFixed(2)}s</span>`;
  const txt = state.sample.text || '';
  const tb = el('textBox');
  if(txt){ tb.style.display=''; tb.textContent = txt; } else { tb.style.display='none'; }
  el('playBtn').textContent='Pause';
  renderList(); draw();
}

// -- Projection (mirrors projectedPoints in serve_motion12_npz_viewer.py) -------
function projectedPoints(frame){
  const joints = state.sample.joints[frame];
  const center = el('centerRoot').checked ? joints[0] : [0,0,0];
  const view = el('view').value;
  return joints.map(p=>{
    // SMPL Y-up → XZY (matches the original viewer exactly)
    const x = p[0]-center[0];
    const y = p[2]-center[2];
    const z = p[1]-center[1];
    if(view==='project'){
      const ca=Math.cos(oldView.azim), sa=Math.sin(oldView.azim);
      const ce=Math.cos(oldView.elev), se=Math.sin(oldView.elev);
      const xr = ca*x + sa*y;
      const yr = -sa*x + ca*y;
      const sx = xr;
      const sy = ce*z - se*yr;
      const depth = ce*xr + se*z;
      return [sx, sy, depth];
    }
    if(view==='side')   return [y,   z, x];
    if(view==='threeq') return [0.72*x-0.72*y, z, 0.72*x+0.72*y];
    if(view==='top')    return [x,   y, z];
    return [x, z, y];  // front
  });
}

function fitScale(){
  if(!state.sample) return {minX:-1,maxX:1,minY:-1,maxY:1};
  let minX=1e9,minY=1e9,maxX=-1e9,maxY=-1e9;
  const step = Math.max(1,Math.floor(state.sample.joints.length/60));
  for(let f=0;f<state.sample.joints.length;f+=step){
    for(const p of projectedPoints(f)){
      minX=Math.min(minX,p[0]); maxX=Math.max(maxX,p[0]);
      minY=Math.min(minY,p[1]); maxY=Math.max(maxY,p[1]);
    }
  }
  if(maxX-minX<.01){minX-=1;maxX+=1;}
  if(maxY-minY<.01){minY-=1;maxY+=1;}
  return {minX,maxX,minY,maxY};
}

function draw(){
  const canvas = el('stage');
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio||1;
  canvas.width = Math.max(1,Math.floor(rect.width*dpr));
  canvas.height = Math.max(1,Math.floor(rect.height*dpr));
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,rect.width,rect.height);
  if(!state.sample) return;

  const pts = projectedPoints(state.frame);
  const fit = fitScale();
  const pad = 46;
  const sx=(rect.width-pad*2)/(fit.maxX-fit.minX), sy=(rect.height-pad*2)/(fit.maxY-fit.minY);
  const scale = Math.max(30,Math.min(sx,sy));
  const cx = rect.width/2  - (fit.minX+fit.maxX)*0.5*scale;
  const cy = rect.height/2 + (fit.minY+fit.maxY)*0.5*scale;
  const P = p=>[cx+p[0]*scale, cy-p[1]*scale];

  ctx.lineCap='round'; ctx.lineJoin='round';

  // Ground ellipse
  ctx.fillStyle='rgba(96,96,96,.16)';
  ctx.strokeStyle='rgba(96,96,96,.20)';
  ctx.lineWidth=1;
  ctx.beginPath();
  ctx.ellipse(rect.width*.52, rect.height*.68, rect.width*.34, rect.height*.10, -0.10, 0, Math.PI*2);
  ctx.fill(); ctx.stroke();

  // Root trajectory
  ctx.strokeStyle='rgba(212,81,19,.44)'; ctx.lineWidth=2.5;
  ctx.beginPath();
  const stride = Math.max(1,Math.floor(state.sample.joints.length/100));
  for(let f=0;f<state.sample.joints.length;f+=stride){
    const root=projectedPoints(f)[0]; const q=P(root);
    if(f===0) ctx.moveTo(q[0],q[1]); else ctx.lineTo(q[0],q[1]);
  }
  ctx.stroke();

  // Bones
  chains.forEach((chain,i)=>{
    ctx.strokeStyle=chainColors[i%chainColors.length]; ctx.lineWidth=4;
    ctx.beginPath();
    chain.forEach((jid,j)=>{const q=P(pts[jid]); if(j===0)ctx.moveTo(q[0],q[1]); else ctx.lineTo(q[0],q[1]);});
    ctx.stroke();
  });

  // Joints
  pts.forEach((p,jid)=>{
    const q=P(p);
    ctx.beginPath();
    ctx.fillStyle = jid===0 ? '#d45113' : '#18211f';
    ctx.arc(q[0],q[1],jid===0?5:3.2,0,Math.PI*2);
    ctx.fill();
  });

  const row=state.sample.row||{};
  const follow=el('centerRoot').checked?'follow-root':'global';
  el('overlay').textContent = `frame ${state.frame+1}/${state.sample.joints.length} | ${row.verb||''} | ${follow} | ${el('view').value}`;
}

function loop(ts){
  if(state.playing && state.sample){
    const fps=Math.max(1,Math.min(90,Number(el('fps').value)||30));
    if(!state.lastTs) state.lastTs=ts;
    state.accum+=ts-state.lastTs; state.lastTs=ts;
    const stepMs=1000/fps;
    while(state.accum>=stepMs){
      state.frame=(state.frame+1)%state.sample.joints.length;
      state.accum-=stepMs;
    }
    el('frame').value=state.frame; draw();
  } else { state.lastTs=ts; }
  requestAnimationFrame(loop);
}

el('search').addEventListener('keydown',e=>{if(e.key==='Enter'){state.offset=0;loadList();}});
el('verb').onchange=()=>{state.offset=0;loadList();};
el('sort').onchange=()=>{state.offset=0;loadList();};
el('prevBtn').onclick=()=>{state.offset=Math.max(0,state.offset-state.limit);loadList();};
el('nextBtn').onclick=()=>{if(state.offset+state.limit<state.total){state.offset+=state.limit;loadList();}};
el('randomBtn').onclick=async()=>{const qs=new URLSearchParams({verb:el('verb').value});const r=await api('/api/random?'+qs);loadSample(r.key);};
el('playBtn').onclick=()=>{state.playing=!state.playing;el('playBtn').textContent=state.playing?'Pause':'Play';};
el('frame').oninput=()=>{state.frame=Number(el('frame').value);draw();};
el('view').onchange=draw; el('centerRoot').onchange=draw;
window.addEventListener('resize',draw);
window.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT') return;
  if(e.code==='Space'){e.preventDefault();el('playBtn').click();}
  if(e.key==='ArrowRight'&&state.sample){state.frame=(state.frame+1)%state.sample.joints.length;el('frame').value=state.frame;draw();}
  if(e.key==='ArrowLeft'&&state.sample){state.frame=(state.frame-1+state.sample.joints.length)%state.sample.joints.length;el('frame').value=state.frame;draw();}
});

init().catch(err=>{
  document.body.innerHTML='<pre style="padding:30px">'+esc(err.stack||err)+'</pre>';
});
</script>
</body>
</html>
"""


def _load_jsonl_text_map(jsonl_path: str) -> dict[str, str]:
    """Load the last nonempty caption for each named JSONL record.

    Args:
        jsonl_path: UTF-8 JSON-lines file whose records may contain ``name`` and
            ``text`` strings.

    Returns:
        Mapping from nonempty stripped names to stripped text. Later duplicate
        names overwrite earlier records.
    """
    import json as _json
    text_map: dict[str, str] = {}
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = _json.loads(line)
            name = str(rec.get("name", "")).strip()
            text = str(rec.get("text", "")).strip()
            if name:
                text_map[name] = text
    return text_map


def build_parser() -> argparse.ArgumentParser:
    """Return this tool's argument parser.

    Kept separate from :func:`main` so the manifest generator can introspect the
    arguments without executing the tool.
    """
    p = argparse.ArgumentParser(
        description="Serve a browser viewer for one rotroot135 motion bank.")
    p.add_argument("--bank", required=True, metavar="[NAME=]PATH",
                   help="Motion bank to open. The optional NAME= prefix is accepted for "
                        "symmetry with the batch tools and becomes the page title.")
    p.add_argument("--text-map", default=None, metavar="PATH",
                   help="JSONL file mapping sample name to conditioning text, for banks "
                        "that carry no ::text entries of their own.")
    p.add_argument("--host", default="127.0.0.1",
                   help="Interface to bind. Anything other than 127.0.0.1 exposes the "
                        "viewer beyond this machine and prints a warning.")
    p.add_argument("--port", type=int, default=8765,
                   help="Port to bind; 0 selects any free port.")
    p.add_argument("--json", action="store_true",
                   help="Emit one JSON object on stdout describing the served bank and "
                        "its URL, then serve. All logging goes to stderr.")
    return p


def main() -> int:
    """Load one motion bank and serve the viewer until interrupted.

    Returns:
        Process exit status: ``0`` on a clean shutdown, ``3`` when the requested
        bank cannot be read.
    """
    args = build_parser().parse_args()

    raw = args.bank
    title, path_part = raw.split("=", 1) if "=" in raw else ("", raw)
    npz_path = Path(path_part).expanduser().resolve()
    if not npz_path.exists():
        print(f"[view_motion_bank] error: bank does not exist: {npz_path}", file=sys.stderr)
        return 3

    text_map: dict[str, str] = {}
    if args.text_map:
        jsonl_path = Path(args.text_map).expanduser().resolve()
        if not jsonl_path.exists():
            print(f"[view_motion_bank] warning: text map does not exist: {jsonl_path}",
                  file=sys.stderr)
        else:
            text_map = _load_jsonl_text_map(str(jsonl_path))
            print(f"[view_motion_bank] text map: {len(text_map)} entries from {jsonl_path}",
                  file=sys.stderr)

    try:
        bank = MotionBank(str(npz_path), text_map=text_map)
    except Exception as exc:  # noqa: BLE001 - reported as an exit code, not a traceback
        print(f"[view_motion_bank] error: cannot read bank: {exc}", file=sys.stderr)
        return 3
    Handler.bank = bank

    if args.host != "127.0.0.1":
        print(f"[view_motion_bank] warning: binding {args.host} exposes this viewer "
              "beyond the local machine", file=sys.stderr)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    port = server.server_address[1]
    url = f"http://{args.host}:{port}"

    if args.json:
        json.dump({"tool": "view_motion_bank", "status": "serving", "url": url,
                   "bank": str(npz_path), "title": title or npz_path.stem,
                   "samples": len(bank.rows), "text_map_entries": len(text_map)},
                  sys.stdout)
        sys.stdout.write("\n")
        sys.stdout.flush()

    print(f"[view_motion_bank] bank   : {npz_path}", file=sys.stderr)
    print(f"[view_motion_bank] samples: {len(bank.rows)}", file=sys.stderr)
    print(f"[view_motion_bank] address: {url}", file=sys.stderr)
    print(f"[view_motion_bank] SSH forwarding: ssh -L {port}:localhost:{port} <host>",
          file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[view_motion_bank] stopped", file=sys.stderr)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
