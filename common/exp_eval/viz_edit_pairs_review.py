#!/usr/bin/env python3
"""Serve a local browser UI for visual review of ground-truth edit pairs.

Unlike `viz_edit_results.py`, this internal review tool does not read generated
NPZ results. Its left canvas displays the full source motion and highlights the A
event to be replaced; its right canvas displays the destination motion and
highlights the replacement B event.

Inputs:
    A pair-list JSON array whose records include source/destination motion IDs,
    `seg_a`/`seg_b`, verbs, captions, local event text, and optional context
    metadata. Motion files are float32-compatible Motion16 arrays of shape
    `[T, >=22, >=16]`. CUSTOM138 mean/std arrays of shape `[138]` are loaded
    from `motionlab/datasets/custom138`.
Outputs:
    No files. A local HTTP server exposes an HTML review page, `GET /api/list`
    for filtered pair metadata, and `GET /api/pair?key=...` for one pair plus
    source/destination joint arrays of shape `[T, 22, 3]` serialized as JSON.

Notes:
    Pair segment endpoints are displayed and tested as Python half-open intervals
    `[start, end)`; no conversion from the raw event cache's inclusive-end
    convention is performed. The current GT loader applies `feat * std + mean`
    to the raw output of `_motion16_to_138` before forward kinematics, so the
    displayed geometry reflects that compatibility-risk behavior. Bind to
    loopback unless remote access is explicitly required because error responses
    include tracebacks.

Example:
    python common/exp_eval/viz_edit_pairs_review.py --host 127.0.0.1 --port 8767
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent  # paper_code_release/
MOTIONLAB_ROOT = WORKSPACE_ROOT / "motionlab"
sys.path.insert(0, str(MOTIONLAB_ROOT))
sys.path.insert(0, str(WORKSPACE_ROOT / "datasets"))

MEAN_PATH  = MOTIONLAB_ROOT / "datasets/custom138/Mean.npy"
STD_PATH   = MOTIONLAB_ROOT / "datasets/custom138/Std.npy"

# SMPL skeleton constants shared with viz_edit_results.py.
PARENTS_22 = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
REST_JOINTS_22 = np.array([
    [ 0.00312,  -0.35141,   0.01204], [ 0.06131,  -0.44417,  -0.01396],
    [-0.06014,  -0.45532,  -0.00921], [ 0.00036,  -0.24152,  -0.01558],
    [ 0.11601,  -0.82292,  -0.02336], [-0.10435,  -0.81770,  -0.02604],
    [ 0.00981,  -0.10966,  -0.02152], [ 0.07255,  -1.22598,  -0.05524],
    [-0.08894,  -1.22842,  -0.04623], [-0.00152,  -0.05743,   0.00693],
    [ 0.11981,  -1.28398,   0.06298], [-0.12775,  -1.28676,   0.07282],
    [-0.01369,   0.10774,  -0.02469], [ 0.04484,   0.02752,  -0.00029],
    [-0.04922,   0.02691,  -0.00647], [ 0.01110,   0.26819,  -0.00395],
    [ 0.16408,   0.08524,  -0.01576], [-0.15179,   0.08043,  -0.01914],
    [ 0.41820,   0.01309,  -0.05821], [-0.42294,   0.04394,  -0.04561],
    [ 0.67019,   0.03631,  -0.06069], [-0.67221,   0.03941,  -0.06093],
], dtype=np.float32)
CHAINS = [[0,2,5,8,11],[0,1,4,7,10],[0,3,6,9,12,15],[9,14,17,19,21],[9,13,16,18,20]]

# Forward kinematics shared with viz_edit_results.py.

def rot6d_to_rotmat(d6):
    """Convert continuous 6D rotations to orthonormal rotation matrices.

    Args:
        d6: Float-compatible array of shape `[..., 6]` containing the first two
            rotation-basis vectors.

    Returns:
        Array of shape `[..., 3, 3]`. Norms at or below `1e-8` use a unit
        denominator to avoid division by zero; the output dtype follows NumPy's
        operations on `d6`.
    """
    a1 = d6[..., :3]; a2 = d6[..., 3:]
    b1 = a1 / np.where(np.linalg.norm(a1, axis=-1, keepdims=True) > 1e-8,
                       np.linalg.norm(a1, axis=-1, keepdims=True), 1.0)
    b2_ = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2_ / np.where(np.linalg.norm(b2_, axis=-1, keepdims=True) > 1e-8,
                        np.linalg.norm(b2_, axis=-1, keepdims=True), 1.0)
    return np.stack([b1, b2, np.cross(b1, b2, axis=-1)], axis=-2)


def forward_kinematics(rot_mats, root_pos):
    """Recover global joints for the fixed 22-joint SMPL kinematic tree.

    Args:
        rot_mats: Local rotation matrices of shape `[T, 22, 3, 3]`.
        root_pos: Root translations of shape `[T, 3]` in dataset spatial units.

    Returns:
        Float32 joint positions of shape `[T, 22, 3]`. Rest-pose root offsets
        are removed before `root_pos` is applied to every joint.
    """
    T, J = rot_mats.shape[:2]
    rj = REST_JOINTS_22
    lt = np.zeros((T, J, 4, 4), dtype=np.float32); lt[..., 3, 3] = 1.0
    lt[..., :3, :3] = rot_mats
    for j in range(J):
        p = PARENTS_22[j]
        lt[:, j, :3, 3] = rj[j] if p < 0 else rj[j] - rj[p]
    gt = lt.copy()
    for j in range(1, J):
        gt[:, j] = gt[:, PARENTS_22[j]] @ lt[:, j]
    joints = gt[..., :3, 3]
    joints -= joints[:, 0:1, :]
    joints += root_pos[:, None, :]
    return joints


def rotroot135_to_joints(arr):
    """Convert rotroot135 motion features to global SMPL joint positions.

    Args:
        arr: Float-compatible array of shape `[T, 135]` with 22-joint rot6d in
            columns `0:132` and root position in `132:135`.

    Returns:
        Float32 array of global joints shaped `[T, 22, 3]`.
    """
    T = arr.shape[0]
    rot6d    = arr[:, :132].reshape(T, 22, 6)
    root_pos = arr[:, 132:135]
    return forward_kinematics(rot6d_to_rotmat(rot6d), root_pos)


def load_gt_joints(motion_id, motion_dir, mean, std):
    """Load one ground-truth Motion16 file and recover display joints.

    Args:
        motion_id: Identifier resolved as `<motion_dir>/<motion_id>.npy`.
        motion_dir: Directory containing arrays shaped `[T, >=22, >=16]`.
        mean: CUSTOM138 feature mean of shape `[138]`.
        std: CUSTOM138 feature standard deviation of shape `[138]`.

    Returns:
        Finite joint array of shape `[T, 22, 3]`; NaN and infinite values are
        replaced with zero. The current implementation applies `feat * std +
        mean` to the raw converter output before discarding root velocity and
        subtracting the first root position.

    Raises:
        OSError: If the motion array cannot be loaded.
        ValueError: If its shape is incompatible with the Motion16 converter.
    """
    from rfmotion.data.Custom138 import _motion16_to_138
    arr      = np.load(str(motion_dir / f"{motion_id}.npy")).astype(np.float32)
    feat138  = _motion16_to_138(arr)
    feat_denorm = feat138 * std + mean
    rot6d    = feat_denorm[:, :132]
    root_pos = feat_denorm[:, 132:135] - feat_denorm[:1, 132:135]
    rot135   = np.concatenate([rot6d, root_pos], axis=1)
    j = rotroot135_to_joints(rot135)
    return np.nan_to_num(j, nan=0.0, posinf=0.0, neginf=0.0)  # (T,22,3)


# Review data preparation.

class ReviewBank:
    """In-memory edit-pair metadata and decoded ground-truth joint sequences.

    Args:
        pairs_path: JSON array of edit-pair records. Required fields are the two
            motion IDs, slot/verb identifiers, `seg_a`/`seg_b`, source caption,
            and both local texts; optional review metadata receives display
            defaults.
        motion_dir: Directory containing Motion16 `<motion_id>.npy` files.

    Notes:
        Motions referenced by multiple pairs are decoded once. A pair is omitted
        from `rows` if either motion fails to load.
    """

    def __init__(self, pairs_path, motion_dir):
        mean = np.load(str(MEAN_PATH)).astype(np.float32)
        std  = np.load(str(STD_PATH)).astype(np.float32)

        with open(pairs_path) as f:
            pairs = json.load(f)

        # Decode each referenced motion once because many pairs share sources.
        needed = set()
        for p in pairs:
            needed.add(p["src_motion_id"])
            needed.add(p["dst_motion_id"])
        print(f"[bank] Loading {len(needed)} GT motions ...")
        cache = {}
        for mid in sorted(needed):
            try:
                cache[mid] = load_gt_joints(mid, motion_dir, mean, std)
            except Exception as e:
                print(f"  [WARN] {mid}: {e}")
        print(f"[bank] {len(cache)} motions loaded.")

        # Keep only pairs whose source and destination both decoded successfully.
        self.rows = []
        for p in pairs:
            if p["src_motion_id"] not in cache: continue
            if p["dst_motion_id"] not in cache: continue
            self.rows.append({
                "key":          f"{p['src_motion_id']}|{p['slot_idx']}|{p['verb_a']}|{p['verb_b']}",
                "motion_id":    p["src_motion_id"],
                "dst_motion_id": p["dst_motion_id"],
                "slot_idx":     p["slot_idx"],
                "verb_a":       p["verb_a"],
                "verb_b":       p["verb_b"],
                "seg_a":        p["seg_a"],
                "seg_b":        p["seg_b"],
                "caption_orig": p["src_caption"],
                "local_text_a": p["local_text_a"],
                "local_text_b": p["local_text_b"],
                "word_start_a": p.get("word_start_a"),
                "word_end_a":   p.get("word_end_a"),
                "has_pre":      p.get("has_pre", True),
                "has_post":     p.get("has_post", True),
                "cat_a":        p.get("cat_a", "?"),
                "cat_b":        p.get("cat_b", "?"),
            })
        self.cache = cache
        print(f"[bank] {len(self.rows)} pairs ready.")

    def list_rows(self, params):
        """Filter review rows from URL query parameters.

        Args:
            params: `parse_qs`-style mapping from names to value lists. Supported
                filters are exact `verb_a`/`verb_b` and a case-insensitive
                key substring `q`.

        Returns:
            JSON-compatible mapping with `total`, filtered `rows`, and sorted
            full-bank `verbs_a`/`verbs_b` option lists. Rows contain metadata
            only and exclude the large joint arrays.
        """
        verb_a = (params.get("verb_a", [""])[0] or "").strip()
        verb_b = (params.get("verb_b", [""])[0] or "").strip()
        q      = (params.get("q",      [""])[0] or "").strip().lower()
        rows = self.rows
        if verb_a: rows = [r for r in rows if r["verb_a"] == verb_a]
        if verb_b: rows = [r for r in rows if r["verb_b"] == verb_b]
        if q:      rows = [r for r in rows if q in r["key"].lower()]
        return {
            "total":   len(rows),
            "rows":    rows,
            "verbs_a": sorted({r["verb_a"] for r in self.rows}),
            "verbs_b": sorted({r["verb_b"] for r in self.rows}),
        }

    def get_pair(self, key):
        """Build the detailed API payload for one composite edit-pair key.

        Args:
            key: `src_motion_id|slot_idx|verb_a|verb_b` identifier.

        Returns:
            JSON-compatible pair metadata including source/destination IDs and
            text, `A_start`/`A_end` and `B_start`/`B_end` half-open frame
            bounds, source/destination lengths in frames, context/category fields,
            and `joints_orig`/`joints_dst` lists shaped `[T, 22, 3]`.

        Raises:
            KeyError: If `key` is not present in the review bank.
        """
        row = next((r for r in self.rows if r["key"] == key), None)
        if row is None:
            raise KeyError(key)

        src_j = self.cache[row["motion_id"]].tolist()    # (T_src, 22, 3)
        dst_j = self.cache[row["dst_motion_id"]].tolist() # (T_dst, 22, 3)

        return {
            "key":          key,
            "motion_id":    row["motion_id"],
            "dst_motion_id": row["dst_motion_id"],
            "verb_a":       row["verb_a"],
            "verb_b":       row["verb_b"],
            "caption_orig": row["caption_orig"],
            "local_text_a": row["local_text_a"],
            "local_text_b": row["local_text_b"],
            "word_start_a": row["word_start_a"],
            "word_end_a":   row["word_end_a"],
            "A_start":      row["seg_a"][0],
            "A_end":        row["seg_a"][1],
            "B_start":      row["seg_b"][0],
            "B_end":        row["seg_b"][1],
            "T_src":        len(src_j),
            "T_dst":        len(dst_j),
            "has_pre":      row["has_pre"],
            "has_post":     row["has_post"],
            "cat_a":        row["cat_a"],
            "cat_b":        row["cat_b"],
            "joints_orig":  src_j,
            "joints_dst":   dst_j,
        }


# HTTP service adapted from viz_edit_results.py.

class Handler(BaseHTTPRequestHandler):
    """Serve the embedded review page and read-only JSON endpoints.

    `bank` is assigned once by `main` before requests are accepted. Access
    logs are suppressed; API errors are returned as JSON, with unexpected errors
    including a traceback for local debugging.
    """

    bank: ReviewBank

    def log_message(self, fmt, *args): pass

    def _send(self, status, body, ct):
        self.send_response(status)
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(status, data, "application/json; charset=utf-8")

    def do_GET(self):
        """Handle the HTML page, pair-list API, and pair-detail API routes."""
        parsed = urlparse(self.path)
        path   = parsed.path
        params = parse_qs(parsed.query)
        try:
            if path in ("/", "/index.html"):
                self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/list":
                self._json(self.bank.list_rows(params))
            elif path == "/api/pair":
                key = unquote(params.get("key", [""])[0])
                self._json(self.bank.get_pair(key))
            else:
                self._json({"error": f"not found: {path}"}, 404)
        except KeyError as e:
            self._json({"error": f"key not found: {e}"}, 404)
        except Exception as e:
            import traceback
            self._json({"error": str(e), "trace": traceback.format_exc()}, 500)


# Embedded review frontend adapted from viz_edit_results.py.

HTML = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8"/>
<title>Edit Pairs Review</title>
<style>
:root{--ink:#18211f;--muted:#63716d;--line:rgba(24,33,31,.14);--panel:rgba(255,252,242,.88);
  --accent:#d45113;--accent2:#117c72;--blue:#2456a6;--gen:#8e44ad;}
*{box-sizing:border-box;margin:0;padding:0;}
body{height:100vh;overflow:hidden;background:linear-gradient(135deg,#f4ecd1,#fbf8ea 46%,#e7f0e8);
  font-family:"Trebuchet MS",Verdana,sans-serif;color:var(--ink);}
.app{height:100vh;display:grid;grid-template-columns:340px 1fr;gap:12px;padding:12px;}
.sidebar{background:var(--panel);border-radius:24px;border:1px solid var(--line);
  display:flex;flex-direction:column;overflow:hidden;backdrop-filter:blur(12px);}
.brand{padding:18px 18px 12px;border-bottom:1px solid var(--line);}
.brand h1{font-family:Georgia,serif;font-size:22px;letter-spacing:-.03em;line-height:1.1;}
.brand .sub{color:var(--muted);font-size:11px;margin-top:6px;}
.filters{padding:10px 14px;display:grid;gap:8px;border-bottom:1px solid var(--line);}
input,select{font:inherit;border:1px solid var(--line);border-radius:10px;padding:6px 8px;
  background:rgba(255,255,255,.62);color:var(--ink);width:100%;}
.frow{display:flex;gap:6px;}
.frow select{flex:1;}
.metabar{font-size:11px;color:var(--muted);}
.list{overflow-y:auto;flex:1;padding:8px;display:grid;gap:6px;}
.card{border:1px solid var(--line);border-radius:14px;padding:9px 11px;cursor:pointer;
  background:rgba(255,255,255,.5);}
.card:hover{border-color:rgba(212,81,19,.4);}
.card.active{border-color:var(--accent);background:rgba(255,244,222,.9);}
.ctop{display:flex;justify-content:space-between;align-items:baseline;gap:8px;}
.va{font-weight:800;color:var(--accent);font-size:13px;}
.vb{font-weight:800;color:var(--gen);font-size:13px;}
.arr{color:var(--muted);}
.mid{font-family:monospace;font-size:10px;color:var(--muted);margin-top:3px;}
.ctxt{font-size:10px;color:var(--muted);margin-top:3px;overflow:hidden;
  display:-webkit-box;-webkit-line-clamp:1;-webkit-box-orient:vertical;}
.main{background:var(--panel);border-radius:24px;border:1px solid var(--line);
  display:grid;grid-template-rows:auto auto 1fr auto;gap:10px;padding:14px;
  overflow:hidden;backdrop-filter:blur(12px);}
.texts{display:grid;grid-template-columns:1fr 1fr;gap:10px;}
.textbox{background:rgba(255,255,255,.55);border:1px solid var(--line);border-radius:12px;
  padding:8px 12px;font-size:12px;line-height:1.5;}
.textbox .label{font-size:10px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;
  margin-bottom:4px;}
.textbox.orig .label{color:var(--accent);}
.textbox.dst  .label{color:var(--gen);}
.highlight-a{background:rgba(212,81,19,.22);border-radius:3px;padding:0 2px;}
.highlight-b{background:rgba(142,68,173,.22);border-radius:3px;padding:0 2px;}
.canvases{display:grid;grid-template-columns:1fr 1fr;gap:10px;min-height:0;}
.canvaswrap{position:relative;border-radius:18px;overflow:hidden;
  background:radial-gradient(circle at 50% 50%,rgba(255,255,255,.8),rgba(230,225,205,.5));
  border:1px solid var(--line);}
.canvaswrap .clabel{position:absolute;top:10px;left:14px;font-size:11px;font-weight:700;
  padding:3px 8px;border-radius:8px;letter-spacing:.04em;}
.canvaswrap.orig .clabel{background:rgba(212,81,19,.18);color:var(--accent);}
.canvaswrap.dst  .clabel{background:rgba(142,68,173,.15);color:var(--gen);}
.regionbar{position:absolute;bottom:0;left:0;right:0;height:5px;}
canvas{width:100%;height:100%;display:block;}
.controls{display:grid;grid-template-columns:auto 1fr auto auto;gap:10px;align-items:center;}
button{font:inherit;border:1px solid var(--line);border-radius:10px;padding:7px 14px;
  cursor:pointer;background:rgba(255,255,255,.62);color:var(--ink);}
button.primary{background:var(--ink);color:#fff7df;border-color:var(--ink);}
input[type=range]{padding:0;accent-color:var(--accent);}
.pill{border:1px solid var(--line);border-radius:999px;padding:5px 10px;font-size:11px;
  background:rgba(255,255,255,.55);}
</style>
</head>
<body>
<div class="app">
<aside class="sidebar">
  <div class="brand">
    <h1>Edit Pairs<br/>Review</h1>
    <div class="sub">edit_pairs_v2 · 120 GT pairs</div>
  </div>
  <div class="filters">
    <input id="search" placeholder="Search motion_id or verb…"/>
    <div class="frow">
      <select id="fa"><option value="">All verb_a</option></select>
      <select id="fb"><option value="">All verb_b</option></select>
    </div>
    <div class="metabar" id="meta">0 pairs</div>
  </div>
  <div class="list" id="list"></div>
</aside>

<main class="main">
  <div class="texts" id="texts">
    <div class="textbox orig">
      <div class="label">SRC caption (event A: <span id="va_label"></span>)</div>
      <div id="t_orig">Select an edit pair on the left</div>
      <div id="t_meta" style="font-size:10px;color:var(--muted);margin-top:4px;"></div>
    </div>
    <div class="textbox dst">
      <div class="label">DST segment source (event B: <span id="vb_label"></span>)</div>
      <div id="t_dst"></div>
      <div id="t_meta2" style="font-size:10px;color:var(--muted);margin-top:4px;"></div>
    </div>
  </div>
  <div class="canvases">
    <div class="canvaswrap orig">
      <div class="clabel">SRC original motion — segment A highlighted</div>
      <canvas id="c_orig"></canvas>
      <div class="regionbar" id="rb_orig"></div>
    </div>
    <div class="canvaswrap dst">
      <div class="clabel">DST replacement source — segment B highlighted</div>
      <canvas id="c_dst"></canvas>
      <div class="regionbar" id="rb_dst"></div>
    </div>
  </div>
  <div class="controls">
    <button id="playBtn" class="primary">Play</button>
    <input id="frameSlider" type="range" min="0" max="0" value="0"/>
    <label class="pill"><input id="follow" type="checkbox"/> follow root</label>
    <label class="pill">fps <input id="fps" style="width:46px" type="number" value="30" min="1" max="90"/></label>
  </div>
</main>
</div>

<script>
const el = id => document.getElementById(id);
const CHAINS = [[0,2,5,8,11],[0,1,4,7,10],[0,3,6,9,12,15],[9,14,17,19,21],[9,13,16,18,20]];
const COLORS  = ['#2456a6','#5d7fbd','#18211f','#d45113','#117c72'];

const state = {rows:[], pair:null, frame:0, playing:false, lastTs:0, accum:0};

async function api(path){ const r=await fetch(path); if(!r.ok) throw new Error(await r.text()); return r.json(); }

async function init(){
  const data = await api('/api/list');
  state.rows = data.rows;
  populateFilter(el('fa'), data.verbs_a, 'All verb_a');
  populateFilter(el('fb'), data.verbs_b, 'All verb_b');
  renderList(data.rows);
  el('fa').onchange = el('fb').onchange = loadList;
  el('search').addEventListener('keydown', e => { if(e.key==='Enter') loadList(); });
  requestAnimationFrame(loop);
}

function populateFilter(sel, verbs, placeholder){
  sel.innerHTML = `<option value="">${placeholder} (${verbs.length})</option>` +
    verbs.map(v=>`<option value="${v}">${v}</option>`).join('');
}

async function loadList(){
  const qs = new URLSearchParams({verb_a:el('fa').value, verb_b:el('fb').value, q:el('search').value});
  const data = await api('/api/list?'+qs);
  state.rows = data.rows;
  renderList(data.rows);
}

function renderList(rows){
  el('meta').textContent = rows.length + ' pairs';
  const box = el('list');
  if(!rows.length){ box.innerHTML='<div style="padding:20px;color:var(--muted);text-align:center">No matches</div>'; return; }
  box.innerHTML = rows.map(r=>`
    <div class="card ${state.pair&&state.pair.key===r.key?'active':''}" data-key="${esc(r.key)}">
      <div class="ctop">
        <span><span class="va">${esc(r.verb_a)}</span> <span class="arr">→</span> <span class="vb">${esc(r.verb_b)}</span></span>
        <span style="font-size:10px;color:var(--muted)">${r.has_pre&&r.has_post?'bilateral':r.has_pre?'←left':'right→'}</span>
      </div>
      <div class="mid">${esc(r.motion_id)} → ${esc(r.dst_motion_id)}</div>
      <div class="ctxt">"${esc(r.local_text_a)}" → "${esc(r.local_text_b)}"</div>
    </div>`).join('');
  box.querySelectorAll('.card').forEach(c => c.onclick = () => loadPair(c.dataset.key));
}

function esc(s){ return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }

function highlightText(text, phrase, cls){
  if(!phrase) return esc(text);
  const idx = text.toLowerCase().indexOf(phrase.toLowerCase());
  if(idx<0) return esc(text);
  return esc(text.slice(0,idx))+`<span class="${cls}">${esc(text.slice(idx,idx+phrase.length))}</span>`+esc(text.slice(idx+phrase.length));
}

async function loadPair(key){
  const pair = await api('/api/pair?key='+encodeURIComponent(key));
  state.pair = pair;
  state.frame = 0;
  state.playing = true;
  el('playBtn').textContent = 'Pause';

  const maxT = Math.max(pair.joints_orig.length, pair.joints_dst.length);
  el('frameSlider').max   = maxT - 1;
  el('frameSlider').value = 0;

  el('va_label').textContent = pair.verb_a;
  el('vb_label').textContent = pair.verb_b;

  // Left: src_caption, with local_text_a highlighted.
  el('t_orig').innerHTML = highlightText(pair.caption_orig, pair.local_text_a, 'highlight-a');
  el('t_meta').textContent =
    `seg_a: [${pair.A_start}–${pair.A_end}], ${pair.A_end-pair.A_start} frames` +
    ` | ctx: ${pair.has_pre&&pair.has_post?'bilateral':pair.has_pre?'←left':'right→'} | ${pair.cat_a}`;

  // Right: local_text_b, with verb_b highlighted.
  el('t_dst').innerHTML = highlightText(pair.local_text_b, pair.verb_b, 'highlight-b');
  el('t_meta2').textContent =
    `seg_b: [${pair.B_start}–${pair.B_end}], ${pair.B_end-pair.B_start} frames | ${pair.cat_b}` +
    ` | src: ${pair.dst_motion_id}`;

  renderList(state.rows);
  drawBoth();
}

// ── Drawing (identical to viz_edit_results.py) ──────────────────────────────────

function projPts(joints_frame, follow){
  const center = follow ? joints_frame[0] : [0,0,0];
  const ca=Math.cos(-2.094), sa=Math.sin(-2.094);
  const ce=Math.cos(0.524),  se=Math.sin(0.524);
  return joints_frame.map(p=>{
    const x=p[0]-center[0], y=p[2]-center[2], z=p[1]-center[1];
    const xr=ca*x+sa*y, yr=-sa*x+ca*y;
    return [xr, ce*z-se*yr, ce*xr+se*z];
  });
}

function fitBounds(jointsArr){
  let minX=1e9,minY=1e9,maxX=-1e9,maxY=-1e9;
  const step = Math.max(1, Math.floor(jointsArr.length/80));
  for(let f=0;f<jointsArr.length;f+=step){
    for(const p of projPts(jointsArr[f], false)){
      minX=Math.min(minX,p[0]); maxX=Math.max(maxX,p[0]);
      minY=Math.min(minY,p[1]); maxY=Math.max(maxY,p[1]);
    }
  }
  if(maxX-minX<.01){minX-=1;maxX+=1;} if(maxY-minY<.01){minY-=1;maxY+=1;}
  return {minX,maxX,minY,maxY};
}

function drawCanvas(canvasId, jointsArr, frame, fit, isHighlight){
  const canvas = el(canvasId);
  const rect   = canvas.getBoundingClientRect();
  const dpr    = window.devicePixelRatio||1;
  canvas.width  = Math.max(1, Math.floor(rect.width*dpr));
  canvas.height = Math.max(1, Math.floor(rect.height*dpr));
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,rect.width,rect.height);

  const f = Math.min(frame, jointsArr.length-1);
  if(f < 0) return;

  const follow = el('follow').checked;
  const pts = projPts(jointsArr[f], follow);
  const pad=40, sx=(rect.width-pad*2)/(fit.maxX-fit.minX), sy=(rect.height-pad*2)/(fit.maxY-fit.minY);
  const scale=Math.max(30,Math.min(sx,sy));
  const cx=rect.width/2-(fit.minX+fit.maxX)*0.5*scale;
  const cy=rect.height/2+(fit.minY+fit.maxY)*0.5*scale;
  const P=p=>[cx+p[0]*scale, cy-p[1]*scale];

  if(isHighlight){
    ctx.fillStyle='rgba(142,68,173,.07)';
    ctx.fillRect(0,0,rect.width,rect.height);
  }

  // Ground ellipse.
  ctx.fillStyle='rgba(96,96,96,.12)'; ctx.strokeStyle='rgba(96,96,96,.18)'; ctx.lineWidth=1;
  ctx.beginPath(); ctx.ellipse(rect.width*.52,rect.height*.68,rect.width*.34,rect.height*.10,-0.10,0,Math.PI*2);
  ctx.fill(); ctx.stroke();

  // Root trajectory.
  ctx.strokeStyle='rgba(212,81,19,.38)'; ctx.lineWidth=2;
  ctx.beginPath();
  const stride=Math.max(1,Math.floor(jointsArr.length/100));
  for(let i=0;i<jointsArr.length;i+=stride){
    const q=P(projPts(jointsArr[i], follow)[0]);
    if(i===0) ctx.moveTo(q[0],q[1]); else ctx.lineTo(q[0],q[1]);
  }
  ctx.stroke();

  // Skeleton.
  CHAINS.forEach((chain,i)=>{
    ctx.strokeStyle=COLORS[i]; ctx.lineWidth=4; ctx.lineCap='round'; ctx.lineJoin='round';
    ctx.beginPath();
    chain.forEach((jid,j)=>{const q=P(pts[jid]); if(j===0)ctx.moveTo(q[0],q[1]); else ctx.lineTo(q[0],q[1]);});
    ctx.stroke();
  });
  pts.forEach((p,jid)=>{
    const q=P(p); ctx.beginPath();
    ctx.fillStyle=jid===0?'#d45113':'#18211f';
    ctx.arc(q[0],q[1],jid===0?5:3,0,Math.PI*2); ctx.fill();
  });
}

function drawRegionBar(barId, T, seg_start, seg_end, color){
  const bar = el(barId); if(!bar) return;
  const pct = f => (f/T*100).toFixed(2)+'%';
  bar.style.background = `linear-gradient(to right,
    rgba(24,33,31,.12) 0%, rgba(24,33,31,.12) ${pct(seg_start)},
    ${color} ${pct(seg_start)}, ${color} ${pct(seg_end)},
    rgba(24,33,31,.12) ${pct(seg_end)}, rgba(24,33,31,.12) 100%)`;
}

function drawBoth(){
  if(!state.pair) return;
  const p = state.pair;
  const f = state.frame;

  const fitOrig = fitBounds(p.joints_orig);
  const fitDst  = fitBounds(p.joints_dst);

  const inA = f >= p.A_start && f < p.A_end;
  const inB = f >= p.B_start && f < p.B_end;

  drawCanvas('c_orig', p.joints_orig, f, fitOrig, inA);
  drawCanvas('c_dst',  p.joints_dst,  f, fitDst,  inB);

  drawRegionBar('rb_orig', p.T_src, p.A_start, p.A_end, 'rgba(212,81,19,.55)');
  drawRegionBar('rb_dst',  p.T_dst, p.B_start, p.B_end, 'rgba(142,68,173,.55)');
}

function loop(ts){
  if(state.playing && state.pair){
    const fps = Math.max(1,Math.min(90,Number(el('fps').value)||30));
    if(!state.lastTs) state.lastTs=ts;
    state.accum += ts - state.lastTs; state.lastTs = ts;
    const step = 1000/fps;
    while(state.accum >= step){
      const maxT = Math.max(state.pair.joints_orig.length, state.pair.joints_dst.length);
      state.frame = (state.frame+1) % maxT;
      state.accum -= step;
    }
    el('frameSlider').value = state.frame;
    drawBoth();
  } else { state.lastTs = ts; }
  requestAnimationFrame(loop);
}

el('playBtn').onclick = () => {
  state.playing = !state.playing;
  el('playBtn').textContent = state.playing ? 'Pause' : 'Play';
};
el('frameSlider').oninput = () => { state.frame = Number(el('frameSlider').value); drawBoth(); };
el('follow').onchange = drawBoth;
window.addEventListener('resize', drawBoth);
window.addEventListener('keydown', e=>{
  if(e.target.tagName==='INPUT') return;
  if(e.code==='Space'){e.preventDefault();el('playBtn').click();}
  if(e.key==='ArrowRight'&&state.pair){
    const maxT=Math.max(state.pair.joints_orig.length,state.pair.joints_dst.length);
    state.frame=(state.frame+1)%maxT; el('frameSlider').value=state.frame; drawBoth();
  }
  if(e.key==='ArrowLeft'&&state.pair){
    const maxT=Math.max(state.pair.joints_orig.length,state.pair.joints_dst.length);
    state.frame=(state.frame-1+maxT)%maxT; el('frameSlider').value=state.frame; drawBoth();
  }
});

init().catch(err=>{ document.body.innerHTML='<pre style="padding:30px">'+esc(String(err.stack||err))+'</pre>'; });
</script>
</body>
</html>"""


def main():
    """Load the review bank and serve it until interrupted.

    Returns:
        None. The server writes no review artifact and closes its socket during
        normal keyboard-interrupt shutdown.

    Raises:
        OSError: If required JSON, motion, or normalization files cannot be read,
            or if the requested host/port cannot be bound.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-json", default=str(WORKSPACE_ROOT / "datasets/custom138/edit_pairs_v5.json"))
    ap.add_argument("--motion-dir", default=str(WORKSPACE_ROOT / "datasets/HumanML3D/single_motionnew"))
    ap.add_argument("--port",       type=int, default=8767)
    ap.add_argument("--host",       default="127.0.0.1")
    args = ap.parse_args()

    bank = ReviewBank(Path(args.pairs_json), Path(args.motion_dir))
    Handler.bank = bank

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[review] {len(bank.rows)} pairs ready")
    print(f"[review] http://localhost:{args.port}")
    print(f"[review] SSH: ssh -L {args.port}:localhost:{args.port} <cluster>")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[review] stopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
