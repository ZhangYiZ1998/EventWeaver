#!/usr/bin/env python3
"""Serve a local skeleton picker for qualitative NPZ comparisons.

This qualitative-triage stage intersects keys across generated-motion banks,
adds event/text metadata, and previews lightweight SMPL-X skeletons before
users open the heavier mesh viewer.

Inputs: One or more NPZ banks with matching rotroot135 keys, where each motion
    is float32-compatible ``[T,135]`` (22 local 6D rotations plus root position
    in metres); optional sidecar JSON ``samples`` metadata and event-cache JSON
    ``items`` metadata; and the neutral SMPL-X model.
Outputs: No files. A local HTTP service exposes HTML and JSON APIs containing
    bank metadata and float joint arrays ``[T,22,3]`` in metres. It binds the
    requested host and fixed port (default 8833) with no port fallback.

Example:
    python common/event_processing/trainfile/tools/serve_qualitative_npz_picker.py --bank model_a,ModelA,<model-a.npz> --bank model_b,ModelB,<model-b.npz> --port 8833
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch

DATASETS_ROOT = Path(__file__).resolve().parents[4] / "datasets"
REPO_ROOT = Path(__file__).resolve().parents[4]
for p in [DATASETS_ROOT, DATASETS_ROOT / "models"]:
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

from common.datautil import split_motion  # noqa: E402
from models.smpl_joint import SMPLJoint  # noqa: E402

CHAINS = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]
CHAIN_COLORS = ["#1d5fd0", "#ef3b20", "#242424", "#6e9d8a", "#7e62a3"]

PRESETS = {
    "event": [
        ("event_baseline", "EventBaseline", "MotionLab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/exports/mb_s1/run_01/results_rotroot135.npz"),
        ("fullseq", "FullSeq", "MotionLab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/exports/fs_on_events/run_01/results_rotroot135.npz"),
    ],
    "parallel": [
        ("event_baseline", "EventBaseline Parallel", "MotionLab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/fullseq/event_parallel_epoch=194_rootv3_run00.npz"),
        ("fullseq", "FullSeq Parallel", "MotionLab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/fullseq/val_parallel_epoch=844_rootv3_run00.npz"),
    ],
    "longtext": [
        ("event_chain", "EventChain", "MotionLab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/freetext_chain_test/test_chain_run1.npz"),
        ("fullseq", "FullSeq", "MotionLab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/freetext_direct/fs_freetext_run00.npz"),
    ],
}

DEFAULT_EVENT_CACHE = REPO_ROOT / "datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json"


def _unpack_rotroot135(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split float32 rotroot135 ``[T,135]`` into rotations and root positions.

    Returns:
        Local 6D rotations ``[T,22,6]`` and root translations ``[T,3]`` in
        metres, both float32.
    """
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 135:
        raise ValueError(f"Expected [T,135], got {tuple(arr.shape)}")
    return arr[:, :132].reshape(arr.shape[0], 22, 6), arr[:, 132:135]


def _decode_text(arr: np.ndarray) -> str:
    try:
        return bytes(np.asarray(arr, dtype=np.uint8).tolist()).decode("utf-8", errors="replace")
    except Exception:
        return ""


def _base_text_key(key: str) -> str:
    if key.endswith("::txt00"):
        return key[:-7] + "::text"
    if "::" in key:
        return key.rsplit("::", 1)[0] + "::text"
    return ""


def _key_label(key: str) -> dict[str, Any]:
    out = {"key": key, "verb": "", "name": key, "seg": "", "text": ""}
    if "|" in key:
        fields = key.split("|")
        out["verb"] = fields[0] if len(fields) > 0 else ""
        out["name"] = fields[1] if len(fields) > 1 else key
        if len(fields) >= 4:
            out["seg"] = f"{fields[2]}-{fields[3]}"
        out["text"] = key
    elif "::" in key:
        out["name"] = key.split("::", 1)[0]
    return out


class MotionBank:
    """Read one rotroot135 NPZ bank and lazily cache recovered joints.

    Motion keys are all NPZ keys except ``*::text`` entries. An optional JSON
    file beside the NPZ supplies a top-level ``samples`` mapping; malformed or
    missing sidecars fall back to no metadata. Loading permits legacy pickled
    arrays, and joint recovery is cached in memory without writing files.
    """
    def __init__(self, key: str, label: str, path: Path):
        self.key = key
        self.label = label
        self.path = path.resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.z = np.load(self.path, allow_pickle=True)
        self.keys = sorted(k for k in self.z.files if self._is_motion_key(k))
        self.sample_meta = self._load_sidecar_samples()
        self._joints_cache: dict[str, np.ndarray] = {}

    def _load_sidecar_samples(self) -> dict[str, dict[str, Any]]:
        sidecar = self.path.with_suffix(".json")
        if not sidecar.is_file():
            return {}
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
        except Exception:
            return {}
        samples = data.get("samples", {}) if isinstance(data, dict) else {}
        return dict(samples) if isinstance(samples, dict) else {}

    @staticmethod
    def _is_motion_key(k: str) -> bool:
        if k.endswith("::text"):
            return False
        return True

    def text_for(self, key: str) -> str:
        meta = self.sample_meta.get(key, {})
        if isinstance(meta, dict):
            text = str(meta.get("text", "") or "").strip()
            if text:
                return text
            lower = str(meta.get("lower_text", "") or "").strip()
            upper = str(meta.get("upper_text", "") or "").strip()
            if lower and upper:
                return f"{lower} while {upper}"
            if lower or upper:
                return lower or upper
        tk = _base_text_key(key)
        if tk and tk in self.z.files:
            return _decode_text(self.z[tk])
        return _key_label(key).get("text", "")

    def meta_for(self, key: str) -> dict[str, Any]:
        meta = self.sample_meta.get(key, {})
        return dict(meta) if isinstance(meta, dict) else {}

    def length(self, key: str) -> int:
        return int(np.asarray(self.z[key]).shape[0])

    def joints(self, key: str, smpl: SMPLJoint) -> np.ndarray:
        """Recover and cache finite float32 joints ``[T,22,3]`` in metres."""
        if key in self._joints_cache:
            return self._joints_cache[key]
        rot, root = _unpack_rotroot135(np.asarray(self.z[key], dtype=np.float32))
        with torch.inference_mode():
            d = split_motion(torch.from_numpy(root).unsqueeze(0), torch.from_numpy(rot).unsqueeze(0), smpl, 22)
        joints = np.nan_to_num(np.asarray(d[0, :, :, :3], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        self._joints_cache[key] = joints
        return joints


class PickerApp:
    """Build browse/search responses over keys shared by all motion banks."""
    def __init__(self, banks: list[MotionBank], preset: str, event_cache_path: Path | None = None):
        self.banks = banks
        self.preset = preset
        self.event_items = self._load_event_items(event_cache_path)
        self.name_events = self._build_name_events(self.event_items)
        common = set(banks[0].keys)
        for b in banks[1:]:
            common &= set(b.keys)
        self.common_keys = sorted(common)
        self.smpl: SMPLJoint | None = None
        self.rows = self._build_rows()

    @staticmethod
    def _load_event_items(path: Path | None) -> dict[str, dict[str, Any]]:
        if path is None or not path.is_file():
            return {}
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("items", data) if isinstance(data, dict) else {}
        return dict(items) if isinstance(items, dict) else {}

    @staticmethod
    def _build_name_events(items: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for item in items.values():
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "") or "")
            ev = item.get("event", {}) if isinstance(item.get("event", {}), dict) else {}
            if not name or not ev:
                continue
            out.setdefault(name, []).append({
                "verb": str(ev.get("verb", "") or ""),
                "local_text": str(ev.get("local_text", "") or ""),
                "parts_hint": list(ev.get("parts_hint", []) or []),
                "seg": item.get("seg"),
            })
        return out

    @property
    def smpl_model(self) -> SMPLJoint:
        if self.smpl is None:
            self.smpl = SMPLJoint(str(DATASETS_ROOT / "models" / "SMPLX_NEUTRAL.npz"), ext="npz")
        return self.smpl

    def _build_rows(self) -> list[dict[str, Any]]:
        rows = []
        for key in self.common_keys:
            label = _key_label(key)
            item = self.event_items.get(key, {})
            ev = item.get("event", {}) if isinstance(item, dict) else {}
            name_events = self.name_events.get(str(label.get("name", "")), [])
            text = ""
            bank_metas = {}
            for b in self.banks:
                bank_metas[b.key] = b.meta_for(key)
                text = b.text_for(key)
                if text:
                    break
            lower_text = ""
            upper_text = ""
            full_text = ""
            for meta in bank_metas.values():
                if not full_text:
                    full_text = str(meta.get("text", "") or "").strip()
                if not lower_text:
                    lower_text = str(meta.get("lower_text", "") or "").strip()
                if not upper_text:
                    upper_text = str(meta.get("upper_text", "") or "").strip()
            label["local_text"] = str(ev.get("local_text", "") or "").strip()
            label["modifier_text"] = str(ev.get("modifier_text", "") or "").strip()
            label["caption"] = str(item.get("caption", "") or "").strip() if isinstance(item, dict) else ""
            label["parallel_text"] = full_text or (f"{lower_text} while {upper_text}" if lower_text and upper_text else "")
            label["lower_text"] = lower_text
            label["upper_text"] = upper_text
            label["parts_hint"] = list(ev.get("parts_hint", []) or []) if isinstance(ev, dict) else []
            verbs = []
            for e in name_events:
                v = str(e.get("verb", "") or "")
                if v and v not in verbs:
                    verbs.append(v)
            if not label.get("verb") and verbs:
                label["verb"] = ", ".join(verbs[:4]) + (" ..." if len(verbs) > 4 else "")
            label["verbs"] = verbs
            label["events"] = name_events
            label["text"] = label["local_text"] or label["parallel_text"] or text or label.get("text", "")
            if not label["caption"] and text:
                label["caption"] = text
            label["lengths"] = {b.key: b.length(key) for b in self.banks}
            rows.append(label)
        return rows

    def info(self) -> dict[str, Any]:
        """Return service metadata: preset, counts, banks, and viewer hint."""
        return {
            "preset": self.preset,
            "count": len(self.rows),
            "banks": [{"key": b.key, "label": b.label, "path": str(b.path)} for b in self.banks],
            "event_cache_items": len(self.event_items),
            "mesh_viewer_script": "datasets/newproj/trainfile/tools/serve_smpl_mesh_viewer.py",
        }

    def list_rows(self, q: str = "", verb: str = "", offset: int = 0, limit: int = 80) -> dict[str, Any]:
        """Return a filtered page of metadata rows and global verb counts.

        The HTTP layer clamps ``offset`` to nonnegative values and ``limit`` to
        ``[1,300]``; the default page size is 80. Search is case-insensitive
        across keys, text, captions, modifiers, and verbs.
        """
        rows = self.rows
        verb = str(verb or "").strip()
        if verb:
            rows = [r for r in rows if str(r.get("verb", "")) == verb or verb in set(r.get("verbs", []) or [])]
        if q:
            ql = q.lower()
            rows = [
                r for r in rows
                if ql in r["key"].lower()
                or ql in str(r.get("text", "")).lower()
                or ql in str(r.get("caption", "")).lower()
                or ql in str(r.get("modifier_text", "")).lower()
                or ql in str(r.get("verb", "")).lower()
            ]
        verb_counts: dict[str, int] = {}
        for r in self.rows:
            vs = list(r.get("verbs", []) or [])
            if not vs and r.get("verb"):
                vs = [str(r.get("verb", ""))]
            for v in sorted(set(x for x in vs if x)):
                verb_counts[v] = verb_counts.get(v, 0) + 1
        verbs = [{"verb": k, "count": v} for k, v in sorted(verb_counts.items())]
        return {"total": len(rows), "offset": offset, "limit": limit, "rows": rows[offset : offset + limit], "verbs": verbs}

    def sample(self, key: str) -> dict[str, Any]:
        """Return one shared key with each bank's joint array serialized to JSON.

        Joint coordinates are rounded to five decimals solely for the HTTP
        response. The first request may lazily load SMPL-X and populate the
        in-memory per-bank joint cache.
        """
        if key not in self.common_keys:
            raise KeyError(key)
        row = next(r for r in self.rows if r["key"] == key)
        out = {"key": key, "row": row, "banks": {}}
        for b in self.banks:
            joints = self.banks_by_key()[b.key].joints(key, self.smpl_model)
            out["banks"][b.key] = {
                "label": b.label,
                "path": str(b.path),
                "shape": list(joints.shape),
                "joints": np.round(joints, 5).tolist(),
            }
        return out

    def banks_by_key(self) -> dict[str, MotionBank]:
        return {b.key: b for b in self.banks}


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Qualitative NPZ Picker</title>
<style>
:root{--ink:#17201d;--muted:#68736e;--line:rgba(23,32,29,.15);--panel:rgba(255,252,242,.86);--accent:#c6532b;--green:#117c72;--shadow:0 18px 55px rgba(35,31,24,.16)}
*{box-sizing:border-box}html,body{height:100%}body{margin:0;overflow:hidden;color:var(--ink);font-family:"Trebuchet MS",Verdana,sans-serif;background:linear-gradient(135deg,#f3ecd9,#eef2eb)}
.app{height:100vh;display:grid;grid-template-columns:390px 1fr;gap:14px;padding:14px}.side,.main{min-height:0;background:var(--panel);border:1px solid var(--line);box-shadow:var(--shadow);backdrop-filter:blur(12px)}.side{border-radius:24px;display:flex;flex-direction:column;overflow:hidden}.main{border-radius:28px;padding:14px;display:grid;grid-template-rows:auto auto 1fr;gap:12px;overflow:hidden}
.head{padding:18px;border-bottom:1px solid var(--line)}h1{margin:0;font-family:Georgia,serif;font-size:28px;letter-spacing:-.04em}.sub{font-size:12px;color:var(--muted);margin-top:8px;line-height:1.4}.filters{padding:12px;border-bottom:1px solid var(--line);display:grid;gap:8px}.row{display:flex;gap:8px;align-items:center}input,button,select{font:inherit;border:1px solid var(--line);border-radius:12px;padding:8px 10px;background:rgba(255,255,255,.66);color:var(--ink)}input{width:100%}button{cursor:pointer}.primary{background:var(--ink);color:#fff7df}.metaBar{display:flex;justify-content:space-between;color:var(--muted);font-size:12px}.list{overflow:auto;padding:10px;display:grid;gap:8px}.card{border:1px solid var(--line);border-radius:16px;background:rgba(255,255,255,.58);padding:10px;cursor:pointer}.card.active{border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent);background:#fff1dd}.cardTop{display:flex;justify-content:space-between;gap:8px}.key{font-family:"Courier New",monospace;color:var(--accent);font-weight:800;overflow-wrap:anywhere}.verb{color:var(--green);font-weight:800}.txt{font-size:13px;line-height:1.35;margin-top:5px}
.title h2{margin:0;font-family:Georgia,serif;font-size:28px}.details{color:var(--muted);font-size:13px;margin-top:4px;overflow-wrap:anywhere}.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.controls input[type=range]{width:220px}
.grid{min-height:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:12px;overflow:auto}.panel{min-height:0;border:1px solid var(--line);border-radius:20px;padding:10px;background:rgba(255,255,255,.5);display:grid;grid-template-rows:auto 1fr auto;gap:8px}.panel h3{margin:0;font-size:20px}.panelMeta{font-family:"Courier New",monospace;color:var(--muted);font-size:11px;overflow-wrap:anywhere}.canvasBox{position:relative;border:1px solid var(--line);border-radius:16px;overflow:hidden;background:linear-gradient(rgba(24,33,31,.05) 1px,transparent 1px),linear-gradient(90deg,rgba(24,33,31,.05) 1px,transparent 1px),radial-gradient(circle at 50% 50%,rgba(255,255,255,.86),rgba(225,226,210,.55));background-size:44px 44px,44px 44px,cover;aspect-ratio:1/1}canvas{width:100%;height:100%;display:block}.overlay{position:absolute;left:10px;bottom:10px;background:rgba(255,248,231,.78);border:1px solid var(--line);border-radius:999px;padding:6px 9px;font-family:"Courier New",monospace;font-size:12px;color:var(--muted)}
@media(max-width:1000px){.app{grid-template-columns:1fr}.side{height:38vh}.main{height:58vh}}
</style></head><body><div class="app">
<aside class="side"><div class="head"><h1>Qual Picker</h1><div class="sub" id="subline"></div></div><div class="filters"><div class="row"><select id="verb" onchange="setVerb()"><option value="">All verbs</option></select></div><div class="row"><input id="search" placeholder="Search key / text / verb"/></div><div class="row"><button class="primary" onclick="randomPick()">Random</button><button onclick="page(-1)">Prev</button><button onclick="page(1)">Next</button></div><div class="metaBar"><span id="countLabel"></span><span id="rangeLabel"></span></div></div><div class="list" id="list"></div></aside>
<main class="main"><div class="title"><h2 id="title">Select a key</h2><div class="details" id="details"></div></div><div class="controls"><button id="playBtn" onclick="togglePlay()">Play</button><label>Frame <input id="frame" type="range" min="0" max="0" value="0" oninput="seek()"/></label><label>FPS <select id="fps"><option>12</option><option selected>20</option><option>30</option></select></label><label>View <select id="view" onchange="draw()"><option value="threeq" selected>3/4</option><option value="xz">XZ</option><option value="xy">XY</option><option value="zy">ZY</option></select></label><button id="copyKeyBtn" onclick="copyKey()">Copy key</button></div><div class="grid" id="grid"></div></main>
</div><script>
const chains=%CHAINS%; const chainColors=%CHAIN_COLORS%; let info=null, rows=[], sample=null, key=null, offset=0, limit=80, frame=0, playing=false, lastTs=0, accum=0, verb='';
const el=id=>document.getElementById(id); const esc=s=>String(s??'').replace(/[&<>"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]));
async function api(path){const r=await fetch(path);const j=await r.json();if(!r.ok)throw new Error(j.error||'HTTP '+r.status);return j;}
async function init(){info=await api('/api/info');el('subline').textContent=`${info.preset} · ${info.count} shared keys · ${info.banks.map(b=>b.label).join(' vs ')} · event texts ${info.event_cache_items||0}`;await loadList();requestAnimationFrame(loop)}
async function loadList(){const qs=new URLSearchParams({q:el('search').value||'',verb,offset,limit});const d=await api('/api/list?'+qs);rows=d.rows;renderVerbSelect(d.verbs||[]);el('countLabel').textContent=`${d.total} items`;el('rangeLabel').textContent=d.total?`${Math.min(d.total,d.offset+1)}-${Math.min(d.total,d.offset+d.limit)}`:'0-0';const list=el('list');list.innerHTML='';rows.forEach(r=>{const c=document.createElement('div');c.className='card'+(r.key===key?' active':'');const tags=(r.parts_hint||[]).slice(0,5).map(x=>`<span class="verb">${esc(x)}</span>`).join(' ');c.innerHTML=`<div class="cardTop"><span class="key">${esc(r.key)}</span><span class="verb">${esc(r.verb||'')}</span></div><div class="txt"><strong>${esc(r.local_text||r.text||'')}</strong></div>${r.caption?`<div class="txt">${esc(r.caption)}</div>`:''}${tags?`<div class="txt">${tags}</div>`:''}`;c.onclick=()=>loadSample(r.key);list.appendChild(c)});if(rows.length&&(!key||!rows.some(r=>r.key===key)))loadSample(rows[0].key)}
function renderVerbSelect(verbs){const sel=el('verb');const cur=verb;sel.innerHTML='<option value="">All verbs</option>';verbs.forEach(v=>{const o=document.createElement('option');o.value=v.verb;o.textContent=`${v.verb} (${v.count})`;if(v.verb===cur)o.selected=true;sel.appendChild(o)})}
function setVerb(){verb=el('verb').value||'';offset=0;key=null;loadList()}
async function loadSample(k){sample=await api('/api/sample?key='+encodeURIComponent(k));key=k;frame=0;playing=false;el('playBtn').textContent='Play';renderMeta();buildGrid();syncFrame();draw();document.querySelectorAll('.card').forEach(n=>n.classList.toggle('active',n.querySelector('.key')?.textContent===key))}
function renderMeta(){const r=sample.row;const evs=(r.events||[]).slice(0,8).map(e=>`${e.verb}: ${e.local_text}`).join(' | ');const parallel=(r.lower_text||r.upper_text)?`<br/><strong>lower:</strong> ${esc(r.lower_text||'')}<br/><strong>upper:</strong> ${esc(r.upper_text||'')}`:'';el('title').textContent=r.verb?`${r.verb} · ${r.name}`:r.name;el('details').innerHTML=`<strong>local/text:</strong> ${esc(r.local_text||r.text||'')}${parallel}<br/><strong>caption:</strong> ${esc(r.caption||'')}<br/><strong>events:</strong> ${esc(evs)}<br/><strong>key:</strong> ${esc(r.key)} · <strong>parts:</strong> ${esc((r.parts_hint||[]).join(', '))}`}
function buildGrid(){const grid=el('grid');grid.innerHTML='';for(const b of info.banks){const d=sample.banks[b.key];const card=document.createElement('div');card.className='panel';card.innerHTML=`<div><h3>${esc(b.label)}</h3><div class="panelMeta">${esc(d.path)}</div></div><div class="canvasBox"><canvas id="cv_${b.key}"></canvas><div class="overlay" id="ov_${b.key}"></div></div>`;grid.appendChild(card)}}
function maxFrames(){if(!sample)return 1;return Math.max(...Object.values(sample.banks).map(b=>b.joints.length))}
function syncFrame(){const m=maxFrames();frame=Math.min(frame,m-1);el('frame').max=Math.max(0,m-1);el('frame').value=frame}
function projected(joints,f){const view=el('view').value, pts=joints[Math.min(f,joints.length-1)];return pts.map(p=>{const x=p[0],y=p[1],z=p[2];if(view==='xz')return[x,z];if(view==='xy')return[x,y];if(view==='zy')return[z,y];const az=-125*Math.PI/180, elv=25*Math.PI/180, ca=Math.cos(az),sa=Math.sin(az),ce=Math.cos(elv),se=Math.sin(elv);const xr=ca*x-sa*z,zr=sa*x+ca*z;return[xr,ce*y-se*zr]})}
function fit(joints){let minX=1e9,maxX=-1e9,minY=1e9,maxY=-1e9;const step=Math.max(1,Math.floor(joints.length/50));for(let f=0;f<joints.length;f+=step){for(const p of projected(joints,f)){minX=Math.min(minX,p[0]);maxX=Math.max(maxX,p[0]);minY=Math.min(minY,p[1]);maxY=Math.max(maxY,p[1])}}if(maxX-minX<.01){minX-=1;maxX+=1}if(maxY-minY<.01){minY-=1;maxY+=1}return{minX,maxX,minY,maxY}}
function drawOne(bankKey){const b=sample.banks[bankKey], joints=b.joints, canvas=el('cv_'+bankKey), rect=canvas.getBoundingClientRect(), dpr=window.devicePixelRatio||1;canvas.width=Math.max(1,Math.floor(rect.width*dpr));canvas.height=Math.max(1,Math.floor(rect.height*dpr));const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,rect.width,rect.height);const f=Math.min(frame,joints.length-1), pts=projected(joints,f), box=fit(joints), pad=28, scale=Math.max(20,Math.min((rect.width-pad*2)/(box.maxX-box.minX),(rect.height-pad*2)/(box.maxY-box.minY)));const cx=rect.width/2-(box.minX+box.maxX)*.5*scale, cy=rect.height/2+(box.minY+box.maxY)*.5*scale, P=p=>[cx+p[0]*scale,cy-p[1]*scale];ctx.fillStyle='rgba(96,96,96,.16)';ctx.beginPath();ctx.ellipse(rect.width*.52,rect.height*.70,rect.width*.34,rect.height*.10,-.1,0,Math.PI*2);ctx.fill();ctx.strokeStyle='rgba(212,81,19,.42)';ctx.lineWidth=2;ctx.beginPath();const st=Math.max(1,Math.floor(joints.length/100));for(let i=0;i<joints.length;i+=st){const q=P(projected(joints,i)[0]);if(i===0)ctx.moveTo(q[0],q[1]);else ctx.lineTo(q[0],q[1])}ctx.stroke();chains.forEach((ch,i)=>{ctx.strokeStyle=chainColors[i%chainColors.length];ctx.lineWidth=i<2?5:3;ctx.lineCap='round';ctx.beginPath();ch.forEach((jid,j)=>{const q=P(pts[jid]);if(j===0)ctx.moveTo(q[0],q[1]);else ctx.lineTo(q[0],q[1])});ctx.stroke()});pts.forEach((p,jid)=>{const q=P(p);ctx.fillStyle=jid===0?'#c6532b':'#17201d';ctx.beginPath();ctx.arc(q[0],q[1],jid===0?5:3,0,Math.PI*2);ctx.fill()});el('ov_'+bankKey).textContent=`frame ${f+1}/${joints.length}`}
function draw(){if(!sample)return;for(const b of info.banks)drawOne(b.key)}
function loop(ts){if(playing&&sample){if(!lastTs)lastTs=ts;accum+=ts-lastTs;lastTs=ts;const step=1000/(Number(el('fps').value)||20);while(accum>=step){frame=(frame+1)%maxFrames();accum-=step}el('frame').value=frame;draw()}else lastTs=ts;requestAnimationFrame(loop)}
function togglePlay(){playing=!playing;el('playBtn').textContent=playing?'Pause':'Play'} function seek(){frame=Number(el('frame').value);draw()}
function page(d){offset=Math.max(0,offset+d*limit);loadList()} async function randomPick(){if(!rows.length)return;loadSample(rows[Math.floor(Math.random()*rows.length)].key)} el('search').addEventListener('keydown',e=>{if(e.key==='Enter'){offset=0;key=null;loadList()}})
async function copyKey(){if(!sample)return;const btn=el('copyKeyBtn');try{await navigator.clipboard.writeText(sample.key);const old=btn.textContent;btn.textContent='Copied';setTimeout(()=>btn.textContent=old,900)}catch(e){btn.textContent='Copy failed';setTimeout(()=>btn.textContent='Copy key',900)}}
window.addEventListener('resize',draw);window.addEventListener('keydown',e=>{if(e.code==='Space'){e.preventDefault();togglePlay()}if(e.key==='ArrowRight'&&sample){frame=(frame+1)%maxFrames();el('frame').value=frame;draw()}if(e.key==='ArrowLeft'&&sample){frame=(frame-1+maxFrames())%maxFrames();el('frame').value=frame;draw()}})
init().catch(e=>{document.body.innerHTML='<pre style="padding:30px">'+esc(e.stack||e)+'</pre>'})
</script></body></html>""".replace("%CHAINS%", json.dumps(CHAINS)).replace("%CHAIN_COLORS%", json.dumps(CHAIN_COLORS))


class Handler(BaseHTTPRequestHandler):
    """Serve the picker HTML and read-only JSON endpoints.

    ``GET /api/info`` returns service metadata, ``GET /api/list`` accepts
    ``q``, ``verb``, ``offset``, and ``limit``, and ``GET /api/sample?key=...``
    returns skeleton coordinates. Responses disable caching; errors are JSON
    with status 500, unknown paths return 404, and no request writes locally.
    """
    app: PickerApp

    def log_message(self, fmt: str, *args: Any) -> None:
        print("[qual-picker] " + fmt % args)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self) -> None:
        body = HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        try:
            if parsed.path in {"/", "/index.html"}:
                self._send_html()
            elif parsed.path == "/api/info":
                self._send_json(self.app.info())
            elif parsed.path == "/api/list":
                q = (params.get("q", [""])[0] or "").strip()
                verb = (params.get("verb", [""])[0] or "").strip()
                offset = max(0, int(params.get("offset", [0])[0]))
                limit = max(1, min(300, int(params.get("limit", [80])[0])))
                self._send_json(self.app.list_rows(q=q, verb=verb, offset=offset, limit=limit))
            elif parsed.path == "/api/sample":
                key = urllib.parse.unquote(params.get("key", [""])[0])
                self._send_json(self.app.sample(key))
            elif parsed.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            else:
                self._send_json({"error": f"not found: {parsed.path}"}, 404)
        except Exception as exc:
            self._send_json({"error": str(exc), "type": exc.__class__.__name__}, 500)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Browse qualitative NPZ banks with lightweight skeletons before opening mesh rendering.")
    p.add_argument("--preset", choices=sorted(PRESETS), default="event")
    p.add_argument("--bank", action="append", default=[], help="Custom bank as key,label,path. Can be repeated.")
    p.add_argument("--event-cache", default=str(DEFAULT_EVENT_CACHE), help="Optional event cache JSON used to display local_text for event-level keys.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8833)
    return p.parse_args()


def _parse_bank_arg(arg: str) -> tuple[str, str, str]:
    parts = arg.split(",", 2)
    if len(parts) != 3:
        raise ValueError("--bank must be key,label,path")
    return parts[0].strip(), parts[1].strip(), parts[2].strip()


def main() -> int:
    args = parse_args()
    specs = [_parse_bank_arg(x) for x in args.bank] if args.bank else PRESETS[args.preset]
    banks = [MotionBank(k, label, (REPO_ROOT / p).resolve() if not Path(p).is_absolute() else Path(p)) for k, label, p in specs]
    event_cache = Path(args.event_cache)
    if not event_cache.is_absolute():
        event_cache = (REPO_ROOT / event_cache).resolve()
    app = PickerApp(banks, preset=args.preset, event_cache_path=event_cache)
    Handler.app = app
    print(f"[qual-picker] preset={args.preset} shared_keys={len(app.rows)}", flush=True)
    print(f"[qual-picker] event_cache={event_cache} items={len(app.event_items)}", flush=True)
    for b in banks:
        print(f"[qual-picker] bank {b.key}: {b.path} ({len(b.keys)} keys)", flush=True)
    server = ThreadingHTTPServer((args.host, int(args.port)), Handler)
    print(f"[qual-picker] open http://{args.host}:{int(args.port)}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[qual-picker] stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
