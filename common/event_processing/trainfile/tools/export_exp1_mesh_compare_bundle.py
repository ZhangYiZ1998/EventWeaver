#!/usr/bin/env python3
"""Export an EXP1 side-by-side SMPL-X mesh comparison bundle.

This qualitative-export stage converts matching rotroot135 samples from two
motion banks into browser-ready SMPL-X buffers and a local comparison page.

Inputs: NPZ motion banks whose sample arrays are float32 ``[T, 135]``
    (22 local 6D rotations followed by a root translation in metres), an event
    cache JSON with an ``items`` map, selected keys, and an SMPL-X model NPZ.
Outputs: A bundle directory containing ``manifest.json``, ``selected_keys.txt``,
    ``index.html``, a local server script, vendored JavaScript, ``faces.bin``
    (uint32), and per-key/model float32 vertex and joint buffers plus
    ``meta.json``. The generated server starts at port 8844 and tries 20 ports.

Example:
    python common/event_processing/trainfile/tools/export_exp1_mesh_compare_bundle.py --bank event_baseline,EventBaseline,<event-bank.npz> --bank fullseq,FullSeq,<fullseq-bank.npz> --out-dir <bundle-dir>

Determinism: no model is run and no random numbers are drawn, so there is no --seed;
the same inputs always produce the same bundle.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


REPO_ROOT = _repo_root()
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_smpl_mesh_sequence import resolve_device  # noqa: E402
from serve_smpl_mesh_viewer import MeshViewerData  # noqa: E402


DEFAULT_KEYS = [
    "balance|002625|0|299",
    "balance|000273|186|242",
    "walk|000014|0|299",
    "stretch|000096|33|175",
    "punch|002746|67|111",
    "point|003955|25|66",
    "kick|000017|30|71",
    "dance|005199|33|299",
    "throw|000925|47|71",
    "drink|011317|100|249",
]

DEFAULT_BANKS = [
    (
        "event_baseline",
        "EventBaseline",
        "motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/exports/mb_s1/run_01/results_rotroot135.npz",
    ),
    (
        "fullseq",
        "FullSeq",
        "motionlab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/exports/fs_on_events/run_01/results_rotroot135.npz",
    ),
]

DEFAULT_EVENT_CACHE = (
    "datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json"
)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:120] or "item"


def _parse_bank(raw: str) -> tuple[str, str, Path]:
    parts = raw.split(",", 2)
    if len(parts) != 3:
        raise ValueError("--bank must be key,label,path")
    return parts[0], parts[1], (REPO_ROOT / parts[2]).resolve() if not Path(parts[2]).is_absolute() else Path(parts[2])


def _read_keys(args: argparse.Namespace) -> list[str]:
    if args.keys:
        return [k.strip() for k in args.keys if k.strip()]
    if args.keys_file:
        return [ln.strip() for ln in Path(args.keys_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    return list(DEFAULT_KEYS)


def _load_event_items(path: Path) -> dict[str, Any]:
    """Load the optional event-cache ``items`` mapping.

    Missing files or JSON objects without a dictionary-valued ``items`` key
    intentionally fall back to an empty mapping, leaving display metadata
    blank while mesh export continues.
    """
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("items"), dict):
        return data["items"]
    return {}


def _compact_event_meta(key: str, event_items: dict[str, Any]) -> dict[str, Any]:
    item = event_items.get(key, {}) if isinstance(event_items, dict) else {}
    fields = key.split("|")
    out = {
        "key": key,
        "slug": _slug(key),
        "verb": fields[0] if len(fields) > 0 else "",
        "name": fields[1] if len(fields) > 1 else "",
        "start": int(fields[2]) if len(fields) > 2 and fields[2].isdigit() else None,
        "end": int(fields[3]) if len(fields) > 3 and fields[3].isdigit() else None,
        "local_text": "",
        "caption": "",
        "parts_hint": [],
    }
    if isinstance(item, dict):
        ev = item.get("event") if isinstance(item.get("event"), dict) else {}
        for src, dst in [
            ("local_text", "local_text"),
            ("text", "local_text"),
            ("caption", "caption"),
            ("caption_en", "caption"),
            ("local_text_en", "local_text"),
        ]:
            if not out.get(dst) and item.get(src):
                out[dst] = str(item.get(src))
        if not out["local_text"] and ev.get("local_text"):
            out["local_text"] = str(ev.get("local_text"))
        if not out["verb"] and ev.get("trigger_lemma"):
            out["verb"] = str(ev.get("trigger_lemma"))
        parts = (
            item.get("parts_hint")
            or item.get("part_targets")
            or item.get("parts")
            or ev.get("parts_hint")
            or []
        )
        if isinstance(parts, (list, tuple)):
            out["parts_hint"] = [str(x) for x in parts]
    return out


def _write_bytes(path: Path, arr: np.ndarray) -> None:
    """Write an array as contiguous, headerless C-order bytes.

    The caller fixes the dtype before this function: vertices and joints are
    float32 coordinate triples in metres, while flattened faces are uint32
    triangle indices. Parent directories are created locally.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.ascontiguousarray(arr).tobytes(order="C"))


def _copy_or_write_server(out_dir: Path) -> None:
    """Install browser dependencies and a local-only bundle server.

    The generated script serves ``out_dir`` over HTTP, defaults to
    ``127.0.0.1:8844``, and falls back through the next 19 ports when a port is
    already in use. It may open the default browser unless ``--no-open`` is
    passed; it does not upload data.
    """
    vendor_src = Path(__file__).resolve().parent / "web_vendor"
    vendor_dst = out_dir / "vendor"
    vendor_dst.mkdir(parents=True, exist_ok=True)
    for name in ["three.module.js", "OrbitControls.js"]:
        src = vendor_src / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing vendored browser dependency: {src}")
        shutil.copy2(src, vendor_dst / name)

    (out_dir / "start_local_server.py").write_text(
        """#!/usr/bin/env python3
from __future__ import annotations

import argparse
import http.server
import socketserver
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

def parse_args():
    p = argparse.ArgumentParser(description="Serve this mesh comparison bundle locally.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8844)
    p.add_argument("--no-open", action="store_true")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    last_error = None
    for port in range(args.port, args.port + 20):
        try:
            with socketserver.ThreadingTCPServer((args.host, port), Handler) as httpd:
                httpd.allow_reuse_address = True
                url = f"http://{args.host}:{port}/index.html"
                print(f"Serving {ROOT}")
                print(f"Open {url}")
                if not args.no_open:
                    try:
                        webbrowser.open(url)
                    except Exception:
                        pass
                httpd.serve_forever()
        except OSError as exc:
            last_error = exc
            if getattr(exc, "errno", None) == 98:
                print(f"Port {port} is in use, trying {port + 1}...")
                continue
            raise
    raise SystemExit(f"Could not bind any port from {args.port} to {args.port + 19}: {last_error}")
""",
        encoding="utf-8",
    )


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>EXP1 Mesh Compare</title>
<style>
:root{--bg:#efebe3;--panel:#fbf6eb;--ink:#17201c;--muted:#6d6b62;--line:#d6c8ad;--gold:#d99a16;--teal:#04a88a}
*{box-sizing:border-box}body{margin:0;background:linear-gradient(120deg,#f6f1e8,#e9e1d2);color:var(--ink);font-family:Georgia,"Times New Roman",serif;height:100vh;display:grid;grid-template-columns:330px 1fr;overflow:hidden}
aside{border-right:1px solid var(--line);background:rgba(251,246,235,.82);display:flex;flex-direction:column;min-width:0}
.head{padding:18px;border-bottom:1px solid var(--line)}h1{margin:0;font-size:28px;letter-spacing:-.04em}.sub{font-family:Arial,sans-serif;font-size:12px;color:var(--muted);line-height:1.45;margin-top:8px}
.list{overflow:auto;padding:10px;display:grid;gap:8px}.item{border:1px solid var(--line);background:rgba(255,255,255,.52);border-radius:15px;padding:10px;cursor:pointer}
.item.active{border-color:#ac7514;box-shadow:inset 0 0 0 1px #ac7514;background:#fff3d8}.key{font-family:"Courier New",monospace;font-weight:800;color:#9d5e00;overflow-wrap:anywhere}.verb{font-family:Arial,sans-serif;color:#0f7f68;font-weight:800}.txt{font-family:Arial,sans-serif;font-size:13px;line-height:1.35;margin-top:5px;color:#2d302c}
main{display:grid;grid-template-rows:auto 1fr;min-width:0}.top{padding:14px 18px;border-bottom:1px solid var(--line);background:rgba(251,246,235,.64);display:grid;gap:8px}
h2{margin:0;font-size:25px}.meta{font-family:Arial,sans-serif;color:var(--muted);font-size:13px;line-height:1.45}.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;font-family:Arial,sans-serif}
button,select,input{font:inherit;border:1px solid var(--line);border-radius:12px;padding:7px 10px;background:rgba(255,255,255,.72);color:var(--ink)}button{cursor:pointer}.primary{background:#18221e;color:#fff5dc}
#frame{width:min(520px,42vw)}#stageWrap{position:relative;min-height:0}#stage{position:absolute;inset:0}canvas{width:100%;height:100%;display:block}.labelRow{position:absolute;left:18px;right:18px;bottom:14px;display:flex;justify-content:space-between;gap:12px;pointer-events:none}
.badge{font-family:Arial,sans-serif;background:rgba(251,246,235,.83);border:1px solid var(--line);border-radius:16px;padding:8px 12px;font-weight:800}.badge.event{color:#a06600}.badge.full{color:#00826e}.hint{position:absolute;right:18px;top:14px;font-family:Arial,sans-serif;color:#6d6b62;background:rgba(251,246,235,.72);border:1px solid var(--line);border-radius:14px;padding:8px 10px;font-size:12px}
.loading{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);font-family:Arial,sans-serif;background:rgba(251,246,235,.92);border:1px solid var(--line);padding:14px 18px;border-radius:18px;color:var(--muted)}
</style>
</head>
<body>
<aside><div class="head"><h1>EXP1 Mesh Compare</h1><div class="sub" id="summary">loading manifest...</div></div><div class="list" id="list"></div></aside>
<main>
  <div class="top">
    <h2 id="title">Select a motion</h2>
    <div class="meta" id="details"></div>
    <div class="controls">
      <button class="primary" id="playBtn">Play</button>
      <button id="prevBtn">Prev</button><button id="nextBtn">Next</button>
      <label>Frame <input id="frame" type="range" min="0" max="0" value="0"/></label>
      <label>FPS <select id="fps"><option>12</option><option selected>20</option><option>30</option></select></label>
      <label>Event color <input id="eventColor" type="color" value="#d99a16"/></label>
      <label>FullSeq color <input id="fullColor" type="color" value="#04a88a"/></label>
    </div>
  </div>
  <div id="stageWrap"><div id="stage"></div><div class="hint">drag rotate · wheel zoom · right drag pan · space play</div><div class="labelRow"><div class="badge event">EventBaseline</div><div class="badge full">FullSeq</div></div><div class="loading" id="loading">loading mesh...</div></div>
</main>
<script type="module">
import * as THREE from './vendor/three.module.js';
import { OrbitControls } from './vendor/OrbitControls.js';

const $=id=>document.getElementById(id);
let manifest, faces, item=null, frame=0, playing=false, last=0, accum=0;
let scene,camera,renderer,controls,meshes={}, modelData={};
const DISPLAY_MIRROR_X=true;
const banks=['event_baseline','fullseq'];

async function fetchJson(p){const r=await fetch(p); if(!r.ok) throw new Error(await r.text()); return await r.json();}
async function fetchArray(p, Type){const r=await fetch(p); if(!r.ok) throw new Error(await r.text()); return new Type(await r.arrayBuffer());}
function esc(s){return String(s||'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function hexColor(hex){return new THREE.Color(hex)}

async function init(){
  manifest=await fetchJson('manifest.json');
  faces=await fetchArray('assets/faces.bin', Uint32Array);
  $('summary').textContent=`${manifest.items.length} selected motions · ${manifest.banks.map(b=>b.label).join(' vs ')}`;
  buildList();
  initThree();
  await loadItem(manifest.items[0].key);
  requestAnimationFrame(loop);
}
function buildList(){
  const list=$('list'); list.innerHTML='';
  manifest.items.forEach(it=>{
    const d=document.createElement('div'); d.className='item'; d.dataset.key=it.key;
    d.innerHTML=`<div><span class="key">${esc(it.key)}</span></div><div><span class="verb">${esc(it.verb)}</span></div><div class="txt"><strong>${esc(it.local_text||'')}</strong></div><div class="txt">${esc(it.caption||'')}</div>`;
    d.onclick=()=>loadItem(it.key); list.appendChild(d);
  });
}
function initThree(){
  const wrap=$('stageWrap');
  scene=new THREE.Scene(); scene.background=new THREE.Color(0xefebe3);
  camera=new THREE.PerspectiveCamera(38, wrap.clientWidth/wrap.clientHeight, .01, 100);
  camera.position.set(0,1.8,5.2);
  renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio,2)); renderer.setSize(wrap.clientWidth,wrap.clientHeight);
  renderer.shadowMap.enabled=true; $('stage').appendChild(renderer.domElement);
  controls=new OrbitControls(camera, renderer.domElement); controls.target.set(0,.85,0); controls.enableDamping=true; controls.update();
  scene.add(new THREE.HemisphereLight(0xffffff,0x8c8678,1.45));
  const key=new THREE.DirectionalLight(0xffffff,2.7); key.position.set(-3,5,4); key.castShadow=true; scene.add(key);
  const floorGeom=new THREE.PlaneGeometry(7.5,3.8,1,1);
  const floorMat=new THREE.MeshStandardMaterial({color:0xb9b7af,roughness:.72,metalness:0,transparent:true,opacity:.7});
  const floor=new THREE.Mesh(floorGeom,floorMat); floor.rotation.x=-Math.PI/2; floor.position.y=-.02; floor.receiveShadow=true; scene.add(floor);
  const grid=new THREE.GridHelper(7.5,10,0x8b8b84,0xcac6bc); grid.material.opacity=.55; grid.material.transparent=true; scene.add(grid);
  window.addEventListener('resize',resize);
}
function resize(){const wrap=$('stageWrap'); camera.aspect=wrap.clientWidth/wrap.clientHeight; camera.updateProjectionMatrix(); renderer.setSize(wrap.clientWidth,wrap.clientHeight);}
async function loadItem(key){
  $('loading').style.display='block';
  item=manifest.items.find(x=>x.key===key); frame=0; playing=false; $('playBtn').textContent='Play';
  document.querySelectorAll('.item').forEach(n=>n.classList.toggle('active',n.dataset.key===key));
  $('title').textContent=`${item.verb} · ${item.name}`;
  $('details').innerHTML=`<strong>local text:</strong> ${esc(item.local_text||'')}<br/><strong>caption:</strong> ${esc(item.caption||'')}<br/><strong>key:</strong> ${esc(item.key)} · <strong>segment:</strong> ${item.start}-${item.end}`;
  for(const m of Object.values(meshes)){scene.remove(m); m.geometry.dispose(); m.material.dispose();}
  meshes={}; modelData={};
  for(const bank of banks){
    const meta=item.models[bank]; if(!meta) continue;
    const verts=await fetchArray(meta.vertices, Float32Array);
    modelData[bank]={meta,verts,V:meta.vertex_count,T:meta.frames};
  }
  const maxFrames=Math.max(...Object.values(modelData).map(d=>d.T));
  $('frame').max=Math.max(0,maxFrames-1); $('frame').value=0;
  const spacing=computeSpacing();
  createMesh('event_baseline', -spacing/2, $('eventColor').value);
  createMesh('fullseq', spacing/2, $('fullColor').value);
  resetCamera();
  updateFrame();
  $('loading').style.display='none';
}
function computeSpacing(){
  let maxX=1.2;
  for(const bank of banks){const d=modelData[bank]; if(d){maxX=Math.max(maxX, d.meta.bounds.extent[0]);}}
  return maxX+1.15;
}
function createMesh(bank,xoff,color){
  const d=modelData[bank]; if(!d) return;
  const geom=new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(d.V*3),3));
  geom.setIndex(new THREE.BufferAttribute(faces,1));
  const mat=new THREE.MeshStandardMaterial({color:hexColor(color),roughness:.54,metalness:.03,side:THREE.DoubleSide});
  const mesh=new THREE.Mesh(geom,mat); mesh.castShadow=true; mesh.userData.xoff=xoff; meshes[bank]=mesh; scene.add(mesh);
}
function resetCamera(){
  camera.position.set(0,1.7,5.2); controls.target.set(0,.86,0); controls.update();
}
function updateFrame(){
  if(!item) return;
  const fGlobal=Math.max(0,Math.min(parseInt($('frame').value||0), parseInt($('frame').max||0)));
  frame=fGlobal;
  for(const bank of banks){
    const d=modelData[bank], mesh=meshes[bank]; if(!d||!mesh) continue;
    const f=Math.min(frame,d.T-1), src=d.verts.subarray(f*d.V*3,(f+1)*d.V*3), dst=mesh.geometry.attributes.position.array;
    const center=d.meta.bounds.center, minY=d.meta.bounds.min[1];
    for(let i=0;i<d.V;i++){const x=src[i*3]-center[0]; dst[i*3]=(DISPLAY_MIRROR_X?-x:x)+mesh.userData.xoff; dst[i*3+1]=src[i*3+1]-minY; dst[i*3+2]=src[i*3+2]-center[2];}
    mesh.geometry.attributes.position.needsUpdate=true; mesh.geometry.computeVertexNormals();
  }
}
function loop(ts){
  if(playing && item){
    const fps=parseFloat($('fps').value||20); if(last){accum+=(ts-last)/1000;}
    while(accum>1/fps){accum-=1/fps; frame=(frame+1)%(parseInt($('frame').max)+1); $('frame').value=frame; updateFrame();}
  }
  last=ts; controls.update(); renderer.render(scene,camera); requestAnimationFrame(loop);
}
function next(delta){const i=manifest.items.findIndex(x=>x.key===item.key); const j=(i+delta+manifest.items.length)%manifest.items.length; loadItem(manifest.items[j].key);}
$('playBtn').onclick=()=>{playing=!playing; $('playBtn').textContent=playing?'Pause':'Play'; accum=0; last=0;};
$('prevBtn').onclick=()=>next(-1); $('nextBtn').onclick=()=>next(1); $('frame').oninput=updateFrame;
$('eventColor').oninput=()=>{if(meshes.event_baseline) meshes.event_baseline.material.color=hexColor($('eventColor').value)};
$('fullColor').oninput=()=>{if(meshes.fullseq) meshes.fullseq.material.color=hexColor($('fullColor').value)};
window.addEventListener('keydown',e=>{if(e.code==='Space'){e.preventDefault();$('playBtn').click();} if(e.key==='ArrowRight')next(1); if(e.key==='ArrowLeft')next(-1);});
init().catch(e=>{$('loading').textContent=e.stack||String(e); console.error(e);});
</script>
</body>
</html>
"""


def _write_html(out_dir: Path) -> None:
    """Write the comparison viewer to ``out_dir/index.html``."""
    (out_dir / "index.html").write_text(HTML, encoding="utf-8")


def export_bundle(args: argparse.Namespace) -> None:
    """Convert selected rotroot135 entries into a comparison bundle.

    Args:
        args: Parsed CLI options. Each bank NPZ must contain every selected key
            as float32-compatible ``[T, 135]`` data. ``frame_stride`` is at
            least one, ``max_frames=0`` keeps all strided frames, and
            ``clean=True`` removes the existing output directory first.

    Side Effects:
        Runs neutral SMPL-X forward passes, optionally uses CUDA, and writes
        JSON, text, HTML, JavaScript, and binary assets below ``out_dir``.
        The current viewer UI recognizes bank keys ``event_baseline`` and
        ``fullseq`` even though the exporter accepts custom bank specs.
    """
    keys = _read_keys(args)
    banks = [_parse_bank(x) for x in args.bank] if args.bank else [
        (k, label, (REPO_ROOT / path).resolve()) for k, label, path in DEFAULT_BANKS
    ]
    out_dir = (REPO_ROOT / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    if out_dir.exists() and args.clean:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    event_items = _load_event_items((REPO_ROOT / args.event_cache).resolve() if not Path(args.event_cache).is_absolute() else Path(args.event_cache))
    device = resolve_device(args.device)
    smpl_model = (REPO_ROOT / args.smpl_model).resolve() if not Path(args.smpl_model).is_absolute() else Path(args.smpl_model)
    if not smpl_model.is_file():
        raise FileNotFoundError(smpl_model)

    manifest: dict[str, Any] = {
        "title": "EXP1 selected mesh comparison",
        "created_by": "export_exp1_mesh_compare_bundle.py",
        "smpl_model": str(smpl_model),
        "frame_stride": int(args.frame_stride),
        "banks": [{"key": k, "label": label, "source": str(path)} for k, label, path in banks],
        "items": [],
    }
    faces_written = False
    for idx, key in enumerate(keys, start=1):
        item = _compact_event_meta(key, event_items)
        item["models"] = {}
        item_slug = item["slug"]
        print(f"[{idx}/{len(keys)}] {key}", flush=True)
        for bank_key, bank_label, bank_path in banks:
            if not bank_path.is_file():
                raise FileNotFoundError(bank_path)
            print(f"  - {bank_label}: forward SMPL-X", flush=True)
            data = MeshViewerData(
                input_path=bank_path,
                key=key,
                smpl_model=smpl_model,
                device=device,
                frame_stride=int(args.frame_stride),
                max_frames=int(args.max_frames),
                batch_size=int(args.batch_size),
            )
            model_dir = assets_dir / item_slug / bank_key
            _write_bytes(model_dir / "vertices.bin", data.vertices.astype(np.float32))
            _write_bytes(model_dir / "joints.bin", data.joints.astype(np.float32))
            meta = dict(data.meta)
            meta.update(
                {
                    "bank": bank_key,
                    "bank_label": bank_label,
                    "vertices": f"assets/{item_slug}/{bank_key}/vertices.bin",
                    "joints": f"assets/{item_slug}/{bank_key}/joints.bin",
                }
            )
            (model_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            item["models"][bank_key] = meta
            if not faces_written:
                _write_bytes(assets_dir / "faces.bin", data.faces.astype(np.uint32).reshape(-1))
                manifest["faces"] = {
                    "path": "assets/faces.bin",
                    "face_count": int(data.faces.shape[0]),
                    "dtype": "uint32",
                }
                faces_written = True
            del data
            if device.type == "cuda":
                torch.cuda.empty_cache()
        manifest["items"].append(item)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "selected_keys.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
    _write_html(out_dir)
    _copy_or_write_server(out_dir)
    print(f"[done] bundle: {out_dir}", flush=True)
    print(f"[open] cd {out_dir} && python start_local_server.py", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export an offline/local EXP1 SMPL mesh comparison bundle.")
    p.add_argument("--out-dir", default="datasets/thesis/qualitative_mesh_bundles/exp1_selected_mesh_compare")
    p.add_argument("--keys", action="append", default=[], help="Selected event key. Can be repeated.")
    p.add_argument("--keys-file", default="", help="Optional text file with one key per line.")
    p.add_argument("--bank", action="append", default=[], help="Custom bank: key,label,path. Repeat for comparisons.")
    p.add_argument("--event-cache", default=DEFAULT_EVENT_CACHE)
    p.add_argument("--smpl-model", default="datasets/models/SMPLX_NEUTRAL.npz")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--frame-stride", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--clean", action="store_true", help="Remove output directory before exporting.")
    return p.parse_args()


def main() -> None:
    export_bundle(parse_args())


if __name__ == "__main__":
    main()
