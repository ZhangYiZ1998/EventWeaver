#!/usr/bin/env python3
"""Convert an EXP1 mesh bundle into a direct-open static demo.

This final qualitative-packaging stage embeds the server bundle's mesh buffers
as base64 JavaScript chunks so the comparison viewer works without HTTP.

Inputs: A bundle directory containing ``manifest.json``, the referenced
    float32 ``vertices.bin`` files, a uint32 ``faces.bin``, and per-model mesh
    metadata produced by ``export_exp1_mesh_compare_bundle.py``.
Outputs: A static directory with ``index.html``, ``README.md``, vendored
    Three.js, and one ``assets_js/<slug>.js`` base64 data chunk per sample.

Example:
    python common/event_processing/trainfile/tools/make_static_mesh_demo_bundle.py --src-dir <bundle-dir> --out-dir <static-dir>
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


REPO_ROOT = _repo_root()


def _b64(path: Path) -> str:
    """Read a local binary asset and return its ASCII base64 encoding."""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _safe_js_string(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>EXP1 Mesh Demo</title>
<style>
:root{--bg:#ece7dd;--panel:#fbf7ec;--ink:#17201c;--muted:#6e6a5f;--line:#d2c4aa;--gold:#d99a16;--teal:#04a88a}
*{box-sizing:border-box}body{margin:0;height:100vh;overflow:hidden;background:#ece7dd;color:var(--ink);font-family:Georgia,"Times New Roman",serif;display:grid;grid-template-columns:310px 1fr}
aside{background:rgba(251,247,236,.92);border-right:1px solid var(--line);display:flex;flex-direction:column;min-width:0}.head{padding:17px;border-bottom:1px solid var(--line)}
h1{margin:0;font-size:26px;letter-spacing:-.04em}.sub{font-family:Arial,sans-serif;color:var(--muted);font-size:12px;line-height:1.4;margin-top:8px}
.list{overflow:auto;padding:10px;display:grid;gap:8px}.item{border:1px solid var(--line);border-radius:14px;background:rgba(255,255,255,.58);padding:10px;cursor:pointer}.item.active{background:#fff1d1;border-color:#a86b05;box-shadow:inset 0 0 0 1px #a86b05}
.key{font-family:"Courier New",monospace;color:#9d5e00;font-weight:800;overflow-wrap:anywhere}.verb{font-family:Arial,sans-serif;color:#087b65;font-weight:800}.txt{font-family:Arial,sans-serif;font-size:13px;line-height:1.33;margin-top:5px}
main{position:relative;min-width:0}.bar{position:absolute;left:18px;right:18px;top:16px;z-index:5;background:rgba(251,247,236,.84);border:1px solid var(--line);border-radius:18px;padding:12px 14px;display:grid;gap:8px}
h2{margin:0;font-size:24px}.meta{font-family:Arial,sans-serif;color:var(--muted);font-size:13px;line-height:1.35}.controls{display:flex;gap:9px;align-items:center;flex-wrap:wrap;font-family:Arial,sans-serif}
button,input,select{font:inherit;border:1px solid var(--line);border-radius:11px;padding:7px 10px;background:rgba(255,255,255,.76);color:var(--ink)}button{cursor:pointer}.primary{background:#18221e;color:#fff4da}#frame{width:min(460px,35vw)}
#stage{position:absolute;inset:0}.labels{position:absolute;left:18px;right:18px;bottom:16px;z-index:4;display:flex;justify-content:space-between;pointer-events:none}.badge{font-family:Arial,sans-serif;font-weight:800;background:rgba(251,247,236,.84);border:1px solid var(--line);border-radius:16px;padding:8px 12px}.event{color:#a16600}.full{color:#007d69}.loading{position:absolute;left:50%;top:52%;transform:translate(-50%,-50%);font-family:Arial,sans-serif;background:rgba(251,247,236,.96);border:1px solid var(--line);padding:14px 18px;border-radius:18px;color:var(--muted);z-index:10}.hint{position:absolute;right:18px;bottom:64px;z-index:4;font-family:Arial,sans-serif;color:var(--muted);font-size:12px;background:rgba(251,247,236,.75);border:1px solid var(--line);padding:7px 10px;border-radius:14px}
</style>
<script src="vendor/three.min.js"></script>
</head>
<body>
<aside><div class="head"><h1>EXP1 Mesh Demo</h1><div class="sub">Double-click HTML demo. No Python server. Data is loaded per selected sample.</div></div><div class="list" id="list"></div></aside>
<main>
  <div id="stage"></div>
  <div class="bar">
    <h2 id="title">Loading</h2>
    <div class="meta" id="meta"></div>
    <div class="controls">
      <button class="primary" id="play">Play</button>
      <button id="prev">Prev</button><button id="next">Next</button>
      <label>Frame <input id="frame" type="range" min="0" max="0" value="0"/></label>
      <label>FPS <select id="fps"><option>12</option><option selected>20</option><option>30</option></select></label>
    </div>
  </div>
  <div class="labels"><div class="badge event">EventBaseline</div><div class="badge full">FullSeq</div></div>
  <div class="hint">drag rotate · wheel zoom · space play · arrows switch</div>
  <div class="loading" id="loading">loading...</div>
</main>
<script>
const MANIFEST = __MANIFEST__;
const FACES_B64 = "__FACES_B64__";
window.EXP1_MESH_CHUNKS = window.EXP1_MESH_CHUNKS || {};
const $=id=>document.getElementById(id);
let faces, item=null, itemIndex=0, scene,camera,renderer,meshes={}, current={}, frame=0, playing=false, last=0, accum=0;
const DISPLAY_MIRROR_X=true;
let yaw=0.0,pitch=0.13,dist=5.5,target=new THREE.Vector3(0,.82,0),drag=false,lastMouse=[0,0];
const banks=['event_baseline','fullseq'];
function esc(s){return String(s||'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function b64ToBytes(b64){const bin=atob(b64); const out=new Uint8Array(bin.length); for(let i=0;i<bin.length;i++) out[i]=bin.charCodeAt(i); return out;}
function b64ToFloat32(b64){const bytes=b64ToBytes(b64); return new Float32Array(bytes.buffer);}
function b64ToUint32(b64){const bytes=b64ToBytes(b64); return new Uint32Array(bytes.buffer);}
function buildList(){const list=$('list'); list.innerHTML=''; MANIFEST.items.forEach((it,i)=>{const d=document.createElement('div'); d.className='item'; d.dataset.i=i; d.innerHTML=`<div class="key">${esc(it.key)}</div><div class="verb">${esc(it.verb)}</div><div class="txt"><strong>${esc(it.local_text||'')}</strong></div>`; d.onclick=()=>loadIndex(i); list.appendChild(d);});}
function initThree(){faces=b64ToUint32(FACES_B64); const wrap=$('stage'); scene=new THREE.Scene(); scene.background=new THREE.Color(0xece7dd); camera=new THREE.PerspectiveCamera(38,innerWidth/innerHeight,.01,100); renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true}); renderer.setPixelRatio(Math.min(devicePixelRatio,2)); renderer.setSize(wrap.clientWidth,wrap.clientHeight); renderer.shadowMap.enabled=true; wrap.appendChild(renderer.domElement); scene.add(new THREE.HemisphereLight(0xffffff,0x8c8678,1.45)); const key=new THREE.DirectionalLight(0xffffff,2.8); key.position.set(-3,5,4); scene.add(key); const floor=new THREE.Mesh(new THREE.PlaneGeometry(7.5,3.8),new THREE.MeshStandardMaterial({color:0xb8b6ae,roughness:.75,transparent:true,opacity:.72})); floor.rotation.x=-Math.PI/2; floor.position.y=-.02; scene.add(floor); const grid=new THREE.GridHelper(7.5,10,0x8c8a83,0xc8c3b9); grid.material.opacity=.55; grid.material.transparent=true; scene.add(grid); addMouse(); resize();}
function addMouse(){const c=renderer.domElement; c.addEventListener('mousedown',e=>{drag=true; lastMouse=[e.clientX,e.clientY];}); window.addEventListener('mouseup',()=>drag=false); window.addEventListener('mousemove',e=>{if(!drag)return; const dx=e.clientX-lastMouse[0],dy=e.clientY-lastMouse[1]; lastMouse=[e.clientX,e.clientY]; yaw-=dx*.006; pitch=Math.max(-.6,Math.min(.9,pitch-dy*.006));}); c.addEventListener('wheel',e=>{e.preventDefault(); dist=Math.max(1.8,Math.min(12,dist*(1+Math.sign(e.deltaY)*.08)));},{passive:false});}
function updateCamera(){const x=Math.sin(yaw)*Math.cos(pitch)*dist, z=Math.cos(yaw)*Math.cos(pitch)*dist, y=target.y+Math.sin(pitch)*dist; camera.position.set(x,y,z); camera.lookAt(target);}
function loadScript(src){return new Promise((res,rej)=>{const s=document.createElement('script'); s.src=src; s.onload=res; s.onerror=()=>rej(new Error('Failed to load '+src)); document.body.appendChild(s);});}
async function loadIndex(i){itemIndex=(i+MANIFEST.items.length)%MANIFEST.items.length; item=MANIFEST.items[itemIndex]; $('loading').style.display='block'; $('loading').textContent='loading '+item.key; document.querySelectorAll('.item').forEach(n=>n.classList.toggle('active',Number(n.dataset.i)===itemIndex)); $('title').textContent=`${item.verb} · ${item.name}`; $('meta').innerHTML=`<strong>local text:</strong> ${esc(item.local_text||'')}<br/><strong>caption:</strong> ${esc(item.caption||'')}<br/><strong>key:</strong> ${esc(item.key)}`; current={}; for(const m of Object.values(meshes)){scene.remove(m); m.geometry.dispose(); m.material.dispose();} meshes={}; if(!window.EXP1_MESH_CHUNKS[item.slug]) await loadScript('assets_js/'+item.slug+'.js'); const chunk=window.EXP1_MESH_CHUNKS[item.slug]; for(const bank of banks){const meta=item.models[bank]; const verts=b64ToFloat32(chunk[bank]); current[bank]={meta,verts,V:meta.vertex_count,T:meta.frames};} delete window.EXP1_MESH_CHUNKS[item.slug]; const maxF=Math.max(...Object.values(current).map(x=>x.T)); $('frame').max=maxF-1; $('frame').value=0; frame=0; const spacing=computeSpacing(); makeMesh('event_baseline',-spacing/2,'#d99a16'); makeMesh('fullseq',spacing/2,'#04a88a'); updateFrame(); $('loading').style.display='none';}
function computeSpacing(){let x=1.2; for(const d of Object.values(current)) x=Math.max(x,d.meta.bounds.extent[0]); return x+1.15;}
function makeMesh(bank,xoff,color){const d=current[bank]; const geom=new THREE.BufferGeometry(); geom.setAttribute('position',new THREE.BufferAttribute(new Float32Array(d.V*3),3)); geom.setIndex(new THREE.BufferAttribute(faces,1)); const mat=new THREE.MeshStandardMaterial({color:new THREE.Color(color),roughness:.54,metalness:.03,side:THREE.DoubleSide}); const mesh=new THREE.Mesh(geom,mat); mesh.userData.xoff=xoff; scene.add(mesh); meshes[bank]=mesh;}
function updateFrame(){frame=Number($('frame').value||0); for(const bank of banks){const d=current[bank],mesh=meshes[bank]; if(!d||!mesh)continue; const f=Math.min(frame,d.T-1),src=d.verts.subarray(f*d.V*3,(f+1)*d.V*3),dst=mesh.geometry.attributes.position.array,c=d.meta.bounds.center,minY=d.meta.bounds.min[1]; for(let i=0;i<d.V;i++){const x=src[i*3]-c[0]; dst[i*3]=(DISPLAY_MIRROR_X?-x:x)+mesh.userData.xoff; dst[i*3+1]=src[i*3+1]-minY; dst[i*3+2]=src[i*3+2]-c[2];} mesh.geometry.attributes.position.needsUpdate=true; mesh.geometry.computeVertexNormals();}}
function resize(){const wrap=$('stage'); if(!renderer)return; camera.aspect=wrap.clientWidth/wrap.clientHeight; camera.updateProjectionMatrix(); renderer.setSize(wrap.clientWidth,wrap.clientHeight);}
function stepItem(d){loadIndex(itemIndex+d);} function toggle(){playing=!playing; $('play').textContent=playing?'Pause':'Play'; last=0; accum=0;}
function loop(ts){if(playing&&item){const fps=Number($('fps').value||20); if(last)accum+=(ts-last)/1000; while(accum>1/fps){accum-=1/fps; frame=(frame+1)%(Number($('frame').max)+1); $('frame').value=frame; updateFrame();}} last=ts; updateCamera(); renderer.render(scene,camera); requestAnimationFrame(loop);}
$('play').onclick=toggle; $('prev').onclick=()=>stepItem(-1); $('next').onclick=()=>stepItem(1); $('frame').oninput=updateFrame;
window.addEventListener('resize',resize); window.addEventListener('keydown',e=>{if(e.code==='Space'){e.preventDefault();toggle();} if(e.key==='ArrowRight')stepItem(1); if(e.key==='ArrowLeft')stepItem(-1);});
buildList(); initThree(); loadIndex(0); requestAnimationFrame(loop);
</script>
</body>
</html>
"""


def make_static(src_dir: Path, out_dir: Path, clean: bool) -> None:
    """Build a self-contained, direct-open mesh viewer directory.

    Args:
        src_dir: Server bundle whose manifest has ``faces.path`` and ``items``;
            each item has a ``slug`` and model records with ``vertices`` plus
            frame, vertex, joint, face, and bounds metadata.
        out_dir: Local destination directory.
        clean: Remove ``out_dir`` recursively before writing when true.

    Side Effects:
        Reads headerless uint32 faces and float32 ``[T,V,3]`` vertex buffers,
        writes base64 JavaScript chunks and HTML/README files, and copies the
        vendored Three.js file. Source assets are not modified.
    """
    manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "assets_js").mkdir(parents=True, exist_ok=True)

    faces_b64 = _b64(src_dir / manifest["faces"]["path"])
    static_manifest = {
        "title": manifest.get("title", "EXP1 mesh demo"),
        "banks": manifest.get("banks", []),
        "items": [],
    }
    for item in manifest["items"]:
        slim = {k: item.get(k) for k in ["key", "slug", "verb", "name", "start", "end", "local_text", "caption", "parts_hint"]}
        slim["models"] = {}
        chunks = {}
        for bank_key, meta in item["models"].items():
            slim_meta = {
                k: meta[k]
                for k in ["frames", "vertex_count", "joint_count", "face_count", "bounds"]
                if k in meta
            }
            slim["models"][bank_key] = slim_meta
            chunks[bank_key] = _b64(src_dir / meta["vertices"])
        static_manifest["items"].append(slim)
        js = (
            "window.EXP1_MESH_CHUNKS=window.EXP1_MESH_CHUNKS||{};\n"
            f"window.EXP1_MESH_CHUNKS[{_safe_js_string(item['slug'])}]="
            + json.dumps(chunks, separators=(",", ":"))
            + ";\n"
        )
        (out_dir / "assets_js" / f"{item['slug']}.js").write_text(js, encoding="utf-8")

    vendor_src = Path(__file__).resolve().parent / "web_vendor" / "three.min.js"
    vendor_dst = out_dir / "vendor" / "three.min.js"
    vendor_dst.parent.mkdir(parents=True, exist_ok=True)
    if not vendor_src.is_file():
        raise FileNotFoundError(f"Missing vendored Three.js: {vendor_src}")
    shutil.copy2(vendor_src, vendor_dst)

    html = HTML_TEMPLATE.replace("__MANIFEST__", json.dumps(static_manifest, ensure_ascii=False))
    html = html.replace("__FACES_B64__", faces_b64)
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    (out_dir / "README.md").write_text(
        """# EXP1 Static Mesh Demo

Open `index.html` directly by double-clicking it. No Python server is required.

The page loads each selected example from `assets_js/` on demand. Three.js is vendored in `vendor/`, so internet access is not required.

The viewer applies an x-axis display mirror so visible left/right sides match the text labels. The stored mesh data is not modified.

Controls: drag to rotate, mouse wheel to zoom, Space to play/pause, left/right arrows to switch examples, frame slider to inspect time.
""",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert a server-based mesh bundle into a direct-open static HTML demo.")
    p.add_argument("--src-dir", default="datasets/thesis/qualitative_mesh_bundles/exp1_selected_mesh_compare")
    p.add_argument("--out-dir", default="datasets/thesis/qualitative_mesh_bundles/exp1_selected_mesh_compare_static")
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    src = (REPO_ROOT / args.src_dir).resolve() if not Path(args.src_dir).is_absolute() else Path(args.src_dir)
    out = (REPO_ROOT / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    make_static(src, out, args.clean)
    print(f"[done] static demo: {out}")
    print(f"[open] {out / 'index.html'}")


if __name__ == "__main__":
    main()
