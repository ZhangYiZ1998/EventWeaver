#!/usr/bin/env python3
"""Serve a local viewer for MotionLab chain generation NPZ files.

NPZ key format:
  {motionID}::txt00  -> [T, 135] rotroot135 motion
  {motionID}::text   -> uint8 byte-encoded generation text

Usage:
  python serve_chain_npz_viewer.py --npz /path/to/test_chain_runN.npz [--port 8797]
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import torch

DATASETS_ROOT = Path(__file__).resolve().parents[4] / "datasets"
if str(DATASETS_ROOT) not in sys.path:
    sys.path.insert(0, str(DATASETS_ROOT))

from common.datautil import split_motion
from models.smpl_joint import SMPLJoint

CHAINS = [
    [0, 2, 5, 8, 11],
    [0, 1, 4, 7, 10],
    [0, 3, 6, 9, 12, 15],
    [9, 14, 17, 19, 21],
    [9, 13, 16, 18, 20],
]
CHAIN_COLORS = ["#2456a6", "#5d7fbd", "#18211f", "#d45113", "#117c72"]


def _unpack_rotroot135(arr: np.ndarray):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 135:
        raise ValueError(f"Expected [T,135], got {tuple(arr.shape)}")
    rot = arr[:, :22 * 6].reshape(arr.shape[0], 22, 6)
    root = arr[:, 22 * 6: 22 * 6 + 3]
    return rot, root


class ChainNpzViewer:
    def __init__(self, npz_path: Path) -> None:
        self.npz_path = npz_path
        self._data = np.load(npz_path, allow_pickle=False)
        self.motions: List[Dict[str, Any]] = []
        for k in sorted(self._data.files):
            if not k.endswith('::txt00'):
                continue
            name = k[:-7]
            text = ''
            tk = name + '::text'
            if tk in self._data.files:
                try:
                    text = bytes(np.asarray(self._data[tk], dtype=np.uint8).tolist()).decode('utf-8', errors='replace')
                except Exception:
                    pass
            self.motions.append({'name': name, 'text': text, 'T': int(self._data[k].shape[0])})
        self._smpl: Optional[SMPLJoint] = None
        self._joints_cache: Dict[str, np.ndarray] = {}

    @property
    def smpl(self) -> SMPLJoint:
        if self._smpl is None:
            self._smpl = SMPLJoint("models/SMPLX_NEUTRAL.npz")
        return self._smpl

    def _joints(self, name: str) -> np.ndarray:
        if name in self._joints_cache:
            return self._joints_cache[name]
        arr = np.asarray(self._data[name + '::txt00'], dtype=np.float32)
        rot, root = _unpack_rotroot135(arr)
        d18 = split_motion(torch.from_numpy(root).unsqueeze(0), torch.from_numpy(rot).unsqueeze(0), self.smpl, 22)
        joints = np.nan_to_num(np.asarray(d18[0, :, :, :3], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        self._joints_cache[name] = joints
        return joints

    def list_motions(self, q: str = '', offset: int = 0, limit: int = 80) -> Dict[str, Any]:
        rows = self.motions
        if q:
            ql = q.lower()
            rows = [r for r in rows if ql in r['name'] or ql in r['text'].lower()]
        total = len(rows)
        return {'rows': rows[offset: offset + limit], 'total': total, 'offset': offset, 'limit': limit}

    def sample(self, name: str) -> Dict[str, Any]:
        row = next((r for r in self.motions if r['name'] == name), None)
        if row is None:
            raise KeyError(f'Unknown: {name}')
        joints = self._joints(name)
        return {'name': name, 'text': row['text'], 'T': row['T'],
                'joints': np.round(joints, 5).tolist()}

    def random_name(self, q: str = '') -> str:
        rows = self.list_motions(q=q, offset=0, limit=9999)['rows']
        if not rows:
            raise KeyError('No matching motions')
        return str(rows[int(np.random.randint(0, len(rows)))]['name'])


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Chain NPZ Viewer</title>
<style>
:root{--ink:#18211f;--muted:#63716d;--line:rgba(24,33,31,.14);--panel:rgba(255,252,242,.82);--paper:#f8f2df;--accent:#d45113;--accent2:#117c72;--shadow:0 18px 55px rgba(38,33,22,.18)}
*{box-sizing:border-box}html,body{height:100%}body{margin:0;color:var(--ink);font-family:"Trebuchet MS",Verdana,sans-serif;background:radial-gradient(circle at 15% 12%,rgba(212,81,19,.18),transparent 30%),radial-gradient(circle at 90% 5%,rgba(17,124,114,.14),transparent 28%),linear-gradient(135deg,#f4ecd1 0%,#fbf8ea 46%,#e7f0e8 100%);overflow:hidden}
.app{height:100vh;display:grid;grid-template-columns:380px 1fr;gap:18px;padding:18px}
.sidebar,.stageWrap{min-height:0;border:1px solid var(--line);background:var(--panel);box-shadow:var(--shadow);backdrop-filter:blur(12px)}
.sidebar{border-radius:28px;display:flex;flex-direction:column;overflow:hidden}
.brand{padding:22px 22px 14px;border-bottom:1px solid var(--line)}.brand h1{margin:0;font-family:Georgia,"Times New Roman",serif;font-size:28px;letter-spacing:-.04em;line-height:.95}.brand .sub{margin-top:8px;color:var(--muted);font-size:12px;line-height:1.4;word-break:break-all}
.filters{padding:12px 16px 10px;display:grid;gap:8px;border-bottom:1px solid var(--line)}.row{display:flex;gap:8px;align-items:center}input,button{font:inherit;border:1px solid var(--line);border-radius:13px;padding:8px 10px;background:rgba(255,255,255,.62);color:var(--ink)}input{width:100%}button{cursor:pointer}.primary{background:var(--ink);color:#fff7df;border-color:var(--ink)}
.metaBar{font-size:12px;color:var(--muted);display:flex;justify-content:space-between}
.list{overflow:auto;padding:10px;display:grid;gap:8px}
.card{border:1px solid var(--line);border-radius:18px;padding:11px;background:rgba(255,255,255,.56);cursor:pointer}.card.active{border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent);background:rgba(255,244,222,.9)}
.cardTop{display:flex;justify-content:space-between;gap:8px;align-items:baseline}.cname{font-weight:800;font-family:"Courier New",monospace;color:var(--accent)}.clen{font-family:"Courier New",monospace;font-size:12px;color:var(--accent2)}
.ctext{margin-top:5px;font-size:13px;line-height:1.3;color:var(--ink)}
.stageWrap{border-radius:34px;padding:16px;display:grid;grid-template-rows:auto auto 1fr auto;gap:12px;overflow:auto}
.topline{padding:3px 4px 0}.title h2{margin:0;font-family:Georgia,"Times New Roman",serif;font-size:26px;letter-spacing:-.04em}.title .details{color:var(--muted);margin-top:5px;font-size:13px;overflow-wrap:anywhere;line-height:1.4}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.controls input[type=range]{width:180px}select{font:inherit;border:1px solid var(--line);border-radius:13px;padding:8px 10px;background:rgba(255,255,255,.62);color:var(--ink)}
.canvasBox{position:relative;min-height:0;border-radius:18px;overflow:hidden;background:linear-gradient(rgba(24,33,31,.05) 1px,transparent 1px),linear-gradient(90deg,rgba(24,33,31,.05) 1px,transparent 1px),radial-gradient(circle at 50% 50%,rgba(255,255,255,.8),rgba(230,225,205,.52));background-size:44px 44px,44px 44px,cover;border:1px solid var(--line);aspect-ratio:1/1}canvas{width:100%;height:100%;display:block}.overlay{position:absolute;left:12px;bottom:12px;color:rgba(24,33,31,.72);font-family:"Courier New",monospace;font-size:13px;padding:8px 11px;border-radius:999px;background:rgba(255,248,231,.76);border:1px solid rgba(24,33,31,.10)}
</style></head>
<body><div class="app">
<aside class="sidebar">
  <div class="brand"><h1>Chain NPZ</h1><div class="sub" id="subline"></div></div>
  <div class="filters">
    <div class="row"><input id="search" placeholder="Search ID / text…"/></div>
    <div class="row"><button class="primary" id="randomBtn">Random</button><button id="prevBtn">Prev</button><button id="nextBtn">Next</button></div>
    <div class="metaBar"><span id="countLabel">0 items</span><span id="rangeLabel">0–0</span></div>
  </div>
  <div class="list" id="list"></div>
</aside>
<main class="stageWrap">
  <div class="topline">
    <div class="title"><h2 id="title">Select a motion</h2><div class="details" id="details"></div></div>
  </div>
  <div class="controls">
    <button id="playBtn">Play</button>
    <label>Frame <input id="frame" type="range" min="0" max="0" value="0"/></label>
    <label>FPS <select id="fps"><option>12</option><option selected>20</option><option>30</option><option>48</option></select></label>
    <label>View <select id="view"><option value="xz" selected>XZ</option><option value="xy">XY</option><option value="zy">ZY</option></select></label>
  </div>
  <div class="canvasBox"><canvas id="main_canvas"></canvas><div class="overlay" id="main_overlay"></div></div>
</main></div>
<script>
const chains=%CHAINS%; const chainColors=%CHAIN_COLORS%;
const state={rows:[],joints:null,name:null,offset:0,limit:80,total:0,playing:false,frame:0,lastTs:0,accum:0};
const el=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]));
async function api(url){const r=await fetch(url);const j=await r.json();if(!r.ok)throw new Error(j.error||'HTTP '+r.status);return j;}
async function init(){
  const info=await api('/api/info');
  el('subline').textContent=info.npz+' · '+info.count+' motions';
  await loadList();
  requestAnimationFrame(loop);
}
async function loadList(){
  const q=el('search').value||'';
  const qs=new URLSearchParams({q,offset:String(state.offset),limit:String(state.limit)});
  const data=await api('/api/list?'+qs.toString());
  state.rows=data.rows; state.total=data.total;
  el('countLabel').textContent=data.total+' items';
  el('rangeLabel').textContent=(Math.min(data.total,data.offset+1))+'-'+(Math.min(data.total,data.offset+data.limit));
  const list=el('list'); list.innerHTML='';
  state.rows.forEach(r=>{
    const card=document.createElement('div');
    card.className='card'+(r.name===state.name?' active':'');
    card.innerHTML='<div class="cardTop"><div class="cname">'+esc(r.name)+'</div><div class="clen">T='+r.T+'</div></div><div class="ctext">'+esc(r.text)+'</div>';
    card.onclick=()=>loadSample(r.name);
    list.appendChild(card);
  });
  if(!state.name&&state.rows.length) loadSample(state.rows[0].name);
}
async function loadSample(name){
  const data=await api('/api/sample?name='+encodeURIComponent(name));
  state.joints=data.joints; state.name=name; state.frame=0; state.playing=false;
  el('playBtn').textContent='Play';
  const maxT=data.joints.length;
  el('frame').max=String(Math.max(0,maxT-1)); el('frame').value='0';
  el('title').textContent=data.name;
  el('details').textContent=data.text+' · T='+data.T;
  draw();
  document.querySelectorAll('.card').forEach(n=>{
    const nameEl=n.querySelector('.cname');
    n.classList.toggle('active', nameEl&&nameEl.textContent===name);
  });
}
function projectedPoints(joints,frameIdx){
  const view=el('view').value; const frame=joints[frameIdx];
  return frame.map(p=>view==='xz'?[p[0],p[2]]:view==='xy'?[p[0],p[1]]:[p[2],p[1]]);
}
function fitScale(joints){
  let minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity;
  const stride=Math.max(1,Math.floor(joints.length/40));
  for(let f=0;f<joints.length;f+=stride){for(const p of projectedPoints(joints,f)){minX=Math.min(minX,p[0]);maxX=Math.max(maxX,p[0]);minY=Math.min(minY,p[1]);maxY=Math.max(maxY,p[1]);}}
  if(!isFinite(minX)){minX=-1;maxX=1;minY=-1;maxY=1}
  if(maxX-minX<.01){minX-=1;maxX+=1} if(maxY-minY<.01){minY-=1;maxY+=1}
  return{minX,maxX,minY,maxY};
}
function draw(){
  const joints=state.joints; if(!joints||!joints.length) return;
  const canvas=el('main_canvas'); const rect=canvas.getBoundingClientRect();
  const dpr=window.devicePixelRatio||1;
  canvas.width=Math.max(1,Math.floor(rect.width*dpr)); canvas.height=Math.max(1,Math.floor(rect.height*dpr));
  const ctx=canvas.getContext('2d'); ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,rect.width,rect.height);
  const frameIdx=Math.min(state.frame,joints.length-1);
  const pts=projectedPoints(joints,frameIdx); const fit=fitScale(joints);
  const pad=30; const sx=(rect.width-pad*2)/(fit.maxX-fit.minX),sy=(rect.height-pad*2)/(fit.maxY-fit.minY);
  const scale=Math.max(24,Math.min(sx,sy));
  const cx=rect.width/2-(fit.minX+fit.maxX)*0.5*scale; const cy=rect.height/2+(fit.minY+fit.maxY)*0.5*scale;
  const P=p=>[cx+p[0]*scale,cy-p[1]*scale];
  ctx.fillStyle='rgba(96,96,96,.16)'; ctx.strokeStyle='rgba(96,96,96,.20)'; ctx.lineWidth=1;
  ctx.beginPath(); ctx.ellipse(rect.width*.52,rect.height*.68,rect.width*.34,rect.height*.10,-.10,0,Math.PI*2); ctx.fill(); ctx.stroke();
  ctx.strokeStyle='rgba(212,81,19,.44)'; ctx.lineWidth=2.5; ctx.beginPath();
  const stride=Math.max(1,Math.floor(joints.length/100));
  for(let f=0;f<joints.length;f+=stride){const root=projectedPoints(joints,f)[0];const q=P(root);if(f===0)ctx.moveTo(q[0],q[1]);else ctx.lineTo(q[0],q[1]);}
  ctx.stroke();
  chains.forEach((chain,i)=>{ctx.strokeStyle=chainColors[i%chainColors.length];ctx.lineWidth=4;ctx.beginPath();chain.forEach((jid,j)=>{const q=P(pts[jid]);if(j===0)ctx.moveTo(q[0],q[1]);else ctx.lineTo(q[0],q[1]);});ctx.stroke();});
  pts.forEach((p,jid)=>{const q=P(p);ctx.beginPath();ctx.fillStyle=jid===0?'#d45113':'#18211f';ctx.arc(q[0],q[1],jid===0?5:3.2,0,Math.PI*2);ctx.fill();});
  el('main_overlay').textContent='frame '+(frameIdx+1)+'/'+joints.length;
}
function loop(ts){
  if(state.playing&&state.joints){
    const fps=Math.max(1,Math.min(90,Number(el('fps').value)||20));
    if(!state.lastTs) state.lastTs=ts;
    state.accum+=ts-state.lastTs; state.lastTs=ts;
    const stepMs=1000/fps; const maxT=state.joints.length;
    while(state.accum>=stepMs){state.frame=(state.frame+1)%maxT;state.accum-=stepMs;}
    el('frame').value=state.frame; draw();
  } else { state.lastTs=ts; }
  requestAnimationFrame(loop);
}
el('search').addEventListener('keydown',e=>{if(e.key==='Enter'){state.offset=0;loadList();}});
el('prevBtn').onclick=()=>{state.offset=Math.max(0,state.offset-state.limit);loadList();};
el('nextBtn').onclick=()=>{if(state.offset+state.limit<state.total){state.offset+=state.limit;loadList();}};
el('randomBtn').onclick=async()=>{const r=await api('/api/random?q='+(el('search').value||''));loadSample(r.name);};
el('playBtn').onclick=()=>{state.playing=!state.playing;el('playBtn').textContent=state.playing?'Pause':'Play';};
el('frame').oninput=()=>{state.frame=Number(el('frame').value);draw();};
el('view').onchange=draw; window.addEventListener('resize',draw);
window.addEventListener('keydown',e=>{
  if(e.code==='Space'){e.preventDefault();el('playBtn').click();}
  if(e.key==='ArrowRight'&&state.joints){const maxT=state.joints.length;state.frame=(state.frame+1)%maxT;el('frame').value=state.frame;draw();}
  if(e.key==='ArrowLeft'&&state.joints){const maxT=state.joints.length;state.frame=(state.frame-1+maxT)%maxT;el('frame').value=state.frame;draw();}
});
init().catch(err=>{console.error(err);document.body.innerHTML='<pre style="padding:30px">'+esc(err.stack||err)+'</pre>';});
</script></body></html>'''.replace('%CHAINS%', json.dumps(CHAINS)).replace('%CHAIN_COLORS%', json.dumps(CHAIN_COLORS))


class Handler(BaseHTTPRequestHandler):
    app: 'ChainNpzViewer'

    def log_message(self, fmt: str, *args: Any) -> None:
        print('[chain-viewer] ' + fmt % args)

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, status: int = 200) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)
        try:
            if path in ['/', '/index.html']:
                self._send(200, HTML.encode('utf-8'), 'text/html; charset=utf-8')
            elif path == '/api/info':
                self._json({'npz': str(self.app.npz_path.name), 'count': len(self.app.motions)})
            elif path == '/api/list':
                q = (params.get('q', [''])[0] or '').strip()
                offset = max(0, int(params.get('offset', [0])[0]))
                limit = max(1, min(200, int(params.get('limit', [80])[0])))
                self._json(self.app.list_motions(q=q, offset=offset, limit=limit))
            elif path == '/api/sample':
                name = unquote(params.get('name', [''])[0])
                self._json(self.app.sample(name))
            elif path == '/api/random':
                q = (params.get('q', [''])[0] or '').strip()
                self._json({'name': self.app.random_name(q=q)})
            else:
                self._json({'error': f'not found: {path}'}, 404)
        except Exception as exc:
            self._json({'error': str(exc), 'type': exc.__class__.__name__}, 500)


def main() -> None:
    p = argparse.ArgumentParser('Chain NPZ viewer')
    p.add_argument('--npz', type=str, required=True, help='Path to chain NPZ file')
    p.add_argument('--host', type=str, default='0.0.0.0')
    p.add_argument('--port', type=int, default=8797)
    args = p.parse_args()

    npz_path = Path(args.npz).expanduser().resolve()
    if not npz_path.exists():
        print(f'[chain-viewer] ERROR: NPZ not found: {npz_path}')
        sys.exit(1)

    print(f'[chain-viewer] Loading {npz_path}…', flush=True)
    app = ChainNpzViewer(npz_path)
    print(f'[chain-viewer] Loaded {len(app.motions)} motions', flush=True)

    Handler.app = app
    server = ThreadingHTTPServer((args.host, int(args.port)), Handler)
    print(f'[chain-viewer] open http://{args.host}:{int(args.port)}/', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
