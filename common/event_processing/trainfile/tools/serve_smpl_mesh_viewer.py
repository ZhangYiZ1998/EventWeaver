#!/usr/bin/env python3
"""Serve an interactive local SMPL-X mesh viewer for one motion.

This qualitative-inspection stage converts a selected rotroot135 sequence to
SMPL-X geometry once, then streams typed buffers to a browser viewer.

Inputs: An NPY/NPZ motion accepted by ``load_motion`` (normally float32
    ``[T,135]``: 22 local 6D rotations plus a root translation in metres), an
    optional NPZ key, and a neutral SMPL-X model NPZ.
Outputs: No server-side files. A local HTTP service returns HTML, metadata JSON,
    float32 vertices ``[T,V,3]`` and joints ``[T,22,3]`` in metres, and uint32
    faces ``[F,3]``. Browser-composed PNGs are downloaded client-side. Binding
    starts at port 8823 by default and tries the next 19 ports on address use.

Example:
    python common/event_processing/trainfile/tools/serve_smpl_mesh_viewer.py --input <motions.npz> --key <sample-key> --port 8823
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import torch


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _add_project_paths() -> None:
    root = _repo_root()
    for p in [root / "datasets", root / "datasets" / "common", root / "datasets" / "models", Path(__file__).resolve().parent]:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


_add_project_paths()
from common.rotation_conversions import matrix_to_axis_angle, rotation_6d_to_matrix  # noqa: E402
from render_smpl_mesh_sequence import load_motion, resolve_device, t2m22_axis_to_smplx22_axis  # noqa: E402


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>SMPL Mesh Motion Viewer</title>
<style>
:root{--ink:#1e211b;--muted:#6f7568;--line:#c7c7c7;--panel:rgba(238,238,238,.88);--accent:#c94d37}
*{box-sizing:border-box}
body{margin:0;height:100vh;overflow:hidden;color:var(--ink);font-family:Georgia,"Times New Roman",serif;background:#d7d7d7}
.app{height:100vh;display:grid;grid-template-rows:auto 1fr auto;gap:10px;padding:12px}
.bar,.bottom{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:10px 14px;box-shadow:0 12px 36px rgba(30,25,15,.07)}
.bar{display:grid;grid-template-columns:1fr auto;gap:12px;align-items:center}
.title{font-size:20px;font-weight:900;line-height:1.1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.meta{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;margin-top:4px}
.middle{min-height:0;display:grid;grid-template-columns:minmax(0,1fr) 310px;gap:10px}
#stage{position:relative;min-height:0;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#d2d2d2}
#canvas{display:block;width:100%;height:100%}
.captionOverlay{position:absolute;left:14px;top:14px;z-index:4;max-width:min(760px,calc(100% - 28px));background:rgba(255,253,247,.82);border:1px solid rgba(80,70,55,.22);border-radius:14px;padding:8px 12px;font-size:15px;font-weight:900;line-height:1.28;box-shadow:0 8px 24px rgba(40,34,24,.08);pointer-events:none}
.shotPanel{min-height:0;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:10px;display:grid;grid-template-rows:auto auto 1fr;gap:10px;overflow:hidden}
.panelTitle{font-weight:900;font-size:16px}
.previewBox{border:1px solid var(--line);background:#d2d2d2;border-radius:10px;overflow:hidden;aspect-ratio:4/3;display:grid;place-items:center;color:var(--muted);font-size:12px;text-align:center}
.previewBox img{width:100%;height:100%;object-fit:cover;display:block}
.thumbs{min-height:0;overflow:auto;display:grid;gap:8px;align-content:start}
.thumb{position:relative;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#ddd;cursor:pointer}
.thumb.active{outline:3px solid var(--accent)}
.thumb img{width:100%;display:block;aspect-ratio:16/9;object-fit:cover}
.thumbMeta{position:absolute;left:6px;bottom:6px;background:rgba(30,30,30,.68);color:white;border-radius:999px;padding:3px 7px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11px}
.thumbDel{position:absolute;right:6px;top:6px;border:0;border-radius:999px;background:rgba(255,255,255,.86);color:#222;font-weight:900;cursor:pointer;width:24px;height:24px;line-height:22px}
.pill{border:1px solid var(--line);background:#fffdf8;border-radius:999px;padding:8px 12px;font-weight:900;color:var(--ink);cursor:pointer}
.pill.active{background:var(--accent);color:white;border-color:transparent}
.controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.controls input[type=range]{min-width:260px;flex:1}
.bottom{display:grid;grid-template-columns:auto 1fr auto;gap:12px;align-items:center}
.hint{font-size:12px;color:var(--muted)}
.loading{position:absolute;inset:0;display:grid;place-items:center;font-size:18px;font-weight:900;color:var(--muted);background:rgba(255,252,244,.72);z-index:5}
label{font-size:13px;color:var(--muted);font-weight:900}
input[type=number]{width:62px;border:1px solid var(--line);border-radius:999px;padding:7px 9px;background:#fffdf8}
input[type=color]{width:38px;height:34px;border:1px solid var(--line);border-radius:999px;background:#fffdf8;padding:3px;cursor:pointer}
select{border:1px solid var(--line);border-radius:999px;padding:7px 9px;background:#fffdf8;color:var(--ink);font-family:inherit;font-weight:900}
.swatch{width:28px;height:28px;border-radius:999px;border:2px solid rgba(30,33,27,.14);cursor:pointer}
.shotList{display:flex;gap:5px;align-items:center;flex-wrap:wrap;max-width:360px}
.shot{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;border:1px solid var(--line);border-radius:999px;background:#fffdf8;padding:5px 8px}
.shot.empty{color:var(--muted);font-family:inherit}
@media(max-width:950px){.middle{grid-template-columns:1fr;grid-template-rows:minmax(420px,1fr) 280px}.bar,.bottom{grid-template-columns:1fr}.controls input[type=range]{min-width:160px}}
body.compact .app{grid-template-rows:1fr auto;gap:6px;padding:6px}
body.compact .bar{display:none}
body.compact .middle{grid-template-columns:minmax(0,1fr) 250px;gap:6px}
body.compact .shotPanel{padding:8px;gap:7px}
body.compact .panelTitle{font-size:14px}
body.compact .hint{font-size:11px}
body.compact .bottom{padding:6px 8px;border-radius:12px;gap:8px}
body.compact .pill{padding:6px 9px}
body.compact .controls{gap:6px}
body.compact .controls input[type=range]{min-width:180px}
body.compact .captionOverlay{font-size:12px;max-width:min(520px,calc(100% - 28px));padding:6px 9px;border-radius:10px}
@media(max-width:1100px){body.compact .middle{grid-template-columns:minmax(0,1fr) 220px}}
</style>
</head>
<body>
<div class="app">
  <div class="bar">
    <div>
      <div class="title" id="title">SMPL Mesh Motion Viewer</div>
      <div class="meta" id="meta">loading metadata...</div>
    </div>
    <div class="controls">
      <button class="pill active" id="meshBtn" onclick="toggleMesh()">Mesh</button>
      <button class="pill active" id="skelBtn" onclick="toggleSkeleton()">Skeleton</button>
      <button class="pill active" id="floorBtn" onclick="toggleFloor()">Floor</button>
      <label>Color <input id="colorPick" type="color" value="#f15f6b" oninput="setBodyColor(this.value)"/></label>
      <button class="swatch" style="background:#d89a16" onclick="setBodyColor('#d89a16')" title="gold"></button>
      <button class="swatch" style="background:#00b894" onclick="setBodyColor('#00b894')" title="teal"></button>
      <button class="swatch" style="background:#77c6a3" onclick="setBodyColor('#77c6a3')" title="mint"></button>
      <button class="swatch" style="background:#f15f6b" onclick="setBodyColor('#f15f6b')" title="coral"></button>
      <button class="pill" onclick="resetCamera()">Reset camera</button>
    </div>
  </div>
  <div class="middle">
    <div id="stage"><canvas id="canvas"></canvas><div class="captionOverlay" id="captionOverlay"></div><div class="loading" id="loading">loading mesh buffers...</div></div>
    <aside class="shotPanel">
      <div>
        <div class="panelTitle">Shot Composer</div>
        <div class="hint">Preview updates after each shot, color change, or camera move.</div>
      </div>
      <div class="previewBox" id="comboPreview">no composite preview</div>
      <div class="thumbs" id="thumbs"><div class="hint">No frames captured yet.</div></div>
    </aside>
  </div>
  <div class="bottom">
    <button class="pill" id="playBtn" onclick="togglePlay()">Pause</button>
    <div class="controls">
      <label>frame <span id="frameText">0/0</span></label>
      <input id="frame" type="range" min="0" max="0" value="0" oninput="seekFrame()"/>
      <label>fps <input id="fps" type="number" min="1" max="90" value="30"/></label>
      <label>Color <input id="colorPickBottom" type="color" value="#f15f6b" oninput="setBodyColor(this.value)"/></label>
      <button class="swatch" style="background:#d89a16" onclick="setBodyColor('#d89a16')" title="gold"></button>
      <button class="swatch" style="background:#00b894" onclick="setBodyColor('#00b894')" title="teal"></button>
      <button class="swatch" style="background:#77c6a3" onclick="setBodyColor('#77c6a3')" title="mint"></button>
      <button class="swatch" style="background:#f15f6b" onclick="setBodyColor('#f15f6b')" title="coral"></button>
      <button class="swatch" style="background:#4f78ff" onclick="setBodyColor('#4f78ff')" title="blue"></button>
      <label><input id="spreadShots" type="checkbox" checked onchange="refreshCompositeLayout()"/> Spread</label>
      <label>Gap <input id="spreadGap" type="number" min="0" max="3" step="0.05" value="0.42" onchange="refreshCompositeLayout()"/></label>
      <label>Axis <select id="spreadAxis" onchange="refreshCompositeLayout()"><option value="x">X</option><option value="z">Z</option></select></label>
      <button class="pill" onclick="addSnapshot()">Shot frame</button>
      <button class="pill" onclick="undoSnapshot()">Undo</button>
      <button class="pill" onclick="clearSnapshots()">Clear</button>
      <button class="pill active" onclick="window.composeSnapshots(true)">Compose PNG</button>
      <button class="pill" id="liveBtn" onclick="window.exitComposite()" style="display:none">Back to live</button>
      <div class="shotList" id="shotList"><span class="shot empty">no shots</span></div>
    </div>
    <div class="hint">Mouse: drag rotate, wheel zoom, right-drag pan. Keys: space play/pause, ←/→ step, C shot, P compose.</div>
  </div>
</div>

<script type="module">
import * as THREE from './vendor/three.module.js';
import { OrbitControls } from './vendor/OrbitControls.js';

let meta, vertices, joints, faces, scene, camera, renderer, controls, mesh, skeleton, floorMesh, floorGrid, compositeGroup=null;
let frame=0, playing=true, lastTs=0, accum=0, showMesh=true, showSkeleton=true;
let showFloor=true;
let bodyColor=new THREE.Color(0xf15f6b), snapshots=[], previewTimer=null;
const el=id=>document.getElementById(id);
const chains=[[0,2,5,8,11],[0,1,4,7,10],[0,3,6,9,12,15],[9,14,17,19,21],[9,13,16,18,20]];
const chainColors=[0x1f6fff,0xff3a1e,0x222222,0x6e8f84,0x8165a9];

async function fetchJson(url){const r=await fetch(url); if(!r.ok)throw new Error(await r.text()); return await r.json();}
async function fetchArray(url, Type){const r=await fetch(url); if(!r.ok)throw new Error(await r.text()); return new Type(await r.arrayBuffer());}

function makeSkeleton(){
  const group=new THREE.Group();
  for(let c=0;c<chains.length;c++){
    const ch=chains[c];
    for(let i=0;i<ch.length-1;i++){
      const geom=new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6),3));
      const mat=new THREE.LineBasicMaterial({color:chainColors[c], linewidth:4});
      const line=new THREE.Line(geom,mat);
      line.userData={a:ch[i],b:ch[i+1]};
      group.add(line);
    }
  }
  const sphereGeom=new THREE.SphereGeometry(0.018,12,8);
  const mat=new THREE.MeshBasicMaterial({color:0x101412});
  for(let i=0;i<meta.joint_count;i++){
    const s=new THREE.Mesh(sphereGeom,mat);
    s.userData={jid:i};
    group.add(s);
  }
  return group;
}

function updateFrame(){
  if(compositeGroup) return;
  const T=meta.frames, V=meta.vertex_count, J=meta.joint_count;
  frame=(frame+T)%T;
  const src=vertices.subarray(frame*V*3,(frame+1)*V*3);
  mesh.geometry.attributes.position.array.set(src);
  mesh.geometry.attributes.position.needsUpdate=true;
  mesh.geometry.computeVertexNormals();
  for(const child of skeleton.children){
    if(child.isLine){
      const a=child.userData.a, b=child.userData.b;
      const arr=child.geometry.attributes.position.array;
      arr.set(joints.subarray((frame*J+a)*3,(frame*J+a+1)*3),0);
      arr.set(joints.subarray((frame*J+b)*3,(frame*J+b+1)*3),3);
      child.geometry.attributes.position.needsUpdate=true;
    }else if(child.isMesh){
      const jid=child.userData.jid;
      const p=joints.subarray((frame*J+jid)*3,(frame*J+jid+1)*3);
      child.position.set(p[0],p[1],p[2]);
    }
  }
  el('frame').value=frame;
  el('frameText').textContent=`${frame+1}/${T}`;
}

function initScene(){
  const canvas=el('canvas');
  renderer=new THREE.WebGLRenderer({canvas, antialias:true, preserveDrawingBuffer:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
  renderer.setClearColor(0xd2d2d2,1);
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=THREE.PCFSoftShadowMap;
  scene=new THREE.Scene();
  scene.background=new THREE.Color(0xd2d2d2);
  camera=new THREE.PerspectiveCamera(42,1,0.01,100);
  controls=new OrbitControls(camera,renderer.domElement);
  controls.enableDamping=true;
  controls.dampingFactor=0.08;
  controls.addEventListener('change',()=>scheduleCompositePreview());

  scene.add(new THREE.HemisphereLight(0xffffff,0x8f8f8f,1.75));
  const key=new THREE.DirectionalLight(0xffffff,2.8);
  key.position.set(-3.5,5.0,4.0);
  key.castShadow=true;
  key.shadow.mapSize.set(2048,2048);
  key.shadow.camera.near=0.1;
  key.shadow.camera.far=20;
  key.shadow.camera.left=-5;
  key.shadow.camera.right=5;
  key.shadow.camera.top=5;
  key.shadow.camera.bottom=-5;
  scene.add(key);
  const fill=new THREE.DirectionalLight(0xffffff,.85);
  fill.position.set(4,2.2,-3);
  scene.add(fill);

  const geom=new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(meta.vertex_count*3),3));
  geom.setIndex(new THREE.BufferAttribute(faces,1));
  const mat=new THREE.MeshStandardMaterial({color:bodyColor.clone(),roughness:.72,metalness:0,side:THREE.DoubleSide});
  mesh=new THREE.Mesh(geom,mat);
  mesh.castShadow=true;
  mesh.receiveShadow=false;
  scene.add(mesh);
  skeleton=makeSkeleton();
  scene.add(skeleton);

  const floorSize=Math.max(3.2, meta.bounds.extent[0], meta.bounds.extent[2])*1.9;
  const floorGeom=new THREE.PlaneGeometry(floorSize,floorSize);
  const floorMat=new THREE.MeshStandardMaterial({color:0x8f8f8f,roughness:.92,metalness:0});
  floorMesh=new THREE.Mesh(floorGeom,floorMat);
  floorMesh.rotation.x=-Math.PI/2;
  floorMesh.position.set(meta.bounds.center[0], meta.bounds.min[1]-0.018, meta.bounds.center[2]);
  floorMesh.receiveShadow=true;
  scene.add(floorMesh);
  floorGrid=new THREE.GridHelper(floorSize, Math.ceil(floorSize*2), 0x6f6f6f, 0x9f9f9f);
  floorGrid.position.set(meta.bounds.center[0], meta.bounds.min[1]-0.016, meta.bounds.center[2]);
  floorGrid.material.transparent=true;
  floorGrid.material.opacity=.18;
  floorGrid.visible=false;
  scene.add(floorGrid);
  resetCamera();
  updateFrame();
  resize();
  window.addEventListener('resize',resize);
  requestAnimationFrame(loop);
}

window.resetCamera=function(){
  const c=meta.bounds.center, e=meta.bounds.extent;
  const radius=Math.max(e[0],e[1],e[2],1.0);
  const dist=radius*2.2+1.2;
  controls.minDistance=Math.max(0.35, radius*0.22);
  controls.maxDistance=Math.max(5.0, radius*7.0+3.0);
  camera.near=0.005;
  camera.far=Math.max(100, controls.maxDistance*6);
  camera.updateProjectionMatrix();
  camera.position.set(c[0]-dist*.9, c[1]+Math.max(e[1],1)*.35, c[2]-dist*.9);
  controls.target.set(c[0], c[1], c[2]);
  controls.update();
}
function setPlaying(v){
  playing=!!v;
  el('playBtn').textContent=playing?'Pause':'Play';
}
function resize(){
  const stage=el('stage'), w=stage.clientWidth, h=stage.clientHeight;
  renderer.setSize(w,h,false);
  camera.aspect=w/Math.max(1,h);
  camera.updateProjectionMatrix();
}
function loop(ts){
  if(playing){
    if(!lastTs)lastTs=ts;
    accum+=ts-lastTs;
    const step=1000/Math.max(1,Math.min(90,Number(el('fps').value)||30));
    while(accum>=step){frame=(frame+1)%meta.frames; updateFrame(); accum-=step;}
    lastTs=ts;
  }else{lastTs=ts}
  controls.update();
  renderer.render(scene,camera);
  requestAnimationFrame(loop);
}
window.togglePlay=function(){window.exitComposite(false); setPlaying(!playing);}
window.seekFrame=function(){window.exitComposite(false); frame=Number(el('frame').value)||0; updateFrame();}
window.toggleMesh=function(){showMesh=!showMesh; mesh.visible=showMesh; el('meshBtn').classList.toggle('active',showMesh);}
window.toggleSkeleton=function(){showSkeleton=!showSkeleton; skeleton.visible=showSkeleton; el('skelBtn').classList.toggle('active',showSkeleton);}
window.toggleFloor=function(){showFloor=!showFloor; floorMesh.visible=showFloor; floorGrid.visible=false; el('floorBtn').classList.toggle('active',showFloor);}
window.setBodyColor=function(hex){
  bodyColor.set(hex);
  const current='#'+bodyColor.getHexString();
  if(el('colorPick')) el('colorPick').value=current;
  if(el('colorPickBottom')) el('colorPickBottom').value=current;
  if(mesh) mesh.material.color.copy(bodyColor);
  if(compositeGroup) window.composeSnapshots(false);
}
window.refreshCompositeLayout=function(){
  if(compositeGroup) window.composeSnapshots(false);
  else captureCompositePreview();
}
function lighten(color, amount){
  return color.clone().lerp(new THREE.Color(0xffffff), Math.max(0,Math.min(1,amount)));
}
function disposeObject(obj){
  obj.traverse(child=>{
    if(child.geometry) child.geometry.dispose();
    if(child.material){
      if(Array.isArray(child.material)) child.material.forEach(m=>m.dispose());
      else child.material.dispose();
    }
  });
}
function renderShotList(){
  if(!snapshots.length){el('shotList').innerHTML='<span class="shot empty">no shots</span>';return;}
  el('shotList').innerHTML=snapshots.map((s,i)=>`<span class="shot"><span style="color:${s.color};font-weight:900">●</span> ${i+1}: ${s.frame+1}</span>`).join('');
  el('thumbs').innerHTML=snapshots.map((s,i)=>{
    const f=s.frame, src=s.thumb||'';
    const active=f===frame?' active':'';
    return `<div class="thumb${active}" onclick="jumpToShot(${f})">
      ${src?`<img src="${src}" alt="frame ${f+1}"/>`:''}
      <span class="thumbMeta"><span style="color:${s.color}">●</span> ${i+1}: frame ${f+1}</span>
      <button class="thumbDel" onclick="removeSnapshot(${i},event)">×</button>
    </div>`;
  }).join('');
}
function captureLiveThumb(){
  if(compositeGroup) return '';
  controls.update();
  renderer.render(scene,camera);
  return renderer.domElement.toDataURL('image/png');
}
function getSpreadOptions(){
  return {
    enabled: !!(el('spreadShots') && el('spreadShots').checked),
    gap: Math.max(0, Number(el('spreadGap')?.value)||0),
    axis: (el('spreadAxis')?.value || 'x')
  };
}
function getSnapshotSpreadOffsets(){
  const opt=getSpreadOptions();
  const offsets=new Map();
  if(!opt.enabled || !snapshots.length || opt.gap<=0) return offsets;
  const ordered=snapshots.map((s,i)=>({...s, order:i})).sort((a,b)=>a.frame-b.frame || a.order-b.order);
  const center=(ordered.length-1)/2;
  ordered.forEach((s,idx)=>offsets.set(s.order,(idx-center)*opt.gap));
  return offsets;
}
function makeCompositeGroup(){
  const group=new THREE.Group();
  const spread=getSpreadOptions();
  const spreadOffsets=getSnapshotSpreadOffsets();
  const grouped=new Map();
  snapshots.forEach((s,i)=>{
    const key=s.color||'#'+bodyColor.getHexString();
    if(!grouped.has(key)) grouped.set(key, []);
    grouped.get(key).push({...s, order:i});
  });
  for(const groupShots of grouped.values()) groupShots.sort((a,b)=>a.frame-b.frame || a.order-b.order);
  snapshots.forEach((s,i)=>{
    const f=s.frame;
    const key=s.color||'#'+bodyColor.getHexString();
    const groupShots=grouped.get(key)||[s];
    const gi=groupShots.findIndex(x=>x.order===i);
    const gn=groupShots.length;
    const t=gn<=1?1:Math.max(0,gi)/(gn-1);
    const color=lighten(new THREE.Color(key),0.78*(1-t));
    const mat=new THREE.MeshStandardMaterial({
      color,
      roughness:.72,
      metalness:0,
      side:THREE.DoubleSide,
      transparent:gn>1,
      opacity:gn>1?(0.56+0.40*t):1.0,
      depthWrite:true
    });
    const m=new THREE.Mesh(makeFrameGeometry(f),mat);
    const delta=spreadOffsets.get(i)||0;
    if(spread.enabled && delta){
      if(spread.axis==='z') m.position.z+=delta;
      else m.position.x+=delta;
    }
    m.castShadow=true;
    m.receiveShadow=false;
    m.renderOrder=i;
    group.add(m);
  });
  return group;
}
function captureCompositePreview(){
  if(!snapshots.length){el('comboPreview').textContent='no composite preview';return;}
  let temp=null;
  const oldMeshVisible=mesh.visible, oldSkelVisible=skeleton.visible;
  if(!compositeGroup){
    temp=makeCompositeGroup();
    scene.add(temp);
    mesh.visible=false;
    skeleton.visible=false;
  }
  controls.update();
  renderer.render(scene,camera);
  const url=renderer.domElement.toDataURL('image/png');
  el('comboPreview').innerHTML=`<img src="${url}" alt="composite preview"/>`;
  if(temp){
    scene.remove(temp);
    disposeObject(temp);
    mesh.visible=oldMeshVisible;
    skeleton.visible=oldSkelVisible;
  }
}
function scheduleCompositePreview(){
  if(!snapshots.length || !renderer) return;
  clearTimeout(previewTimer);
  previewTimer=setTimeout(()=>captureCompositePreview(),180);
}
window.addSnapshot=function(){
  window.exitComposite(false);
  setPlaying(false);
  const color='#'+bodyColor.getHexString();
  const existing=snapshots.find(s=>s.frame===frame);
  const shot={frame, color, thumb:captureLiveThumb()};
  if(existing && existing.color===color){
    existing.thumb=shot.thumb;
  }else{
    snapshots.push(shot);
  }
  snapshots.sort((a,b)=>a.frame-b.frame);
  renderShotList();
  captureCompositePreview();
}
window.undoSnapshot=function(){
  snapshots.pop();
  renderShotList();
  captureCompositePreview();
}
window.clearSnapshots=function(){
  snapshots=[];
  renderShotList();
  el('comboPreview').textContent='no composite preview';
}
window.jumpToShot=function(f){
  window.exitComposite(false);
  setPlaying(false);
  frame=Number(f)||0;
  updateFrame();
  renderShotList();
}
window.removeSnapshot=function(i,event){
  if(event) event.stopPropagation();
  snapshots.splice(Number(i),1);
  renderShotList();
  captureCompositePreview();
}
window.exitComposite=function(restoreFrame=true){
  if(compositeGroup){
    scene.remove(compositeGroup);
    disposeObject(compositeGroup);
    compositeGroup=null;
  }
  if(mesh) mesh.visible=showMesh;
  if(skeleton) skeleton.visible=showSkeleton;
  el('liveBtn').style.display='none';
  if(restoreFrame) updateFrame();
}
function makeFrameGeometry(frameIdx){
  const V=meta.vertex_count;
  const geom=new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(vertices.subarray(frameIdx*V*3,(frameIdx+1)*V*3)),3));
  geom.setIndex(new THREE.BufferAttribute(faces,1));
  geom.computeVertexNormals();
  return geom;
}
function downloadCanvasPng(){
  const safe=(meta.key||'motion').replace(/[^A-Za-z0-9_.-]+/g,'_').slice(0,80);
  const a=document.createElement('a');
  a.href=renderer.domElement.toDataURL('image/png');
  a.download=`${safe}_timelapse_${snapshots.map(s=>s.frame+1).join('-')||frame+1}.png`;
  a.click();
}
window.composeSnapshots=function(download=true){
  if(!snapshots.length) window.addSnapshot();
  if(compositeGroup){
    scene.remove(compositeGroup);
    disposeObject(compositeGroup);
  }
  setPlaying(false);
  mesh.visible=false;
  skeleton.visible=false;
  compositeGroup=makeCompositeGroup();
  scene.add(compositeGroup);
  el('liveBtn').style.display='inline-block';
  controls.update();
  renderer.render(scene,camera);
  captureCompositePreview();
  if(download) setTimeout(downloadCanvasPng,60);
}
document.addEventListener('keydown',e=>{
  if(e.code==='Space'){e.preventDefault(); window.togglePlay();}
  else if(e.key==='ArrowRight'){window.exitComposite(false); setPlaying(false); frame++; updateFrame();}
  else if(e.key==='ArrowLeft'){window.exitComposite(false); setPlaying(false); frame--; updateFrame();}
  else if(e.key.toLowerCase()==='c'){window.addSnapshot();}
  else if(e.key.toLowerCase()==='p'){window.composeSnapshots(true);}
});

async function main(){
  meta=await fetchJson('/meta.json');
  el('title').textContent=meta.title||'SMPL Mesh Motion Viewer';
  el('meta').textContent=`${meta.input} | key=${meta.key||''} | frames=${meta.frames} | vertices=${meta.vertex_count}`;
  el('captionOverlay').textContent=meta.display_text||meta.title||meta.key||'';
  el('captionOverlay').style.display=(meta.display_text||meta.title)?'block':'none';
  vertices=await fetchArray('/vertices.bin',Float32Array);
  joints=await fetchArray('/joints.bin',Float32Array);
  faces=await fetchArray('/faces.bin',Uint32Array);
  el('frame').max=meta.frames-1;
  el('loading').style.display='none';
  initScene();
}
main().catch(err=>{el('loading').textContent=err.stack||String(err); console.error(err);});
</script>
</body>
</html>
"""


class MeshViewerData:
    """Prepare floor-normalized SMPL-X buffers and viewer metadata.

    Input frames are strided by at least one and optionally capped when
    ``max_frames > 0``. The neutral-body forward pass yields float32 vertices
    ``[T,V,3]`` and joints ``[T,22,3]`` in metres plus uint32 faces ``[F,3]``.
    Geometry is shifted so its minimum y coordinate is zero. ``mirror_x``
    mirrors only in-memory display geometry and reverses face winding; it never
    alters the source motion file.
    """
    def __init__(
        self,
        input_path: Path,
        key: str,
        smpl_model: Path,
        device: torch.device,
        frame_stride: int,
        max_frames: int,
        batch_size: int,
        title_override: str = "",
        mirror_x: bool = False,
    ) -> None:
        root, rot, meta = load_motion(input_path, key)
        stride = max(1, int(frame_stride))
        root = root[::stride]
        rot = rot[::stride]
        if max_frames > 0:
            root = root[:max_frames]
            rot = rot[:max_frames]
        if len(root) == 0:
            raise ValueError("No frames left after stride/max-frames filtering")

        self.input_path = input_path
        self.key = str(meta.get("key") or key)
        self.source = str(meta.get("source") or "")
        self.title = str(title_override or meta.get("text") or self.key or input_path.name)
        self.vertices, self.joints, self.faces = self._forward_smplx(root, rot, smpl_model, device, batch_size)
        if mirror_x:
            # Display-only convention fix: HumanML3D/T2M side labels are
            # opposite to the SMPL anatomical side in our mesh view. Mirroring
            # the rendered geometry preserves the motion channels and avoids
            # corrupting limb rotations by swapping SMPL pose parameters.
            self.vertices[:, :, 0] *= -1.0
            self.joints[:, :, 0] *= -1.0
            self.faces = np.ascontiguousarray(self.faces[:, [0, 2, 1]], dtype=np.uint32)
        floor_y = float(self.vertices[:, :, 1].min())
        self.vertices[:, :, 1] -= floor_y
        self.joints[:, :, 1] -= floor_y
        allv = self.vertices.reshape(-1, 3)
        vmin = allv.min(axis=0)
        vmax = allv.max(axis=0)
        self.meta = {
            "input": str(input_path),
            "key": self.key,
            "source": self.source,
            "title": self.title,
            "display_text": self.title,
            "display_mirror_x": bool(mirror_x),
            "frames": int(self.vertices.shape[0]),
            "vertex_count": int(self.vertices.shape[1]),
            "joint_count": int(self.joints.shape[1]),
            "face_count": int(self.faces.shape[0]),
            "bounds": {
                "min": [float(x) for x in vmin],
                "max": [float(x) for x in vmax],
                "center": [float(x) for x in ((vmin + vmax) / 2.0)],
                "extent": [float(x) for x in np.maximum(vmax - vmin, 1e-4)],
            },
        }

    @staticmethod
    def _forward_smplx(
        root_pos: np.ndarray,
        rot6d: np.ndarray,
        smpl_model_path: Path,
        device: torch.device,
        batch_size: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run batched neutral SMPL-X forward kinematics.

        Args:
            root_pos: Float-compatible root translations ``[T,3]`` in metres.
            rot6d: Float-compatible local rotations ``[T,22,6]``.
            smpl_model_path: Neutral SMPL-X model NPZ or model directory.
            device: Torch execution device.
            batch_size: Maximum forward-pass chunk size.

        Returns:
            Contiguous float32 vertices ``[T,V,3]`` and joints ``[T,22,3]`` in
            metres, plus contiguous uint32 face indices ``[F,3]``. Shape,
            hands, face, and expression parameters are fixed to zero.
        """
        import smplx

        root = torch.as_tensor(root_pos, dtype=torch.float32, device=device)
        rot = torch.as_tensor(rot6d, dtype=torch.float32, device=device)
        axis = matrix_to_axis_angle(rotation_6d_to_matrix(rot).float())
        axis = t2m22_axis_to_smplx22_axis(axis)
        T = int(axis.shape[0])
        model = smplx.create(
            str(smpl_model_path),
            model_type="smplx",
            gender="neutral",
            ext="npz",
            use_pca=False,
            batch_size=min(max(1, int(batch_size)), T),
        ).to(device)
        model.eval()
        verts = []
        joints = []
        with torch.inference_mode():
            for start in range(0, T, batch_size):
                end = min(T, start + batch_size)
                n = end - start
                model.batch_size = n
                out = model(
                    betas=torch.zeros(n, 10, dtype=torch.float32, device=device),
                    global_orient=axis[start:end, 0],
                    body_pose=axis[start:end, 1:22].reshape(n, 63),
                    transl=root[start:end],
                    left_hand_pose=torch.zeros(n, 45, dtype=torch.float32, device=device),
                    right_hand_pose=torch.zeros(n, 45, dtype=torch.float32, device=device),
                    jaw_pose=torch.zeros(n, 3, dtype=torch.float32, device=device),
                    leye_pose=torch.zeros(n, 3, dtype=torch.float32, device=device),
                    reye_pose=torch.zeros(n, 3, dtype=torch.float32, device=device),
                    expression=torch.zeros(n, 10, dtype=torch.float32, device=device),
                    return_verts=True,
                )
                verts.append(out.vertices[:, :, :].detach().cpu().numpy().astype(np.float32))
                joints.append(out.joints[:, :22, :].detach().cpu().numpy().astype(np.float32))
        return (
            np.ascontiguousarray(np.concatenate(verts, axis=0), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(joints, axis=0), dtype=np.float32),
            np.ascontiguousarray(np.asarray(model.faces, dtype=np.uint32)),
        )


class Handler(BaseHTTPRequestHandler):
    """Serve read-only viewer assets from the prepared in-memory arrays.

    ``/meta.json`` reports shape/bounds metadata; ``/vertices.bin`` and
    ``/joints.bin`` are headerless C-order float32 buffers; ``/faces.bin`` is a
    flattened uint32 buffer. HTML and vendored JavaScript are also served.
    Responses disable caching, unknown paths return 404, and requests do not
    write local files.
    """
    data: MeshViewerData

    def log_message(self, fmt: str, *args) -> None:
        print("[mesh-viewer] " + fmt % args)

    def _send(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _route_body(self, path: str) -> tuple[bytes, str] | None:
        if path in {"/", "/index.html"}:
            return HTML.encode("utf-8"), "text/html; charset=utf-8"
        if path == "/vendor/three.module.js":
            body = (Path(__file__).resolve().parent / "web_vendor" / "three.module.js").read_bytes()
            return body, "application/javascript"
        if path == "/vendor/OrbitControls.js":
            body = (Path(__file__).resolve().parent / "web_vendor" / "OrbitControls.js").read_bytes()
            return body, "application/javascript"
        if path == "/meta.json":
            return json.dumps(self.data.meta, ensure_ascii=False).encode("utf-8"), "application/json"
        if path == "/vertices.bin":
            return self.data.vertices.tobytes(order="C"), "application/octet-stream"
        if path == "/joints.bin":
            return self.data.joints.tobytes(order="C"), "application/octet-stream"
        if path == "/faces.bin":
            return self.data.faces.reshape(-1).tobytes(order="C"), "application/octet-stream"
        return None

    def do_HEAD(self) -> None:
        path = urlparse(self.path).path
        routed = self._route_body(path)
        if routed is None:
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            self.send_error(404, f"Not found: {path}")
            return
        body, content_type = routed
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        routed = self._route_body(path)
        if routed is not None:
            body, content_type = routed
            self._send(body, content_type)
            return
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        self.send_error(404, f"Not found: {path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Serve an interactive local WebGL viewer for SMPL-X mesh motion.")
    p.add_argument("--input", required=True, help="Input .npz/.npy motion file.")
    p.add_argument("--key", default="", help="Entry key inside .npz. If omitted, auto-select the first motion-like array.")
    p.add_argument("--smpl-model", default="datasets/models/SMPLX_NEUTRAL.npz")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8823)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--frame-stride", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--title", default="", help="Optional display text shown in the viewer.")
    p.add_argument(
        "--mirror-x",
        action="store_true",
        help="Mirror rendered geometry on the x axis for display only. This does not modify source motion data.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).resolve()
    smpl_model = Path(args.smpl_model).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if not smpl_model.is_file():
        raise FileNotFoundError(smpl_model)
    device = resolve_device(args.device)
    print(f"[mesh-viewer] preparing mesh data on {device} ...", flush=True)
    data = MeshViewerData(
        input_path=input_path,
        key=str(args.key),
        smpl_model=smpl_model,
        device=device,
        frame_stride=int(args.frame_stride),
        max_frames=int(args.max_frames),
        batch_size=int(args.batch_size),
        title_override=str(args.title),
        mirror_x=bool(args.mirror_x),
    )
    Handler.data = data
    print(f"[mesh-viewer] frames={data.meta['frames']} vertices={data.meta['vertex_count']} faces={data.meta['face_count']}", flush=True)
    last_error = None
    for port in range(int(args.port), int(args.port) + 20):
        try:
            server = ThreadingHTTPServer((args.host, port), Handler)
            url = f"http://{args.host}:{port}/"
            print(f"[mesh-viewer] open {url}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("\n[mesh-viewer] stopped", flush=True)
            return 0
        except OSError as exc:
            last_error = exc
            if getattr(exc, "errno", None) == 98:
                print(f"[mesh-viewer] port {port} is in use, trying {port + 1}...", flush=True)
                continue
            raise
    raise RuntimeError(f"Could not bind any port from {args.port} to {int(args.port) + 19}: {last_error}")


if __name__ == "__main__":
    raise SystemExit(main())
