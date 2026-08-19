#!/usr/bin/env python3
"""Serve an interactive comparison viewer for the EXP4 edit outputs.

The viewer joins edit-pair JSON with raw motion16 ground truth and optional
directories of generated ``rotroot135`` NPZ files. Repeated values are averaged
per key, each generated B segment is rigidly stitched between unchanged A
context, and all motions are converted to 22-joint trajectories for display.

Inputs:
    Edit-pair JSON; raw float-compatible motion arrays shaped ``[T,J,>=12]``;
    CUSTOM138 ``Mean.npy``/``Std.npy``; and NPZ archives mapping
    ``motion_id|slot_idx|verb_a|verb_b`` to float-compatible ``[T,135]`` arrays.
    Rotroot135 columns are ``rot6d[0:132] + root_pos[132:135]``. Pair edit bounds
    are consumed as Python half-open frame ranges.

Outputs:
    A local HTML viewer and read-only ``/api/list`` and ``/api/pair`` JSON
    endpoints. Pair payloads contain metadata and rounded joint positions shaped
    ``[T,22,3]`` for each available method.

Example:
    python motionlab/viz_edit_results.py \
        --pairs-json datasets/thesis/edit_workspace/edit_pairs_v5.json \
        --fs-dir datasets/thesis/edit_workspace/edit_results/fullseq \
        --ec-dir datasets/thesis/edit_workspace/edit_results/eventchain \
        --motion-dir datasets/HumanML3D/single_motionnew --port 8766
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

MOTIONLAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = MOTIONLAB_ROOT.parent
sys.path.insert(0, str(MOTIONLAB_ROOT))
sys.path.insert(0, str(WORKSPACE_ROOT / "datasets"))

MEAN_PATH = MOTIONLAB_ROOT / "datasets/custom138/Mean.npy"
STD_PATH  = MOTIONLAB_ROOT / "datasets/custom138/Std.npy"

PARENTS_22 = [-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
REST_JOINTS_22 = np.array([
    [ 0.00312,-0.35141, 0.01204],[ 0.06131,-0.44417,-0.01396],
    [-0.06014,-0.45532,-0.00921],[ 0.00036,-0.24152,-0.01558],
    [ 0.11601,-0.82292,-0.02336],[-0.10435,-0.81770,-0.02604],
    [ 0.00981,-0.10966,-0.02152],[ 0.07255,-1.22598,-0.05524],
    [-0.08894,-1.22842,-0.04623],[-0.00152,-0.05743, 0.00693],
    [ 0.11981,-1.28398, 0.06298],[-0.12775,-1.28676, 0.07282],
    [-0.01369, 0.10774,-0.02469],[ 0.04484, 0.02752,-0.00029],
    [-0.04922, 0.02691,-0.00647],[ 0.01110, 0.26819,-0.00395],
    [ 0.16408, 0.08524,-0.01576],[-0.15179, 0.08043,-0.01914],
    [ 0.41820, 0.01309,-0.05821],[-0.42294, 0.04394,-0.04561],
    [ 0.67019, 0.03631,-0.06069],[-0.67221, 0.03941,-0.06093],
], dtype=np.float32)
CHAINS = [[0,2,5,8,11],[0,1,4,7,10],[0,3,6,9,12,15],[9,14,17,19,21],[9,13,16,18,20]]


def rot6d_to_rotmat(d6: np.ndarray) -> np.ndarray:
    """Convert row-vector rot6d features ``[...,6]`` to matrices ``[...,3,3]``."""
    a1=d6[...,:3]; a2=d6[...,3:]
    n1=np.linalg.norm(a1,axis=-1,keepdims=True)
    b1=a1/np.where(n1>1e-8,n1,1.0)
    b2_=a2-(b1*a2).sum(-1,keepdims=True)*b1
    n2=np.linalg.norm(b2_,axis=-1,keepdims=True)
    b2=b2_/np.where(n2>1e-8,n2,1.0)
    return np.stack([b1,b2,np.cross(b1,b2,axis=-1)],axis=-2)


def forward_kinematics(rot_mats: np.ndarray, root_pos: np.ndarray) -> np.ndarray:
    """Recover world-space joints using the fixed 22-joint rest skeleton.

    Args:
        rot_mats: Float array shaped ``[T,22,3,3]``.
        root_pos: Float array shaped ``[T,3]`` in meters.

    Returns:
        Float32 joint positions shaped ``[T,22,3]`` in meters.
    """
    T,J=rot_mats.shape[:2]; rj=REST_JOINTS_22
    lt=np.zeros((T,J,4,4),dtype=np.float32); lt[...,3,3]=1.0
    lt[...,:3,:3]=rot_mats
    for j in range(J):
        p=PARENTS_22[j]
        lt[:,j,:3,3]=rj[j] if p<0 else rj[j]-rj[p]
    gt=lt.copy()
    for j in range(1,J):
        gt[:,j]=gt[:,PARENTS_22[j]]@lt[:,j]
    joints=gt[...,:3,3]; joints-=joints[:,0:1,:]
    joints+=root_pos[:,None,:]
    return joints


def rotroot135_to_joints(arr: np.ndarray) -> np.ndarray:
    """Convert float ``rotroot135[T,135]`` into joints ``[T,22,3]`` in meters."""
    T=arr.shape[0]
    rot6d=arr[:,:132].reshape(T,22,6)
    root_pos=arr[:,132:135]
    return forward_kinematics(rot6d_to_rotmat(rot6d),root_pos)


# -- Rigid alignment -----------------------------------------------------------

def _extract_yaw(frame135: np.ndarray) -> float:
    r6d=frame135[:6]
    R=rot6d_to_rotmat(r6d.reshape(1,6)).squeeze()
    return float(np.arctan2(R[0,2],R[2,2]))


def _apply_yaw_rot(seg: np.ndarray, yaw: float) -> np.ndarray:
    seg=seg.copy()
    c,s=float(np.cos(yaw)),float(np.sin(yaw))
    x,z=seg[:,132].copy(),seg[:,134].copy()
    seg[:,132]=c*x+s*z
    seg[:,134]=-s*x+c*z
    R_yaw=np.array([[c,0,s],[0,1,0],[-s,0,c]],dtype=np.float32)
    r6d=seg[:,:6].reshape(-1,6)
    R_old=rot6d_to_rotmat(r6d)
    R_new=R_yaw[None]@R_old
    seg[:,:3]=R_new[:,:,0]
    seg[:,3:6]=R_new[:,:,1]
    return seg


def align_seg_to(seg: np.ndarray, target_pos: np.ndarray, target_yaw: float) -> np.ndarray:
    """Place a ``rotroot135`` segment's first root at a target pose.

    Args:
        seg: Float array shaped ``[T,135]`` with ``T > 0``.
        target_pos: Root translation shaped ``[3]`` in meters.
        target_yaw: Desired first-frame yaw in radians.

    Returns:
        An aligned copy shaped ``[T,135]``. Local joint rotations and relative
        root motion are preserved apart from the global yaw transform.
    """
    seg=seg.copy()
    cur_pos=seg[0,132:135].copy()
    cur_yaw=_extract_yaw(seg[0])
    seg[:,132:135]-=cur_pos[None]
    seg=_apply_yaw_rot(seg,-cur_yaw)
    seg=_apply_yaw_rot(seg,target_yaw)
    seg[:,132:135]+=target_pos[None]
    return seg


def stitch_edit_segments(
    pre_A: np.ndarray | None,
    gen_B: np.ndarray,
    post_A: np.ndarray | None,
) -> np.ndarray:
    """Rigidly concatenate unchanged context and a generated edit segment.

    The generated segment is aligned to the last prefix frame, or to the world
    origin when no prefix exists. The suffix is independently aligned to the
    last generated frame; no transition blending is applied.

    Args:
        pre_A: Optional prefix ``rotroot135[T_pre,135]``.
        gen_B: Non-empty generated edit ``rotroot135[T_b,135]``.
        post_A: Optional suffix ``rotroot135[T_post,135]``.

    Returns:
        Concatenated float array shaped ``[T_pre+T_b+T_post,135]``.
    """
    parts: list[np.ndarray]=[]
    if pre_A is not None and len(pre_A)>0:
        parts.append(pre_A)
        ref_pos=pre_A[-1,132:135].copy(); ref_yaw=_extract_yaw(pre_A[-1])
    else:
        ref_pos=np.zeros(3,dtype=np.float32); ref_yaw=0.0
    aligned_B=align_seg_to(gen_B,ref_pos,ref_yaw)
    parts.append(aligned_B)
    if post_A is not None and len(post_A)>0:
        b_ref_pos=aligned_B[-1,132:135].copy(); b_ref_yaw=_extract_yaw(aligned_B[-1])
        parts.append(align_seg_to(post_A,b_ref_pos,b_ref_yaw))
    return np.concatenate(parts,axis=0)


# -- Ground-truth loading ------------------------------------------------------

def load_gt_rotroot135(motion_id: str, motion_dir: Path,
                        mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Load raw motion16 and apply the viewer's current stats transform.

    Args:
        motion_id: Motion stem resolved as ``motion_dir/{motion_id}.npy``.
        motion_dir: Directory of raw ``[T,J,>=12]`` motion16 arrays.
        mean: CUSTOM138 mean shaped ``[138]``.
        std: CUSTOM138 standard deviation shaped ``[138]``.

    Returns:
        Float-compatible ``rotroot135[T,135]`` with root position rebased to the
        first frame.

    Notes:
        Current behavior converts raw motion16 directly to raw CUSTOM138 and then
        applies ``features * std + mean`` before dropping root velocity. That
        expression normally denotes de-normalization and may double-transform
        already-raw features. It is documented here because changing it would
        alter the existing viewer rather than merely its interface documentation.
    """
    from rfmotion.data.Custom138 import _motion16_to_138
    arr=np.load(str(motion_dir/f"{motion_id}.npy")).astype(np.float32)
    feat138=_motion16_to_138(arr)
    fd=feat138*std+mean
    rot6d=fd[:,:132]; root_pos=fd[:,132:135]
    root_pos=root_pos-root_pos[0]
    return np.concatenate([rot6d,root_pos],axis=1)


def _load_npz_dir(npz_dir: Path | None) -> dict[str, np.ndarray]:
    """Average every repeated ``[T,135]`` NPZ value by sample key."""
    if npz_dir is None or not npz_dir.is_dir():
        return {}
    npz_files=sorted(npz_dir.glob("*.npz"))
    run_data: dict[str,list[np.ndarray]]={}
    for p in npz_files:
        d=np.load(str(p))
        for k in d.files:
            run_data.setdefault(k,[]).append(d[k])
    return {k: np.mean(np.stack(v,axis=0),axis=0) for k,v in run_data.items()}


# -- Data preparation ----------------------------------------------------------

class EditBank:
    """Join EXP4 pair metadata, generated NPZ runs, and cached GT motions.

    Rows are retained only when source GT loads and at least one generated method
    supplies the canonical composite key. Missing/non-directory NPZ paths yield
    empty method columns.
    """
    def __init__(self, pairs_path: Path, motion_dir: Path,
                 fs_dir: Path|None, ec_dir: Path|None, ctx_dir: Path|None):
        mean=np.load(str(MEAN_PATH)).astype(np.float32)
        std =np.load(str(STD_PATH )).astype(np.float32)
        self.mean=mean; self.std=std

        with pairs_path.open() as f:
            self.pairs: list[dict]=json.load(f)

        print("[bank] Loading NPZ dirs ...")
        self.gen_fs  = _load_npz_dir(fs_dir)
        self.gen_ec  = _load_npz_dir(ec_dir)
        self.gen_ctx = _load_npz_dir(ctx_dir)
        print(f"  FS={len(self.gen_fs)}  EC={len(self.gen_ec)}  CTX={len(self.gen_ctx)}")

        print("[bank] Loading GT motions ...")
        all_gen_keys = set(self.gen_fs) | set(self.gen_ec) | set(self.gen_ctx)
        needed = {k.split("|")[0] for k in all_gen_keys}
        print(f"  need {len(needed)} motions (from the generated-result keys)")
        self.gt_cache: dict[str,np.ndarray]={}
        for mid in needed:
            try: self.gt_cache[mid]=load_gt_rotroot135(mid,motion_dir,mean,std)
            except Exception as e: print(f"  [WARN] {mid}: {e}")
        print(f"[bank] {len(self.gt_cache)} GT motions loaded")

        any_gen=self.gen_fs or self.gen_ec or self.gen_ctx
        self.rows=[]
        for p in self.pairs:
            key=f"{p['src_motion_id']}|{p['slot_idx']}|{p['verb_a']}|{p['verb_b']}"
            if p["src_motion_id"] not in self.gt_cache: continue
            if not any(key in g for g in [self.gen_fs,self.gen_ec,self.gen_ctx]): continue
            self.rows.append({
                "key":key,"motion_id":p["src_motion_id"],
                "slot_idx":p["slot_idx"],"verb_a":p["verb_a"],"verb_b":p["verb_b"],
                "seg_a":p["seg_a"],"seg_b":p["seg_b"],
                "caption_orig":p["src_caption"],
                "local_text_a":p["local_text_a"],"local_text_b":p["local_text_b"],
                "word_start_a":p.get("word_start_a"),"word_end_a":p.get("word_end_a"),
                "has_pre":p["has_pre"],"has_post":p["has_post"],
                "has_fs" :key in self.gen_fs,
                "has_ec" :key in self.gen_ec,
                "has_ctx":key in self.gen_ctx,
            })
        print(f"[bank] {len(self.rows)} displayable pairs")

    def list_rows(self, params: dict) -> dict:
        """Return filtered row metadata and the complete verb vocabularies."""
        verb_a=(params.get("verb_a",[""])[0] or "").strip()
        verb_b=(params.get("verb_b",[""])[0] or "").strip()
        q=(params.get("q",[""])[0] or "").strip().lower()
        rows=self.rows
        if verb_a: rows=[r for r in rows if r["verb_a"]==verb_a]
        if verb_b: rows=[r for r in rows if r["verb_b"]==verb_b]
        if q:      rows=[r for r in rows if q in r["key"].lower()]
        return {"total":len(rows),"rows":rows,
                "verbs_a":sorted({r["verb_a"] for r in self.rows}),
                "verbs_b":sorted({r["verb_b"] for r in self.rows})}

    def get_pair(self, key: str) -> dict:
        """Build the viewer JSON payload for one canonical edit-pair key.

        Returns:
            Metadata, skeleton chains, and rounded ``[T,22,3]`` joint lists.
            Missing generated methods use ``None`` joints and zero lengths.

        Raises:
            KeyError: If ``key`` is not among the displayable rows.
        """
        row=next((r for r in self.rows if r["key"]==key),None)
        if row is None: raise KeyError(key)
        mid=row["motion_id"]
        A_start,A_end=int(row["seg_a"][0]),int(row["seg_a"][1])
        B_len=int(row["seg_b"][1])-int(row["seg_b"][0])

        gt_full=self.gt_cache[mid]; T_orig=gt_full.shape[0]
        post_len=T_orig-A_end
        pre_part =gt_full[:A_start]        if A_start>0  else None
        post_part=gt_full[A_end:A_end+post_len] if post_len>0 else None

        def build_edited(gen_avg: dict) -> np.ndarray | None:
            if key not in gen_avg: return None
            gen_B=gen_avg[key]
            return stitch_edit_segments(pre_part,gen_B,post_part)

        fs_full =build_edited(self.gen_fs)
        ec_full =build_edited(self.gen_ec)
        ctx_full=build_edited(self.gen_ctx)

        def to_joints(arr: np.ndarray | None):
            if arr is None: return None
            j=rotroot135_to_joints(arr.astype(np.float32))
            j=np.nan_to_num(j,nan=0.0,posinf=0.0,neginf=0.0)
            return np.round(j,5).tolist()

        import re
        words=re.findall(r"[A-Za-z0-9\-']+",row["caption_orig"])
        b_toks=re.findall(r"[A-Za-z0-9\-']+",row["local_text_b"])
        ws=row["word_start_a"]; we=row["word_end_a"]
        caption_edit=" ".join(words[:ws]+b_toks+words[we+1:]) if (ws is not None and we is not None) \
                     else row["caption_orig"].rstrip(".")+", "+row["local_text_b"]+"."

        A_end_fs =A_start+B_len if fs_full  is not None else A_end
        A_end_ec =A_start+B_len if ec_full  is not None else A_end
        A_end_ctx=A_start+B_len if ctx_full is not None else A_end

        return {
            "key":key,"motion_id":mid,"verb_a":row["verb_a"],"verb_b":row["verb_b"],
            "caption_orig":row["caption_orig"],"caption_edit":caption_edit,
            "local_text_a":row["local_text_a"],"local_text_b":row["local_text_b"],
            "A_start":A_start,"A_end":A_end,"T_orig":T_orig,"chains":CHAINS,
            "A_end_fs":A_end_fs,"A_end_ec":A_end_ec,"A_end_ctx":A_end_ctx,
            "T_fs" :int(fs_full.shape[0])  if fs_full  is not None else 0,
            "T_ec" :int(ec_full.shape[0])  if ec_full  is not None else 0,
            "T_ctx":int(ctx_full.shape[0]) if ctx_full is not None else 0,
            "joints_orig":to_joints(gt_full),
            "joints_fs"  :to_joints(fs_full),
            "joints_ec"  :to_joints(ec_full),
            "joints_ctx" :to_joints(ctx_full),
        }


# -- HTTP service --------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    """Serve the embedded HTML and read-only EditBank JSON endpoints."""
    bank: EditBank
    def log_message(self,fmt,*args): pass
    def _send(self,status,body,ct):
        self.send_response(status)
        self.send_header("Content-Type",ct)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.end_headers(); self.wfile.write(body)
    def _json(self,obj,status=200):
        self._send(status,json.dumps(obj,ensure_ascii=False).encode(),"application/json;charset=utf-8")
    def do_GET(self):
        parsed=urlparse(self.path); path=parsed.path; params=parse_qs(parsed.query)
        try:
            if path in("/","/index.html"): self._send(200,HTML.encode(),"text/html;charset=utf-8")
            elif path=="/api/list":        self._json(self.bank.list_rows(params))
            elif path=="/api/pair":
                self._json(self.bank.get_pair(unquote(params.get("key",[""])[0])))
            else: self._json({"error":f"not found: {path}"},404)
        except KeyError as e: self._json({"error":f"key not found: {e}"},404)
        except Exception as e:
            import traceback; self._json({"error":str(e),"trace":traceback.format_exc()},500)


# -- Embedded front end --------------------------------------------------------

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Edit Four-Model Comparison</title>
<style>
:root{--ink:#18211f;--muted:#63716d;--line:rgba(24,33,31,.14);--panel:rgba(255,252,242,.88);
  --accent:#d45113;--gen:#8e44ad;--ec:#117c72;--ctx:#2456a6;}
*{box-sizing:border-box;margin:0;padding:0;}
body{height:100vh;overflow:hidden;background:linear-gradient(135deg,#f4ecd1,#fbf8ea 46%,#e7f0e8);
  font-family:"Trebuchet MS",Verdana,sans-serif;color:var(--ink);}
.app{height:100vh;display:grid;grid-template-columns:300px 1fr;gap:10px;padding:10px;}
.sidebar{background:var(--panel);border-radius:20px;border:1px solid var(--line);
  display:flex;flex-direction:column;overflow:hidden;backdrop-filter:blur(12px);}
.brand{padding:14px 16px 10px;border-bottom:1px solid var(--line);}
.brand h1{font-family:Georgia,serif;font-size:18px;letter-spacing:-.03em;line-height:1.2;}
.brand .sub{color:var(--muted);font-size:10px;margin-top:4px;}
.filters{padding:8px 12px;display:grid;gap:6px;border-bottom:1px solid var(--line);}
input,select{font:inherit;border:1px solid var(--line);border-radius:8px;padding:5px 7px;
  background:rgba(255,255,255,.62);color:var(--ink);width:100%;}
.frow{display:flex;gap:5px;} .frow select{flex:1;}
.metabar{font-size:10px;color:var(--muted);}
.list{overflow-y:auto;flex:1;padding:6px;display:grid;gap:5px;}
.card{border:1px solid var(--line);border-radius:12px;padding:7px 10px;cursor:pointer;
  background:rgba(255,255,255,.5);}
.card:hover{border-color:rgba(212,81,19,.4);}
.card.active{border-color:var(--accent);background:rgba(255,244,222,.9);}
.ctop{display:flex;justify-content:space-between;align-items:baseline;gap:6px;}
.va{font-weight:800;color:var(--accent);font-size:12px;}
.vb{font-weight:800;color:var(--gen);font-size:12px;}
.mid{font-family:monospace;font-size:10px;color:var(--muted);margin-top:2px;}
.ctxt{font-size:10px;color:var(--muted);margin-top:2px;overflow:hidden;
  display:-webkit-box;-webkit-line-clamp:1;-webkit-box-orient:vertical;}
.badge{font-size:9px;padding:1px 5px;border-radius:6px;margin-left:3px;}
.b-fs{background:rgba(142,68,173,.15);color:var(--gen);}
.b-ec{background:rgba(17,124,114,.15);color:var(--ec);}
.b-ctx{background:rgba(36,86,166,.15);color:var(--ctx);}

.main{background:var(--panel);border-radius:20px;border:1px solid var(--line);
  display:grid;grid-template-rows:auto 1fr auto;gap:8px;padding:12px;
  overflow:hidden;backdrop-filter:blur(12px);}
.texts{display:grid;grid-template-columns:1fr 1fr;gap:8px;}
.textbox{background:rgba(255,255,255,.55);border:1px solid var(--line);border-radius:10px;
  padding:7px 10px;font-size:11px;line-height:1.5;}
.textbox .label{font-size:10px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;margin-bottom:3px;}
.textbox.orig .label{color:var(--accent);} .textbox.edit .label{color:var(--gen);}
.highlight-a{background:rgba(212,81,19,.18);border-radius:3px;padding:0 2px;}
.highlight-b{background:rgba(142,68,173,.20);border-radius:3px;padding:0 2px;}

/* 2×2 canvas grid */
.canvases{display:grid;grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr;gap:8px;min-height:0;}
.canvaswrap{position:relative;border-radius:14px;overflow:hidden;
  background:radial-gradient(circle at 50% 50%,rgba(255,255,255,.8),rgba(230,225,205,.5));
  border:1px solid var(--line);}
.clabel{position:absolute;top:8px;left:10px;font-size:10px;font-weight:700;
  padding:2px 7px;border-radius:6px;letter-spacing:.04em;}
.cw-orig .clabel{background:rgba(212,81,19,.15);color:var(--accent);}
.cw-fs   .clabel{background:rgba(142,68,173,.13);color:var(--gen);}
.cw-ec   .clabel{background:rgba(17,124,114,.13);color:var(--ec);}
.cw-ctx  .clabel{background:rgba(36,86,166,.13);color:var(--ctx);}
.regionbar{position:absolute;bottom:0;left:0;right:0;height:4px;}
canvas{width:100%;height:100%;display:block;}
.dim{opacity:.3;}

.controls{display:grid;grid-template-columns:auto 1fr auto auto;gap:8px;align-items:center;}
button{font:inherit;border:1px solid var(--line);border-radius:8px;padding:6px 12px;
  cursor:pointer;background:rgba(255,255,255,.62);color:var(--ink);}
button.primary{background:var(--ink);color:#fff7df;border-color:var(--ink);}
input[type=range]{padding:0;accent-color:var(--accent);}
.pill{border:1px solid var(--line);border-radius:999px;padding:4px 9px;font-size:10px;
  background:rgba(255,255,255,.55);}
</style>
</head>
<body>
<div class="app">
<aside class="sidebar">
  <div class="brand">
    <h1>Edit Result<br/>Comparison Browser</h1>
    <div class="sub">GT · FullSeq③ · EventChain① · CTX (optional 3rd method)</div>
  </div>
  <div class="filters">
    <input id="search" placeholder="Search motion_id or verb..."/>
    <div class="frow">
      <select id="fa"><option value="">All verb_a</option></select>
      <select id="fb"><option value="">All verb_b</option></select>
    </div>
    <div class="metabar" id="meta">0 pairs</div>
  </div>
  <div class="list" id="list"></div>
</aside>

<main class="main">
  <div class="texts">
    <div class="textbox orig">
      <div class="label">Original text (A: <span id="va_label"></span>)</div>
      <div id="t_orig">Select an edit pair on the left</div>
    </div>
    <div class="textbox edit">
      <div class="label">Replaced text (B: <span id="vb_label"></span>)</div>
      <div id="t_edit"></div>
    </div>
  </div>

  <div class="canvases">
    <div class="canvaswrap cw-orig">
      <div class="clabel">GT original</div>
      <canvas id="c_orig"></canvas>
      <div class="regionbar" id="rb_orig"></div>
    </div>
    <div class="canvaswrap cw-fs" id="wrap_fs">
      <div class="clabel">FullSeq ③</div>
      <canvas id="c_fs"></canvas>
      <div class="regionbar" id="rb_fs"></div>
    </div>
    <div class="canvaswrap cw-ec" id="wrap_ec">
      <div class="clabel">EventChain ①</div>
      <canvas id="c_ec"></canvas>
      <div class="regionbar" id="rb_ec"></div>
    </div>
    <div class="canvaswrap cw-ctx" id="wrap_ctx">
      <div class="clabel">CTX (optional)</div>
      <canvas id="c_ctx"></canvas>
      <div class="regionbar" id="rb_ctx"></div>
    </div>
  </div>

  <div class="controls">
    <button id="playBtn" class="primary">Play</button>
    <input id="frameSlider" type="range" min="0" max="0" value="0"/>
    <label class="pill"><input id="follow" type="checkbox"/> follow root</label>
    <label class="pill">fps <input id="fps" style="width:42px" type="number" value="30" min="1" max="90"/></label>
  </div>
</main>
</div>

<script>
const el=id=>document.getElementById(id);
const CHAINS=[[0,2,5,8,11],[0,1,4,7,10],[0,3,6,9,12,15],[9,14,17,19,21],[9,13,16,18,20]];
const BONE_COLORS=['#2456a6','#5d7fbd','#18211f','#d45113','#117c72'];

const state={rows:[],pair:null,frame:0,playing:false,lastTs:0,accum:0};

async function api(path){const r=await fetch(path);if(!r.ok)throw new Error(await r.text());return r.json();}

async function init(){
  const data=await api('/api/list');
  state.rows=data.rows;
  populateFilter(el('fa'),data.verbs_a,'All verb_a');
  populateFilter(el('fb'),data.verbs_b,'All verb_b');
  renderList(data.rows);
  el('fa').onchange=el('fb').onchange=loadList;
  el('search').addEventListener('keydown',e=>{if(e.key==='Enter')loadList();});
  requestAnimationFrame(loop);
}

function populateFilter(sel,verbs,ph){
  sel.innerHTML=`<option value="">${ph} (${verbs.length})</option>`+
    verbs.map(v=>`<option value="${esc(v)}">${esc(v)}</option>`).join('');
}

async function loadList(){
  const qs=new URLSearchParams({verb_a:el('fa').value,verb_b:el('fb').value,q:el('search').value});
  const data=await api('/api/list?'+qs);
  state.rows=data.rows; renderList(data.rows);
}

function renderList(rows){
  el('meta').textContent=rows.length+' pairs';
  const box=el('list');
  if(!rows.length){box.innerHTML='<div style="padding:16px;color:var(--muted);text-align:center">No matches</div>';return;}
  box.innerHTML=rows.map(r=>`
    <div class="card ${state.pair&&state.pair.key===r.key?'active':''}" data-key="${esc(r.key)}">
      <div class="ctop">
        <span><span class="va">${esc(r.verb_a)}</span> → <span class="vb">${esc(r.verb_b)}</span></span>
        <span>${r.has_fs?'<span class="badge b-fs">FS</span>':''}${r.has_ec?'<span class="badge b-ec">EC</span>':''}${r.has_ctx?'<span class="badge b-ctx">CTX</span>':''}</span>
      </div>
      <div class="mid">${esc(r.motion_id)} · slot${r.slot_idx}</div>
      <div class="ctxt">${esc(r.local_text_a)} → ${esc(r.local_text_b)}</div>
    </div>`).join('');
  box.querySelectorAll('.card').forEach(c=>c.onclick=()=>loadPair(c.dataset.key));
}

function esc(s){return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}

function highlightText(text,phrase,cls){
  if(!phrase)return esc(text);
  const idx=text.toLowerCase().indexOf(phrase.toLowerCase());
  if(idx<0)return esc(text);
  return esc(text.slice(0,idx))+`<span class="${cls}">${esc(text.slice(idx,idx+phrase.length))}</span>`+esc(text.slice(idx+phrase.length));
}

async function loadPair(key){
  const pair=await api('/api/pair?key='+encodeURIComponent(key));
  state.pair=pair; state.frame=0; state.playing=true;
  el('playBtn').textContent='Pause';
  const maxT=Math.max(pair.joints_orig.length,pair.T_fs||0,pair.T_ec||0,pair.T_ctx||0);
  el('frameSlider').max=maxT-1; el('frameSlider').value=0;
  el('va_label').textContent=pair.verb_a;
  el('vb_label').textContent=pair.verb_b;
  el('t_orig').innerHTML=highlightText(pair.caption_orig,pair.local_text_a,'highlight-a');
  el('t_edit').innerHTML=highlightText(pair.caption_edit,pair.local_text_b,'highlight-b');
  // Dim the canvases that have no motion for this pair
  ['fs','ec','ctx'].forEach(m=>{
    const w=el('wrap_'+m);
    if(w) w.classList.toggle('dim',!pair['joints_'+m]);
  });
  renderList(state.rows);
  drawAll();
}

// ── Drawing ───────────────────────────────────────────────────────────────────

function projPts(joints_frame,follow){
  const center=follow?joints_frame[0]:[0,0,0];
  const ca=Math.cos(-2.094),sa=Math.sin(-2.094);
  const ce=Math.cos(0.524), se=Math.sin(0.524);
  return joints_frame.map(p=>{
    const x=p[0]-center[0],y=p[2]-center[2],z=p[1]-center[1];
    const xr=ca*x+sa*y,yr=-sa*x+ca*y;
    return [xr,ce*z-se*yr,ce*xr+se*z];
  });
}

function fitBounds(jointsArr){
  let minX=1e9,minY=1e9,maxX=-1e9,maxY=-1e9;
  const step=Math.max(1,Math.floor(jointsArr.length/80));
  for(let f=0;f<jointsArr.length;f+=step)
    for(const p of projPts(jointsArr[f],false)){
      minX=Math.min(minX,p[0]);maxX=Math.max(maxX,p[0]);
      minY=Math.min(minY,p[1]);maxY=Math.max(maxY,p[1]);
    }
  if(maxX-minX<.01){minX-=1;maxX+=1;}if(maxY-minY<.01){minY-=1;maxY+=1;}
  return {minX,maxX,minY,maxY};
}

function drawCanvas(canvasId,jointsArr,frame,fit,isEditRegion){
  if(!jointsArr)return;
  const canvas=el(canvasId); if(!canvas)return;
  const rect=canvas.getBoundingClientRect();
  const dpr=window.devicePixelRatio||1;
  canvas.width=Math.max(1,Math.floor(rect.width*dpr));
  canvas.height=Math.max(1,Math.floor(rect.height*dpr));
  const ctx=canvas.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,rect.width,rect.height);
  const f=Math.min(frame,jointsArr.length-1); if(f<0)return;
  const follow=el('follow').checked;
  const pts=projPts(jointsArr[f],follow);
  const pad=36,sx=(rect.width-pad*2)/(fit.maxX-fit.minX),sy=(rect.height-pad*2)/(fit.maxY-fit.minY);
  const scale=Math.max(30,Math.min(sx,sy));
  const cx=rect.width/2-(fit.minX+fit.maxX)*0.5*scale;
  const cy=rect.height/2+(fit.minY+fit.maxY)*0.5*scale;
  const P=p=>[cx+p[0]*scale,cy-p[1]*scale];
  if(isEditRegion){ctx.fillStyle='rgba(142,68,173,.06)';ctx.fillRect(0,0,rect.width,rect.height);}
  ctx.fillStyle='rgba(96,96,96,.10)';ctx.strokeStyle='rgba(96,96,96,.16)';ctx.lineWidth=1;
  ctx.beginPath();ctx.ellipse(rect.width*.52,rect.height*.68,rect.width*.33,rect.height*.09,-0.10,0,Math.PI*2);
  ctx.fill();ctx.stroke();
  ctx.strokeStyle='rgba(212,81,19,.32)';ctx.lineWidth=1.5;
  ctx.beginPath();
  const stride=Math.max(1,Math.floor(jointsArr.length/120));
  for(let i=0;i<jointsArr.length;i+=stride){
    const q=P(projPts(jointsArr[i],follow)[0]);
    if(i===0)ctx.moveTo(q[0],q[1]);else ctx.lineTo(q[0],q[1]);
  }
  ctx.stroke();
  CHAINS.forEach((chain,i)=>{
    ctx.strokeStyle=BONE_COLORS[i];ctx.lineWidth=3.5;ctx.lineCap='round';ctx.lineJoin='round';
    ctx.beginPath();
    chain.forEach((jid,j)=>{const q=P(pts[jid]);if(j===0)ctx.moveTo(q[0],q[1]);else ctx.lineTo(q[0],q[1]);});
    ctx.stroke();
  });
  pts.forEach((p,jid)=>{
    const q=P(p);ctx.beginPath();
    ctx.fillStyle=jid===0?'#d45113':'#18211f';
    ctx.arc(q[0],q[1],jid===0?4.5:2.5,0,Math.PI*2);ctx.fill();
  });
}

function drawRegionBar(barId,T,A_start,A_end_new){
  const bar=el(barId);if(!bar||!T)return;
  const pct=f=>(f/T*100).toFixed(2)+'%';
  bar.style.background=`linear-gradient(to right,
    rgba(24,33,31,.10) 0%,rgba(24,33,31,.10) ${pct(A_start)},
    rgba(212,81,19,.40) ${pct(A_start)},rgba(212,81,19,.40) ${pct(A_end_new)},
    rgba(24,33,31,.10) ${pct(A_end_new)},rgba(24,33,31,.10) 100%)`;
}

function drawAll(){
  if(!state.pair)return;
  const p=state.pair; const f=state.frame;
  const follow=el('follow').checked;
  const fitOrig=fitBounds(p.joints_orig);
  const fitFs  =p.joints_fs  ?fitBounds(p.joints_fs)  :fitOrig;
  const fitEc  =p.joints_ec  ?fitBounds(p.joints_ec)  :fitOrig;
  const fitCtx =p.joints_ctx ?fitBounds(p.joints_ctx) :fitOrig;
  drawCanvas('c_orig',p.joints_orig,f,fitOrig,f>=p.A_start&&f<p.A_end);
  drawCanvas('c_fs',  p.joints_fs,  f,fitFs,  f>=p.A_start&&f<p.A_end_fs);
  drawCanvas('c_ec',  p.joints_ec,  f,fitEc,  f>=p.A_start&&f<p.A_end_ec);
  drawCanvas('c_ctx', p.joints_ctx, f,fitCtx, f>=p.A_start&&f<p.A_end_ctx);
  drawRegionBar('rb_orig',p.joints_orig.length,p.A_start,p.A_end);
  drawRegionBar('rb_fs',  p.T_fs, p.A_start,p.A_end_fs);
  drawRegionBar('rb_ec',  p.T_ec, p.A_start,p.A_end_ec);
  drawRegionBar('rb_ctx', p.T_ctx,p.A_start,p.A_end_ctx);
}

function loop(ts){
  if(state.playing&&state.pair){
    const fps=Math.max(1,Math.min(90,Number(el('fps').value)||30));
    if(!state.lastTs)state.lastTs=ts;
    state.accum+=ts-state.lastTs;state.lastTs=ts;
    const step=1000/fps;
    while(state.accum>=step){
      const maxT=Math.max(state.pair.joints_orig.length,state.pair.T_fs||0,state.pair.T_ec||0,state.pair.T_ctx||0);
      state.frame=(state.frame+1)%maxT; state.accum-=step;
    }
    el('frameSlider').value=state.frame; drawAll();
  }else{state.lastTs=ts;}
  requestAnimationFrame(loop);
}

el('playBtn').onclick=()=>{state.playing=!state.playing;el('playBtn').textContent=state.playing?'Pause':'Play';};
el('frameSlider').oninput=()=>{state.frame=Number(el('frameSlider').value);drawAll();};
el('follow').onchange=drawAll;
window.addEventListener('resize',drawAll);
window.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT')return;
  if(e.code==='Space'){e.preventDefault();el('playBtn').click();}
  if(e.key==='ArrowRight'&&state.pair){
    const maxT=Math.max(state.pair.joints_orig.length,state.pair.T_fs||0,state.pair.T_ec||0,state.pair.T_ctx||0);
    state.frame=(state.frame+1)%maxT;el('frameSlider').value=state.frame;drawAll();
  }
  if(e.key==='ArrowLeft'&&state.pair){
    const maxT=Math.max(state.pair.joints_orig.length,state.pair.T_fs||0,state.pair.T_ec||0,state.pair.T_ctx||0);
    state.frame=(state.frame-1+maxT)%maxT;el('frameSlider').value=state.frame;drawAll();
  }
});

init().catch(err=>{document.body.innerHTML='<pre style="padding:30px">'+esc(String(err.stack||err))+'</pre>';});
</script>
</body>
</html>"""


def main():
    """Parse viewer paths, build the edit bank, and serve until interrupted."""
    p = argparse.ArgumentParser()
    p.add_argument("--pairs-json",  required=True)
    p.add_argument("--fs-dir",      default="")
    p.add_argument("--ec-dir",      default="")
    p.add_argument("--ctx-dir",     default="")
    p.add_argument("--motion-dir",  required=True)
    p.add_argument("--port",        type=int, default=8766)
    p.add_argument("--host",        default="127.0.0.1")
    args = p.parse_args()

    def _dir(s): return Path(s).resolve() if s else None

    bank = EditBank(
        pairs_path = Path(args.pairs_json).resolve(),
        motion_dir = Path(args.motion_dir).resolve(),
        fs_dir  = _dir(args.fs_dir),
        ec_dir  = _dir(args.ec_dir),
        ctx_dir = _dir(args.ctx_dir),
    )
    Handler.bank = bank

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[viz] {len(bank.rows)} pairs ready")
    print(f"[viz] http://{args.host}:{args.port}")
    print(f"[viz] SSH forwarding: ssh -L {args.port}:localhost:{args.port} <cluster>")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[viz] stopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
