#!/usr/bin/env python3
"""Measure an EXP3/EXP4 ground-truth retrieval upper bound.

This entry point builds one deterministic set of GT query pairs and evaluates it
with the sampled-pool protocol from ``eval_per_sample_retrieval.py``. EXP4 uses
``dst_motion_id`` cropped to ``seg_b`` and pairs it with ``local_text_b`` (or
``verb_b``). EXP3 uses ``motion_id`` cropped to the union of ``lower.seg`` and
``upper.seg`` and pairs it with parallel-event text. Crops follow the package's
current Python-exclusive end behavior even though cache producers model stored
segment ends as inclusive.

Inputs:
    ``--meta_json`` is an EXP4 pair list or an EXP3 pair list/``{"pairs": ...}``
    mapping. Optional ``--ref_npz`` filters EXP3 records to keys present in that
    NPZ. Source ``single_motion/<name>.npy`` files are float-like motion16 arrays
    of shape ``[T, >=22, >=16]``. ``--gt_embed_npz`` supplies float32
    ``[N, 512]`` GT motion distractors and must have been built with the same
    evaluator checkpoint/configuration selected here; compatibility is not
    checked.

Metrics and output:
    Every source crop is converted to normalized ALIGN_START CUSTOM138 and
    encoded with its paired text. A local RNG seeded by ``--seed`` constructs one
    sampled distractor pool per pair. MMDist is lower-is-better Euclidean paired
    distance; R@1/2/3 are higher-is-better hit rates. ``--out_json`` stores
    ``mode``, ``eval_target=gt``, pool size, seed, sample count, and the four
    scalar metrics. No across-run variance is computed.

Example:
    python event138_eval_pkg/scripts/eval_gt_retrieval.py --mode exp4_edit \
        --meta_json metadata/edit_pairs.json \
        --gt_embed_npz checkpoints/event138_cache/gt_test_embed.npz \
        --out_json results/exp4_gt_retrieval.json
"""
import json, sys, argparse
from pathlib import Path
import numpy as np, torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/"lib"))
ROOT=HERE.parent.parent.parent  # paper_code_release/ (HERE = datasets/event138_eval_pkg/scripts/)
sys.path.insert(0,str(ROOT/"datasets"))
from eval_per_sample_retrieval import (load_model,load_normalizer,load_gt_pool,
    encode_motions,encode_texts,per_sample_retrieval,arr_to_feat138,_default_ckpt,_default_cfg)
from event_data_utils import load_motion_crop
SM_ROOT=ROOT/"datasets/HumanML3D/single_motion"
DATASETS_ROOT=ROOT/"datasets"

def gt_specs_exp4(meta):
    """Build EXP4 GT crop/text specifications from edit-pair metadata.

    Args:
        meta: Path to a JSON list. Each record requires ``dst_motion_id`` and a
            two-endpoint ``seg_b`` and may provide ``local_text_b``/``verb_b``.

    Returns:
        List of ``{"name": str, "seg": [start, end], "text": str}`` mappings
        in metadata order.
    """
    pairs=json.loads(Path(meta).read_text())
    out=[]
    for p in pairs:
        out.append({"name":str(p["dst_motion_id"]),"seg":[int(p["seg_b"][0]),int(p["seg_b"][1])],
                    "text":str(p.get("local_text_b") or p.get("verb_b",""))})
    return out

def gt_specs_exp3val(meta,ref_npz):
    """Build union-window EXP3 GT specifications, optionally key-filtered.

    Args:
        meta: JSON list, or mapping with a ``pairs`` list. Records require
            ``motion_id``, ``lower.seg``, and ``upper.seg`` and may provide
            ``parallel_local_text``/``parallel_caption``.
        ref_npz: Optional NPZ path. When present, retain only records whose
            ``<motion_id>::txt00`` key occurs among its members.

    Returns:
        List of ``name``, union ``seg=[min(starts), max(ends)]``, and ``text``
        mappings in metadata order.
    """
    lib=json.loads(Path(meta).read_text())
    pairs=lib.get("pairs",lib) if isinstance(lib,dict) else lib
    ref=set(np.load(ref_npz).files) if ref_npz else None
    out=[]
    for p in pairs:
        mid=str(p["motion_id"]); key="%s::txt00"%mid
        if ref is not None and key not in ref: continue
        lo=p["lower"]["seg"]; up=p["upper"]["seg"]
        seg=[int(min(lo[0],up[0])),int(max(lo[1],up[1]))]
        text=str(p.get("parallel_local_text") or p.get("parallel_caption",""))
        out.append({"name":mid,"seg":seg,"text":text})
    return out

def main():
    """Encode GT crop/text pairs, evaluate sampled retrieval, and write JSON.

    Raises:
        FileNotFoundError: If metadata, optional reference NPZ, source motion,
            evaluator assets, statistics, or GT cache are unavailable.
        ValueError: If source motion violates its format contract or an encoded
            input is empty.
    """
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",required=True,choices=["exp4_edit","exp3_val"])
    ap.add_argument("--meta_json",required=True)
    ap.add_argument("--gt_embed_npz",required=True)
    ap.add_argument("--out_json",required=True)
    ap.add_argument("--ref_npz",default=None)
    ap.add_argument("--pool_size",type=int,default=64)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--batch_size",type=int,default=32)
    ap.add_argument("--device",default="auto",choices=["auto","cpu","cuda"])
    a=ap.parse_args()
    dev=("cuda" if torch.cuda.is_available() else "cpu") if a.device=="auto" else a.device
    specs=gt_specs_exp4(a.meta_json) if a.mode=="exp4_edit" else gt_specs_exp3val(a.meta_json,a.ref_npz)
    print("[gt] mode=%s specs=%d"%(a.mode,len(specs)),flush=True)
    model,rep=load_model(Path(str(_default_ckpt())),Path(str(_default_cfg())),dev)
    normalizer=load_normalizer(DATASETS_ROOT)
    _,gt_pool=load_gt_pool(Path(a.gt_embed_npz))
    print("[gt] pool=%d"%gt_pool.shape[0],flush=True)
    feats=[]; texts=[]
    for s in specs:
        m16=load_motion_crop(s["name"],s["seg"],SM_ROOT)  # (T,22,16)
        # The shared converter accepts motion16 directly as [T, 22, >=12].
        f=arr_to_feat138(np.asarray(m16),s["name"],DATASETS_ROOT,normalizer)
        feats.append(f); texts.append(s["text"])
    gm=encode_motions(model,feats,a.batch_size,dev)
    gt=encode_texts(model,texts,dev)
    res=per_sample_retrieval(gen_text_emb=gt,gen_motion_emb=gm,gt_motion_emb=gt_pool,pool_size=a.pool_size,seed=a.seed)
    print("[GT] MM=%.4f R@1=%.4f R@2=%.4f R@3=%.4f n=%d"%(res["mm_dist"],res["R1"],res["R2"],res["R3"],res["n"]),flush=True)
    out={"mode":a.mode,"eval_target":"gt","pool_size":a.pool_size,"seed":a.seed,"n_samples":res["n"],
         "mm_dist":res["mm_dist"],"R1":res["R1"],"R2":res["R2"],"R3":res["R3"]}
    Path(a.out_json).write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print("[GT] saved -> %s"%a.out_json,flush=True)

if __name__=="__main__": main()
