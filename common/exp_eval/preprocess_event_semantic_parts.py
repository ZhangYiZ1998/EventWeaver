#!/usr/bin/env python3
"""Add text-derived semantic-part labels to motion-event cache records.

This preprocessing entry point enriches the train/validation/test event caches
used by the EXP3 real-fragment pairing stage. It parses each event's local text,
falls back to the enclosing caption when local text is empty, and writes a new
cache without modifying the source file.

Inputs:
    `motion_event_cache_<split>.json` under
    `datasets/animation/newproj/motion_event_cache_raw30_v3`. The top-level
    object must contain an `items` mapping; each item may contain
    `event.local_text` and `caption` in addition to the existing cache schema.
Outputs:
    `motion_event_cache_<split>_sempart.json` in the same directory. Existing
    top-level metadata is preserved, and every selected item gains
    `semantic_part`: the parser's `target_key` string (for example `lhand`,
    `rhand`, `both_hands`, `lleg`, `rleg`, or `both_legs`), or JSON
    `null` when no semantic target is recognized. With `--limit`, only the
    first requested items are copied to the output cache. Existing `seg` and
    `core_seg` values remain inclusive raw 30-fps endpoints and are not modified.

Example:
    python common/exp_eval/preprocess_event_semantic_parts.py \\
        --splits train,val,test --limit 0
"""
import json, sys, time
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parent.parent.parent  # paper_code_release/
sys.path.insert(0, str(ROOT / "motionlab")); sys.path.insert(0, str(ROOT / "common")); sys.path.insert(0, str(ROOT / "datasets"))
from event_processing.trainfile.tools.export_judge_partmatch_fulltest_events import _extended_target_from_local_text as parse_part
CACHE = ROOT / "datasets/animation/newproj/motion_event_cache_raw30_v3"
def local_text_of(ev):
    """Select the text used for semantic-part parsing.

    Args:
        ev: Event-cache item mapping. `event` may be absent or null.

    Returns:
        Stripped `event.local_text` when nonempty, otherwise the stripped
        top-level `caption`; missing values yield an empty string.
    """
    e = ev.get("event", {}) or {}
    return (e.get("local_text") or "").strip() or (ev.get("caption") or "").strip()
def process(split, limit=None):
    """Enrich one cache split with semantic-part labels and write a sibling JSON.

    Args:
        split: Cache split suffix, normally `"train"`, `"val"`, or
            `"test"`.
        limit: Optional maximum number of insertion-ordered items to process.
            `None` or zero processes the full split.

    Returns:
        None. Writes `motion_event_cache_<split>_sempart.json` with a top-level
        `items` mapping and all non-`items` metadata copied from the source.

    Raises:
        OSError: If the source cache cannot be read or the output cannot be written.
        json.JSONDecodeError: If the source is not valid JSON.

    Notes:
        Parser exceptions are intentionally converted to `semantic_part=null`
        so a malformed description does not abort preprocessing of the split.
    """
    f = CACHE / ("motion_event_cache_%s.json" % split)
    data = json.loads(f.read_text()); items = data.get("items", {})
    keys = list(items.keys())
    if limit: keys = keys[:limit]
    t0=time.time(); dist=Counter(); n_part=0
    for k in keys:
        ev=items[k]; lt=local_text_of(ev); tk=None
        if lt:
            try:
                r=parse_part(lt); tk=r.get("target_key") if isinstance(r,dict) else r
            except Exception: tk=None
        ev["semantic_part"]=tk; dist[tk]+=1
        if tk: n_part+=1
    out={"items":{k:items[k] for k in keys}}
    for mk in data:
        if mk!="items": out[mk]=data[mk]
    outf=CACHE/("motion_event_cache_%s_sempart.json"%split)
    outf.write_text(json.dumps(out,ensure_ascii=False))
    print("[%s] n=%d with_part=%d dist=%s took=%.1fs -> %s"%(split,len(keys),n_part,dict(dist),time.time()-t0,outf.name),flush=True)
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--splits",default="train,val,test"); ap.add_argument("--limit",type=int,default=0)
    a=ap.parse_args()
    for sp in a.splits.split(","): process(sp,limit=(a.limit or None))
