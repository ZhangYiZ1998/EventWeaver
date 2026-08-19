"""Run the legacy single-event duration predictor on JSON records.

Inputs: a model config, checkpoint, and JSON list (or ``{"records": [...]}``) whose rows
contain an ``event`` mapping. The configured training cache supplies median verb priors.
Outputs: a JSON list with deterministic predicted durations in raw frames, prior values,
and copied identity/event fields. The released configs use 30 fps.

Example:
    python common/event_processing/trainfile/infer/infer_event_dura_predictor.py \
        --cfg common/event_processing/configs/legacy/event_dura.yaml \
        --ckpt /path/to/model.ckpt --input_json /path/to/events.json \
        --out_json /path/to/predictions.json
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from common.datautil import get_config
from newproj.models.event_dura_predictor import (
    EventDuraPredictor,
    build_event_duration_prior_stats,
    collate_event_dura_records,
    resolve_verb_prior_log_dura,
)


def parse_args():
    parser = argparse.ArgumentParser('Inference for event->dura predictor')
    parser.add_argument('--cfg', type=str, default='newproj/configs/legacy/event_dura.yaml')
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--input_json', type=str, required=True)
    parser.add_argument('--out_json', type=str, default='checkpoints/newproj/event_dura_predictor/predictions.json')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max_records', type=int, default=-1)
    parser.add_argument('--sample', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def _strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not any(k.startswith('module.') for k in state_dict.keys()):
        return state_dict
    return {k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()}


def load_model(cfg, ckpt_path: str, device: torch.device) -> EventDuraPredictor:
    """Construct the predictor and permissively restore a checkpoint.

    Raw state dictionaries and Lightning ``state_dict`` payloads are accepted; optional
    ``module.`` and ``model.`` prefixes are removed. Loading uses ``strict=False`` and only
    prints missing/unexpected counts, so callers must ensure the checkpoint matches the
    requested config.
    """
    model = EventDuraPredictor(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    raw = ckpt.get('state_dict', ckpt)
    if not isinstance(raw, dict):
        raise ValueError(f'Invalid checkpoint format: {ckpt_path}')
    raw = _strip_module_prefix(raw)
    model_state = {k[len('model.'):]: v for k, v in raw.items() if k.startswith('model.')}
    if not model_state:
        model_state = raw
    missing, unexpected = model.load_state_dict(model_state, strict=False)
    print(f'[event-dura] checkpoint load: loaded={len(model_state)} missing={len(missing)} unexpected={len(unexpected)}')
    model.eval()
    return model


def _load_records(path: str, max_records: int, prior_stats: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Load eligible event rows and attach natural-log per-verb frame priors."""
    with open(path, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    if isinstance(payload, dict) and 'records' in payload:
        records = list(payload['records'])
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError('input_json must be a list of records or {"records": [...]}')
    out = []
    for rec in records:
        if 'event' not in rec:
            continue
        verb = str((rec['event'] or {}).get('verb', '')).strip().lower()
        out.append({
            'name': rec.get('name', ''),
            'source_line_idx': rec.get('source_line_idx', -1),
            'caption': rec.get('caption', ''),
            'event': rec['event'],
            'verb': verb,
            'event_dura': float(rec.get('event_dura', 1.0)),
            'verb_prior_log_dura': float(resolve_verb_prior_log_dura(prior_stats, verb)),
        })
        if max_records > 0 and len(out) >= max_records:
            break
    return out


if __name__ == '__main__':
    args = parse_args()
    cfg = get_config(args.cfg)
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(args.ckpt)
    if not os.path.exists(args.input_json):
        raise FileNotFoundError(args.input_json)
    parent = os.path.dirname(args.out_json)
    if parent:
        os.makedirs(parent, exist_ok=True)

    torch.manual_seed(int(args.seed))
    device = torch.device(args.device)
    model = load_model(cfg, args.ckpt, device)
    prior_stats = build_event_duration_prior_stats(str(cfg.DATA.TRAIN_CACHE))
    records = _load_records(args.input_json, int(args.max_records), prior_stats)
    outputs: List[Dict[str, Any]] = []
    for rec in records:
        batch = collate_event_dura_records(
            [rec],
            verb_to_idx=model.verb_to_idx,
            unk_verb_idx=model.unk_verb_idx,
        )
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.no_grad():
            out = model(batch)
        mu = out['event_log_dura_mu'][0]
        delta = out['event_log_dura_delta'][0]
        prior_log = out['verb_prior_log_dura'][0]
        outputs.append({
            'name': rec.get('name', ''),
            'source_line_idx': rec.get('source_line_idx', -1),
            'caption': rec.get('caption', ''),
            'event': rec['event'],
            'verb': rec.get('verb', ''),
            'pred_event_dura': float(torch.exp(mu).item()),
            'pred_event_dura_mu': float(torch.exp(mu).item()),
            'pred_event_dura_prior': float(torch.exp(prior_log).item()),
            'pred_event_log_delta': float(delta.item()),
            'sampled': False,
            'sampling_supported': False,
            'temperature': float(args.temperature),
        })
    with open(args.out_json, 'w', encoding='utf-8') as f:
        json.dump(outputs, f, ensure_ascii=True, indent=2)
    print(f'[event-dura] saved: {args.out_json}')
