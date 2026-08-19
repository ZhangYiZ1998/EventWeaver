"""Predict total 30-fps motion duration for caption records in JSONL.

Inputs: a model config/checkpoint and JSONL rows containing nonempty ``caption`` fields.
Outputs: a JSON list containing sampled or mean duration in frames, mean duration, log of
the predicted log-space sigma, and copied identity fields.

Example:
    python common/event_processing/trainfile/infer/infer_text_total_dura_predictor.py \
        --cfg common/event_processing/configs/text_total_dura_raw30.yaml \
        --ckpt /path/to/model.ckpt --input_jsonl /path/to/records.jsonl \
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
from newproj.models.text_total_dura_predictor import TextTotalDuraPredictor, collate_fn


def parse_args():
    parser = argparse.ArgumentParser('Inference for text->total_dura predictor')
    parser.add_argument('--cfg', type=str, default='newproj/configs/text_total_dura_raw30.yaml')
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--input_jsonl', type=str, required=True)
    parser.add_argument('--out_json', type=str, default='checkpoints/newproj/text_total_dura_predictor/predictions.json')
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


def load_model(cfg, ckpt_path: str, device: torch.device) -> TextTotalDuraPredictor:
    """Construct the predictor and permissively restore a checkpoint.

    Raw state dictionaries and Lightning ``state_dict`` payloads are accepted; optional
    ``module.`` and ``model.`` prefixes are removed. Loading uses ``strict=False`` and only
    prints missing/unexpected counts, so callers must ensure the checkpoint matches the
    requested config.
    """
    model = TextTotalDuraPredictor(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    raw = ckpt.get('state_dict', ckpt)
    if not isinstance(raw, dict):
        raise ValueError(f'Invalid checkpoint format: {ckpt_path}')
    raw = _strip_module_prefix(raw)
    model_state = {k[len('model.'):]: v for k, v in raw.items() if k.startswith('model.')}
    if not model_state:
        model_state = raw
    missing, unexpected = model.load_state_dict(model_state, strict=False)
    print(f'[text-total-dura] checkpoint load: loaded={len(model_state)} missing={len(missing)} unexpected={len(unexpected)}')
    model.eval()
    return model


def _load_records(path: str, max_records: int) -> List[Dict[str, Any]]:
    """Read up to ``max_records`` nonempty-caption objects from UTF-8 JSONL."""
    records = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not str(rec.get('caption', '')).strip():
                continue
            records.append(rec)
            if max_records > 0 and len(records) >= max_records:
                break
    return records


def _sample_log_dura(mu: torch.Tensor, sigma: torch.Tensor, temperature: float) -> torch.Tensor:
    """Sample ``mu + N(0,1)*sigma*temperature``; nonpositive temperature returns ``mu``."""
    if float(temperature) <= 0.0:
        return mu
    return mu + torch.randn_like(mu) * sigma * float(temperature)


if __name__ == '__main__':
    args = parse_args()
    cfg = get_config(args.cfg)
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(args.ckpt)
    if not os.path.exists(args.input_jsonl):
        raise FileNotFoundError(args.input_jsonl)
    parent = os.path.dirname(args.out_json)
    if parent:
        os.makedirs(parent, exist_ok=True)

    torch.manual_seed(int(args.seed))
    device = torch.device(args.device)
    model = load_model(cfg, args.ckpt, device)
    records = _load_records(args.input_jsonl, int(args.max_records))
    outputs: List[Dict[str, Any]] = []
    for rec in records:
        batch = collate_fn([rec])
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.no_grad():
            out = model(batch)
        mu = out['total_log_dura_mu'][0]
        sigma = out['total_log_dura_sigma'][0]
        chosen = _sample_log_dura(mu, sigma, args.temperature) if args.sample else mu
        outputs.append({
            'name': rec.get('name', ''),
            'source_line_idx': rec.get('source_line_idx', -1),
            'caption': rec.get('caption', ''),
            'pred_total_dura': float(torch.exp(chosen).item()),
            'pred_total_dura_mu': float(torch.exp(mu).item()),
            'pred_total_log_sigma': float(torch.log(sigma).item()),
            'duration_unit': 'frames_30fps',
            'sampled': bool(args.sample),
            'temperature': float(args.temperature),
        })
    with open(args.out_json, 'w', encoding='utf-8') as f:
        json.dump(outputs, f, ensure_ascii=True, indent=2)
    print(f'[text-total-dura] saved: {args.out_json}')
