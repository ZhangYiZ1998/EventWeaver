from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn


class AB(nn.Module):
    def __init__(self, r: int, d_in: int, d_out: int, init_scale: float = 0.02):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(r, d_in))
        self.B = nn.Parameter(torch.zeros(d_out, r))
        if init_scale > 0:
            nn.init.normal_(self.A, std=init_scale)
        nn.init.zeros_(self.B)


def _normalize_unique_verbs(verbs: Iterable[str]):
    normalized_verbs = []
    for verb in verbs:
        verb_str = str(verb).strip()
        if verb_str and verb_str not in normalized_verbs:
            normalized_verbs.append(verb_str)
    return normalized_verbs


class MotionVerbLoRAModule(nn.Module):
    def __init__(self, act: str, n_layers: int, d_model: int, r: int, init_scale: float = 0.02):
        super().__init__()
        self.act = str(act)
        self.n_layers = int(n_layers)
        self.d_model = int(d_model)
        self.r = int(r)
        self.layer_params = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "q": AB(r=r, d_in=d_model, d_out=d_model, init_scale=init_scale),
                        "k": AB(r=r, d_in=d_model, d_out=d_model, init_scale=init_scale),
                        "v": AB(r=r, d_in=d_model, d_out=d_model, init_scale=init_scale),
                    }
                )
                for _ in range(n_layers)
            ]
        )

    def get_lora_per_layer(self, layer_idx: int):
        return self.layer_params[layer_idx]


class MotionVerbLoRABank(nn.Module):
    def __init__(self, verbs: Iterable[str], n_layers: int, d_model: int, r: int, init_scale: float = 0.02):
        super().__init__()
        self.n_layers = int(n_layers)
        self.d_model = int(d_model)
        self.r = int(r)
        self.moduleDic = nn.ModuleDict()
        self.ensure_verbs(verbs, init_scale=init_scale)

    def ensure_verbs(self, verbs: Iterable[str], init_scale: float = 0.02):
        added_verbs = []
        for verb in _normalize_unique_verbs(verbs):
            if verb in self.moduleDic:
                continue
            self.moduleDic[verb] = MotionVerbLoRAModule(
                act=verb,
                n_layers=self.n_layers,
                d_model=self.d_model,
                r=self.r,
                init_scale=init_scale,
            )
            added_verbs.append(verb)
        if not self.moduleDic:
            raise ValueError("MotionVerbLoRABank requires at least one verb.")
        return added_verbs

    def get_lora_per_layer(self, verb: str | None, layer_idx: int):
        if verb is None:
            return None
        verb_key = str(verb).strip()
        if not verb_key or verb_key not in self.moduleDic:
            return None
        return self.moduleDic[verb_key].get_lora_per_layer(layer_idx)

    def get_batched_lora_per_layer(self, verbs: Iterable[str], layer_idx: int):
        layer_modules = []
        for verb in verbs:
            verb_key = str(verb).strip()
            if not verb_key:
                raise ValueError("Batched verb LoRA routing requires non-empty verb labels.")
            if verb_key not in self.moduleDic:
                raise KeyError(f"Verb '{verb_key}' is missing from the LoRA bank.")
            layer_modules.append(self.moduleDic[verb_key].get_lora_per_layer(layer_idx))

        if not layer_modules:
            return None

        return {
            proj_name: {
                "A": torch.stack([layer_module[proj_name].A for layer_module in layer_modules], dim=0),
                "B": torch.stack([layer_module[proj_name].B for layer_module in layer_modules], dim=0),
            }
            for proj_name in ["q", "k", "v"]
        }

    def get_batched_lora_per_layer_nullable(self, verbs: Iterable[str | None], layer_idx: int):
        """
        Like get_batched_lora_per_layer but allows None / empty-string entries.
        Batch elements with no verb get zero-delta LoRA weights so their gradients
        do not affect any LoRA module.  Returns None if ALL entries are null.
        """
        verbs_list = list(verbs)
        layer_modules = []
        has_any = False

        for verb in verbs_list:
            verb_key = "" if verb is None else str(verb).strip()
            if verb_key and verb_key in self.moduleDic:
                layer_modules.append(self.moduleDic[verb_key].get_lora_per_layer(layer_idx))
                has_any = True
            else:
                layer_modules.append(None)

        if not has_any:
            return None

        ref_module = next(m for m in layer_modules if m is not None)
        r = ref_module["q"].A.shape[0]
        d_in = ref_module["q"].A.shape[1]
        d_out = ref_module["q"].B.shape[0]
        ref_device = ref_module["q"].A.device
        ref_dtype = ref_module["q"].A.dtype

        result = {}
        for proj_name in ["q", "k", "v"]:
            A_tensors, B_tensors = [], []
            for m in layer_modules:
                if m is not None:
                    A_tensors.append(m[proj_name].A)
                    B_tensors.append(m[proj_name].B)
                else:
                    A_tensors.append(torch.zeros(r, d_in, device=ref_device, dtype=ref_dtype))
                    B_tensors.append(torch.zeros(d_out, r, device=ref_device, dtype=ref_dtype))
            result[proj_name] = {
                "A": torch.stack(A_tensors, dim=0),
                "B": torch.stack(B_tensors, dim=0),
            }
        return result


def apply_lora_linear(hidden_states: torch.Tensor, linear: nn.Linear, lora_module: AB | None, scale: float = 1.0):
    base = linear(hidden_states)
    if lora_module is None or scale == 0.0:
        return base
    if isinstance(lora_module, dict):
        if "A" not in lora_module or "B" not in lora_module:
            raise KeyError("Batched LoRA modules must provide 'A' and 'B' tensors.")
        lora_a = lora_module["A"]
        lora_b = lora_module["B"]
        if lora_a.dim() != 3 or lora_b.dim() != 3:
            raise ValueError("Batched LoRA tensors must have shape [B, R, D] and [B, D, R].")
        if lora_a.shape[0] != hidden_states.shape[0] or lora_b.shape[0] != hidden_states.shape[0]:
            raise ValueError(
                f"Batched LoRA tensors expect batch size {hidden_states.shape[0]}, got A={tuple(lora_a.shape)} B={tuple(lora_b.shape)}"
            )
        lora_hidden = torch.einsum("btd,brd->btr", hidden_states.to(dtype=lora_a.dtype), lora_a)
        lora_delta = torch.einsum("btr,bdr->btd", lora_hidden, lora_b).to(dtype=base.dtype)
        return base + (float(scale) * lora_delta)
    lora_hidden = F.linear(hidden_states.to(dtype=lora_module.A.dtype), lora_module.A)
    lora_delta = F.linear(lora_hidden, lora_module.B).to(dtype=base.dtype)
    return base + (float(scale) * lora_delta)


def apply_multievent_lora_linear(
    hidden_states: torch.Tensor,
    linear: nn.Linear,
    segment_loras: list,
    proj_key: str,
    scale: float = 1.0,
) -> torch.Tensor:
    """
    Apply per-segment LoRA to a concatenated multi-event motion tensor.

    hidden_states: [B, M_total, D_in] — concatenated motion tokens for all events.
    segment_loras: list of (seg_start, seg_end, event_lora_or_None), one per event.
        event_lora format: {"q": {"A":[B,R,D],"B":[B,D,R]}, "k":..., "v":...}
        A None entry means no LoRA for that event.
    proj_key: "q", "k", or "v".
    scale: LoRA scale factor.

    Returns [B, M_total, D_out].  Events without LoRA pass through the base linear.
    """
    base = linear(hidden_states)
    if scale == 0.0 or not segment_loras:
        return base

    delta = torch.zeros_like(base)
    for (seg_start, seg_end, event_lora) in segment_loras:
        if event_lora is None or proj_key not in event_lora:
            continue
        proj_lora = event_lora[proj_key]
        h_seg = hidden_states[:, seg_start:seg_end, :]
        lora_a = proj_lora["A"]
        lora_b = proj_lora["B"]
        lora_h = torch.einsum("btd,brd->btr", h_seg.to(dtype=lora_a.dtype), lora_a)
        seg_delta = torch.einsum("btr,bdr->btd", lora_h, lora_b).to(dtype=base.dtype)
        delta[:, seg_start:seg_end, :] = delta[:, seg_start:seg_end, :] + seg_delta

    return base + scale * delta