from __future__ import annotations

import os
import re
import socket
import time

import torch


BASE_MODEL_PREFIXES = (
    "vae.",
    "denoiser.",
    "text_encoder.",
    "style_encoder.",
    "content_encoder.",
)
VERB_LORA_PREFIX = "denoiser.verb_lora_bank."


def is_verb_lora_key(key: str) -> bool:
    return key.startswith(VERB_LORA_PREFIX)


def sanitize_stage2_state_dict(state_dict: dict):
    return {
        key: value
        for key, value in state_dict.items()
        if key.startswith(BASE_MODEL_PREFIXES)
    }


def extract_single_verb_lora_state_dict(state_dict: dict, verb: str):
    verb_prefix = f"{VERB_LORA_PREFIX}moduleDic.{verb}."
    verb_state = {
        key: value
        for key, value in sanitize_stage2_state_dict(state_dict).items()
        if key.startswith(verb_prefix)
    }
    if not verb_state:
        raise RuntimeError(f"No verb LoRA keys found for '{verb}'.")
    return verb_state


def load_base_state_dict(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint format: {ckpt_path}")
    state_dict = ckpt.get("state_dict", ckpt)
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint missing valid state_dict: {ckpt_path}")
    sanitized = sanitize_stage2_state_dict(state_dict)
    return {
        key: value
        for key, value in sanitized.items()
        if not is_verb_lora_key(key)
    }


def atomic_torch_save(obj, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    base_dir = os.path.dirname(path) or "."
    tmp_dir = os.path.join(base_dir, ".atomic_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_name = (
        f"{os.path.basename(path)}.tmp."
        f"{socket.gethostname()}."
        f"{os.getpid()}."
        f"{time.time_ns()}"
    )
    tmp_path = os.path.join(tmp_dir, tmp_name)
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def save_lora_checkpoint_from_merged(merged_path: str, lora_path: str):
    if not os.path.exists(merged_path):
        raise FileNotFoundError(f"Merged checkpoint not found: {merged_path}")
    merged = torch.load(merged_path, map_location="cpu")
    if not isinstance(merged, dict):
        raise ValueError(f"Invalid merged checkpoint format: {merged_path}")
    state_dict = merged.get("state_dict", {})
    if not isinstance(state_dict, dict):
        raise ValueError(f"Merged checkpoint missing state_dict: {merged_path}")
    lora_only = {key: value for key, value in state_dict.items() if is_verb_lora_key(key)}
    payload = {
        "state_dict": lora_only,
        "trained_verbs": list(merged.get("trained_verbs", [])),
        "last_trained_verb": merged.get("last_trained_verb", None),
        "verb_best": dict(merged.get("verb_best", {})) if isinstance(merged.get("verb_best", {}), dict) else {},
        "source_merged_ckpt": merged_path,
        "stage1_ckpt": merged.get("stage1_ckpt", None),
    }
    atomic_torch_save(payload, lora_path)


def merge_single_verb_checkpoint(verb_ckpt_path: str, merged_path: str, verb: str, base_policy: str = "keep_existing"):
    if base_policy not in {"replace", "keep_existing"}:
        raise ValueError(f"Unsupported base_policy: {base_policy}")

    src = torch.load(verb_ckpt_path, map_location="cpu")
    if not isinstance(src, dict):
        raise ValueError(f"Unsupported checkpoint format: {verb_ckpt_path}")
    src_sd = sanitize_stage2_state_dict(src.get("state_dict", src))

    verb_prefix = f"{VERB_LORA_PREFIX}moduleDic.{verb}."
    src_verb_keys = {key: value for key, value in src_sd.items() if key.startswith(verb_prefix)}
    if not src_verb_keys:
        raise RuntimeError(f"No verb LoRA keys found for '{verb}' in {verb_ckpt_path}")

    if os.path.exists(merged_path):
        dst = torch.load(merged_path, map_location="cpu")
        if not isinstance(dst, dict):
            dst = {}
        dst_sd = sanitize_stage2_state_dict(dst.get("state_dict", {}))
    else:
        dst = {}
        dst_sd = {}

    src_base = {key: value for key, value in src_sd.items() if not is_verb_lora_key(key)}
    dst_has_base = any(not is_verb_lora_key(key) for key in dst_sd.keys())
    if base_policy == "replace" or not dst_has_base:
        if not src_base:
            stage1_ckpt = src.get("stage1_ckpt", dst.get("stage1_ckpt", None))
            if not stage1_ckpt:
                raise RuntimeError(
                    f"No base model weights available while merging '{verb}' from {verb_ckpt_path}."
                )
            src_base = load_base_state_dict(stage1_ckpt)
        dst_sd = {key: value for key, value in dst_sd.items() if is_verb_lora_key(key)}
        dst_sd.update(src_base)

    dst_sd = {key: value for key, value in dst_sd.items() if not key.startswith(verb_prefix)}
    dst_sd.update(src_verb_keys)

    merged_trained = []
    for verbs in (dst.get("trained_verbs", []), src.get("trained_verbs", [])):
        if isinstance(verbs, (list, tuple)):
            for item in verbs:
                if item not in merged_trained:
                    merged_trained.append(item)
    if verb not in merged_trained:
        merged_trained.append(verb)

    merged_verb_best = {}
    if isinstance(dst.get("verb_best", {}), dict):
        merged_verb_best.update(dst.get("verb_best", {}))
    if isinstance(src.get("verb_best", {}), dict):
        merged_verb_best.update(src.get("verb_best", {}))

    payload = {
        "state_dict": dst_sd,
        "trained_verbs": merged_trained,
        "last_trained_verb": verb,
        "stage1_ckpt": src.get("stage1_ckpt", dst.get("stage1_ckpt", None)),
        "verb_best": merged_verb_best,
    }
    atomic_torch_save(payload, merged_path)
    return payload


def load_state_dict_and_meta(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint format: {ckpt_path}")

    state_dict = ckpt.get("state_dict", ckpt)
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint missing valid state_dict: {ckpt_path}")

    trained_verbs = ckpt.get("trained_verbs", [])
    if not isinstance(trained_verbs, (list, tuple)):
        trained_verbs = []

    verb_best = ckpt.get("verb_best", {})
    if not isinstance(verb_best, dict):
        verb_best = {}

    state_verbs = sorted(
        {
            match.group(1)
            for key in state_dict.keys()
            for match in [re.match(r"^denoiser\.verb_lora_bank\.moduleDic\.([^.]+)\.", key)]
            if match
        }
    )

    return sanitize_stage2_state_dict(state_dict), list(trained_verbs), dict(verb_best), state_verbs