"""Train and merge the EXP5 stage-2 per-verb LoRA adapters.

This entry point freezes a stage-1 CUSTOM138 Event Baseline, builds one LoRA
adapter for each selected verb, trains adapters sequentially or through a
multi-worker claim loop, and atomically merges completed adapters. Only the
active verb's LoRA parameters remain trainable; the backbone and all other
adapters stay frozen and in evaluation mode.

Inputs:
    MotionLab experiment/assets YAML, a required stage-1 Lightning checkpoint,
    an optional stage-2 merged checkpoint, and per-verb training/LoRA options.
    The configured datamodule supplies normalized float CUSTOM138 motion
    ``[B,T,138]`` (``rot6d[0:132] + root_pos[132:135] + root_vel[135:138]``).

Outputs:
    Per-verb TensorBoard/checkpoint directories, ``verb_{verb}_last.ckpt`` files,
    full ``merged_last.ckpt``, LoRA-only ``lora_merged_last.ckpt``, and optional
    claim-token/registry JSON state. Single-verb checkpoints contain LoRA
    ``state_dict``, trained verb names, the stage-1 path, and validation metadata.

Example:
    python motionlab/train_stage2_verb_lora.py \
        --cfg motionlab/configs/config_rfmotion_custom138_s2_excl10_lora.yaml \
        --cfg_assets motionlab/configs/assets.yaml \
        --stage1_ckpt STAGE1.ckpt --verbs kick,hop,jump --lora_rank 16 \
        --stage2_epochs 1000 --stage2_lr 5e-5 --claim_one --claim_loop
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import socket
import sys
import time
from pathlib import Path
from typing import Optional

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint, RichProgressBar
from torch.optim import AdamW


REPO_ROOT = Path(__file__).resolve().parent
PYOVERLAY_DIR = REPO_ROOT / ".pyoverlay_min"
if PYOVERLAY_DIR.exists() and str(PYOVERLAY_DIR) not in sys.path:
    sys.path.insert(0, str(PYOVERLAY_DIR))

from rfmotion.config import get_module_config
from rfmotion.data.get_data import get_datasets
from rfmotion.models.get_model import get_model
from rfmotion.stage2.verb_lora_utils import (
    atomic_torch_save,
    extract_single_verb_lora_state_dict,
    load_state_dict_and_meta,
    merge_single_verb_checkpoint,
    sanitize_stage2_state_dict,
    save_lora_checkpoint_from_merged,
)


def _parse_args():
    """Parse configs, LoRA hyperparameters, and optional worker-claim settings."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="./configs/config.yaml")
    parser.add_argument("--cfg_assets", type=str, default="./configs/assets.yaml")
    parser.add_argument("--stage1_ckpt", type=str, required=True)
    parser.add_argument("--stage2_init_ckpt", type=str, default="")
    parser.add_argument("--log_dir", type=str, default="")
    parser.add_argument("--verbs", type=str, default="all")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", type=int, nargs="+", default=None)
    parser.add_argument("--nodebug", action="store_true")
    parser.add_argument("--stage2_epochs", type=int, default=None)
    parser.add_argument("--stage2_lr", type=float, default=None)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_init_scale", type=float, default=0.02)
    parser.add_argument("--lora_scale", type=float, default=1.0)
    parser.add_argument("--claim_one", action="store_true")
    parser.add_argument("--claim_loop", action="store_true")
    parser.add_argument("--force_retrain", action="store_true",
                        help="Ignore trained_verbs in merged checkpoint and retrain all requested verbs.")
    parser.add_argument("--worker_id", type=str, default="")
    parser.add_argument("--lock_path", type=str, default="")
    parser.add_argument("--claim_registry", type=str, default="")
    parser.add_argument("--claim_dir", type=str, default="")
    parser.add_argument("--claim_stale_seconds", type=int, default=3600)
    parser.add_argument("--claim_heartbeat_seconds", type=int, default=60)
    return parser.parse_args()


def _load_cfg(args):
    """Merge base, experiment, model, and asset configs for stage-2 training.

    CLI overrides are applied last. Stage-1 resume/pretrained fields are cleared
    because checkpoints are loaded explicitly, preventing a second implicit load.
    Validation defaults to every three epochs when the config leaves it unset.
    """
    cfg_base = OmegaConf.load(str(REPO_ROOT / "configs" / "base.yaml"))
    cfg_exp = OmegaConf.merge(cfg_base, OmegaConf.load(args.cfg))
    cfg_model = get_module_config(cfg_exp.model, cfg_exp.model.target)
    cfg_assets = OmegaConf.load(args.cfg_assets)
    cfg = OmegaConf.merge(cfg_exp, cfg_model, cfg_assets)

    if args.batch_size is not None:
        cfg.TRAIN.BATCH_SIZE = args.batch_size
    if args.device is not None:
        cfg.DEVICE = args.device
    if args.nodebug:
        cfg.DEBUG = False
    if args.stage2_epochs is not None:
        cfg.TRAIN.END_EPOCH = int(args.stage2_epochs)
    if args.stage2_lr is not None:
        cfg.TRAIN.OPTIM.LR = float(args.stage2_lr)

    # Stage2 loads stage1/stage2 checkpoints explicitly; clear any stage1 training
    # resume/pretrained fields carried over from the source config to avoid
    # accidental double-loading or stale checkpoint metadata.
    cfg.TRAIN.RESUME = None
    cfg.TRAIN.PRETRAINED = ""
    if "PRETRAINED_STRICT" in cfg.TRAIN:
        cfg.TRAIN.PRETRAINED_STRICT = False
    if "TEST" in cfg and "CHECKPOINTS" in cfg.TEST:
        cfg.TEST.CHECKPOINTS = ""
    if "DEMO" in cfg and "CHECKPOINTS" in cfg.DEMO:
        cfg.DEMO.CHECKPOINTS = ""

    check_val_every = getattr(cfg.LOGGER, "CHECK_VAL_EVERY_N_EPOCH", None)
    if check_val_every in {None, ""}:
        cfg.LOGGER.CHECK_VAL_EVERY_N_EPOCH = 3
    return cfg


def _normalize_path(path: str):
    return os.path.abspath(os.path.expanduser(path)) if path else ""


def _looks_like_placeholder_path(path: str) -> bool:
    if not path:
        return False
    normalized = str(path).strip()
    placeholder_prefixes = (
        "/path",
        "path/",
        "./path/",
        "../path/",
    )
    if normalized in {"/path", "path", "./path", "../path"}:
        return True
    if normalized.startswith(placeholder_prefixes):
        return True
    return "/path/to/" in normalized


def _validate_user_path_arg(name: str, raw_path: str, *, must_exist: bool = False):
    """Expand one CLI path while rejecting placeholder and optionally missing paths.

    Raises:
        ValueError: If the value still resembles a documentation placeholder.
        FileNotFoundError: If ``must_exist`` is true and the path is absent.
    """
    if not raw_path:
        return ""
    if _looks_like_placeholder_path(raw_path):
        raise ValueError(
            f"{name} still looks like a placeholder path: {raw_path}. Replace it with a real workspace path or omit it."
        )
    normalized = _normalize_path(raw_path)
    if must_exist and not os.path.exists(normalized):
        raise FileNotFoundError(f"{name} does not exist: {normalized}")
    return normalized


def _parse_verbs(csv_verbs: str):
    verbs = [verb.strip() for verb in csv_verbs.split(",") if verb.strip()]
    if not verbs:
        raise ValueError("--verbs is empty")
    return verbs


def _safe_verb_name(verb: str):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(verb))


def _default_worker_id():
    job_id = os.environ.get("SLURM_JOB_ID", "").strip()
    host = socket.gethostname().split(".")[0]
    if job_id:
        return f"{host}-slurm-{job_id}"
    return f"{host}-pid{os.getpid()}"


@contextlib.contextmanager
def _exclusive_lock(lock_path: str):
    """Hold an exclusive advisory file lock for an atomic registry/merge update."""
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_claim_registry(path: str):
    """Load claim JSON or fall back to empty running/history/blocked mappings.

    Malformed, missing, or non-object JSON is treated as an empty registry so a
    worker can continue. The returned mapping always has ``running``, ``history``,
    and ``blocked`` keys.
    """
    if not os.path.exists(path):
        return {"running": {}, "history": [], "blocked": {}}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            obj = json.load(handle)
        if not isinstance(obj, dict):
            return {"running": {}, "history": [], "blocked": {}}
        obj.setdefault("running", {})
        obj.setdefault("history", [])
        obj.setdefault("blocked", {})
        return obj
    except Exception:
        return {"running": {}, "history": [], "blocked": {}}


def _atomic_write_json(path: str, obj):
    """Write JSON through a same-directory temporary file and ``os.replace``."""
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
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=True, indent=2, sort_keys=True)
    os.replace(tmp_path, path)


def _append_claim_history(registry_path: str, lock_path: str, event: dict):
    """Append an event under lock, retaining the latest 50,000 history entries."""
    with _exclusive_lock(lock_path):
        reg = _read_claim_registry(registry_path)
        history = list(reg.get("history", []))
        history.append(event)
        reg["history"] = history[-50000:]
        _atomic_write_json(registry_path, reg)


def _claim_token_path(claim_dir: str, verb: str):
    return os.path.join(claim_dir, f"{_safe_verb_name(verb)}.claim.json")


def _write_claim_token(token_path: str, payload: dict):
    """Atomically write one JSON claim-token mapping via ``os.replace``."""
    os.makedirs(os.path.dirname(token_path) or ".", exist_ok=True)
    tmp_path = f"{token_path}.tmp.{os.getpid()}.{time.time_ns()}"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2, sort_keys=True)
    os.replace(tmp_path, token_path)


def _touch_claim_token(claim_dir: str, verb: str, worker_id: str, extras: Optional[dict] = None):
    """Atomically refresh one verb claim token with worker, Unix time, and status."""
    token_path = _claim_token_path(claim_dir, verb)
    payload = {
        "verb": verb,
        "worker": worker_id,
        "ts": int(time.time()),
    }
    if extras:
        payload.update(extras)
    _write_claim_token(token_path, payload)


def _read_json_silent(path: str):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            obj = json.load(handle)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _claim_token_timestamp(info: dict, token_path: str, now: int):
    timestamp = int(info.get("ts", 0)) if info else 0
    if timestamp > 0:
        return timestamp
    try:
        return int(os.path.getmtime(token_path))
    except OSError:
        return now


def _maybe_remove_stale_claim_token(token_path: str, stale_seconds: int, now: int):
    if not os.path.exists(token_path):
        return False
    info = _read_json_silent(token_path)
    timestamp = _claim_token_timestamp(info, token_path, now)
    if now - timestamp <= stale_seconds:
        return False
    try:
        os.remove(token_path)
        return True
    except OSError:
        return False


def _blocked_verbs_from_registry(registry: dict):
    blocked = set()
    for verb in (registry.get("blocked", {}) or {}).keys():
        if verb:
            blocked.add(str(verb))
    return blocked


def _claim_one_verb(requested_verbs, merged_path: str, registry_path: str, lock_path: str, claim_dir: str, worker_id: str, stale_seconds: int, force_retrain: bool = False, local_exclude=None):
    """Atomically claim the first available requested verb for this worker.

    Completed verbs are read from ``merged_path`` unless ``force_retrain`` is
    true. Registry-blocked, locally excluded, and live-token verbs are skipped;
    tokens older than ``stale_seconds`` are removed. ``O_EXCL`` creation prevents
    two workers from claiming the same verb.

    Returns:
        Claimed verb string, or ``None`` when no requested verb is available.
    """
    now = int(time.time())
    os.makedirs(claim_dir, exist_ok=True)
    registry = _read_claim_registry(registry_path)
    blocked_verbs = _blocked_verbs_from_registry(registry)

    trained_verbs = []
    if os.path.exists(merged_path):
        _, trained_verbs, _, _ = load_state_dict_and_meta(merged_path)
    trained_set = set(trained_verbs) if not force_retrain else set()
    if local_exclude:
        trained_set |= set(local_exclude)

    cleaned = []
    for verb in requested_verbs:
        token_path = _claim_token_path(claim_dir, verb)
        if verb in trained_set or verb in blocked_verbs:
            if os.path.exists(token_path):
                try:
                    os.remove(token_path)
                    cleaned.append(verb)
                except OSError:
                    pass
            continue
        if _maybe_remove_stale_claim_token(token_path, stale_seconds=stale_seconds, now=now):
            cleaned.append(verb)
    if cleaned:
        _append_claim_history(registry_path, lock_path, {"event": "cleanup", "verbs": sorted(set(cleaned)), "ts": now})

    for verb in requested_verbs:
        if verb in trained_set or verb in blocked_verbs:
            continue
        token_path = _claim_token_path(claim_dir, verb)
        payload = {"verb": verb, "worker": worker_id, "ts": now}
        try:
            fd = os.open(token_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            continue
        except OSError:
            continue
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=True, indent=2, sort_keys=True)
        except Exception:
            try:
                os.remove(token_path)
            except OSError:
                pass
            continue
        _append_claim_history(registry_path, lock_path, {"event": "claim", "verb": verb, "worker": worker_id, "ts": now})
        return verb
    return None


def _release_claim(registry_path: str, lock_path: str, claim_dir: str, verb: str, worker_id: str, status: str):
    """Release an owned claim and append its terminal status to registry history.

    ``empty_cached_dataset`` additionally creates a persistent ``blocked`` entry;
    other statuses clear an existing block for the verb.
    """
    now = int(time.time())
    token_path = _claim_token_path(claim_dir, verb)
    owner = _read_json_silent(token_path)
    token_worker = owner.get("worker", None) if isinstance(owner, dict) else None
    if token_worker in (None, worker_id):
        try:
            if os.path.exists(token_path):
                os.remove(token_path)
        except OSError:
            pass
    with _exclusive_lock(lock_path):
        reg = _read_claim_registry(registry_path)
        history = list(reg.get("history", []))
        history.append({"event": "release", "verb": verb, "worker": worker_id, "status": status, "ts": now})
        reg["history"] = history[-50000:]
        blocked = dict(reg.get("blocked", {}) or {})
        if status == "empty_cached_dataset":
            blocked[str(verb)] = {"status": status, "worker": worker_id, "ts": now}
        elif str(verb) in blocked:
            blocked.pop(str(verb), None)
        reg["blocked"] = blocked
        _atomic_write_json(registry_path, reg)


def _release_completed_nonclaim_claim(
    registry_path: str,
    lock_path: str,
    claim_dir: str,
    merged_path: str,
    verb: str,
    worker_id: str,
    stale_seconds: int,
):
    """Clean a stale claim after non-claim training already merged the verb.

    Cleanup occurs only when ``merged_path`` records the verb as trained. A live
    token owned by another worker is preserved; stale or same-worker tokens and
    blocked registry entries are removed under the normal ownership/lock rules.

    Returns:
        ``True`` when a token or blocked entry was removed, otherwise ``False``.
    """
    if not claim_dir or not os.path.exists(merged_path):
        return False

    try:
        _, trained_verbs, _, _ = load_state_dict_and_meta(merged_path)
    except Exception:
        return False
    if verb not in set(trained_verbs):
        return False

    token_path = _claim_token_path(claim_dir, verb)
    token_exists = os.path.exists(token_path)
    owner = _read_json_silent(token_path) if token_exists else {}
    token_worker = str(owner.get("worker", "")).strip() if isinstance(owner, dict) else ""

    now = int(time.time())
    stale_token = False
    if token_exists:
        timestamp = _claim_token_timestamp(owner, token_path, now)
        stale_token = (now - timestamp) > max(int(stale_seconds), 0)
        if token_worker and token_worker != worker_id and not stale_token:
            return False
        try:
            os.remove(token_path)
        except OSError:
            return False

    with _exclusive_lock(lock_path):
        reg = _read_claim_registry(registry_path)
        blocked = dict(reg.get("blocked", {}) or {})
        history = list(reg.get("history", []))

        blocked_entry_removed = blocked.pop(str(verb), None) is not None
        should_record = token_exists or blocked_entry_removed
        if should_record:
            event = {
                "event": "release",
                "verb": verb,
                "worker": worker_id,
                "status": "done_stale_cleanup" if stale_token else "done",
                "ts": now,
            }
            if token_worker and token_worker != worker_id:
                event["claimed_worker"] = token_worker
            history.append(event)
            reg["history"] = history[-50000:]
        reg["blocked"] = blocked
        _atomic_write_json(registry_path, reg)
    return token_exists or blocked_entry_removed


def _get_early_stopping_callback(trainer):
    for callback in trainer.callbacks:
        if isinstance(callback, EarlyStopping):
            return callback
    return None


def _get_best_checkpoint_callback(trainer):
    for callback in trainer.callbacks:
        if isinstance(callback, ModelCheckpoint) and getattr(callback, "monitor", None) == "total/val":
            return callback
    return None


class ClaimHeartbeatCallback(Callback):
    """Refresh a verb claim during fitting so other workers do not reclaim it.

    The effective heartbeat interval is at least five seconds. Tokens record run
    directory, epoch, global step, and lifecycle/exception status when available.
    """
    def __init__(self, claim_dir: str, verb: str, worker_id: str, interval_seconds: int, run_dir: str):
        super().__init__()
        self.claim_dir = claim_dir
        self.verb = verb
        self.worker_id = worker_id
        self.interval_seconds = max(int(interval_seconds), 5)
        self.run_dir = run_dir
        self._last_heartbeat = 0.0

    def _heartbeat(self, trainer=None, status: Optional[str] = None):
        now = time.time()
        if status is None and (now - self._last_heartbeat) < self.interval_seconds:
            return
        extras = {
            "run_dir": self.run_dir,
        }
        if trainer is not None:
            extras["epoch"] = int(getattr(trainer, "current_epoch", 0))
            extras["global_step"] = int(getattr(trainer, "global_step", 0))
        if status is not None:
            extras["status"] = status
        _touch_claim_token(self.claim_dir, self.verb, self.worker_id, extras=extras)
        self._last_heartbeat = now

    def on_fit_start(self, trainer, pl_module):
        self._heartbeat(trainer=trainer, status="fit_start")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._heartbeat(trainer=trainer)

    def on_validation_end(self, trainer, pl_module):
        self._heartbeat(trainer=trainer, status="validation")

    def on_exception(self, trainer, pl_module, exception):
        self._heartbeat(trainer=trainer, status=f"exception:{exception.__class__.__name__}")


class ResumeCheckpointCallback(Callback):
    """Atomically save active-verb LoRA state for interruption recovery.

    The checkpoint schema is ``state_dict`` (only the active adapter),
    ``last_trained_verb``, ``epoch``, and ``global_step``. It is saved every
    ``every_n_epochs`` completed epochs and again on exceptions when possible.
    """
    def __init__(self, save_path: str, every_n_epochs: int = 1, claim_dir: str = "", verb: str = "", worker_id: str = ""):
        super().__init__()
        self.save_path = save_path
        self.every_n_epochs = max(int(every_n_epochs), 1)
        self.claim_dir = claim_dir
        self.verb = verb
        self.worker_id = worker_id

    def _save(self, trainer, status: str):
        os.makedirs(os.path.dirname(self.save_path) or ".", exist_ok=True)
        pl_module = trainer.lightning_module
        payload = {
            "state_dict": extract_single_verb_lora_state_dict(pl_module.state_dict(), self.verb),
            "last_trained_verb": self.verb,
            "epoch": int(getattr(trainer, "current_epoch", 0)),
            "global_step": int(getattr(trainer, "global_step", 0)),
        }
        atomic_torch_save(payload, self.save_path)
        if self.claim_dir and self.verb and self.worker_id:
            _touch_claim_token(
                self.claim_dir,
                self.verb,
                self.worker_id,
                extras={
                    "status": status,
                    "resume_ckpt": self.save_path,
                    "epoch": int(getattr(trainer, "current_epoch", 0)),
                    "global_step": int(getattr(trainer, "global_step", 0)),
                },
            )

    def on_train_epoch_end(self, trainer, pl_module):
        completed_epoch = int(getattr(trainer, "current_epoch", 0)) + 1
        if completed_epoch % self.every_n_epochs != 0:
            return
        self._save(trainer, status="resume_saved")

    def on_exception(self, trainer, pl_module, exception):
        try:
            self._save(trainer, status=f"resume_exception:{exception.__class__.__name__}")
        except Exception:
            pass


def _set_allowed_verbs(cfg, verbs):
    """Set the same normalized verb allowlist on every configured train dataset."""
    dataset_names = list(cfg.TRAIN.DATASETS)
    normalized_verbs = [str(verb).strip() for verb in verbs if str(verb).strip()]
    for dataset_name in dataset_names:
        dataset_cfg = getattr(cfg.DATASET, str(dataset_name).upper())
        dataset_cfg.ALLOWED_VERBS = normalized_verbs


def _build_available_verbs(cfg):
    """Return sorted verbs from the unfiltered configured training cache."""
    cfg_all = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    for dataset_name in list(cfg_all.TRAIN.DATASETS):
        dataset_cfg = getattr(cfg_all.DATASET, str(dataset_name).upper())
        dataset_cfg.ALLOWED_VERBS = None
    datasets = get_datasets(cfg_all)
    datamodule = datasets[0]
    datamodule.setup("fit")
    verbs = sorted({item.get("verb", "") for item in datamodule.train_dataset.items if item.get("verb", "")})
    if not verbs:
        raise ValueError("No verbs found in the filtered training cache.")
    return verbs


def _load_lightning_state_dict(ckpt_path: str):
    """Load a CPU checkpoint and return its state mapping or the mapping itself.

    Raises:
        ValueError: If the checkpoint or its ``state_dict`` is not a mapping.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint format: {ckpt_path}")
    state_dict = ckpt.get("state_dict", ckpt)
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint missing state_dict: {ckpt_path}")
    return state_dict


def _load_active_verb_resume_weights(model, ckpt_path: str, active_verb: str):
    """Strictly validate and load only one verb's resumable LoRA tensors."""
    state_dict = _load_lightning_state_dict(ckpt_path)
    verb_prefix = f"denoiser.verb_lora_bank.moduleDic.{active_verb}."
    active_sd = {key: value for key, value in state_dict.items() if key.startswith(verb_prefix)}
    if not active_sd:
        raise RuntimeError(
            f"[MotionLab-Stage2] resume checkpoint does not contain active verb '{active_verb}' weights: {ckpt_path}"
        )

    expected_active_keys = [key for key in model.state_dict().keys() if key.startswith(verb_prefix)]
    missing_active_keys = [key for key in expected_active_keys if key not in active_sd]
    if missing_active_keys:
        raise RuntimeError(
            "[MotionLab-Stage2] resume checkpoint is missing active verb LoRA keys; "
            f"first keys: {missing_active_keys[:10]}"
        )

    _, unexpected_keys = model.load_state_dict(active_sd, strict=False)
    unexpected_keys = list(unexpected_keys)
    if unexpected_keys:
        raise RuntimeError(
            "[MotionLab-Stage2] resume checkpoint has unexpected active verb keys; "
            f"first keys: {unexpected_keys[:10]}"
        )
    print(f"[MotionLab-Stage2] resumed active verb weights from: {ckpt_path}")


def _freeze_for_active_verb(model, active_verb: str):
    """Freeze the complete model and enable gradients only for one LoRA adapter."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    if model.denoiser.verb_lora_bank is None:
        raise RuntimeError("Verb LoRA bank is not initialized.")
    if active_verb not in model.denoiser.verb_lora_bank.moduleDic:
        raise KeyError(f"Active verb '{active_verb}' is missing from the LoRA bank.")
    for parameter in model.denoiser.verb_lora_bank.moduleDic[active_verb].parameters():
        parameter.requires_grad = True
    model.denoiser.set_active_verb(active_verb)


def _unexpected_missing_keys(missing_keys, allowed_prefixes):
    normalized_prefixes = tuple(str(prefix) for prefix in allowed_prefixes if str(prefix))
    if not normalized_prefixes:
        return list(missing_keys)
    return [key for key in missing_keys if not any(str(key).startswith(prefix) for prefix in normalized_prefixes)]


def _set_stage2_module_modes(model, active_verb: str, *, training: bool):
    """Keep the backbone in eval mode and toggle only the active LoRA adapter."""
    for module_name in ["denoiser", "text_encoder", "style_encoder", "content_encoder", "vae"]:
        module = getattr(model, module_name, None)
        if module is not None:
            module.eval()

    if model.denoiser.verb_lora_bank is None:
        raise RuntimeError("Verb LoRA bank is not initialized.")
    if active_verb not in model.denoiser.verb_lora_bank.moduleDic:
        raise KeyError(f"Active verb '{active_verb}' is missing from the LoRA bank.")

    model.denoiser.verb_lora_bank.eval()
    model.denoiser.verb_lora_bank.moduleDic[active_verb].train(mode=bool(training))
    model.denoiser.set_active_verb(active_verb)


class Stage2ModuleModeCallback(Callback):
    """Restore frozen-backbone/active-adapter modes across Lightning transitions."""
    def __init__(self, active_verb: str):
        super().__init__()
        self.active_verb = str(active_verb)

    def on_fit_start(self, trainer, pl_module):
        _set_stage2_module_modes(pl_module, self.active_verb, training=True)

    def on_train_epoch_start(self, trainer, pl_module):
        _set_stage2_module_modes(pl_module, self.active_verb, training=True)

    def on_validation_start(self, trainer, pl_module):
        _set_stage2_module_modes(pl_module, self.active_verb, training=False)

    def on_validation_end(self, trainer, pl_module):
        _set_stage2_module_modes(pl_module, self.active_verb, training=True)


def _build_model_for_verb(cfg, datamodule, args, active_verb: str, stage2_init_ckpt: str):
    """Construct a stage-2 model and load stage-1 plus optional merged weights.

    The LoRA bank is built for verbs found in stage 1, the merged checkpoint, and
    ``active_verb``. Missing keys are accepted only under LoRA-bank prefixes;
    unexpected or missing backbone keys raise. The returned model has an AdamW
    optimizer over only the active adapter.

    Returns:
        ``(model, trained_verbs, verb_best)`` where metadata comes from the
        optional merged checkpoint or is empty.
    """
    model = get_model(cfg, datamodule)

    stage1_sd = _load_lightning_state_dict(args.stage1_ckpt)
    stage1_lora_prefix = "denoiser.verb_lora_bank.moduleDic."
    stage1_verbs = sorted(
        {
            key[len(stage1_lora_prefix):].split(".", 1)[0]
            for key in stage1_sd.keys()
            if key.startswith(stage1_lora_prefix)
        }
    )

    init_verbs = sorted(set(stage1_verbs + [active_verb]))
    resume_sd = None
    trained_verbs = []
    verb_best = {}
    if stage2_init_ckpt and os.path.exists(stage2_init_ckpt):
        resume_sd, trained_verbs, verb_best, state_verbs = load_state_dict_and_meta(stage2_init_ckpt)
        init_verbs = sorted(set(init_verbs + state_verbs + [active_verb]))

    model.denoiser.build_verb_lora_bank(
        verbs=init_verbs,
        rank=args.lora_rank,
        init_scale=args.lora_init_scale,
        scale=args.lora_scale,
    )

    missing_base, unexpected_base = model.load_state_dict(stage1_sd, strict=False)
    unexpected_base = list(unexpected_base)
    missing_base = list(missing_base)
    if unexpected_base:
        raise RuntimeError(
            "[MotionLab-Stage2] stage1 checkpoint has unexpected keys; "
            f"first keys: {unexpected_base[:10]}"
        )
    unexpected_stage1_missing = _unexpected_missing_keys(
        missing_base,
        [f"denoiser.verb_lora_bank.moduleDic.{verb}." for verb in init_verbs],
    )
    if unexpected_stage1_missing:
        raise RuntimeError(
            "[MotionLab-Stage2] stage1 checkpoint is missing non-LoRA model keys; "
            f"first keys: {unexpected_stage1_missing[:10]}"
        )
    if missing_base:
        print(f"[MotionLab-Stage2] stage1 expected LoRA-only missing keys: {len(missing_base)}")

    if resume_sd is not None:
        missing_resume, unexpected_resume = model.load_state_dict(resume_sd, strict=False)
        unexpected_resume = list(unexpected_resume)
        missing_resume = list(missing_resume)
        if unexpected_resume:
            raise RuntimeError(
                "[MotionLab-Stage2] stage2 checkpoint has unexpected keys; "
                f"first keys: {unexpected_resume[:10]}"
            )
        unexpected_resume_missing = _unexpected_missing_keys(
            missing_resume,
            ["denoiser.verb_lora_bank.moduleDic."],
        )
        if unexpected_resume_missing:
            raise RuntimeError(
                "[MotionLab-Stage2] stage2 merged checkpoint is missing non-LoRA model keys; "
                f"first keys: {unexpected_resume_missing[:10]}"
            )
        if missing_resume:
            print(f"[MotionLab-Stage2] stage2 expected active-verb LoRA-only missing keys: {len(missing_resume)}")

    _freeze_for_active_verb(model, active_verb)
    _set_stage2_module_modes(model, active_verb, training=True)
    trainable_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_params:
        raise RuntimeError(f"No trainable parameters left for verb '{active_verb}'.")
    model.optimizer = AdamW(lr=cfg.TRAIN.OPTIM.LR, params=trainable_params)
    return model, trained_verbs, verb_best


def _build_trainer(cfg, verb_dir: str, *, claim_dir: str = "", active_verb: str = "", worker_id: str = "", heartbeat_seconds: int = 60):
    """Build the per-verb Lightning trainer and checkpoint callbacks.

    Validation loss ``total/val`` selects ``checkpoints/best.ckpt`` and drives
    early stopping with patience 50. ``resume_last.ckpt`` is atomically refreshed
    every epoch. Multi-GPU jobs use ``ddp_find_unused_parameters_true`` because
    all non-active adapters and the backbone are frozen.
    """
    tb_logger = pl_loggers.TensorBoardLogger(
        save_dir=verb_dir,
        sub_dir="tensorboard",
        version="",
        name="",
    )

    is_device_list = OmegaConf.is_list(cfg.DEVICE) or isinstance(cfg.DEVICE, (list, tuple))
    if cfg.ACCELERATOR == "cpu":
        normalized_devices = len(cfg.DEVICE) if is_device_list else int(cfg.DEVICE)
        normalized_devices = max(1, normalized_devices)
    else:
        normalized_devices = cfg.DEVICE

    best_checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(verb_dir, "checkpoints"),
        filename="best",
        monitor="total/val",
        mode="min",
        save_top_k=1,
        save_last=False,
        save_on_train_epoch_end=False,
    )
    resume_checkpoint_path = os.path.join(verb_dir, "checkpoints", "resume_last.ckpt")
    callbacks = [
        RichProgressBar(),
        Stage2ModuleModeCallback(active_verb=active_verb),
        EarlyStopping(
            monitor="total/val",
            mode="min",
            patience=50,
            verbose=True,
        ),
        best_checkpoint_callback,
        ResumeCheckpointCallback(
            save_path=resume_checkpoint_path,
            every_n_epochs=1,
            claim_dir=claim_dir,
            verb=active_verb,
            worker_id=worker_id,
        ),
    ]
    if claim_dir and active_verb and worker_id:
        callbacks.append(
            ClaimHeartbeatCallback(
                claim_dir=claim_dir,
                verb=active_verb,
                worker_id=worker_id,
                interval_seconds=heartbeat_seconds,
                run_dir=verb_dir,
            )
        )

    trainer_kwargs = dict(
        max_epochs=cfg.TRAIN.END_EPOCH,
        accelerator=cfg.ACCELERATOR,
        devices=normalized_devices,
        default_root_dir=verb_dir,
        enable_progress_bar=True,
        logger=[tb_logger],
        callbacks=callbacks,
        check_val_every_n_epoch=cfg.LOGGER.CHECK_VAL_EVERY_N_EPOCH,
    )
    if cfg.ACCELERATOR == "gpu" and is_device_list and len(cfg.DEVICE) > 1:
        trainer_kwargs["strategy"] = "ddp_find_unused_parameters_true"
    return pl.Trainer(**trainer_kwargs)


def _save_single_verb_checkpoint(model, ckpt_path: str, active_verb: str, stage1_ckpt: str, trained_verbs, verb_best, trainer):
    """Write one merge-ready active-verb LoRA checkpoint atomically.

    Returns:
        Saved mapping with adapter-only ``state_dict``, sorted ``trained_verbs``,
        ``last_trained_verb``, ``stage1_ckpt``, and ``verb_best`` validation-loss
        mapping. The active metric may be ``None`` when unavailable.
    """
    metric = trainer.callback_metrics.get("total/val")
    metric_value = None
    if metric is not None:
        if isinstance(metric, torch.Tensor):
            metric_value = float(metric.detach().cpu().item())
        else:
            metric_value = float(metric)
    payload = {
        "state_dict": extract_single_verb_lora_state_dict(model.state_dict(), active_verb),
        "trained_verbs": sorted(set(list(trained_verbs) + [active_verb])),
        "last_trained_verb": active_verb,
        "stage1_ckpt": stage1_ckpt,
        "verb_best": {**dict(verb_best), active_verb: metric_value},
    }
    atomic_torch_save(payload, ckpt_path)
    return payload


def _cleanup_completed_verb_artifacts(*paths: str):
    """Best-effort removal of temporary best/resume files after a safe merge."""
    for path in paths:
        normalized = _normalize_path(path)
        if normalized and os.path.isfile(normalized):
            with contextlib.suppress(OSError):
                os.remove(normalized)


def _train_one_verb(cfg, args, active_verb: str, log_dir: str, merged_path: str, lora_merged_path: str, lock_path: str, claim_dir: str = "", worker_id: str = ""):
    """Train, select, save, and merge one verb adapter.

    The dataset is filtered to ``active_verb``. A per-epoch resume checkpoint is
    honored before fitting, while the best ``total/val`` checkpoint supplies the
    final adapter. Reaching maximum epochs without early stopping is considered
    successful. Merge updates are protected by ``lock_path``.

    Returns:
        ``"done"`` or ``"empty_cached_dataset"``.
    """
    cfg_local = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    _set_allowed_verbs(cfg_local, [active_verb])

    datasets = get_datasets(cfg_local)
    datamodule = datasets[0]
    datamodule.setup("fit")
    if len(datamodule.train_dataset) == 0:
        return "empty_cached_dataset"

    stage2_init_ckpt = _normalize_path(args.stage2_init_ckpt)
    if os.path.exists(merged_path):
        stage2_init_ckpt = merged_path

    model, trained_verbs, verb_best = _build_model_for_verb(cfg_local, datamodule, args, active_verb, stage2_init_ckpt)
    if active_verb in trained_verbs and not args.claim_one:
        print(f"[MotionLab-Stage2] verb '{active_verb}' already exists in merged checkpoint; continuing because claim mode is off.")

    verb_dir = os.path.join(log_dir, "verbs", _safe_verb_name(active_verb))
    os.makedirs(verb_dir, exist_ok=True)
    resume_ckpt_path = os.path.join(verb_dir, "checkpoints", "resume_last.ckpt")
    legacy_resume_ckpt_path = os.path.join(verb_dir, "checkpoints", "last.ckpt")
    if not os.path.exists(resume_ckpt_path):
        resume_ckpt_path = legacy_resume_ckpt_path if os.path.exists(legacy_resume_ckpt_path) else None
    elif claim_dir and worker_id:
        _touch_claim_token(
            claim_dir,
            active_verb,
            worker_id,
            extras={"run_dir": verb_dir, "status": "resume_pending", "resume_ckpt": resume_ckpt_path},
        )
    if resume_ckpt_path:
        _load_active_verb_resume_weights(model, resume_ckpt_path, active_verb)
    trainer = _build_trainer(
        cfg_local,
        verb_dir,
        claim_dir=claim_dir,
        active_verb=active_verb,
        worker_id=worker_id,
        heartbeat_seconds=args.claim_heartbeat_seconds,
    )
    trainer.fit(model, datamodule=datamodule)

    early_stop_cb = _get_early_stopping_callback(trainer)
    if early_stop_cb is None:
        raise RuntimeError("Stage2 trainer is missing EarlyStopping callback.")
    best_checkpoint_callback = _get_best_checkpoint_callback(trainer)
    if best_checkpoint_callback is None:
        raise RuntimeError("Stage2 trainer is missing best ModelCheckpoint callback.")
    best_model_path = best_checkpoint_callback.best_model_path

    if int(getattr(early_stop_cb, "stopped_epoch", 0)) <= 0:
        # Max epochs reached without EarlyStopping — treat as done (200 epochs is sufficient).
        # Prior behavior (returning "not_early_stopped") caused an infinite re-claim loop for
        # verbs whose val metric oscillates and never satisfies the patience criterion.
        print(
            f"[MotionLab-Stage2] verb '{active_verb}' reached max epochs without EarlyStopping trigger; "
            f"saving best checkpoint and marking as trained."
        )

    if best_model_path:
        best_state_dict = _load_lightning_state_dict(best_model_path)
        model.load_state_dict(best_state_dict, strict=False)

    verb_ckpt_path = os.path.join(log_dir, f"verb_{_safe_verb_name(active_verb)}_last.ckpt")
    _save_single_verb_checkpoint(model, verb_ckpt_path, active_verb, args.stage1_ckpt, trained_verbs, verb_best, trainer)

    with _exclusive_lock(lock_path):
        merge_single_verb_checkpoint(verb_ckpt_path, merged_path, active_verb, base_policy="keep_existing")
        save_lora_checkpoint_from_merged(merged_path, lora_merged_path)

    _cleanup_completed_verb_artifacts(best_model_path, resume_ckpt_path, legacy_resume_ckpt_path)

    return "done"


def main():
    """Coordinate sequential or claimed per-verb training until work is complete."""
    args = _parse_args()
    cfg = _load_cfg(args)

    args.stage1_ckpt = _validate_user_path_arg("--stage1_ckpt", args.stage1_ckpt, must_exist=True)
    args.stage2_init_ckpt = _validate_user_path_arg("--stage2_init_ckpt", args.stage2_init_ckpt, must_exist=True) if args.stage2_init_ckpt else ""
    args.log_dir = _validate_user_path_arg("--log_dir", args.log_dir) if args.log_dir else ""
    args.lock_path = _validate_user_path_arg("--lock_path", args.lock_path) if args.lock_path else ""
    args.claim_registry = _validate_user_path_arg("--claim_registry", args.claim_registry) if args.claim_registry else ""
    args.claim_dir = _validate_user_path_arg("--claim_dir", args.claim_dir) if args.claim_dir else ""

    if args.claim_loop and not args.claim_one:
        raise ValueError("--claim_loop requires --claim_one")

    is_multi_device = (OmegaConf.is_list(cfg.DEVICE) or isinstance(cfg.DEVICE, (list, tuple))) and len(cfg.DEVICE) > 1
    if args.claim_one and cfg.ACCELERATOR == "gpu" and is_multi_device:
        raise ValueError("Claim-loop stage2 currently expects one process per worker. Use one GPU per claimed verb job.")

    pl.seed_everything(cfg.SEED_VALUE)
    if cfg.ACCELERATOR == "gpu":
        os.environ["PYTHONWARNINGS"] = "ignore"
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True

    log_dir = _normalize_path(args.log_dir)
    if not log_dir:
        log_dir = os.path.join(str(cfg.FOLDER), str(cfg.model.model_type), f"{cfg.NAME}_stage2_lora")
    os.makedirs(log_dir, exist_ok=True)

    merged_path = os.path.join(log_dir, "merged_last.ckpt")
    lora_merged_path = os.path.join(log_dir, "lora_merged_last.ckpt")
    lock_path = _normalize_path(args.lock_path) or os.path.join(log_dir, "merged_last.lock")
    claim_registry = _normalize_path(args.claim_registry) or os.path.join(log_dir, "claim_registry.json")
    claim_dir = _normalize_path(args.claim_dir) or os.path.join(log_dir, "claim_tokens")
    worker_id = args.worker_id.strip() or _default_worker_id()

    requested_verbs = _build_available_verbs(cfg) if args.verbs.strip().lower() == "all" else _parse_verbs(args.verbs)
    print(f"[MotionLab-Stage2] requested verbs: {requested_verbs}")
    print(f"[MotionLab-Stage2] log dir: {log_dir}")
    print(f"[MotionLab-Stage2] merged ckpt: {merged_path}")

    already_trained_this_job: set = set()
    while True:
        if args.claim_one:
            active_verb = _claim_one_verb(
                requested_verbs=requested_verbs,
                merged_path=merged_path,
                registry_path=claim_registry,
                lock_path=lock_path,
                claim_dir=claim_dir,
                worker_id=worker_id,
                stale_seconds=args.claim_stale_seconds,
                force_retrain=getattr(args, "force_retrain", False),
                local_exclude=already_trained_this_job,
            )
            if active_verb is None:
                print("[MotionLab-Stage2] no untrained verb left to claim.")
                break
            already_trained_this_job.add(active_verb)
            verbs_to_run = [active_verb]
        else:
            verbs_to_run = requested_verbs

        for active_verb in verbs_to_run:
            print(f"[MotionLab-Stage2] training verb: {active_verb}")
            claim_released = False
            try:
                status = _train_one_verb(
                    cfg=cfg,
                    args=args,
                    active_verb=active_verb,
                    log_dir=log_dir,
                    merged_path=merged_path,
                    lora_merged_path=lora_merged_path,
                    lock_path=lock_path,
                    claim_dir=claim_dir,
                    worker_id=worker_id,
                )
            except Exception as exc:
                status = f"exception:{exc.__class__.__name__}"
                if args.claim_one:
                    _release_claim(
                        registry_path=claim_registry,
                        lock_path=lock_path,
                        claim_dir=claim_dir,
                        verb=active_verb,
                        worker_id=worker_id,
                        status=status,
                    )
                    claim_released = True
                raise
            if not args.claim_one and status == "done":
                _release_completed_nonclaim_claim(
                    registry_path=claim_registry,
                    lock_path=lock_path,
                    claim_dir=claim_dir,
                    merged_path=merged_path,
                    verb=active_verb,
                    worker_id=worker_id,
                    stale_seconds=args.claim_stale_seconds,
                )
            if args.claim_one and not claim_released:
                _release_claim(
                    registry_path=claim_registry,
                    lock_path=lock_path,
                    claim_dir=claim_dir,
                    verb=active_verb,
                    worker_id=worker_id,
                    status=status,
                )
        if not args.claim_loop:
            break


if __name__ == "__main__":
    main()
