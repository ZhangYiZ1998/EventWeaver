"""Custom138 (our project) data adapter for MoLingo VAE / generation training.

Route-B migration: we keep MoLingo's own training framework but swap the data
source to our event-cache + single_motionnew (motion16) pipeline, encoded into a
**136-D** feature = 132 rot6d + 1 root_pos_Y(height) + 3 root_vel.
Only the absolute global XZ position (2 dims) is dropped (the only non
translation-invariant terms; XZ trajectory is supplied downstream by the shared
root predictor). See datasets/thesis/MOLINGO_INTERFACE_AND_MIGRATION.md.

This module is feature-space agnostic to event vs full-sequence: the VAE is
**universal across the three models** and is trained on full motions (events are
just temporal crops of the same frames). The generation stage decides event vs
fullseq, not the VAE.

Return signature mirrors `Text2MotionDatasetMSBabel.__getitem__` so MoLingo's
`SAETrainer` / `MoLingoTrainer` consume it unchanged:
    SAE  : (caption, motion(maxlen,136), t5_vec, has_babel, m_length)
For VAE feat-only training, t5_vec is a tiny zero placeholder and
has_babel is always False (cosine semantic branch is never triggered).
"""

import os
import json
import codecs as cs
import random

import numpy as np
import torch
from torch.utils import data
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths (our workspace). Overridable via env CUSTOM138_WS.
# The default is anchored dynamically to this file's own location (four levels above
# .../molingo/upstream/mogen/data/, i.e. the repository root) rather than hardcoding
# an absolute path from the machine it was developed on.
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
WS = os.environ.get("CUSTOM138_WS", _REPO_ROOT)
EVENT_CACHE_DIR = os.path.join(WS, "datasets/animation/newproj/motion_event_cache_raw30_v3")
MOTION16_DIR = os.path.join(WS, "datasets/HumanML3D/single_motionnew")
TEXT_DIR = os.path.join(WS, "datasets/HumanML3D/texts")
MEAN_PATH = os.path.join(WS, "motionlab/datasets/custom138/Mean.npy")
STD_PATH = os.path.join(WS, "motionlab/datasets/custom138/Std.npy")

# 138D layout: [0:132]=rot6d, 132=root_x, 133=root_y(height), 134=root_z,
#              135,136,137 = root_vel(vx,vy,vz)
# 136D = keep rot6d + root_y + root_vel ; drop absolute XZ (132,134).
KEEP_IDX = list(range(132)) + [133, 135, 136, 137]
DIM_136 = len(KEEP_IDX)  # 136
assert DIM_136 == 136


def motion16_to_136(motion16: np.ndarray) -> np.ndarray:
    """(T,>=22,>=12) motion16 -> (T,136) feature (rot6d + root_y + root_vel)."""
    motion16 = np.asarray(motion16, dtype=np.float32)
    if motion16.ndim != 3 or motion16.shape[1] < 22 or motion16.shape[2] < 12:
        raise ValueError(f"Expected motion shape (T,>=22,>=12), got {motion16.shape}")
    motion16 = motion16[:, :22]
    rot6d = motion16[:, :, 6:12].reshape(motion16.shape[0], 22 * 6)  # 132
    root_y = motion16[:, 0, 1:2]   # height (root_pos[1])
    root_vel = motion16[:, 0, 3:6]  # vx,vy,vz
    return np.concatenate([rot6d, root_y, root_vel], axis=-1).astype(np.float32)  # 136


def load_custom138_mean_std_136():
    """custom138 (138,) Mean/Std sliced to the kept 136 dims."""
    mean = np.load(MEAN_PATH).astype(np.float32)
    std = np.load(STD_PATH).astype(np.float32)
    assert mean.shape == (138,) and std.shape == (138,), (mean.shape, std.shape)
    return mean[KEEP_IDX], std[KEEP_IDX]


def _unique_motion_names(split: str):
    """Unique motion `name`s from our event cache for a split."""
    path = os.path.join(EVENT_CACHE_DIR, f"motion_event_cache_{split}.json")
    with open(path, "r") as f:
        cache = json.load(f)
    items = cache["items"]
    names = sorted({v["name"] for v in items.values()})
    return names


def _load_zero_span_captions(name: str):
    """HumanML3D-format texts/{name}.txt -> list of full-sequence captions
    (f_tag==to_tag==0). Falls back to all captions if no zero-span line."""
    path = os.path.join(TEXT_DIR, f"{name}.txt")
    caps_zero, caps_all = [], []
    if not os.path.exists(path):
        return caps_zero
    with cs.open(path, "r") as f:
        for line in f.readlines():
            parts = line.strip().split("#")
            if len(parts) < 4:
                continue
            cap = parts[0].strip()
            if not cap:
                continue
            caps_all.append(cap)
            try:
                f_tag = float(parts[2]); to_tag = float(parts[3])
            except ValueError:
                f_tag = to_tag = 0.0
            if (np.isnan(f_tag) or f_tag == 0.0) and (np.isnan(to_tag) or to_tag == 0.0):
                caps_zero.append(cap)
    return caps_zero if caps_zero else caps_all


class Custom138VAEDataset(data.Dataset):
    """Full-motion 136D dataset for the universal VAE (feat-only).

    Mirrors MoLingo's ms-dataset augmentation (coin2 single/double + random
    temporal crop) to preserve the original training dynamics.
    """

    def __init__(self, opt, split: str, min_motion_len: int = 60, max_thred: int = 301):
        self.opt = opt
        self.split = split
        self.max_motion_length = opt.max_motion_length  # 300
        self.unit_length = opt.unit_length
        self.njoints = 22

        self.mean, self.std = load_custom138_mean_std_136()  # (136,)

        names = _unique_motion_names(split)
        debug_n = int(os.environ.get("CUSTOM138_DEBUG_N", "0"))
        if debug_n > 0:
            names = names[:debug_n]
            print(f"[Custom138VAEDataset:{split}] DEBUG cap -> {len(names)} names")

        data_dict, name_list, length_list = {}, [], []
        for name in tqdm(names, desc=f"custom138-vae[{split}]"):
            mpath = os.path.join(MOTION16_DIR, f"{name}.npy")
            if not os.path.exists(mpath):
                continue
            try:
                m16 = np.load(mpath)
                feat = motion16_to_136(m16)  # (T,136)
            except Exception:
                continue
            T = feat.shape[0]
            if T < min_motion_len or T >= max_thred:
                continue
            caps = _load_zero_span_captions(name)
            if not caps:
                caps = ["a person moves."]  # VAE feat-only: text unused
            data_dict[name] = {"motion": feat, "length": T, "text": caps}
            name_list.append(name)
            length_list.append(T)

        self.data_dict = data_dict
        self.name_list = name_list
        self.length_arr = np.array(length_list)
        self.pointer = 0
        print(f"[Custom138VAEDataset:{split}] {len(name_list)} full motions, dim={DIM_136}")

    # --- interfaces SAETrainer touches -------------------------------------
    def inv_transform(self, x):
        return x * self.std + self.mean

    def inv_transform_torch(self, x):
        mean = torch.as_tensor(self.mean).to(x)
        std = torch.as_tensor(self.std).to(x)
        return x * std + mean

    def feats2joints(self, features):
        # Not implemented for 136D (feat-only training never calls this; 272-style
        # joint/velocity recon and ms-FID eval are bypassed). Raise loudly if hit.
        raise NotImplementedError(
            "Custom138VAEDataset.feats2joints is intentionally unavailable "
            "(feat-only VAE). joint/velocity recon ratios must be 0 and ms-FID "
            "eval must be replaced by feat-recon eval."
        )

    def __len__(self):
        return len(self.name_list) - self.pointer

    def __getitem__(self, item):
        name = self.name_list[self.pointer + item]
        d = self.data_dict[name]
        motion, m_length, caps = d["motion"], d["length"], d["text"]
        caption = random.choice(caps)

        if self.unit_length < 10:
            coin2 = np.random.choice(["single", "single", "double"])
        else:
            coin2 = "single"
        if coin2 == "double":
            m_length = (m_length // self.unit_length - 1) * self.unit_length
        else:
            m_length = (m_length // self.unit_length) * self.unit_length
        m_length = max(m_length, self.unit_length)

        start = random.randint(0, len(motion) - m_length)
        motion = motion[start:start + m_length]

        motion = (motion - self.mean) / self.std  # z-norm in 136D space
        if m_length < self.max_motion_length:
            motion = np.concatenate(
                [motion, np.zeros((self.max_motion_length - m_length, motion.shape[1]))], axis=0)

        motion = torch.tensor(np.ascontiguousarray(motion), dtype=torch.float32)
        t5_vec = torch.zeros(1, dtype=torch.float32)  # placeholder; cosine never used
        has_babel = False
        return caption, motion, t5_vec, has_babel, m_length


class Custom138LatentDataset(data.Dataset):
    """Cached-latent dataset for MoLingo generation training (fullseq).

    Reads pre-encoded VAE latents (mu,std) from precompute_vae_latents.py so
    training never re-encodes. Returns (caption, mu, std, m_length_frames);
    the trainer samples z = mu + std*eps (faithful to VAE.encode rsample).
    No random temporal crop (full-motion latents are cached).
    """

    def __init__(self, opt, split, cache_dir):
        self.opt = opt
        self.split = split
        lat_path = os.path.join(cache_dir, f"{split}_latents.npy")
        meta_path = os.path.join(cache_dir, f"{split}_meta.json")
        self.latents = np.load(lat_path, mmap_mode="r")  # (N, token_size, 2*latent)
        with open(meta_path) as f:
            meta = json.load(f)
        self.names = list(meta["names"])
        self.lengths = list(meta["lengths"])
        self.token_size = int(meta["token_size"])
        self.ds_rate = int(meta["ds_rate"])
        self.latent_dim = int(meta["latent_dim"])
        assert self.latents.shape[0] == len(self.names)
        assert self.latents.shape[1] == self.token_size
        assert self.latents.shape[2] == 2 * self.latent_dim
        debug_n = int(os.environ.get("CUSTOM138_DEBUG_N", "0"))
        if debug_n > 0:
            self.names = self.names[:debug_n]
            self.lengths = self.lengths[:debug_n]
            print(f"[Custom138LatentDataset:{split}] DEBUG cap -> {len(self.names)}")
        # captions per motion (full-seq zero-span captions)
        self.caps = {}
        for name in self.names:
            caps = _load_zero_span_captions(name)
            self.caps[name] = caps if caps else ["a person moves."]
        print(f"[Custom138LatentDataset:{split}] {len(self.names)} motions, "
              f"token_size={self.token_size} latent_dim={self.latent_dim}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        lat = np.asarray(self.latents[i], dtype=np.float32)  # (token_size, 2*latent)
        mu = torch.from_numpy(lat[:, :self.latent_dim]).contiguous()
        std = torch.from_numpy(lat[:, self.latent_dim:]).contiguous()
        caption = random.choice(self.caps[name])
        m_length = int(self.lengths[i])
        return caption, mu, std, m_length


@torch.no_grad()
def eval_vae_feat_recon(test_loader, vae_model, ae, device="cuda"):
    """Replacement for eval_vae_ms: masked feature-space recon error over val.

    Returns (recon_metric, recon_metric) so SAETrainer's min_mpjpe / min_fid
    selection both track the same (lower-is-better) reconstruction quality.
    """
    vae_model.eval()
    total, count = 0.0, 0
    for batch_data in test_loader:
        _, feats_ref, _, _, lengths = batch_data
        feats_ref = feats_ref.detach().to(device).float()
        lengths = torch.as_tensor(lengths, device=device)
        if not ae:
            feats_rst, _z, _d = vae_model(feats_ref)
        else:
            feats_rst, _z = vae_model(feats_ref)
        T = feats_ref.shape[1]
        mask = torch.arange(T, device=device).expand(len(lengths), T) < lengths.unsqueeze(1)
        err = ((feats_rst - feats_ref) ** 2).mean(dim=-1)  # (B,T)
        total += (err * mask).sum().item()
        count += mask.sum().item()
    vae_model.train()
    metric = total / max(count, 1)
    return metric, metric


class Custom138LatentDataset(data.Dataset):
    """Cached-latent dataset for MoLingo generation training (fullseq).

    Reads pre-encoded (mu, std) latents from precompute_vae_latents.py so the
    generation trainer samples z = mu + std*eps without re-running the VAE.
    Returns: (caption, mu(token_size,latent), std(token_size,latent), m_length_frames)
    """

    def __init__(self, opt, split, cache_dir):
        self.split = split
        lat_path = os.path.join(cache_dir, f"{split}_latents.npy")
        meta_path = os.path.join(cache_dir, f"{split}_meta.json")
        self.latents = np.load(lat_path, mmap_mode="r")  # (N, token_size, 2*latent)
        with open(meta_path) as f:
            meta = json.load(f)
        # fullseq meta uses "names"; event meta uses "keys" (verb|name|start|end)
        self.names = meta.get("names") or meta.get("keys")
        self.lengths = meta["lengths"]
        debug_n = int(os.environ.get("CUSTOM138_DEBUG_N", "0"))
        if debug_n > 0:
            self.names = self.names[:debug_n]
            self.lengths = self.lengths[:debug_n]
            self.latents = self.latents[:debug_n]
            print(f"[Custom138LatentDataset:{split}] DEBUG cap -> {len(self.names)}")
        self.token_size = int(meta["token_size"])
        self.ds_rate = int(meta["ds_rate"])
        self.latent_dim = int(meta["latent_dim"])
        self.max_motion_length = int(meta["max_len"])
        assert self.latents.shape[0] == len(self.names), (self.latents.shape, len(self.names))
        assert self.latents.shape[1] == self.token_size
        assert self.latents.shape[2] == 2 * self.latent_dim
        # captions: event cache stores local_text directly in meta["captions"];
        # fullseq cache has no such field -> fall back to zero-span text files.
        if "captions" in meta:
            self.caps = [[c] if isinstance(c, str) else c for c in meta["captions"]]
        else:
            self.caps = []
            for name in self.names:
                c = _load_zero_span_captions(name)
                self.caps.append(c if c else ["a person moves."])
        print(f"[Custom138LatentDataset:{split}] {len(self.names)} motions, "
              f"token_size={self.token_size} latent={self.latent_dim} ds={self.ds_rate}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        lat = np.array(self.latents[i], dtype=np.float32)  # copy from mmap -> writable
        mu = torch.from_numpy(lat[:, : self.latent_dim])
        std = torch.from_numpy(lat[:, self.latent_dim:])
        caption = random.choice(self.caps[i])
        m_length = int(self.lengths[i])
        name = str(self.names[i])  # event/motion key, for anomaly-batch logging
        return caption, mu, std, m_length, name
