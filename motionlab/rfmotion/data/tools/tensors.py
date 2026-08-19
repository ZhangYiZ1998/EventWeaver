"""Small tensor, mask, JSON, and dictionary helpers for derived data modules.

Mask helpers use true for valid leading positions and false for right padding.
Conversion helpers preserve nested non-array values and do not infer motion feature
layouts; callers remain responsible for dtype/shape semantics beyond NumPy arrays
being converted to float32 tensors.
"""

from typing import List, Dict
import torch
from torch import Tensor

def lengths_to_mask_njoints(lengths: List[int], njoints: int, device: torch.device) -> Tensor:
    """Build a flattened joint-time validity mask.

    Args:
        lengths: Nonempty per-sample frame counts.
        njoints: Positive joints per frame.
        device: Torch device for the result.

    Returns:
        Boolean tensor ``[B,njoints*max(lengths)]`` with
        ``njoints*lengths[i]`` leading true values per sample.
    """
    joints_lengths = [njoints*l for l in lengths]
    joints_mask = lengths_to_mask(joints_lengths, device)
    return joints_mask


def lengths_to_mask(lengths: List[int], device: torch.device) -> Tensor:
    """Return boolean ``[B,max(lengths)]`` masks for nonempty frame lengths."""
    lengths = torch.tensor(lengths, device=device)
    max_len = max(lengths)
    mask = torch.arange(max_len,
                        device=device).expand(len(lengths),
                                              max_len) < lengths.unsqueeze(1)
    return mask

from copy import copy
import numpy as np
import torch
from torch import Tensor
import logging
import os
import random
from einops import rearrange

def read_json(file_path):
    """Deserialize and return one JSON file using the runtime default encoding."""
    import json
    with open(file_path, 'r') as json_file:
        data = json.load(json_file)
    return data

def freeze(model) -> None:
    """Disable gradients for every parameter and switch a torch module to eval mode."""
    for param in model.parameters():
        param.requires_grad = False

    model.eval()

# Module-local logger retained for downstream callers.
log = logging.getLogger(__name__)
def to_tensor(array):
    """Return tensors unchanged or construct a tensor with inferred dtype/device."""
    if torch.is_tensor(array):
        return array
    else:
        return torch.tensor(array)

def DotDict(in_dict):
    """Recursively copy nested plain dictionaries into attribute-access mappings."""
    if isinstance(in_dict, dotdict):
        return in_dict 
    out_dict = copy(in_dict)
    for k,v in out_dict.items():
        if isinstance(v,dict):
            out_dict[k] = DotDict(v)
    return dotdict(out_dict)


def dict_to_device(tensor_dict, device):
    """Move every value in a shallow tensor mapping to ``device``."""
    return {k: v.to(device) for k, v in tensor_dict.items()}

class dotdict(dict):
    """Dictionary whose keys are readable, writable, and deletable as attributes."""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

def cast_dict_to_tensors(d, device="cpu"):
    """Recursively convert NumPy arrays to float32 tensors and move tensors.

    Args:
        d: Nested dictionaries containing NumPy arrays, tensors, or passthrough values.
        device: Torch destination understood by ``Tensor.to``.

    Returns:
        A recursively rebuilt dictionary; NumPy arrays become float32 tensors on
        ``device``, existing tensors retain dtype and move to ``device``, and all
        other objects are returned unchanged.
    """
    if isinstance(d, dict):
        return {k: cast_dict_to_tensors(v, device) for k, v in d.items()}
    elif isinstance(d, np.ndarray):
        return torch.from_numpy(d).float().to(device)
    elif isinstance(d, torch.Tensor):
        return d.to(device)
    else:
        return d
