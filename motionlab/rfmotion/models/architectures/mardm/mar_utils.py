"""Small self-contained helpers used by the MARDM generator, ported from
https://github.com/neu-vi/MARDM/blob/main/utils/train_utils.py and
utils/eval_utils.py. Kept separate from rfmotion/utils/temos_utils.py on
purpose: the mask convention (True = valid/non-pad) happens to match, but the
call signature differs (tensor-in/tensor-out here vs. python-list input
there), and MARDM's masked-autoregressive training loop relies on this exact
tensor-in signature in several places.
"""

import math

import torch


def lengths_to_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    mask = torch.arange(max_len, device=lengths.device).expand(len(lengths), max_len) < lengths.unsqueeze(1)
    return mask  # (B, max_len), True = valid position


def get_mask_subset_prob(mask: torch.Tensor, prob: float) -> torch.Tensor:
    # torch.bernoulli(bool_tensor, p=prob) samples True independently per
    # element with probability `prob` (values of `mask` are ignored, only its
    # shape/dtype/device matter); AND with `mask` restricts back to the
    # original True positions. Kept identical to the upstream MARDM code.
    subset_mask = torch.bernoulli(mask, p=prob) & mask
    return subset_mask


def uniform(shape, device=None) -> torch.Tensor:
    return torch.zeros(shape, device=device).float().uniform_(0, 1)


def cosine_schedule(t: torch.Tensor) -> torch.Tensor:
    return torch.cos(t * math.pi * 0.5)


def eval_decorator(fn):
    def inner(model, *args, **kwargs):
        was_training = model.training
        model.eval()
        out = fn(model, *args, **kwargs)
        model.train(was_training)
        return out
    return inner
