"""Dictionary-based padding and collation for derived MotionLab datasets.

Unlike the tuple adapters in ``rfmotion.data.utils``, these helpers operate on
feature dictionaries. Variable-length motion features are padded at the sequence
tail, usually by replicating the final frame to avoid introducing artificial zeros
before later normalization. Length lists and boolean masks preserve the true,
unpadded extent.
"""

import torch
from torch.utils.data import default_collate
from typing import List, Dict, Optional
from torch import Tensor
def length_to_mask(length, device: torch.device = None) -> Tensor:
    """Convert nonempty sequence lengths to a boolean valid-time mask.

    Args:
        length: List or one-dimensional integer tensor ``[B]``.
        device: Output device. Lists are converted on this device; tensor callers
            should pass the tensor's device to avoid a cross-device comparison.

    Returns:
        Boolean tensor ``[B,max(length)]`` with true values before each length.
    """
    if device is None:
        device = "cpu"

    if isinstance(length, list):
        length = torch.tensor(length, device=device)

    max_len = max(length)
    mask = torch.arange(max_len, device=device).expand(
        len(length), max_len
    ) < length.unsqueeze(1)
    return mask

def collate_batch_last_padding(batch, feats):
    """Collate text-to-motion or paired-edit feature dictionaries.

    Args:
        batch: Nonempty list of sample dictionaries. Presence of any key containing
            ``source`` selects edit mode; otherwise the batch is text-to-motion.
        feats: Base feature names. The function pads their ``_target`` fields and,
            in edit mode, corresponding ``_source`` fields. ``*_norm`` fields are
            also padded and stacked.

    Returns:
        Mapping whose selected feature tensors are stacked as ``[B,Tmax,...]`` and
        whose remaining values are lists. Padding replicates the last frame. In a
        mixed edit batch, ``dataset_name == "hml3d"`` targets receive zero-valued
        source tensors and ``length_source=0``; those sample mappings are mutated.
    """
    t2m = True
    for batch_items in batch:
        for bk in batch_items.keys():
            if 'source' in bk:
                t2m = False
    if not t2m:
        feats_src = [f'{featype}_source' for featype in feats]
        feats_tgt = [f'{featype}_target' for featype in feats]
        tot_feats = feats_src + feats_tgt
    else:
        feats_tgt = [f'{featype}_target' for featype in feats]
        tot_feats = feats_tgt
        t2m = True

    # Mixed edit batches need source-shaped placeholders for text-only HML samples.
    if not t2m:
        for b in batch:
            if b['dataset_name'] == 'hml3d':
                keys = list(b.keys())
                for k in keys:
                    if k.endswith('_target'):
                        if k == 'length_target':
                            b[k.replace('target', 'source')] = 0
                        else:
                            b[k.replace('target', 'source')] = torch.zeros_like(b[k])

    batch = pad_batch(batch, tot_feats, t2m=t2m)
    batch =  {k: torch.stack([b[k] for b in batch])\
              if k in tot_feats or k.endswith('_norm') else [b[k] for b in batch]
              for k in batch[0].keys()}
    
    return batch

def collate_tensor_with_padding(batch: List[Tensor]) -> Tensor:
    """Stack same-rank tensors with right-side zero padding in every dimension."""
    dims = batch[0].dim()
    max_size = [max([b.size(i) for b in batch]) for i in range(dims)]
    size = (len(batch), ) + tuple(max_size)
    canvas = batch[0].new_zeros(size=size)
    for i, b in enumerate(batch):
        sub_tensor = canvas[i]
        for d in range(dims):
            sub_tensor = sub_tensor.narrow(d, 0, b.size(d))
        sub_tensor.add_(b)
    return canvas

def pad_batch(batch, feats, t2m):
    """Replicate-pad selected motion fields to batch maximum lengths.

    Args:
        batch: Nonempty sample dictionaries containing ``body_pose_target`` and,
            for edit mode, ``body_pose_source``.
        feats: Exact feature keys to pad; keys ending ``_norm`` are always padded.
        t2m: If true, pad target sequences only and set ``task="t2m"``. Otherwise
            pad source and target sequences independently and set ``task="edit"``.

    Returns:
        New list of dictionaries. Selected tensors are padded along dimension 0 by
        replicating the final frame; non-feature values are retained unchanged.
    """
    if t2m:
        max_frames = max(len(b['body_pose_target']) for b in batch)
        pad_length = torch.tensor([max_frames - len(b['body_pose_target'])
                                for b in batch])
        collated_batch =  [{k: _apply_on_feats(v, k, _pad_n(pad_length[i]), 
                                               feats)
                            for k, v in b.items()}
                            for i, b in enumerate(batch)]
        for x in collated_batch:
            x['task'] = 't2m'
    else:
        max_frames_src = max(len(b['body_pose_source']) for b in batch)
        max_frames_tgt = max(len(b['body_pose_target']) for b in batch)
        pad_length_src = torch.tensor([max_frames_src - len(b['body_pose_source'])
                                for b in batch])
        pad_length_tgt = torch.tensor([max_frames_tgt - len(b['body_pose_target'])
                                for b in batch])
        collated_batch =  [{k: _apply_on_feats(v, k, _pad_n(pad_length_src[i]), feats)
            if '_source' in k else _apply_on_feats(v, k, _pad_n(pad_length_tgt[i]), feats)
                for k, v in b.items()}
            for i, b in enumerate(batch)]
        for x in collated_batch:
            x['task'] = 'edit'
    return collated_batch

def _pad_n(n):
    """Return a function that replicate-pads a tensor by ``n`` frames at the end."""
    from torch.nn.functional import pad
    return lambda x: pad(x[None], (0, 0) * (len(x.shape) - 1) + (0, n), "replicate")[0]

def _apply_on_feats(t, name: str, f, feats):
    """Apply a padding function only to selected or normalized feature keys."""
    return f(t) if name in feats or name.endswith('_norm') else t

def collate_x_dict(lst_x_dict: List, *, device: Optional[str] = None) -> Dict:
    """Collate ``{"x": tensor, "length": int}`` records with zero padding.

    Returns:
        ``{"x": [B,Tmax,...], "length": list[int], "mask": bool[B,Tmax]}``,
        optionally moved to ``device``.
    """
    x = collate_tensor_with_padding([x_dict["x"] for x_dict in lst_x_dict])
    if device is not None:
        x = x.to(device)
    length = [x_dict["length"] for x_dict in lst_x_dict]
    mask = length_to_mask(length, device=x.device)
    batch = {"x": x, "length": length, "mask": mask}
    return batch


def collate_text_motion(lst_elements: List, *, device: Optional[str] = None) -> Dict:
    """Default-collate metadata and specially pad every ``*x_dict*`` field."""
    one_el = lst_elements[0]
    keys = one_el.keys()

    x_dict_keys = [key for key in keys if "x_dict" in key]
    other_keys = [key for key in keys if "x_dict" not in key]

    batch = {key: default_collate([x[key] for x in lst_elements]) for key in other_keys}
    for key, val in batch.items():
        if isinstance(val, torch.Tensor) and device is not None:
            batch[key] = val.to(device)

    for key in x_dict_keys:
        batch[key] = collate_x_dict([x[key] for x in lst_elements], device=device)
    return batch

def collate_text_and_body_parts(lst_elements: List[Dict]) -> Dict:
    """Collect string fields as lists and zero-pad ``bp-gpt`` tensors."""
    text_keys = [
        key for key in lst_elements[0] if isinstance(lst_elements[0][key], str)
    ]

    batch = {key: [x[key] for x in lst_elements] for key in text_keys}

    bp_gpt = collate_tensor_with_padding(
        [torch.tensor(x["bp-gpt"]) for x in lst_elements])

    batch["bp_gpt"] = bp_gpt
    return batch

def collate_datastruct_and_text(lst_elements: List) -> Dict:
    """Collate legacy datastruct dictionaries while retaining metadata as lists."""
    # collate_datastruct = lst_elements[0]["datastruct"].transforms.collate
    keys_not_tensor = ['n_frames_orig', 'framerate', 'length_source',
                       'length_target', 'text', 'filename', 'split',
                       'id']
    # keys_tensor = [k for k in lst_elements[0].keys() if k not in keys_not_tensor]
                
    batch = {# Collate with padding for the datastruct
             k : pad_batch([x[k] for x in lst_elements])\
             if k not in keys_not_tensor
             else [x[k] for x in lst_elements]
             for k in lst_elements[0].keys() }
    # add keyid for example
    # otherkeys = [x for x in lst_elements[0].keys() if x not in batch]
    # for key in otherkeys:
    #     batch[key] = [x[key] for x in lst_elements]

    return batch


def collate_length_and_text(lst_elements: List) -> Dict:
    """Collect paired-segment lengths and texts without tensor conversion."""

    batch = {
        "length_0": [x["length_0"] for x in lst_elements],
        "length_1": [x["length_1"] for x in lst_elements],
        "length_transition": [x["length_transition"] for x in lst_elements],
        "length_1_with_transition":
        [x["length_1_with_transition"] for x in lst_elements],
        "text_0": [x["text_0"] for x in lst_elements],
        "text_1": [x["text_1"] for x in lst_elements]
    }

    return batch


def collate_pairs_and_text(lst_elements: List, ) -> Dict:
    """Collate transition pairs as datastructs or padded feature tensors.

    Test records without ``features_0`` use the sample datastruct's own collator.
    Feature records return padded ``motion_feats_0``, ``motion_feats_1``, and
    ``motion_feats_1_with_transition`` plus list-valued lengths and texts.
    """
    if 'features_0' not in lst_elements[0]:  # test set
        collate_datastruct = lst_elements[0]["datastruct"].transforms.collate
        batch = {
            "datastruct":
            collate_datastruct([x["datastruct"] for x in lst_elements]),
            "length_0": [x["length_0"] for x in lst_elements],
            "length_1": [x["length_1"] for x in lst_elements],
            "length_transition":
            [x["length_transition"] for x in lst_elements],
            "length_1_with_transition":
            [x["length_1_with_transition"] for x in lst_elements],
            "text_0": [x["text_0"] for x in lst_elements],
            "text_1": [x["text_1"] for x in lst_elements]
        }

    else:
        batch = {
            "motion_feats_0":
            collate_tensor_with_padding(
                [el["features_0"] for el in lst_elements]),
            "motion_feats_1":
            collate_tensor_with_padding(
                [el["features_1"] for el in lst_elements]),
            "motion_feats_1_with_transition":
            collate_tensor_with_padding(
                [el["features_1_with_transition"] for el in lst_elements]),
            "length_0": [x["length_0"] for x in lst_elements],
            "length_1": [x["length_1"] for x in lst_elements],
            "length_transition":
            [x["length_transition"] for x in lst_elements],
            "length_1_with_transition":
            [x["length_1_with_transition"] for x in lst_elements],
            "text_0": [x["text_0"] for x in lst_elements],
            "text_1": [x["text_1"] for x in lst_elements]
        }
    return batch


def collate_text_and_length(lst_elements: Dict) -> Dict:
    """Collect text/length and propagate other non-datastruct fields as lists."""
    batch = {
        "length": [x["length"] for x in lst_elements],
        "text": [x["text"] for x in lst_elements]
    }

    # add keyid for example
    otherkeys = [
        x for x in lst_elements[0].keys()
        if x not in batch and x != "datastruct"
    ]
    for key in otherkeys:
        batch[key] = [x[key] for x in lst_elements]
    return batch
