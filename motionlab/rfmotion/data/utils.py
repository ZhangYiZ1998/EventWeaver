"""Collate variable-length samples for the derived MotionLab data interfaces.

The functions preserve legacy tuple schemas while converting numeric arrays to
float tensors and zero-padding every tensor dimension to the largest shape in the
batch. Text, identifiers, and sequence lengths remain Python lists unless a schema
explicitly constructs tensors. ``None`` samples are discarded by the text-motion
collators; callers must provide at least one valid sample.
"""

import torch


def lengths_to_mask(lengths):
    """Create a boolean valid-time mask from a nonempty integer tensor.

    Args:
        lengths: One-dimensional integer tensor ``[B]`` on the desired device.

    Returns:
        Boolean tensor ``[B,max(lengths)]`` with true entries before each length.
    """
    max_len = max(lengths)
    mask = torch.arange(max_len, device=lengths.device).expand(
        len(lengths), max_len) < lengths.unsqueeze(1)
    return mask


def collate_tensors(batch):
    """Stack same-rank tensors with right-side zero padding on every dimension.

    Args:
        batch: Nonempty sequence of tensors with equal rank, dtype, and device.

    Returns:
        Tensor shaped ``[B,*max_sizes]`` allocated from the first input. Each input
        occupies the origin-aligned slice and all remaining cells are zero.
    """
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


def all_collate(batch):
    """Collate the legacy 12-field text/edit tuple schema.

    Samples are sorted by descending text length (tuple index 3). The output holds
    padded float ``word_embs``, ``pos_ohot``, ``motion``, ``source_motion``, and
    ``target_motion`` tensors; text/token fields and motion lengths remain lists;
    ``text_len`` is a padded tensor.
    """
    notnone_batches = [b for b in batch if b is not None]
    notnone_batches.sort(key=lambda x: x[3], reverse=True)
    adapted_batch = {
        "word_embs":collate_tensors([torch.tensor(b[0]).float() for b in notnone_batches]),
        "pos_ohot":collate_tensors([torch.tensor(b[1]).float() for b in notnone_batches]),
        "text": [b[2] for b in notnone_batches],
        "text_len":collate_tensors([torch.tensor(b[3]) for b in notnone_batches]),
        "motion":collate_tensors([torch.tensor(b[4]).float() for b in notnone_batches]),
        "length": [b[5] for b in notnone_batches],
        "tokens": [b[6] for b in notnone_batches],

        "edit_text": [b[7] for b in notnone_batches],
        "source_motion": collate_tensors([torch.tensor(b[8]).float() for b in notnone_batches]),
        "target_motion": collate_tensors([torch.tensor(b[9]).float() for b in notnone_batches]),
        "length_source": [b[10] for b in notnone_batches],
        "length_target": [b[11] for b in notnone_batches],

        # "text2": [b[7] for b in notnone_batches],
        # "reference_motion": collate_tensors([torch.tensor(b[8]).float() for b in notnone_batches]),
        # "reference_length":collate_tensors([torch.tensor(b[9]) for b in notnone_batches]),
        # "label": [torch.tensor(int(b[10])) for b in notnone_batches],
        # "style_text": [b[11] for b in notnone_batches],

        # "edit_text": [b[12] for b in notnone_batches],
        # "source_motion": collate_tensors([torch.tensor(b[13]).float() for b in notnone_batches]),
        # "target_motion": collate_tensors([torch.tensor(b[14]).float() for b in notnone_batches]),
        # "length_source": [b[15] for b in notnone_batches],
        # "length_target": [b[16] for b in notnone_batches],
    }

    return adapted_batch

def humanml3d_100style_collate(batch):
    """Dispatch legacy style/CMLD tuple layouts by tuple arity.

    Supported lengths are 3 (single CMLD motion), 6 (paired CMLD), 7 (walk test),
    8 (Xia test), 9 (CMLD triplet), and 12 (style test); other arities use the
    standard seven-field HumanML layout. Motions are float tensors padded with
    zeros, while texts, lengths, and most labels remain lists.
    """
    notnone_batches = [b for b in batch if b is not None]
    
    batch_len = len(notnone_batches[0])

    if batch_len == 3:
        is_cmld = True
        stage = "cmld"
    elif batch_len == 6:
        stage = "cmld_cycle"
    elif batch_len == 9:
        stage = "cmld_tri"
    elif batch_len == 7:
        stage = "test_walk"
    elif batch_len == 8:
        stage = "test_xia"
    elif batch_len == 12 :
        stage = "test"
    else:
        stage = "other"
    # batch.sort(key=lambda x: x[3], reverse=True)


    if stage == "other":
        notnone_batches.sort(key=lambda x: x[3], reverse=True)
        adapted_batch = {
            "motion":
            collate_tensors([torch.tensor(b[4]).float() for b in notnone_batches]),
            "text": [b[2] for b in notnone_batches],
            "length": [b[5] for b in notnone_batches],
            "word_embs":
            collate_tensors([torch.tensor(b[0]).float() for b in notnone_batches]),
            "pos_ohot":
            collate_tensors([torch.tensor(b[1]).float() for b in notnone_batches]),
            "text_len":
            collate_tensors([torch.tensor(b[3]) for b in notnone_batches]),
            "tokens": [b[6] for b in notnone_batches],
        }
    elif stage == 'test':
        notnone_batches.sort(key=lambda x: x[3], reverse=True)
        adapted_batch = {
            "word_embs":collate_tensors([torch.tensor(b[0]).float() for b in notnone_batches]),
            "pos_ohot":collate_tensors([torch.tensor(b[1]).float() for b in notnone_batches]),
            "text": [b[2] for b in notnone_batches],
            "text_len":collate_tensors([torch.tensor(b[3]) for b in notnone_batches]),
            "motion":collate_tensors([torch.tensor(b[4]).float() for b in notnone_batches]),
            "length": [b[5] for b in notnone_batches],
            "tokens": [b[6] for b in notnone_batches],

            "text2": [b[7] for b in notnone_batches],
            "reference_motion": collate_tensors([torch.tensor(b[8]).float() for b in notnone_batches]),
            "reference_length":collate_tensors([torch.tensor(b[9]) for b in notnone_batches]),
            "label": [torch.tensor(int(b[10])) for b in notnone_batches],
            "style_text": [b[11] for b in notnone_batches],
        }
    elif stage == 'test_xia':
        notnone_batches.sort(key=lambda x: x[3], reverse=True)
        adapted_batch = {
            "motion":
            collate_tensors([torch.tensor(b[1]).float() for b in notnone_batches]),
            "text": [b[0] for b in notnone_batches],
            "length": [b[2] for b in notnone_batches],

            "reference_motion": collate_tensors([torch.tensor(b[5]).float() for b in notnone_batches]),
            "text2": [b[4] for b in notnone_batches],
            "label": [torch.tensor(int(b[7])) for b in notnone_batches],
            "label_c": [torch.tensor(int(b[3])) for b in notnone_batches],
            "text_len2": [b[6] for b in notnone_batches], #collate_tensors([torch.tensor(b[5]) for b in notnone_batches]),
        }
    elif stage == 'test_walk':
        notnone_batches.sort(key=lambda x: x[3], reverse=True)

        adapted_batch = {
            "motion":
            collate_tensors([torch.tensor(b[1]).float() for b in notnone_batches]),
            "text": [b[0] for b in notnone_batches],
            "length": [b[2] for b in notnone_batches],

            "reference_motion": collate_tensors([torch.tensor(b[4]).float() for b in notnone_batches]),
            "text2": [b[3] for b in notnone_batches],
            "text_len2": [b[5] for b in notnone_batches], #collate_tensors([torch.tensor(b[5]) for b in notnone_batches]),
            "label": [torch.tensor(int(b[6])) for b in notnone_batches],
        }

        # adapted_batch = {
        #     "motion_1":
        #     collate_tensors([torch.tensor(b[1]).float() for b in notnone_batches]),
        #     "text_1": [b[0] for b in notnone_batches],
        #     "length_1": [b[2] for b in notnone_batches],

        #     "motion_2": collate_tensors([torch.tensor(b[4]).float() for b in notnone_batches]),
        #     "text_2": [b[3] for b in notnone_batches],
        #     "length_2": [b[5] for b in notnone_batches], #collate_tensors([torch.tensor(b[5]) for b in notnone_batches]),
        #     "style_text": [b[6] for b in notnone_batches],
        # }

    elif stage == "cmld":
        notnone_batches.sort(key=lambda x: x[2], reverse=True)
        adapted_batch = {
            "motion":
            collate_tensors([torch.tensor(b[1]).float() for b in notnone_batches]),
            "text": [b[0] for b in notnone_batches],
            "length": [b[2] for b in notnone_batches],
        }
    elif stage == "cmld_tri":
        notnone_batches.sort(key=lambda x: x[2], reverse=True)
        adapted_batch = {
            "motion_1":collate_tensors([torch.tensor(b[1]).float() for b in notnone_batches]),
            "text_1": [b[0] for b in notnone_batches],
            "length_1": [b[2] for b in notnone_batches],

            "motion_1_same":collate_tensors([torch.tensor(b[7]).float() for b in notnone_batches]),
            "text_1_same": [b[6] for b in notnone_batches],
            "length_1_same": [b[8] for b in notnone_batches],
            
            "motion_2":collate_tensors([torch.tensor(b[4]).float() for b in notnone_batches]),
            "text_2": [b[3] for b in notnone_batches],
            "length_2": [b[5] for b in notnone_batches],
        }
    else:
        notnone_batches.sort(key=lambda x: x[2], reverse=True)
        adapted_batch = {
            "motion_1":collate_tensors([torch.tensor(b[1]).float() for b in notnone_batches]),
            "text_1": [b[0] for b in notnone_batches],
            "length_1": [b[2] for b in notnone_batches],
            
            "motion_2":collate_tensors([torch.tensor(b[4]).float() for b in notnone_batches]),
            "text_2": [b[3] for b in notnone_batches],
            "length_2": [b[5] for b in notnone_batches],
        }


    return adapted_batch

def mld_collate(batch):
    """Collate standard seven-field HumanML tuples for the model/evaluator.

    Samples are sorted by descending text length. The returned mapping contains
    padded float ``motion``, ``word_embs``, and ``pos_ohot`` tensors plus ``text``,
    ``length``, ``tokens``, and padded ``text_len``.
    """
    notnone_batches = [b for b in batch if b is not None]
    notnone_batches.sort(key=lambda x: x[3], reverse=True)
    # batch.sort(key=lambda x: x[3], reverse=True)
    adapted_batch = {
        "motion":
        collate_tensors([torch.tensor(b[4]).float() for b in notnone_batches]),
        "text": [b[2] for b in notnone_batches],
        "length": [b[5] for b in notnone_batches],
        "word_embs":
        collate_tensors([torch.tensor(b[0]).float() for b in notnone_batches]),
        "pos_ohot":
        collate_tensors([torch.tensor(b[1]).float() for b in notnone_batches]),
        "text_len":
        collate_tensors([torch.tensor(b[3]) for b in notnone_batches]),
        "tokens": [b[6] for b in notnone_batches],
    }
    return adapted_batch


def custom138_collate(batch):
    """Collate Custom138 tuple variants into the shared model batch schema.

    Samples are sorted by descending target length and ``motion`` is zero-padded to
    float32 ``[B,Tmax,138]``. Every variant returns lists ``text``, ``length``, and
    ``key``. Five/seven/eight-field variants add ``verb``; variants with at least
    six fields add padded ``source_motion``, ``length_source``, and target aliases;
    eight-field variants also add padded float ``target_core_mask``.
    """
    notnone_batches = [b for b in batch if b is not None]
    notnone_batches.sort(key=lambda x: x[2], reverse=True)
    batch_len = len(notnone_batches[0])
    adapted_batch = {
        "text": [b[0] for b in notnone_batches],
        "motion": collate_tensors([torch.tensor(b[1]).float() for b in notnone_batches]),
        "length": [b[2] for b in notnone_batches],
        "key": [b[3] for b in notnone_batches],
    }
    if batch_len in [5, 7, 8]:
        adapted_batch["verb"] = [b[-1] for b in notnone_batches]
    if batch_len >= 6:
        adapted_batch["source_motion"] = collate_tensors([torch.tensor(b[4]).float() for b in notnone_batches])
        adapted_batch["length_source"] = [b[5] for b in notnone_batches]
        adapted_batch["target_motion"] = adapted_batch["motion"]
        adapted_batch["length_target"] = adapted_batch["length"]
    if batch_len >= 8:
        adapted_batch["target_core_mask"] = collate_tensors([torch.tensor(b[6]).float() for b in notnone_batches])
    return adapted_batch


def custom242_collate(batch):
    """Collate Custom242 tuple variants into the shared model batch schema.

    Samples are sorted by descending target length and ``motion`` is zero-padded to
    float32 ``[B,Tmax,242]``. Five-field samples yield ``text``, ``motion``,
    ``length``, ``key``, and ``verb``. Seven-field boundary samples additionally
    yield padded ``source_motion``, ``length_source``, and target aliases.
    """
    notnone_batches = [b for b in batch if b is not None]
    notnone_batches.sort(key=lambda x: x[2], reverse=True)
    batch_len = len(notnone_batches[0])
    adapted_batch = {
        "text": [b[0] for b in notnone_batches],
        "motion": collate_tensors([torch.tensor(b[1]).float() for b in notnone_batches]),
        "length": [b[2] for b in notnone_batches],
        "key": [b[3] for b in notnone_batches],
    }
    if batch_len in [5, 7]:
        adapted_batch["verb"] = [b[-1] for b in notnone_batches]
    if batch_len >= 6:
        adapted_batch["source_motion"] = collate_tensors([torch.tensor(b[4]).float() for b in notnone_batches])
        adapted_batch["length_source"] = [b[5] for b in notnone_batches]
        adapted_batch["target_motion"] = adapted_batch["motion"]
        adapted_batch["length_target"] = adapted_batch["length"]
    return adapted_batch

def motionfix_retarget_collate(batch):
    """Collate MotionFix retarget tuples into paired source/target motion tensors.

    Input tuples are ``(text, source, target, source_len, target_len)`` and are
    sorted by descending source length. Motion outputs are zero-padded float tensors;
    text and lengths remain Python lists.
    """
    notnone_batches = [b for b in batch if b is not None]
    notnone_batches.sort(key=lambda x: x[3], reverse=True)
    # batch.sort(key=lambda x: x[3], reverse=True)
    adapted_batch = {
        "text": [b[0] for b in notnone_batches],
        "source_motion": collate_tensors([torch.tensor(b[1]).float() for b in notnone_batches]),
        "length_source": [b[3] for b in notnone_batches],
        "target_motion": collate_tensors([torch.tensor(b[2]).float() for b in notnone_batches]),
        "length_target": [b[4] for b in notnone_batches],
    }
    return adapted_batch


def a2m_collate(batch):
    """Collate action-to-motion samples and construct their temporal mask.

    Returns:
        Mapping with flattened/permuted ``motion``, integer ``action`` labels,
        ``action_text``, boolean ``mask=[B,T]``, and integer ``length`` tensors.
    """

    databatch = [b[0] for b in batch]
    labelbatch = [b[1] for b in batch]
    lenbatch = [len(b[0][0][0]) for b in batch]
    labeltextbatch = [b[3] for b in batch]

    databatchTensor = collate_tensors(databatch)
    labelbatchTensor = torch.as_tensor(labelbatch).unsqueeze(1)
    lenbatchTensor = torch.as_tensor(lenbatch)

    maskbatchTensor = lengths_to_mask(lenbatchTensor)
    adapted_batch = {
        "motion": databatchTensor.permute(0, 3, 2, 1).flatten(start_dim=2),
        "action": labelbatchTensor,
        "action_text": labeltextbatch,
        "mask": maskbatchTensor,
        "length": lenbatchTensor
    }
    return adapted_batch
