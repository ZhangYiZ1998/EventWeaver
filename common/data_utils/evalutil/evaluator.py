"""Legacy two-person generation datasets and InterCLIP evaluation wrapper."""

from os.path import join as pjoin
import random
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import copy
from evalutil.evaluator_models import InterCLIP
from tqdm import tqdm
from data.datasetutil import MotionNormalizer
from data.motiondataset import TwoPersonDataset
from torch.nn.utils.rnn import pad_sequence
class EvaluationDataset(Dataset):
    """Materialize generated two-person motions for retrieval evaluation.

    Construction runs ``model.forward_test`` over the supplied ground-truth
    dataset in shuffled order. Each generated sample is inverse-normalized,
    reshaped to two actors, and zero-padded to ``dataset.max_length``. A random
    subset of iteration positions is generated ``mm_num_repeats`` times for
    multimodality evaluation; Python's global ``random`` state controls that
    selection.

    Args:
        model: Generation model exposing ``forward_test(batch)`` and returning
            ``batch["output"]`` with a flattened two-actor feature axis.
        dataset: Dataset yielding ``(name, text, motion1, motion2, lengths,
            trajpic, xzlim)`` and exposing ``max_length``.
        device: Device used for the model and trajectory conditions.
        mm_num_samples: Number of shuffled iteration positions selected for
            repeated generation.
        mm_num_repeats: Number of generations retained for each selected
            multimodality prompt.
    """

    def __init__(self, model, dataset, device, mm_num_samples, mm_num_repeats):
        self.normalizer = MotionNormalizer()
        self.model = model.to(device)
        self.model.eval()
        dataloader = DataLoader(dataset, batch_size=1, num_workers=0, shuffle=True)
        self.max_length = dataset.max_length


        idxs = list(range(len(dataset)))
        random.shuffle(idxs)
        mm_idxs = idxs[:mm_num_samples]

        generated_motions = []
        mm_generated_motions = []
        # Pre-process all target captions
        with torch.no_grad():
            for i, data in tqdm(enumerate(dataloader)):

                name, text, motion1, motion2, motion_lens, trajpic, xzlim = data
                p1traj = motion1[:, :,[0,2]]
                p2traj = motion2[:, :,[0,2]]
                trajgt = np.concatenate([p1traj, p2traj], axis=0)
                trajpic,xzlim = trajpic.to(device), xzlim.to(device)
                batch = {}
                if i in mm_idxs:
                    batch["text"] = list(text) * mm_num_repeats
                    batch['trajcond'] = trajpic.repeat(mm_num_repeats, *[1] * (trajpic.dim() - 1))
                    batch['xzlim'] = xzlim.repeat(mm_num_repeats, *[1] * (xzlim.dim() - 1))
                else:
                    batch["text"] = list(text)
                    batch['trajcond'] = trajpic
                    batch['xzlim'] = xzlim
                batch["motion_lens"] = motion_lens
                
                batch = self.model.forward_test(batch)
                motions_output = batch["output"].reshape(batch["output"].shape[0], batch["output"].shape[1], 2, -1)
                motions_output = self.normalizer.backward(motions_output.cpu().detach().numpy())


                B,T = motions_output.shape[0], motions_output.shape[1]
                if T < self.max_length:
                    padding_len = self.max_length - T
                    D = motions_output.shape[-1]
                    padding_zeros = np.zeros((B, padding_len, 2, D))
                    motions_output = np.concatenate((motions_output, padding_zeros), axis=1)
                assert motions_output.shape[1] == self.max_length


                sub_dict = {'motion1': motions_output[0, :,0],
                            'motion2': motions_output[0, :,1],
                            'motion_lens': motion_lens[0],
                            'text': text[0]}
                generated_motions.append(sub_dict)
                if i in mm_idxs:
                    mm_sub_dict = {'mm_motions': motions_output,
                                   'motion_lens': motion_lens[0],
                                   'trajgt': trajgt,
                                    'text': text[0]}
                    mm_generated_motions.append(mm_sub_dict)


        self.generated_motions = generated_motions
        self.mm_generated_motions = mm_generated_motions

    def __len__(self):
        return len(self.generated_motions)

    def __getitem__(self, item):
        data = self.generated_motions[item]
        motion1, motion2, motion_lens, text = data['motion1'], data['motion2'], data['motion_lens'], data['text']
        return "generated", text, motion1, motion2, motion_lens


class MMGeneratedDataset(Dataset):
    """Expose repeated generations from :class:`EvaluationDataset`.

    Each item returns both actor arrays with shape ``(R, T, D)``, a repeated
    ``(R,)`` length array, and the paired ground-truth root trajectories.
    """
    def __init__(self, motion_dataset):
        self.dataset = motion_dataset.mm_generated_motions

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        data = self.dataset[item]
        mm_motions = data['mm_motions']
        trajgt = data['trajgt']
        motion_lens = data['motion_lens']
        mm_motions1 = mm_motions[:,:,0]
        mm_motions2 = mm_motions[:,:,1]
        text = data['text']
        motion_lens = np.array([motion_lens]*mm_motions1.shape[0])
        return "mm_generated", text, mm_motions1, mm_motions2, motion_lens, trajgt


def collate(batch):
    """Pad legacy two-person samples and retain the first 12 joint channels.

    Args:
        batch: Samples ``(name, text, motion1, motion2, length)`` whose motion
            tensors have shape ``(T, J, D)``.

    Returns:
        Names, texts, two padded tensors of shape ``(B, T_max, J, 12)``, and a
        CPU int64 length tensor with shape ``(B,)``.
    """
    name, text, motion1, motion2, lengths = zip(*batch)

    motion1 = pad_sequence(motion1, batch_first=True)           # (B, T, ...)
    motion2 = pad_sequence(motion2, batch_first=True)           # (B, T, ...)
    motion1 = motion1[:,:,:,:12]
    motion2 = motion2[:,:,:,:12]
    lengths = torch.tensor(lengths, dtype=torch.long)

    return  name,text,motion1, motion2, lengths

def get_dataset_motion_loader(opt, batch_size):
    """Build the shuffled, drop-last ground-truth test loader.

    The input options are deep-copied before constructing
    ``TwoPersonDataset(split="test")``. The returned loader uses
    :func:`collate` and emits only full batches.
    """
    opt = copy.deepcopy(opt)

    dataset = TwoPersonDataset(opt,split='test')
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=0, drop_last=True, shuffle=True, collate_fn=collate)

    print('Ground Truth Dataset Loading Completed!!!')
    return dataloader, dataset




def get_motion_loader(batch_size, model, ground_truth_dataset, device, mm_num_samples, mm_num_repeats):
    """Generate evaluation data and return standard and multimodality loaders.

    The standard loader shuffles and drops its last incomplete batch. The
    multimodality loader uses batch size one and preserves every selected
    prompt.
    """
    dataset = EvaluationDataset(model, ground_truth_dataset, device, mm_num_samples=mm_num_samples, mm_num_repeats=mm_num_repeats)
    mm_dataset = MMGeneratedDataset(dataset)

    motion_loader = DataLoader(dataset, batch_size=batch_size, drop_last=True, num_workers=0, shuffle=True)
    mm_motion_loader = DataLoader(mm_dataset, batch_size=1, num_workers=0)

    print('Generated Dataset Loading Completed!!!')

    return motion_loader, mm_motion_loader




def build_models(cfg):
    """Load the legacy InterCLIP evaluator from ``cfg.CKPT``.

    Args:
        cfg: Configuration object containing architecture fields and ``CKPT``.

    Returns:
        An ``InterCLIP`` instance on CPU. The checkpoint must contain a
        ``state_dict``; leading ``interclip.`` prefixes are stripped and the
        result is loaded strictly.

    Raises:
        FileNotFoundError: If ``cfg.CKPT`` cannot be opened.
        KeyError: If the checkpoint has no ``state_dict`` mapping.
        RuntimeError: If the state dictionary does not exactly match the
            configured model.
    """
    model = InterCLIP(cfg)

    checkpoint = torch.load(cfg.CKPT, map_location="cpu")
    # checkpoint = torch.load(pjoin('checkpoints/interclip/model/5.ckpt'),map_location="cpu")
    for k in list(checkpoint["state_dict"].keys()):
        if "interclip" in k:
            checkpoint["state_dict"][k.replace("interclip.", "")] = checkpoint["state_dict"].pop(k)
    model.load_state_dict(checkpoint["state_dict"], strict=True)

    # print('Loading Evaluation Model Wrapper (Epoch %d) Completed!!' % (checkpoint['epoch']))
    return model


class EvaluatorModelWrapper(object):
    """Run a checkpointed legacy InterCLIP evaluator on two-person batches.

    The wrapper concatenates the two actors' final feature axes, flattens the
    joint/features dimensions, and moves tensors to ``device``. For efficient
    motion encoding it sorts samples by decreasing length; returned embeddings
    therefore follow that sorted order rather than the caller's input order.
    """

    def __init__(self, cfg, device):

        self.model = build_models(cfg)
        self.cfg = cfg
        self.device = device

        self.model = self.model.to(device)
        self.model.eval()


    def get_co_embeddings(self, batch_data):
        """Encode paired text and two-person motion in length-sorted order.

        Args:
            batch_data: Mutable sequence containing ``(name, text, motion1,
                motion2, motion_lens)`` plus up to two ignored trailing fields.
                Motion tensors have shape ``(B, T, J, D)`` and are concatenated
                actor-wise before flattening to ``(B, T, J*2D)``.

        Returns:
            ``(text_embedding, motion_embedding)`` tensors with shape
            ``(B, 512)`` on the wrapper device. Both follow descending motion
            length, not original input order.
        """
        with torch.no_grad():
            if len(batch_data) == 7:
                del batch_data[-1]
                del batch_data[-1]
            name, text, motion1, motion2, motion_lens = batch_data
            motion1 = motion1.detach().float()  # .to(self.device)
            motion2 = motion2.detach().float()  # .to(self.device)
            motions = torch.cat([motion1, motion2], dim=-1)
            motions = motions.detach().to(self.device).float()

            align_idx = np.argsort(motion_lens.data.tolist())[::-1].copy()
            motions = motions[align_idx]
            motion_lens = motion_lens[align_idx]
            text = list(text)

            B, T = motions.shape[:2]
            cur_len = torch.LongTensor([min(T, m_len) for m_len in motion_lens]).to(self.device)
            padded_len = cur_len.max()

            batch = {}
            batch["text"] = text
            batch["motions"] = motions.reshape(B, T, -1)[:, :padded_len]
            batch["motion_lens"] = motion_lens

            '''Motion Encoding'''
            motion_embedding = self.model.encode_motion(batch)['motion_emb']

            '''Text Encoding'''
            text_embedding = self.model.encode_text(batch)['text_emb'][align_idx]

        return text_embedding, motion_embedding

    def get_motion_embeddings(self, batch_data):
        """Encode two-person motion and return length-sorted embeddings.

        Args:
            batch_data: Mutable sequence with the same core fields as
                :meth:`get_co_embeddings` and up to two ignored trailing
                fields. Trailing fields are removed in place.

        Returns:
            Motion embeddings with shape ``(B, 512)`` on the wrapper device,
            ordered by descending input length.
        """
        with torch.no_grad():
            if len(batch_data) == 7:
                del batch_data[-1]
                del batch_data[-1]
            elif len(batch_data) == 6:
                del batch_data[-1]
            name, text, motion1, motion2, motion_lens = batch_data
            motion1 = motion1.detach().float()  # .to(self.device)
            motion2 = motion2.detach().float()  # .to(self.device)
            motions = torch.cat([motion1, motion2], dim=-1)
            motions = motions.detach().to(self.device).float()

            align_idx = np.argsort(motion_lens.data.tolist())[::-1].copy()
            motions = motions[align_idx]
            motion_lens = motion_lens[align_idx]
            text = list(text)

            B, T = motions.shape[:2]
            cur_len = torch.LongTensor([min(T, m_len) for m_len in motion_lens]).to(self.device)
            padded_len = cur_len.max()

            batch = {}
            batch["text"] = text
            batch["motions"] = motions.reshape(B, T, -1)[:, :padded_len]
            batch["motion_lens"] = motion_lens

            '''Motion Encoding'''
            motion_embedding = self.model.encode_motion(batch)['motion_emb']

        return motion_embedding
