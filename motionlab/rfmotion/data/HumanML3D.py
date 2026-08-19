"""Derived MotionLab DataModule wrappers for legacy HumanML-family datasets.

The wrappers select an existing dataset implementation by configured name, expose
lazy Lightning loaders through :class:`BASEDataModule`, and translate between the
normalized HumanML feature representation and 22-joint positions. They are retained
for compatibility with the broader derived stack and are separate from Custom138/
Custom242 event-cache training.
"""

import numpy as np
import torch

from rfmotion.data.humanml.scripts.motion_process import (process_file,
                                                     recover_from_ric)

from .base import BASEDataModule
from .humanml.data.dataset import Text2MotionDatasetV2, MotionFixRetarget, Text2MotionDatasetCMLDTest, AllDataset


class HumanML3DDataModule(BASEDataModule):
    """Configure HumanML, style, retarget, or combined legacy datasets.

    Args:
        cfg: Configuration with split names, loader settings, multimodality sample
            count, and dataset-specific ``SPLIT_ROOT``.
        dataset_name: One of ``humanml3d``, ``humanml3d_100style``,
            ``motionfix_retarget``, or ``all`` (case-insensitive).
        train_batch_size: Training loader batch size.
        eval_batch_size: Default validation loader batch size; runtime config may
            override it in the base class.
        test_batch_size: Default test loader batch size.
        num_workers: Worker count passed to inherited loader options.
        collate_fn: Optional dataset-specific batch collator.
        phase: Compatibility phase label retained in saved hyperparameters.
        **kwargs: Additional hyperparameters forwarded through Lightning storage.

    Notes:
        The constructor instantiates a tiny validation sample to infer ``nfeats``
        and loads motion/evaluator statistics from configured hyperparameters and
        ``datasets/<dataset_name>`` assets.
    """

    def __init__(self,
                 cfg,
                 dataset_name,
                 train_batch_size,
                 eval_batch_size,
                 test_batch_size,
                 num_workers,
                 collate_fn=None,
                 phase="train",
                 **kwargs):
        super().__init__(train_batch_size=train_batch_size,
                         eval_batch_size=eval_batch_size,
                         test_batch_size=test_batch_size,
                         num_workers=num_workers,
                         collate_fn=collate_fn)
        self.save_hyperparameters(logger=False)
        self.name = dataset_name
        self.njoints = 22
        if dataset_name.lower() in ["humanml3d"]:
            self.Dataset = Text2MotionDatasetV2
        elif dataset_name.lower() in ["humanml3d_100style"]:
            self.Dataset = Text2MotionDatasetCMLDTest
        elif dataset_name.lower() in ["motionfix_retarget"]:
            self.Dataset = MotionFixRetarget
        elif dataset_name.lower() in ["all"]:
            self.Dataset = AllDataset

        self.cfg = cfg
        sample_overrides = {
            "split": "val",
            "tiny": True,
            "progress_bar": False
        }
        self._sample_set = self.get_sample_set(overrides=sample_overrides)
        # A tiny sample avoids loading the full split merely to infer feature width.
        self.nfeats = self._sample_set.nfeats
        # self.transforms = self._sample_set.transforms
        self.mean_motion = torch.tensor(np.load('./datasets/{}/mean_motion.npy'.format(dataset_name)))
        self.std_motion = torch.tensor(np.load('./datasets/{}/std_motion.npy'.format(dataset_name)))
        self.mean = torch.tensor(self.hparams.mean)
        self.std = torch.tensor(self.hparams.std)

    def feats2joints(self, features):
        """Recover 22 joint positions from normalized HumanML features.

        Args:
            features: Floating tensor ``[...,T,D]`` in the module's training
                normalization and on any torch device.

        Returns:
            Tensor ``[...,T,22,3]`` reconstructed by ``recover_from_ric`` on the
            input device/dtype.
        """
        mean = torch.tensor(self.hparams.mean).to(features)
        std = torch.tensor(self.hparams.std).to(features)
        features = features * std + mean
        return recover_from_ric(features, self.njoints)

    def joints2feats(self, features):
        """Convert joint positions to the legacy HumanML feature representation.

        Args:
            features: Motion joint coordinates accepted by ``process_file``.

        Returns:
            The first feature array returned by ``process_file``; this method does
            not apply the module's mean/std normalization.
        """
        features = process_file(features, self.njoints)[0]
        # mean = torch.tensor(self.hparams.mean).to(features)
        # std = torch.tensor(self.hparams.std).to(features)
        # features = (features - mean) / std
        return features

    def renorm4t2m(self, features):
        """Map training-normalized features to T2M-evaluator normalization.

        Args:
            features: Floating tensor ``[...,T,D]`` in original training stats.

        Returns:
            Tensor of the same shape/device/dtype, denormalized with ``mean/std``
            and standardized with ``mean_eval/std_eval``.
        """
        ori_mean = torch.tensor(self.hparams.mean).to(features)
        ori_std = torch.tensor(self.hparams.std).to(features)
        eval_mean = torch.tensor(self.hparams.mean_eval).to(features)
        eval_std = torch.tensor(self.hparams.std_eval).to(features)
        features = features * ori_std + ori_mean
        features = (features - eval_mean) / eval_std
        return features

    def mm_mode(self, mm_on=True):
        """Toggle the random multimodality subset used by the test loader.

        Enabling stores the full ``test_dataset.name_list`` and replaces it with
        ``TEST.MM_NUM_SAMPLES`` unique names sampled without replacement. Disabling
        restores the stored list. NumPy's global RNG controls selection.
        """
        if mm_on:
            self.is_mm = True
            self.name_list = self.test_dataset.name_list
            self.mm_list = np.random.choice(self.name_list,
                                            self.cfg.TEST.MM_NUM_SAMPLES,
                                            replace=False)
            self.test_dataset.name_list = self.mm_list
        else:
            self.is_mm = False
            self.test_dataset.name_list = self.name_list
