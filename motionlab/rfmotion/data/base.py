"""Shared lazy Lightning DataModule used by derived MotionLab dataset wrappers.

Subclasses provide ``Dataset``, ``name``, ``cfg``, and a small ``_sample_set``.
This base then constructs train/validation/test datasets on first attribute access
and returns PyTorch DataLoaders with the configured collate function and split-
specific batch/worker settings.
"""

from os.path import join as pjoin
import numpy as np
import pytorch_lightning as pl
from torch.utils.data import DataLoader


class BASEDataModule(pl.LightningDataModule):
    """Provide lazy split construction and standard DataLoader factories.

    Args:
        collate_fn: Callable applied to lists of dataset samples, or ``None`` for
            PyTorch's default collation.
        train_batch_size: Training batch size.
        eval_batch_size: Initial validation batch size; ``cfg.EVAL.BATCH_SIZE``
            overrides it when the validation loader is created.
        test_batch_size: Initial test batch size; multimodality mode forces one.
        num_workers: Initial worker count for all splits. Runtime EVAL/TEST worker
            settings override validation/prediction/test loaders.

    Notes:
        All loader factories currently pass ``persistent_workers=True``. PyTorch
        therefore requires the effective ``num_workers`` to be greater than zero.
    """

    def __init__(self, collate_fn, 
                 train_batch_size: int, 
                 eval_batch_size: int,
                 test_batch_size: int,
                 num_workers: int):
        super().__init__()

        # self.dataloader_options = {
        #     "batch_size": batch_size, "num_workers": num_workers,"collate_fn": collate_datastruct_and_text}
        self.train_dataloader_options = {
            "batch_size": train_batch_size,
            "num_workers": num_workers,
            "collate_fn": collate_fn,
        }
        self.eval_dataloader_options = {
            "batch_size": eval_batch_size,
            "num_workers": num_workers,
            "collate_fn": collate_fn,
        }
        self.test_dataloader_options = {
            "batch_size": test_batch_size,
            "num_workers": num_workers,
            "collate_fn": collate_fn,
        }

        # self.collate_fn = collate_fn
        self.persistent_workers = True
        self.is_mm = False
        # Subclasses provide these attributes before the related loader is used:
        # - self.Dataset
        # - self._sample_set => load only a small subset
        #   There is an helper bellow (get_sample_set)
        # - self.nfeats
        # - self.transforms

    def get_sample_set(self, overrides={}):
        """Instantiate a small dataset using saved hyperparameters plus overrides.

        Args:
            overrides: Dataset-constructor values replacing saved hyperparameters.

        Returns:
            ``self.Dataset`` instance using the configured evaluation split file.
        """
        sample_params = self.hparams.copy()
        sample_params.update(overrides)
        split_file = pjoin(eval(f"self.cfg.DATASET.{self.name.upper()}.SPLIT_ROOT"),self.cfg.EVAL.SPLIT + ".txt",)
        return self.Dataset(split_file=split_file, **sample_params)

    def __getattr__(self, item):
        """Lazily create and cache public ``<split>_dataset`` attributes.

        ``val_dataset`` reads ``cfg.EVAL.SPLIT``; other split names are uppercased
        and resolved from ``cfg.<SPLIT>.SPLIT``. Dataset construction receives the
        resolved split file, split name, and saved DataModule hyperparameters.
        """
        # Dataset attributes are cached after the first potentially expensive load.
        if item.endswith("_dataset") and not item.startswith("_"):
            subset = item[:-len("_dataset")]
            item_c = "_" + item
            if item_c not in self.__dict__:
                # todo: config name not consistent
                subset = subset.upper() if subset != "val" else "EVAL"
                split = eval(f"self.cfg.{subset}.SPLIT")
                split_file = pjoin(eval(f"self.cfg.DATASET.{self.name.upper()}.SPLIT_ROOT"),eval(f"self.cfg.{subset}.SPLIT") + ".txt",)
                self.__dict__[item_c] = self.Dataset(split_file=split_file,split=split, **self.hparams)
            return getattr(self, item_c)
        classname = self.__class__.__name__
        raise AttributeError(f"'{classname}' object has no attribute '{item}'")

    def setup(self, stage=None):
        """Materialize datasets required by Lightning's fit or test stage."""
        self.stage = stage
        # Use the getter the first time to load the data
        if stage in (None, "fit"):
            _ = self.train_dataset
            _ = self.val_dataset
        if stage in (None, "test"):
            _ = self.test_dataset

    def train_dataloader(self):
        """Return the shuffled training loader with configured batch collation."""
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            persistent_workers=True,
            **self.train_dataloader_options,
        )

    def predict_dataloader(self):
        """Return an unshuffled test-split loader for prediction."""
        dataloader_options = self.test_dataloader_options.copy()
        dataloader_options[
            "batch_size"] = 1 if self.is_mm else self.cfg.TEST.BATCH_SIZE
        dataloader_options["num_workers"] = self.cfg.TEST.NUM_WORKERS
        dataloader_options["shuffle"] = False
        return DataLoader(
            self.test_dataset,
            persistent_workers=True,
            **dataloader_options,
        )

    def val_dataloader(self):
        """Return an unshuffled validation loader using ``cfg.EVAL`` settings."""
        dataloader_options = self.eval_dataloader_options.copy()
        dataloader_options["batch_size"] = self.cfg.EVAL.BATCH_SIZE
        dataloader_options["num_workers"] = self.cfg.EVAL.NUM_WORKERS
        dataloader_options["shuffle"] = False
        return DataLoader(
            self.val_dataset,
            persistent_workers=True,
            **dataloader_options,
        )

    def test_dataloader(self):
        """Return an unshuffled test loader, using batch size one in MM mode."""
        dataloader_options = self.test_dataloader_options.copy()
        if self.is_mm:
            dataloader_options["batch_size"] = 1 
        dataloader_options["num_workers"] = self.cfg.TEST.NUM_WORKERS
        # dataloader_options["drop_last"] = True
        dataloader_options["shuffle"] = False
        return DataLoader(
            self.test_dataset,
            persistent_workers=True,
            **dataloader_options,
        )
