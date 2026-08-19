"""Legacy dataset-mixture samplers retained by the derived MotionLab stack.

These strategies balance concatenated datasets by inverse dataset size or explicit
mixture allocations. They yield batches of global ``ConcatDataset`` indices, except
``mix_datasets_anysize`` which returns a ``WeightedRandomSampler`` of individual
indices. NumPy/Python/PyTorch global RNG state controls sampling; no class accepts a
dedicated generator or seed.
"""

import numpy as np
import random
from torch.utils.data import Sampler, ConcatDataset

class PercBatchSampler(Sampler):
    """Draw inverse-size-weighted batches with Python sampling replacement.

    Args:
        data_source: Legacy container exposing ``.datasets`` for weight construction
            and iterable elements whose lengths sum to the intended index range.
        batch_size: Positive maximum number of sampled indices per yielded batch.

    Notes:
        ``random.choices`` samples with replacement even though all indices are
        shuffled first. The final batch may be smaller than ``batch_size``.
    """

    def __init__(self, data_source, batch_size):
        self.datasets = data_source
        self.batch_size = batch_size
        self.weights = self._calculate_weights()
        self.total_size = sum(len(d) for d in data_source)

    def _calculate_weights(self):
        """Assign each child dataset a per-sample inverse-size weight."""
        sizes = [len(d) for d in self.datasets.datasets]
        inv_prob = 1 / np.array(sizes, dtype=float)
        inv_prob /= inv_prob.sum()
        weights = np.concatenate([np.full(size, fill_value=weight) for size, weight in zip(sizes, inv_prob)])
        return weights

    def __iter__(self):
        indices = list(range(self.total_size))
        random.shuffle(indices)
        chosen_indices = random.choices(indices, weights=self.weights, k=self.total_size)  # Sampling is with replacement.
        batches = [chosen_indices[i:i + self.batch_size] for i in range(0, self.total_size, self.batch_size)]
        return iter(batches)

    def __len__(self):
        return (self.total_size + self.batch_size - 1) // self.batch_size

# Example usage assuming `datasets` is a list of PyTorch Dataset objects
# batch_sampler = PercBatchSampler(datasets, batch_size=10)
import torch
from torch.utils.data import DataLoader, Dataset, ConcatDataset, WeightedRandomSampler
import numpy as np

class CustomBatchSampler:
    """Legacy wrapper that constructs but does not iterate its weighted sampler.

    Args:
        data_source: ``ConcatDataset`` whose children are nonempty.
        batch_size: Positive maximum batch size.

    Notes:
        Construction stores a ``WeightedRandomSampler`` in ``self.sampler`` with
        epoch size ``num_datasets * min_dataset_size``. The retained ``__iter__``
        instead references undefined ``self.weights`` and currently raises
        ``AttributeError`` before yielding a batch.
    """

    def __init__(self, data_source, batch_size):
        self.concat_dataset = data_source
        self.batch_size = batch_size
        self.sampler = self.create_weighted_sampler(data_source)

    def create_weighted_sampler(self, concat_dataset):
        """Create an inverse-size sampler without replacement for a short epoch."""
        dsize = [len(d) for d in concat_dataset.datasets]
        min_len = min(dsize)
        inv_prob = 1 / np.array(dsize, dtype=float)
        inv_prob /= sum(inv_prob)  # Normalize probabilities

        # Create weights for each sample in the ConcatDataset
        sampler_weights = np.array([])
        for ds, ip in zip(dsize, inv_prob):
            sampler_weights = np.append(sampler_weights, ip * np.ones(ds))

        # Compute epoch size based on the smallest dataset times number of datasets
        epoch_size = int(len(concat_dataset.datasets) * min_len)
        return WeightedRandomSampler(weights=sampler_weights, num_samples=epoch_size, replacement=False)


    def __iter__(self):
        indices = list(range(len(self.concat_dataset)))
        chosen_indices = np.random.choice(indices, size=len(indices), replace=False, p=self.weights)
        batch_indices = [chosen_indices[i:i + self.batch_size] for i in range(0, len(chosen_indices), self.batch_size)]
        for batch in batch_indices:
            yield batch
    # def __iter__(self):
    #     batch = []
    #     for idx in self.sampler:
    #         batch.append(idx)
    #         if len(batch) == self.batch_size:
    #             yield batch
    #             batch = []
    #     if batch:
    #         yield batch  # Yield any remaining items as the last batch

    def __len__(self):
        return (len(self.concat_dataset) + self.batch_size - 1) // self.batch_size

# Assuming your ConcatDataset is already defined and initialized
# concat_dataset = ConcatDataset([YourDataset1(), YourDataset2(), YourDataset3()])
# batch_size = 10

# # Create an instance of your custom batch sampler
# ratio_batch_sampler = CustomBatchSampler(concat_dataset, batch_size)

# # Create DataLoader with the custom batch sampler
# dataloader_options = {'num_workers': 4, 'pin_memory': True}
# train_dataloader = DataLoader(concat_dataset,
#                               batch_sampler=ratio_batch_sampler,
#                               **dataloader_options)

# # Example of iterating over the DataLoader
# for batch in train_dataloader:
#     # process_batch(batch)  # Implement your batch processing logic
#     print(batch)  # Just print batch indices for demonstration
import torch
import numpy as np
from torch.utils.data import ConcatDataset, DataLoader, Sampler

class CustomBatchSamplerV2(Sampler):
    """Yield inverse-size-weighted replacement samples for balanced short epochs.

    ``epoch_size`` is ``num_datasets * min_dataset_size``. The supplied
    ``mix_percentages`` is retained as ``percs`` but does not affect the inverse-size
    probabilities. Batches may be short only at the epoch tail.

    Args:
        concat_dataset: ``ConcatDataset`` containing nonempty child datasets.
        batch_size: Positive maximum number of indices per batch.
        mix_percentages: Compatibility value stored but not used for sampling.
    """

    def __init__(self, concat_dataset, batch_size, mix_percentages):
        self.concat_dataset = concat_dataset
        self.batch_size = batch_size
        self.percs = mix_percentages
        self.sizes = [len(d) for d in concat_dataset.datasets]
        self.weights = self._calculate_weights()
        print(mix_percentages)
        self.epoch_size = len(concat_dataset.datasets) * min(self.sizes)  # Samples per epoch
        # import ipdb;ipdb.set_trace()
    def _calculate_weights(self):
        """Return normalized per-sample weights giving equal child-dataset mass."""
        inv_prob = np.array([1.0 / size for size in self.sizes])
        inv_prob /= np.sum(inv_prob)  # Normalize probabilities
        weights = []
        for size, weight in zip(self.sizes, inv_prob):
            weights.extend([weight] * size)
        weights = np.array(weights)
        weights /= np.sum(weights)  # Ensure weights sum to exactly 1
        print(len(weights))
        # import ipdb;ipdb.set_trace()
        return weights

    def __iter__(self):
        total_samples = self.epoch_size
        # Ensure weights sum to 1
        self.weights /= np.sum(self.weights)
        indices = np.random.choice(len(self.concat_dataset), total_samples, 
                                   replace=True, p=self.weights)
        for i in range(0, total_samples, self.batch_size):
            yield indices[i:i + self.batch_size]

    def __len__(self):
        return (self.epoch_size + self.batch_size - 1) // self.batch_size

import numpy as np
from torch.utils.data import Sampler, ConcatDataset

class CustomBatchSamplerV3(Sampler):
    """Batch sampler using explicit dataset percentages on a 0--100 scale."""

    def __init__(self, concat_dataset, batch_size, mix_percentages):
        """Precompute explicit 0--100 percentage allocations for a short epoch.

        Args:
            concat_dataset: Concatenated named child datasets.
            batch_size: Positive number of indices per yielded full batch.
            mix_percentages: Mapping from each ``dataset.name`` to a percentage on
                the 0--100 scale. Per-dataset counts are floored after multiplying
                by ``epoch_size = num_datasets * min_dataset_size``.
        """
        self.concat_dataset = concat_dataset
        self.batch_size = batch_size
        self.percs = mix_percentages
        self.dataset_names = [d.name for d in concat_dataset.datasets]
        self.sizes = [len(d) for d in concat_dataset.datasets]
        self.min_size = min(self.sizes)
        self.epoch_size = len(concat_dataset.datasets) * self.min_size  # Epoch size as #datasets * min(dataset size)
        self.dataset_indices = self._calculate_dataset_indices()

    def _calculate_dataset_indices(self):
        """Sample each child allocation with replacement in global index space."""
        dataset_start_idx = 0
        dataset_indices = []

        for dataset, dataset_size in zip(self.concat_dataset.datasets, self.sizes):
            dataset_percentage = self.percs[dataset.name]
            num_samples = int(np.floor(dataset_percentage / 100 * self.epoch_size))

            indices = np.random.choice(range(dataset_start_idx, dataset_start_idx + dataset_size), 
                                       num_samples, replace=True)
            dataset_indices.append(indices)
            dataset_start_idx += dataset_size
        
        return dataset_indices

    def __iter__(self):
        """Shuffle precomputed allocations and yield full batches, dropping the tail."""
        batch_indices = []

        # Create full epoch indices by flattening the list of indices arrays
        combined_indices = np.concatenate(self.dataset_indices)
        np.random.shuffle(combined_indices)  # Shuffle to ensure mixing

        for i in range(0, len(combined_indices), self.batch_size):
            batch = combined_indices[i:i + self.batch_size]
            if len(batch) < self.batch_size:
                continue  # Skip the last batch if it's not full
            batch_indices.append(batch)

        for batch in batch_indices:
            yield batch

    def __len__(self):
        return (self.epoch_size + self.batch_size - 1) // self.batch_size


import numpy as np
from torch.utils.data import Sampler, ConcatDataset

class CustomBatchSamplerV4(Sampler):
    """Batch sampler using explicit per-batch dataset fractions on a 0--1 scale."""

    def __init__(self, concat_dataset, batch_size, mix_percentages):
        """Initialize per-batch fractional allocations over named child datasets.

        Args:
            concat_dataset: Concatenated named child datasets.
            batch_size: Required exact size of each yielded batch.
            mix_percentages: Mapping from ``dataset.name`` to fractions multiplied
                directly by ``batch_size`` (for example, ``0.5`` means half).

        Notes:
            ``epoch_size`` is ``num_datasets * min_dataset_size``. Each batch draws
            from each child without replacement, but different batches are sampled
            independently and can repeat the same examples.
        """
        self.concat_dataset = concat_dataset
        self.batch_size = batch_size
        self.percs = mix_percentages
        self.dataset_names = [d.name for d in concat_dataset.datasets]
        self.sizes = [len(d) for d in concat_dataset.datasets]
        self.min_size = min(self.sizes)
        self.epoch_size = len(concat_dataset.datasets) * self.min_size  # Epoch size as #datasets * min(dataset size)
        self.dataset_indices = self._calculate_dataset_indices()
        # import ipdb;ipdb.set_trace()
    def _calculate_dataset_indices(self):
        """Build each child's contiguous global ``ConcatDataset`` index range."""
        dataset_start_idx = 0
        dataset_indices = []

        for dataset, dataset_size in zip(self.concat_dataset.datasets, self.sizes):
            indices = np.arange(dataset_start_idx, dataset_start_idx + dataset_size)
            dataset_indices.append(indices)
            dataset_start_idx += dataset_size
        # import ipdb;ipdb.set_trace()
        return dataset_indices

    def __iter__(self):
        """Sample and shuffle exact-size mixed batches, omitting incomplete ones."""
        batch_indices = []
        # import ipdb;ipdb.set_trace()
        samples_per_dataset_per_batch = {
            name: int(np.floor(self.percs[name] * self.batch_size)) 
            for name in self.dataset_names
        }

        for _ in range((self.epoch_size + self.batch_size - 1) // self.batch_size):
            batch = []
            for dataset_indices, name in zip(self.dataset_indices, self.dataset_names):
                num_samples = samples_per_dataset_per_batch[name]
                if num_samples > 0:
                    batch.extend(np.random.choice(dataset_indices, num_samples, replace=False))
                
            # Fill remaining batch size if necessary
            if len(batch) < self.batch_size:
                additional_samples = self.batch_size - len(batch)
                for dataset_indices, name in zip(self.dataset_indices, self.dataset_names):
                    if additional_samples <= 0:
                        break
                    additional_samples_needed = min(additional_samples, samples_per_dataset_per_batch[name])
                    if additional_samples_needed > 0:
                        batch.extend(np.random.choice(dataset_indices, additional_samples_needed, replace=False))
                    additional_samples -= additional_samples_needed

            if len(batch) == self.batch_size:
                np.random.shuffle(batch)  # Shuffle to ensure mixing
                batch_indices.append(batch)
        # import ipdb;ipdb.set_trace()
        for batch in batch_indices:
            yield batch

    def __len__(self):
        return (self.epoch_size + self.batch_size - 1) // self.batch_size



def mix_datasets_anysize(data_list):
    """Create an inverse-size weighted sampler for multiple nonempty datasets.

    Args:
        data_list: Sequence of datasets whose concatenated sample order is used by
            the downstream loader.

    Returns:
        ``WeightedRandomSampler`` without replacement, drawing
        ``len(data_list) * min(dataset_sizes)`` global indices per epoch.
    """
    import torch
    # Size of each dataset in the list
    dsize = np.array([len(d) for d in data_list])
    # Determine the epoch size based on the smallest dataset
    min_len = min(dsize)
    inv_prob = 1 / dsize
    # Normalise to sum to 1
    inv_prob /= sum(inv_prob)
    sampler_weights = np.array([])
    for ds, ip in zip(dsize, inv_prob):
        sampler_weights = np.append(sampler_weights, ip * np.ones(ds))
    epoch_size = int(len(data_list) * min_len)
    
    sampler = torch.utils.data.WeightedRandomSampler(weights=sampler_weights,
                                                     num_samples=epoch_size,
                                                     replacement=False)
    return sampler
