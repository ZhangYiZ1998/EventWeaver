"""Numerical embedding metrics used by the event138 evaluation package.

The public functions implement matching distance, text-to-motion R-precision,
activation statistics/FID, diversity, and multimodality. Activation-based metrics
retain the evaluator's fixed embedding scale of 6 for compatibility with reported
results.
"""

import numpy as np
from scipy import linalg
emb_scale = 6

# (X - X_train)*(X - X_train) = -2X*X_train + X*X + X_train*X_train
def euclidean_distance_matrix(matrix1, matrix2):
    """Compute all pairwise Euclidean distances between two embedding sets.

    Args:
        matrix1: Numeric array of shape ``[N1, D]``.
        matrix2: Numeric array of shape ``[N2, D]``.

    Returns:
        Array of shape ``[N1, N2]`` where element ``[i, j]`` is the Euclidean
        distance between ``matrix1[i]`` and ``matrix2[j]``.
    """
    assert matrix1.shape[1] == matrix2.shape[1]
    d1 = -2 * np.dot(matrix1, matrix2.T)    # shape (num_test, num_train)
    d2 = np.sum(np.square(matrix1), axis=1, keepdims=True)    # shape (num_test, 1)
    d3 = np.sum(np.square(matrix2), axis=1)     # shape (num_train, )
    dists = np.sqrt(d1 + d2 + d3)  # broadcasting
    return dists

def calculate_top_k(mat, top_k):
    """Mark whether each row's aligned positive appears within its top-K ranking.

    Args:
        mat: Integer ranking matrix of shape ``[N, N]``. Row ``i`` lists candidate
            indices in ascending distance order, and candidate ``i`` is its positive.
        top_k: Number of cumulative rank columns to return; must not exceed ``N``.

    Returns:
        Boolean array of shape ``[N, top_k]``. Column ``k - 1`` indicates whether the
        positive appears in the first ``k`` ranked candidates.
    """
    size = mat.shape[0]
    gt_mat = np.expand_dims(np.arange(size), 1).repeat(size, 1)
    bool_mat = (mat == gt_mat)
    correct_vec = False
    top_k_list = []
    for i in range(top_k):
#         print(correct_vec, bool_mat[:, i])
        correct_vec = (correct_vec | bool_mat[:, i])
        # print(correct_vec)
        top_k_list.append(correct_vec[:, None])
    top_k_mat = np.concatenate(top_k_list, axis=1)
    return top_k_mat


def calculate_R_precision(embedding1, embedding2, top_k, sum_all=False):
    """Compute aligned-pair text-to-motion cumulative R-precision.

    Args:
        embedding1: Query embeddings of shape ``[N, D]``.
        embedding2: Candidate embeddings of shape ``[N, D]``; row ``i`` is the
            positive for query ``i``.
        top_k: Largest retrieval rank to evaluate.
        sum_all: Return hit counts per rank instead of per-query indicators.

    Returns:
        Boolean ``[N, top_k]`` hit matrix, or integer ``[top_k]`` counts when
        ``sum_all`` is true.
    """
    dist_mat = euclidean_distance_matrix(embedding1, embedding2)
    argmax = np.argsort(dist_mat, axis=1)
    top_k_mat = calculate_top_k(argmax, top_k)
    if sum_all:
        return top_k_mat.sum(axis=0)
    else:
        return top_k_mat


def calculate_matching_score(embedding1, embedding2, sum_all=False):
    """Measure Euclidean distance between row-aligned text and motion embeddings.

    Args:
        embedding1: First embedding array of shape ``[N, D]``.
        embedding2: Second embedding array of the same shape.
        sum_all: Return the total distance rather than one value per row.

    Returns:
        Distance array of shape ``[N]``, or a scalar sum when ``sum_all`` is true.
    """
    assert len(embedding1.shape) == 2
    assert embedding1.shape[0] == embedding2.shape[0]
    assert embedding1.shape[1] == embedding2.shape[1]

    dist = linalg.norm(embedding1 - embedding2, axis=1)
    if sum_all:
        return dist.sum(axis=0)
    else:
        return dist



def calculate_activation_statistics(activations):
    """Fit Gaussian statistics to motion embeddings for FID.

    Args:
        activations: Embedding array of shape ``[N, D]``.

    Returns:
        ``(mean, covariance)`` with shapes ``[D]`` and ``[D, D]``.

    Notes:
        Activations are multiplied by the fixed protocol scale 6 before statistics
        are computed. Changing this constant invalidates comparison to existing FID.
    """
    activations = activations * emb_scale
    mu = np.mean(activations, axis=0)
    cov = np.cov(activations, rowvar=False)
    return mu, cov


def calculate_diversity(activation, diversity_times):
    """Estimate embedding diversity from randomly paired samples.

    Args:
        activation: Motion embeddings of shape ``[N, D]``.
        diversity_times: Number of independently drawn index pairs; must be less than
            ``N``. Sampling uses NumPy's global RNG.

    Returns:
        Mean pair distance after the fixed protocol transformation
        ``(6 * a - 6 * b) / 2``.
    """
    assert len(activation.shape) == 2
    assert activation.shape[0] > diversity_times
    num_samples = activation.shape[0]

    activation = activation * emb_scale
    first_indices = np.random.choice(num_samples, diversity_times, replace=False)
    second_indices = np.random.choice(num_samples, diversity_times, replace=False)
    dist = linalg.norm((activation[first_indices] - activation[second_indices])/2, axis=1)
    return dist.mean()


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Compute Fréchet distance between two fitted Gaussian distributions.

    Implements ``||mu1 - mu2||^2 + Tr(sigma1 + sigma2 -
    2 * sqrt(sigma1 sigma2))`` with stabilization for nearly singular covariance
    products.

    Args:
        mu1: First mean vector of shape ``[D]``.
        sigma1: First covariance matrix of shape ``[D, D]``.
        mu2: Second mean vector of shape ``[D]``.
        sigma2: Second covariance matrix of shape ``[D, D]``.
        eps: Diagonal offset used only when the covariance square root is non-finite.

    Returns:
        Scalar Fréchet distance.

    Raises:
        AssertionError: If the paired means or covariance matrices differ in shape.
        ValueError: If the covariance square root has a material imaginary component.
    """

    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)

    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, \
        'Training and test mean vectors have different lengths'
    assert sigma1.shape == sigma2.shape, \
        'Training and test covariances have different dimensions'

    diff = mu1 - mu2

    # Product might be almost singular
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        msg = ('fid calculation produces singular product; '
               'adding %s to diagonal of cov estimates') % eps
        print(msg)
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError('Imaginary component {}'.format(m))
        covmean = covmean.real

    tr_covmean = np.trace(covmean)

    return (diff.dot(diff) + np.trace(sigma1) +
            np.trace(sigma2) - 2 * tr_covmean)


def calculate_multimodality(activation, multimodality_times):
    """Estimate within-prompt variation across repeated motion generations.

    Args:
        activation: Embeddings of shape ``[N_prompt, N_repeat, D]``.
        multimodality_times: Number of repeat-index pairs to sample; must be less than
            ``N_repeat``. The same sampled repeat indices are used for every prompt.

    Returns:
        Mean Euclidean distance across prompts and sampled repeat pairs.
    """
    assert len(activation.shape) == 3
    assert activation.shape[1] > multimodality_times
    num_per_sent = activation.shape[1]

    first_dices = np.random.choice(num_per_sent, multimodality_times, replace=False)
    second_dices = np.random.choice(num_per_sent, multimodality_times, replace=False)
    dist = linalg.norm(activation[:, first_dices] - activation[:, second_dices], axis=2)
    return dist.mean()
