"""Low-level retrieval and distribution metrics for evaluator embeddings."""

import numpy as np
from scipy import linalg
emb_scale = 6

# (X - X_train)*(X - X_train) = -2X*X_train + X*X + X_train*X_train
def euclidean_distance_matrix(matrix1, matrix2):
    """Compute all pairwise Euclidean distances between embedding rows.

    Args:
        matrix1: Numeric array with shape ``(N_query, D)``.
        matrix2: Numeric array with shape ``(N_candidate, D)``.

    Returns:
        Array with shape ``(N_query, N_candidate)`` where element ``(i, j)``
        is the distance from query ``i`` to candidate ``j``.

    Raises:
        AssertionError: If the embedding dimensions differ.
    """
    assert matrix1.shape[1] == matrix2.shape[1]
    d1 = -2 * np.dot(matrix1, matrix2.T)    # shape (num_test, num_train)
    d2 = np.sum(np.square(matrix1), axis=1, keepdims=True)    # shape (num_test, 1)
    d3 = np.sum(np.square(matrix2), axis=1)     # shape (num_train, )
    dists = np.sqrt(d1 + d2 + d3)  # broadcasting
    return dists

def calculate_top_k(mat, top_k):
    """Convert ranked candidate indices into cumulative diagonal-match hits.

    Args:
        mat: Square integer array with shape ``(N, N)``. Row ``i`` lists
            candidate indices in nearest-first order, and candidate ``i`` is
            treated as the sole correct match.
        top_k: Number of cumulative ranks to return. It must not exceed the
            number of candidates ``N``.

    Returns:
        Boolean array with shape ``(N, top_k)``. Once a correct candidate is
        found at rank ``r``, that row remains true for every larger K.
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
    """Compute cumulative text-to-motion R@K using paired row identities.

    Args:
        embedding1: Query embeddings with shape ``(N, D)``; evaluator callers
            conventionally pass text embeddings.
        embedding2: Candidate embeddings with shape ``(N, D)``;
            conventionally paired motion embeddings.
        top_k: Largest cumulative retrieval rank to evaluate.
        sum_all: Return hit counts per K instead of per-query indicators.

    Returns:
        If ``sum_all`` is false, a boolean ``(N, top_k)`` hit matrix;
        otherwise an integer ``(top_k,)`` vector of cumulative hit counts.
    """
    dist_mat = euclidean_distance_matrix(embedding1, embedding2)
    argmax = np.argsort(dist_mat, axis=1)
    top_k_mat = calculate_top_k(argmax, top_k)
    if sum_all:
        return top_k_mat.sum(axis=0)
    else:
        return top_k_mat


def calculate_matching_score(embedding1, embedding2, sum_all=False):
    """Compute paired-row Euclidean distances, commonly reported as MMDist.

    Args:
        embedding1: Embeddings with shape ``(N, D)``.
        embedding2: Paired embeddings with the same shape.
        sum_all: Sum distances across rows instead of returning each distance.

    Returns:
        A distance array with shape ``(N,)``, or a scalar sum when
        ``sum_all=True``. This is matching/multimodal distance, not maximum
        mean discrepancy.

    Raises:
        AssertionError: If either input is not 2-D or their shapes differ.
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
    """Fit Gaussian statistics after applying the protocol embedding scale.

    Args:
        activations: Embedding array with shape ``(N, D)``.

    Returns:
        Mean ``(D,)`` and sample covariance ``(D, D)`` computed after
        multiplying embeddings by the fixed scale ``6``. These statistics are
        consumed by evaluator-space FID and are not image Inception features.
    """
    activations = activations * emb_scale
    mu = np.mean(activations, axis=0)
    cov = np.cov(activations, rowvar=False)
    return mu, cov


def calculate_diversity(activation, diversity_times):
    """Estimate within-set diversity from random embedding pairs.

    Args:
        activation: Motion embeddings with shape ``(N, D)``.
        diversity_times: Number of independently sampled pairs; must be less
            than ``N``.

    Returns:
        Mean Euclidean distance after the legacy scale-six, divide-two
        convention. Sampling uses NumPy's global RNG.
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

    The Frechet distance between two multivariate Gaussians X_1 ~ N(mu_1, C_1)
    and X_2 ~ N(mu_2, C_2) is
            d^2 = ||mu_1 - mu_2||^2 + Tr(C_1 + C_2 - 2*sqrt(C_1*C_2)).
    Args:
        mu1: First mean vector with shape ``(D,)``.
        sigma1: First covariance matrix with shape ``(D, D)``.
        mu2: Second mean vector with shape ``(D,)``.
        sigma2: Second covariance matrix with shape ``(D, D)``.
        eps: Diagonal regularizer used only when the covariance product is
            numerically singular.

    Returns:
        Scalar Fréchet distance. Callers use this on evaluator motion
        embeddings to report motion FID.

    Raises:
        AssertionError: If corresponding mean or covariance shapes differ.
        ValueError: If the covariance square root has a material imaginary
            component.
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
    """Estimate variation among repeated motions for each text prompt.

    Args:
        activation: Embeddings with shape ``(N_text, N_repeat, D)``.
        multimodality_times: Number of repeat indices sampled for each side;
            it must be smaller than ``N_repeat``.

    Returns:
        Mean Euclidean distance across prompts and sampled repeat pairs.
        Sampling uses NumPy's global RNG.
    """
    assert len(activation.shape) == 3
    assert activation.shape[1] > multimodality_times
    num_per_sent = activation.shape[1]

    first_dices = np.random.choice(num_per_sent, multimodality_times, replace=False)
    second_dices = np.random.choice(num_per_sent, multimodality_times, replace=False)
    dist = linalg.norm(activation[:, first_dices] - activation[:, second_dices], axis=2)
    return dist.mean()
