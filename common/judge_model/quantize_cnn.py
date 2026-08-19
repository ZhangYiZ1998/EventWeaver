"""Vector-quantization layers for channel-first temporal latent features.

The active judge autoencoder imports :class:`QuantizeEMAReset`. The remaining
classes preserve alternative learned, reset-on-use, and EMA codebook variants.
All variants use squared Euclidean nearest-neighbor assignment.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans,MiniBatchKMeans

class QuantizeEMAReset(nn.Module):
    """Quantize temporal latents with an EMA codebook and dead-code resets.

    The codebook is initialized by mini-batch k-means on the first training
    batch. During training, EMA updates run every second forward call; entries
    whose EMA count is below 1 are replaced with samples from the current
    batch. A straight-through estimator passes reconstruction gradients.

    Args:
        nb_code: Number of codebook entries ``K``.
        code_dim: Feature width ``C`` of each entry.
        mu: EMA decay in ``[0, 1]`` for code sums and counts.
    """

    def __init__(self, nb_code, code_dim, mu):
        super().__init__()
        self.nb_code = nb_code
        self.code_dim = code_dim
        self.mu = mu
        self.reset_codebook()
        self.cnt = 0
        self.usage_stats = None  # Populated by perplexity evaluation, not EMA updates.

    def reset_codebook(self):
        self.init = False
        self.code_sum = None
        self.code_count = None
        self.register_buffer('codebook', torch.randn(self.nb_code, self.code_dim, device='cuda') * 5.0) if torch.cuda.is_available() else self.register_buffer('codebook', torch.randn(self.nb_code, self.code_dim, device='cpu') * 5.0)

    def _tile(self, x):
        """Repeat undersized batches so every code can receive a seed vector."""
        nb_code_x, code_dim = x.shape
        if nb_code_x < self.nb_code:
            n_repeats = (self.nb_code + nb_code_x - 1) // nb_code_x
            # Dimension-scaled noise breaks ties between repeated seed vectors.
            std = 0.01 / np.sqrt(code_dim)
            out = x.repeat(n_repeats, 1)
            out = out + torch.randn_like(out) * std
        else :
            out = x
        return out

    def init_codebook(self, x):
        """Initialize the codebook with deterministic mini-batch k-means.

        Args:
            x: Floating-point latent matrix of shape ``[M, code_dim]`` on the
                target codebook device.

        Notes:
            Ten initializations and ``random_state=0`` stabilize centroids
            across runs. This method mutates codebook and EMA state in place.
        """

        out = self._tile(x)
        X = out.detach().cpu().numpy()
        # Multiple seeded starts reduce sensitivity to a poor initial partition.
        kmeans = MiniBatchKMeans(n_clusters=self.nb_code, n_init=10, random_state=0)
        kmeans.fit(X)
        centers = torch.from_numpy(kmeans.cluster_centers_).to(out.device).float()  # [nb_code, code_dim]
        # Start EMA statistics from the selected cluster centers.
        self.codebook = centers
        self.code_sum = self.codebook.clone()
        self.code_count = torch.ones(self.nb_code, device=self.codebook.device)
        self.init = True
        
    @torch.no_grad()
    def compute_perplexity(self, code_idx) : 
        """Measure effective codebook usage for flattened assignments.

        Args:
            code_idx: Integer tensor of shape ``[M]`` with values in
                ``[0, nb_code)``.

        Returns:
            A scalar floating-point tensor on ``code_idx.device`` equal to
            ``exp(-sum(p * log(p + 1e-7)))`` over codes used by the batch.

        Notes:
            The ``1e-7`` term prevents ``log(0)`` under finite precision. This
            call also caches a ``[nb_code]`` usage-frequency tensor.
        """
        code_onehot = torch.zeros(self.nb_code, code_idx.shape[0], device=code_idx.device)  # nb_code, N * L
        code_onehot.scatter_(0, code_idx.view(1, code_idx.shape[0]), 1)

        code_count = code_onehot.sum(dim=-1)  # nb_code
        mask = code_count > 0
        prob = code_count[mask] / code_count[mask].sum()
        perplexity = torch.exp(-torch.sum(prob * torch.log(prob + 1e-7)))
        self.usage_stats = code_count / torch.sum(code_count)
        return perplexity
    
    @torch.no_grad()
    def update_codebook(self, x, code_idx):
        """Apply one EMA update and replace entries with insufficient support.

        Args:
            x: Floating-point latent matrix of shape ``[M, code_dim]``.
            code_idx: Integer assignment tensor of shape ``[M]`` on the same
                device, with values in ``[0, nb_code)``.

        Returns:
            Scalar batch perplexity on the input device.

        Notes:
            EMA entries with count below ``1.0`` are replaced by current-batch
            vectors. The ``1e-7`` entropy stabilizer prevents ``log(0)``.
        """
        code_onehot = torch.zeros(self.nb_code, x.shape[0], device=x.device)  # nb_code, N * L
        code_onehot.scatter_(0, code_idx.view(1, x.shape[0]), 1)

        code_sum = torch.matmul(code_onehot, x)  # nb_code, w
        code_count = code_onehot.sum(dim=-1)  # nb_code

        out = self._tile(x)
        code_rand = out[:self.nb_code]

        # EMA smoothing avoids abrupt codebook movement between update batches.
        self.code_sum = self.mu * self.code_sum + (1. - self.mu) * code_sum  # w, nb_code
        self.code_count = self.mu * self.code_count + (1. - self.mu) * code_count  # nb_code

        usage = (self.code_count.view(self.nb_code, 1) >= 1.0).float()
        code_update = self.code_sum.view(self.nb_code, self.code_dim) / self.code_count.view(self.nb_code, 1)

        self.codebook = usage * code_update + (1 - usage) * code_rand
        mask = code_count > 0
        prob = code_count[mask] / code_count[mask].sum()
        perplexity = torch.exp(-torch.sum(prob * torch.log(prob + 1e-7)))

        return perplexity

    def get_usage_stats(self):
        """Return cached codebook usage frequencies.

        Returns:
            A floating-point tensor of shape ``[nb_code]`` on the most recent
            assignment device, or ``None`` before perplexity is computed.
        """
        return self.usage_stats

    def preprocess(self, x):
        # NCT -> NTC -> [NT, C]
        x = x.permute(0, 2, 1).contiguous()
        x = x.view(-1, x.shape[-1])  
        return x

    def quantize(self, x):
        """Assign each flattened latent vector to its nearest code.

        Args:
            x: Floating-point matrix of shape ``[M, code_dim]``.

        Returns:
            Integer code indices of shape ``[M]`` on ``x.device``.
        """
        # Expanded squared distance avoids materializing [M, K, C] differences.
        k_w = self.codebook.t()
        distance = torch.sum(x ** 2, dim=-1, keepdim=True) - 2 * torch.matmul(x, k_w) + torch.sum(k_w ** 2, dim=0,
                                                                                            keepdim=True)  # (N * L, b)
        _, code_idx = torch.min(distance, dim=-1)
        return code_idx

    def dequantize(self, code_idx):
        """Look up code vectors for an integer tensor of arbitrary shape."""
        x = F.embedding(code_idx, self.codebook)
        return x
        
    def dequantize_from_one_hot(self, code_idx):
        """Map one-hot or soft code weights ``[..., nb_code]`` to code vectors."""
        final_variable = torch.matmul(code_idx, self.codebook)
        return final_variable
        

    
    def forward(self, x):
        """Quantize a channel-first temporal latent sequence.

        Args:
            x: Floating-point tensor of shape ``[N, code_dim, T]``. The
                codebook and input must share a device.

        Returns:
            A tuple ``(x_d, commit_loss, perplexity, usage, code_idx)``:
            ``x_d`` has shape ``[N, code_dim, T]`` and uses a straight-through
            gradient; ``commit_loss`` and ``perplexity`` are scalar tensors;
            ``usage`` is ``[nb_code]`` or ``None``; and ``code_idx`` is the
            flattened integer assignment tensor of shape ``[N * T]``.

        Notes:
            Training initializes the codebook lazily and updates its EMA state
            every second call. Evaluation only measures assignment statistics.
        """

        N, width, T = x.shape

        x = self.preprocess(x)

        if self.training and not self.init:
            self.init_codebook(x)

        code_idx = self.quantize(x)
        x_d = self.dequantize(code_idx)

        if self.training:
            self.cnt += 1
            if self.cnt == 2:
                perplexity = self.update_codebook(x, code_idx)
                self.cnt = 0
            else:
                self.perplexity = self.compute_perplexity(code_idx)
        else : 
            self.perplexity = self.compute_perplexity(code_idx)

        commit_loss = F.mse_loss(x, x_d.detach())

        # Straight-through estimation preserves encoder gradients.
        x_d = x + (x_d - x).detach()
        
        x_d = x_d.view(N, T, -1).permute(0, 2, 1).contiguous()   #(N, DIM, T)

        return x_d, commit_loss, self.perplexity, self.get_usage_stats(), code_idx

    def get_code_idx(self, x):
        """Return temporal code indices for channel-first latents.

        Args:
            x: Floating-point tensor of shape ``[N, code_dim, T]``.

        Returns:
            Integer tensor of shape ``[N, T]`` on the input device.
        """
        N, width, T = x.shape
        # Preprocess
        x = self.preprocess(x)

        # Init codebook if not inited
        if self.training and not self.init:
            self.init_codebook(x)

        # quantize and dequantize through bottleneck
        code_idx = self.quantize(x).view(N, T).contiguous()
        return code_idx
    
    
    def forward_from_code_idx(self, x_idx):
        """Decode integer indices or per-code weights to temporal latents.

        Args:
            x_idx: Either integer indices shaped ``[N, T]`` or one-hot/soft
                weights shaped ``[N, T, nb_code]``.

        Returns:
            Floating-point tensor shaped ``[N, code_dim, T]`` on the codebook
            device.
        """
        if len(x_idx.shape) == 3:
            N, T, F = x_idx.shape
            code_idx = x_idx.view(N * T, F)
            x_d = self.dequantize_from_one_hot(code_idx)
            x_d = x_d.view(N, T, -1).permute(0, 2, 1).contiguous()
        else:
            N, T = x_idx.shape
            code_idx = x_idx.view(N * T)
            x_d = self.dequantize(code_idx)
            code_idx = self.quantize(x_d).view(N, T).contiguous()
            x_d = x_d.view(N, T, -1).permute(0, 2, 1).contiguous()   #(N, DIM, T)
        return x_d
    


class Quantizer(nn.Module):
    """Alternative learned-embedding vector quantizer.

    Args:
        n_e: Number of embeddings.
        e_dim: Embedding width.
        beta: Weight of the encoder commitment term.
    """
    def __init__(self, n_e, e_dim, beta):
        super(Quantizer, self).__init__()

        self.e_dim = e_dim
        self.n_e = n_e
        self.beta = beta

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

    def forward(self, z):
        """Quantize ``[N, e_dim, T]`` latents with a learned embedding table.

        Args:
            z: Floating-point tensor of shape ``[N, e_dim, T]`` on the
                embedding-table device.

        Returns:
            ``(z_q, loss, perplexity)`` where ``z_q`` preserves the input
            shape, dtype, and device, and the remaining values are scalar
            floating-point tensors.

        Notes:
            Perplexity uses ``1e-10`` inside the logarithm to avoid ``log(0)``.
        """
        N, width, T = z.shape
        z = self.preprocess(z)
        assert z.shape[-1] == self.e_dim
        z_flattened = z.contiguous().view(-1, self.e_dim)

        # B x V
        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight**2, dim=1) - 2 * \
            torch.matmul(z_flattened, self.embedding.weight.t())
        # B x 1
        min_encoding_indices = torch.argmin(d, dim=1)
        z_q = self.embedding(min_encoding_indices).view(z.shape)

        # compute loss for embedding
        loss = torch.mean((z_q - z.detach())**2) + self.beta * \
               torch.mean((z_q.detach() - z)**2)

        # preserve gradients
        z_q = z + (z_q - z).detach()
        z_q = z_q.view(N, T, -1).permute(0, 2, 1).contiguous()   #(N, DIM, T)

        min_encodings = F.one_hot(min_encoding_indices, self.n_e).type(z.dtype)
        e_mean = torch.mean(min_encodings, dim=0)
        perplexity = torch.exp(-torch.sum(e_mean*torch.log(e_mean + 1e-10)))
        return z_q, loss, perplexity

    def quantize(self, z):

        assert z.shape[-1] == self.e_dim

        # B x V
        d = torch.sum(z ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight ** 2, dim=1) - 2 * \
            torch.matmul(z, self.embedding.weight.t())
        # B x 1
        min_encoding_indices = torch.argmin(d, dim=1)
        return min_encoding_indices

    def dequantize(self, indices):

        index_flattened = indices.view(-1)
        z_q = self.embedding(index_flattened)
        z_q = z_q.view(indices.shape + (self.e_dim, )).contiguous()
        return z_q

    def preprocess(self, x):
        # NCT -> NTC -> [NT, C]
        x = x.permute(0, 2, 1).contiguous()
        x = x.view(-1, x.shape[-1])  
        return x
    
    def get_code_idx(self, x):
        N, width, T = x.shape
        # Preprocess
        x = self.preprocess(x)

        # Init codebook if not inited
        if self.training and not self.init:
            self.init_codebook(x)

        # quantize and dequantize through bottleneck
        code_idx = self.quantize(x).view(N, T).contiguous()
        return code_idx
    
    def forward_from_code_idx(self, x_idx):
        N, T = x_idx.shape
        code_idx = x_idx.view(N * T)
        x_d = self.dequantize(code_idx)
        
        # quantize and dequantize through bottleneck
        code_idx = self.quantize(x_d).view(N, T).contiguous()
        x_d = x_d.view(N, T, -1).permute(0, 2, 1).contiguous()   #(N, DIM, T)
        return x_d


class QuantizeReset(nn.Module):
    """Alternative trainable codebook that resets unused entries per batch.

    Args:
        nb_code: Number of entries.
        code_dim: Width of each entry.

    Notes:
        Repeated initialization vectors receive Gaussian noise with standard
        deviation ``0.01 / sqrt(code_dim)`` to break ties. Batch perplexity
        uses a ``1e-7`` logarithm stabilizer.
    """
    def __init__(self, nb_code, code_dim):
        super().__init__()
        self.nb_code = nb_code
        self.code_dim = code_dim
        self.reset_codebook()
        self.codebook = nn.Parameter(torch.randn(nb_code, code_dim))
        
    def reset_codebook(self):
        self.init = False
        self.code_count = None

    def _tile(self, x):
        nb_code_x, code_dim = x.shape
        if nb_code_x < self.nb_code:
            n_repeats = (self.nb_code + nb_code_x - 1) // nb_code_x
            std = 0.01 / np.sqrt(code_dim)
            out = x.repeat(n_repeats, 1)
            out = out + torch.randn_like(out) * std
        else :
            out = x
        return out

    def init_codebook(self, x):
        out = self._tile(x)
        self.codebook = nn.Parameter(out[:self.nb_code])
        self.code_count = torch.ones(self.nb_code, device=self.codebook.device)
        self.init = True
        
    @torch.no_grad()
    def compute_perplexity(self, code_idx) : 
        # Calculate new centres
        code_onehot = torch.zeros(self.nb_code, code_idx.shape[0], device=code_idx.device)  # nb_code, N * L
        code_onehot.scatter_(0, code_idx.view(1, code_idx.shape[0]), 1)

        code_count = code_onehot.sum(dim=-1)  # nb_code
        prob = code_count / torch.sum(code_count)  
        perplexity = torch.exp(-torch.sum(prob * torch.log(prob + 1e-7)))
        return perplexity
    
    def update_codebook(self, x, code_idx):
        
        code_onehot = torch.zeros(self.nb_code, x.shape[0], device=x.device)  # nb_code, N * L
        code_onehot.scatter_(0, code_idx.view(1, x.shape[0]), 1)

        code_count = code_onehot.sum(dim=-1)  # nb_code

        out = self._tile(x)
        code_rand = out[:self.nb_code]

        # Update centres
        self.code_count = code_count  # nb_code
        usage = (self.code_count.view(self.nb_code, 1) >= 1.0).float()

        self.codebook.data = usage * self.codebook.data + (1 - usage) * code_rand
        prob = code_count / torch.sum(code_count)  
        perplexity = torch.exp(-torch.sum(prob * torch.log(prob + 1e-7)))

            
        return perplexity

    def preprocess(self, x):
        # NCT -> NTC -> [NT, C]
        x = x.permute(0, 2, 1).contiguous()
        x = x.view(-1, x.shape[-1])  
        return x

    def quantize(self, x):
        # Calculate latent code x_l
        k_w = self.codebook.t()
        distance = torch.sum(x ** 2, dim=-1, keepdim=True) - 2 * torch.matmul(x, k_w) + torch.sum(k_w ** 2, dim=0,
                                                                                            keepdim=True)  # (N * L, b)
        _, code_idx = torch.min(distance, dim=-1)
        return code_idx

    def dequantize(self, code_idx):
        x = F.embedding(code_idx, self.codebook)
        return x

    
    def forward(self, x):
        """Quantize ``[N, code_dim, T]`` latents and reset unused codes.

        Args:
            x: Floating-point tensor of shape ``[N, code_dim, T]`` on the
                codebook device.

        Returns:
            ``(x_d, commit_loss, perplexity)`` where ``x_d`` has the input
            shape, dtype, and device and uses a straight-through gradient,
            while both metrics are scalar floating-point tensors.
        """
        N, width, T = x.shape
        # Preprocess
        x = self.preprocess(x)
        # Init codebook if not inited
        if self.training and not self.init:
            self.init_codebook(x)
        # quantize and dequantize through bottleneck
        code_idx = self.quantize(x)
        x_d = self.dequantize(code_idx)
        # Update embeddings
        if self.training:
            perplexity = self.update_codebook(x, code_idx)
        else : 
            perplexity = self.compute_perplexity(code_idx)
        
        # Loss
        commit_loss = F.mse_loss(x, x_d.detach())

        # Passthrough
        x_d = x + (x_d - x).detach()

        # Postprocess
        x_d = x_d.view(N, T, -1).permute(0, 2, 1).contiguous()   #(N, DIM, T)
        
        return x_d, commit_loss, perplexity
    
    def get_code_idx(self, x):
        N, width, T = x.shape
        # Preprocess
        x = self.preprocess(x)

        # Init codebook if not inited
        if self.training and not self.init:
            self.init_codebook(x)

        # quantize and dequantize through bottleneck
        code_idx = self.quantize(x).view(N, T).contiguous()
        return code_idx
    
    def forward_from_code_idx(self, x_idx):
        N, T = x_idx.shape
        code_idx = x_idx.view(N * T)
        x_d = self.dequantize(code_idx)
        
        # quantize and dequantize through bottleneck
        code_idx = self.quantize(x_d).view(N, T).contiguous()
        x_d = x_d.view(N, T, -1).permute(0, 2, 1).contiguous()   #(N, DIM, T)
        return x_d

    
class QuantizeEMA(nn.Module):
    """Alternative EMA vector quantizer without explicit dead-code resets.

    Args:
        nb_code: Number of entries.
        code_dim: Width of each entry.

    Notes:
        The fixed EMA decay is ``0.99``. Repeated initialization vectors use
        noise with standard deviation ``0.01 / sqrt(code_dim)``, and batch
        perplexity uses a ``1e-7`` logarithm stabilizer.
    """
    def __init__(self, nb_code, code_dim):
        super().__init__()
        self.nb_code = nb_code
        self.code_dim = code_dim
        self.mu = 0.99
        self.reset_codebook()
        
    def reset_codebook(self):
        self.init = False
        self.code_sum = None
        self.code_count = None
        self.register_buffer('codebook', torch.zeros(self.nb_code, self.code_dim).cuda())

    def _tile(self, x):
        nb_code_x, code_dim = x.shape
        if nb_code_x < self.nb_code:
            n_repeats = (self.nb_code + nb_code_x - 1) // nb_code_x
            std = 0.01 / np.sqrt(code_dim)
            out = x.repeat(n_repeats, 1)
            out = out + torch.randn_like(out) * std
        else :
            out = x
        return out

    def init_codebook(self, x):
        out = self._tile(x)
        self.codebook = out[:self.nb_code]
        self.code_sum = self.codebook.clone()
        self.code_count = torch.ones(self.nb_code, device=self.codebook.device)
        self.init = True
        
    @torch.no_grad()
    def compute_perplexity(self, code_idx) : 
        # Calculate new centres
        code_onehot = torch.zeros(self.nb_code, code_idx.shape[0], device=code_idx.device)  # nb_code, N * L
        code_onehot.scatter_(0, code_idx.view(1, code_idx.shape[0]), 1)

        code_count = code_onehot.sum(dim=-1)  # nb_code
        prob = code_count / torch.sum(code_count)  
        perplexity = torch.exp(-torch.sum(prob * torch.log(prob + 1e-7)))
        return perplexity
    
    @torch.no_grad()
    def update_codebook(self, x, code_idx):
        
        code_onehot = torch.zeros(self.nb_code, x.shape[0], device=x.device)  # nb_code, N * L
        code_onehot.scatter_(0, code_idx.view(1, x.shape[0]), 1)

        code_sum = torch.matmul(code_onehot, x)  # nb_code, w
        code_count = code_onehot.sum(dim=-1)  # nb_code

        # Update centres
        self.code_sum = self.mu * self.code_sum + (1. - self.mu) * code_sum  # w, nb_code
        self.code_count = self.mu * self.code_count + (1. - self.mu) * code_count  # nb_code

        code_update = self.code_sum.view(self.nb_code, self.code_dim) / self.code_count.view(self.nb_code, 1)

        self.codebook = code_update
        prob = code_count / torch.sum(code_count)  
        perplexity = torch.exp(-torch.sum(prob * torch.log(prob + 1e-7)))
            
        return perplexity

    def preprocess(self, x):
        # NCT -> NTC -> [NT, C]
        x = x.permute(0, 2, 1).contiguous()
        x = x.view(-1, x.shape[-1])  
        return x

    def quantize(self, x):
        # Calculate latent code x_l
        k_w = self.codebook.t()
        distance = torch.sum(x ** 2, dim=-1, keepdim=True) - 2 * torch.matmul(x, k_w) + torch.sum(k_w ** 2, dim=0,
                                                                                            keepdim=True)  # (N * L, b)
        _, code_idx = torch.min(distance, dim=-1)
        return code_idx

    def dequantize(self, code_idx):
        x = F.embedding(code_idx, self.codebook)
        return x

    
    def forward(self, x):
        """Quantize ``[N, code_dim, T]`` latents and update their EMA codes.

        Args:
            x: Floating-point tensor of shape ``[N, code_dim, T]`` on the
                codebook device.

        Returns:
            ``(x_d, commit_loss, perplexity)`` where ``x_d`` has the input
            shape, dtype, and device and uses a straight-through gradient,
            while both metrics are scalar floating-point tensors.
        """
        N, width, T = x.shape

        # Preprocess
        x = self.preprocess(x)

        # Init codebook if not inited
        if self.training and not self.init:
            self.init_codebook(x)

        # quantize and dequantize through bottleneck
        code_idx = self.quantize(x)
        x_d = self.dequantize(code_idx)

        # Update embeddings
        if self.training:
            perplexity = self.update_codebook(x, code_idx)
        else : 
            perplexity = self.compute_perplexity(code_idx)
        
        # Loss
        commit_loss = F.mse_loss(x, x_d.detach())

        # Passthrough
        x_d = x + (x_d - x).detach()

        # Postprocess
        x_d = x_d.view(N, T, -1).permute(0, 2, 1).contiguous()   #(N, DIM, T)
        
        return x_d, commit_loss, perplexity
