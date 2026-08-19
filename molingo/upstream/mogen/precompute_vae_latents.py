"""Pre-encode the fullseq (long-sequence) custom138 motions into VAE latents.

Caches per-motion (mu, std) so MoLingo generation training never re-encodes.
At train time the latent is sampled as z = mu + std * eps (exactly reproducing
VAE.encode's rsample), so caching is faithful, just skips the conv encoder.

Each motion: raw motion16 -> 136D -> normalize -> pad to max_len(300) ->
VAE.encode -> mu,std of shape (token_size=150, 32). Stored stacked as
(N, token_size, 64) where [...,:32]=mu, [...,32:]=std (fp32).

Output (per split, default under checkpoints/ms/latent_cache_raw30_v3/):
  <split>_latents.npy   (N, token_size, 64) fp32
  <split>_meta.json     {names:[...], lengths:[...], token_size, ds_rate, latent_dim}

Run (dev node):  python mogen/precompute_vae_latents.py --split train
                 python mogen/precompute_vae_latents.py --split val
"""
import sys, os, json, argparse
sys.path.append('.')

import numpy as np
import torch

from mogen.models.vae.vae import VAE
from mogen.data.custom138_dataset import Custom138VAEDataset, load_custom138_mean_std_136
from types import SimpleNamespace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vae', default='mogen/checkpoints/ms/vae_custom138_l2_2_32_1024_d3_kl_1e-05_cos_0.0/model/net_best_fid.ckpt')
    ap.add_argument('--split', required=True, choices=['train', 'val', 'test'])
    ap.add_argument('--max_len', type=int, default=300)
    ap.add_argument('--down_t', type=int, default=1)
    ap.add_argument('--latent', type=int, default=32)
    ap.add_argument('--width', type=int, default=1024)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--out_dir', default='mogen/checkpoints/ms/latent_cache_raw30_v3')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds_rate = 2 ** args.down_t
    token_size = args.max_len // ds_rate  # 150

    vae = VAE(input_width=136, output_emb_width=args.latent, down_t=args.down_t, stride_t=2,
              width=args.width, depth=3, dilation_growth_rate=3, activation='silu',
              norm=None, pad_mode='zero', ae=False).to(device).eval()
    vae.load_state_dict(torch.load(args.vae, map_location='cpu')['state_dict'])
    print(f"VAE loaded ({args.vae}); device={device} token_size={token_size}")

    mean, std = load_custom138_mean_std_136()
    dset = Custom138VAEDataset(SimpleNamespace(max_motion_length=args.max_len, unit_length=ds_rate), split=args.split)
    names = list(dset.name_list)
    N = len(names)
    print(f"split={args.split}: {N} motions")

    latents = np.zeros((N, token_size, 2 * args.latent), dtype=np.float32)
    lengths = np.zeros((N,), dtype=np.int32)

    @torch.no_grad()
    def encode_batch(batch_feats):
        # batch_feats: list of (T,136) normalized, padded to max_len already
        x = torch.tensor(np.stack(batch_feats), dtype=torch.float32, device=device)
        _z, dist = vae.encode(x)           # dist: Normal(mu, std)
        mu = dist.loc.cpu().numpy()         # (B, token_size, 32)
        sd = dist.scale.cpu().numpy()
        return np.concatenate([mu, sd], axis=-1)  # (B, token_size, 64)

    buf, idxs = [], []
    write = 0
    for i, name in enumerate(names):
        raw = dset.data_dict[name]['motion'][:args.max_len]  # (T,136) raw
        T = raw.shape[0]
        lengths[i] = T
        norm = (raw - mean) / std
        if T < args.max_len:
            norm = np.concatenate([norm, np.zeros((args.max_len - T, 136), np.float32)], 0)
        buf.append(norm.astype(np.float32)); idxs.append(i)
        if len(buf) == args.batch_size:
            out = encode_batch(buf)
            for j, gi in enumerate(idxs):
                latents[gi] = out[j]
            write += len(buf); buf, idxs = [], []
            if write % 2048 < args.batch_size:
                print(f"  encoded {write}/{N}")
    if buf:
        out = encode_batch(buf)
        for j, gi in enumerate(idxs):
            latents[gi] = out[j]
        write += len(buf)
    print(f"  encoded {write}/{N} (done)")

    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, f"{args.split}_latents.npy"), latents)
    meta = {
        "names": names,
        "lengths": lengths.tolist(),
        "token_size": token_size,
        "ds_rate": ds_rate,
        "latent_dim": args.latent,
        "max_len": args.max_len,
        "vae_ckpt": os.path.abspath(args.vae),
        "layout": "[...,:latent]=mu, [...,latent:]=std ; z = mu + std*eps",
    }
    with open(os.path.join(args.out_dir, f"{args.split}_meta.json"), 'w') as f:
        json.dump(meta, f)
    sz = latents.nbytes / 1e6
    print(f"saved {args.split}_latents.npy {latents.shape} ({sz:.0f} MB) + meta to {args.out_dir}")
    # quick sanity: latent magnitude + std range
    print(f"  mu  abs-mean {np.abs(latents[..., :args.latent]).mean():.4f}  "
          f"std mean {latents[..., args.latent:].mean():.4f} (min {latents[..., args.latent:].min():.4g})")


if __name__ == '__main__':
    main()
