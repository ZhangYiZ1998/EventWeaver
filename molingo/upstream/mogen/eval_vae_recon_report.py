"""Reconstruction-quality report for the trained custom138 VAE (136D).

Self-contained: needs only the VAE + rotation math (no SMPL / no render).
Encodes->decodes real test motions and reports interpretable errors:
  - normalized feature MSE (same space as the training metric)
  - per-joint rotation geodesic error in DEGREES (denormalized rot6d)
  - root height (Y) MAE and root velocity MAE (denormalized)

Run:  python mogen/eval_vae_recon_report.py --num 200
"""
import sys, argparse
sys.path.append('.')
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from mogen.models.vae.vae import VAE
from mogen.data.custom138_dataset import Custom138VAEDataset, load_custom138_mean_std_136


def rotation_6d_to_matrix(d6):
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-2)  # (...,3,3)


def geodesic_deg(R1, R2):
    # angle of R1^T R2 ; (...,3,3)->(...)
    Rrel = torch.matmul(R1.transpose(-1, -2), R2)
    tr = Rrel[..., 0, 0] + Rrel[..., 1, 1] + Rrel[..., 2, 2]
    cos = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.arccos(cos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vae', default='mogen/checkpoints/ms/vae_custom138_l2_2_32_1024_d3_kl_1e-05_cos_0.0/model/net_best_fid.ckpt')
    ap.add_argument('--split', default='test')
    ap.add_argument('--num', type=int, default=200)
    ap.add_argument('--max_len', type=int, default=300)
    ap.add_argument('--down_t', type=int, default=1)
    ap.add_argument('--latent', type=int, default=32)
    ap.add_argument('--width', type=int, default=1024)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds_rate = 2 ** args.down_t

    vae = VAE(input_width=136, output_emb_width=args.latent, down_t=args.down_t, stride_t=2,
              width=args.width, depth=3, dilation_growth_rate=3, activation='silu',
              norm=None, pad_mode='zero', ae=False).to(device).eval()
    sd = torch.load(args.vae, map_location='cpu')['state_dict']
    vae.load_state_dict(sd)
    print(f"loaded VAE: {args.vae}\n device={device} ds_rate={ds_rate}")

    mean, std = load_custom138_mean_std_136()
    mean_t = torch.tensor(mean, device=device)
    std_t = torch.tensor(std, device=device)

    opt = SimpleNamespace(max_motion_length=args.max_len, unit_length=ds_rate)
    dset = Custom138VAEDataset(opt, split=args.split)
    names = dset.name_list[:args.num]

    feat_mse, rot_mean, rot_med, rot_p95 = [], [], [], []
    rooty_mae, rootvel_mae = [], []
    per_joint_deg = []

    with torch.no_grad():
        for name in names:
            feat = dset.data_dict[name]['motion'][:args.max_len]  # (T,136) raw
            T = feat.shape[0]
            Tpad = int(np.ceil(T / ds_rate) * ds_rate)
            norm = (feat - mean) / std
            if Tpad > T:
                norm = np.concatenate([norm, np.zeros((Tpad - T, 136), np.float32)], 0)
            x = torch.tensor(norm, dtype=torch.float32, device=device).unsqueeze(0)
            rst, _z, _d = vae(x)
            rst = rst[0, :T]                       # (T,136) normalized recon
            gt = x[0, :T]                          # (T,136) normalized gt

            feat_mse.append(((rst - gt) ** 2).mean().item())

            # denormalize
            rst_d = rst * std_t + mean_t
            gt_d = gt * std_t + mean_t

            r_rst = rotation_6d_to_matrix(rst_d[:, :132].reshape(T, 22, 6))
            r_gt = rotation_6d_to_matrix(gt_d[:, :132].reshape(T, 22, 6))
            deg = geodesic_deg(r_gt, r_rst)        # (T,22)
            rot_mean.append(deg.mean().item())
            rot_med.append(deg.median().item())
            rot_p95.append(torch.quantile(deg.flatten(), 0.95).item())
            per_joint_deg.append(deg.mean(0).cpu().numpy())  # (22,)

            rooty_mae.append((rst_d[:, 132] - gt_d[:, 132]).abs().mean().item())
            rootvel_mae.append((rst_d[:, 133:136] - gt_d[:, 133:136]).abs().mean().item())

    pj = np.stack(per_joint_deg).mean(0)  # (22,)
    worst = np.argsort(pj)[::-1][:5]
    print(f"\n=== VAE reconstruction over {len(names)} {args.split} motions ===")
    print(f"normalized feat MSE     : {np.mean(feat_mse):.4f}   (training metric ~0.014)")
    print(f"rotation err (deg)      : mean {np.mean(rot_mean):.2f} | median {np.median(rot_med):.2f} | p95 {np.mean(rot_p95):.2f}")
    print(f"root height(Y) MAE      : {np.mean(rooty_mae):.4f}  (denorm units)")
    print(f"root velocity MAE       : {np.mean(rootvel_mae):.4f}  (denorm units)")
    print(f"worst-5 joints by deg   : " + ", ".join(f"j{int(j)}={pj[j]:.1f}" for j in worst))
    print(f"per-joint deg (0..21)   : " + " ".join(f"{v:.1f}" for v in pj))


if __name__ == '__main__':
    main()
