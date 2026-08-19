"""Parse mol_fullseq training stdout and plot train/val loss curves."""
import re
import sys
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def parse_log(log_path):
    train_epochs, train_losses = [], []
    val_epochs, val_losses = [], []

    with open(log_path) as f:
        for line in f:
            # epoch N  Averaged stats: lr: X  loss: X (global_avg)
            m = re.search(r'epoch\s+(\d+)\s+Averaged stats:.*?loss:\s+[\d.]+\s+\(([\d.]+)\)', line)
            if m:
                train_epochs.append(int(m.group(1)))
                train_losses.append(float(m.group(2)))
                continue
            # [val] epoch N flow_loss X (best X)
            m = re.search(r'\[val\]\s+epoch\s+(\d+)\s+flow_loss\s+([\d.]+)', line)
            if m:
                val_epochs.append(int(m.group(1)))
                val_losses.append(float(m.group(2)))

    return train_epochs, train_losses, val_epochs, val_losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log', help='Path to a training .out log file to parse')
    ap.add_argument('--out', default='training_curve.png')
    args = ap.parse_args()

    te, tl, ve, vl = parse_log(args.log)
    if not te:
        print("No training data found in log."); return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f'MoLingo fullseq training  (epoch 0–{max(te)})', fontsize=12)

    # train loss
    ax = axes[0]
    ax.plot(te, tl, lw=0.8, color='steelblue', label='train loss (global_avg)')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Flow Loss')
    ax.set_title('Train Loss'); ax.legend(); ax.grid(True, alpha=0.3)

    # val loss
    ax = axes[1]
    if ve:
        ax.plot(ve, vl, marker='o', ms=4, lw=1.2, color='tomato', label='val flow_loss')
        best_e = ve[vl.index(min(vl))]
        ax.axvline(best_e, color='gray', ls='--', lw=0.8, label=f'best @ ep{best_e}')
        ax.set_title(f'Val Loss  (best={min(vl):.4f} @ ep{best_e})')
    else:
        ax.set_title('Val Loss (no val data yet)')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Flow Loss')
    ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    print(f'Saved → {out}')


if __name__ == '__main__':
    main()
