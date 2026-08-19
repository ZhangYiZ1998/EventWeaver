"""
Empirical per-GPU batch-size probe for MARDM Stage1 AE training, following
the same "try increasing batch sizes in one job, back off on OOM" approach
already used for the MoLingo migration (bs=32/64/128 probe, see
project_molingo_migration_plan.md). Real Custom138DataModule + real GPU,
a handful of real training steps per candidate, `torch.cuda.max_memory_allocated()`
after each to see actual peak (not a hand-wavy extrapolation from the smoke
job's bs=16 number).

Usage: python probe_mardm_ae_batch_size.py --cfg <config> [--candidates 64,128,256,384,512]
"""

import argparse
import sys

import torch

sys.path.insert(0, ".")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--candidates", type=str, default="64,128,192,256,384,512")
    parser.add_argument("--steps_per_candidate", type=int, default=8)
    args = parser.parse_args()

    sys.argv = ["train.py", "--cfg", args.cfg]
    from rfmotion.config import parse_args
    cfg = parse_args(phase="train")

    from rfmotion.data.get_data import get_datasets
    from rfmotion.models.get_model import get_model

    device = torch.device("cuda")

    for bs in [int(x) for x in args.candidates.split(",")]:
        print(f"\n=== candidate batch_size={bs} ===", flush=True)
        try:
            cfg.TRAIN.BATCH_SIZE = bs
            datasets = get_datasets(cfg, logger=None)
            dm = datasets[0]
            dm.setup()
            loader = dm.train_dataloader()

            model = get_model(cfg, dm).to(device)
            model.train()
            optimizer = model.configure_optimizers()["optimizer"]

            torch.cuda.reset_peak_memory_stats(device)
            it = iter(loader)
            for step in range(args.steps_per_candidate):
                batch = next(it)
                batch["motion"] = batch["motion"].to(device)
                rs = model._step(batch)
                loss = rs["total"]
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            torch.cuda.synchronize()
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            reserved_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
            print(f"OK  batch_size={bs}  last_loss={loss.item():.4f}  "
                  f"peak_allocated={peak_gb:.2f}GB  peak_reserved={reserved_gb:.2f}GB", flush=True)

            del model, optimizer, loader, dm, datasets
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as e:
            print(f"OOM  batch_size={bs}  ({e})", flush=True)
            torch.cuda.empty_cache()
            break


if __name__ == "__main__":
    main()
