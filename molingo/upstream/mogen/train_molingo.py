import sys
sys.path.append('.')
import json
import math
import os
from os.path import join as pjoin

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

import mogen.models.molingo.molingo as molingo_models
import mogen.utils.misc as misc
from mogen.core.molingo_trainer import MoLingoTrainer
from mogen.data.custom138_dataset import Custom138LatentDataset
from mogen.options.molingo_option import arg_parse
from mogen.utils.fixseed import fixseed

os.environ["OMP_NUM_THREADS"] = "1"


if __name__ == "__main__":
    opt = arg_parse(is_train=True)

    misc.init_distributed_mode(opt)
    print('finished setting the distributed mode')
    opt.device = "cuda"

    fixseed(opt.seed)
    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()
    print(f'num tasks: {num_tasks}; global rank: {global_rank}')

    opt.save_root = pjoin(opt.checkpoints_dir, opt.dataset_name, opt.name)
    opt.model_dir = pjoin(opt.save_root, 'model')
    opt.meta_dir = pjoin(opt.save_root, 'meta')
    opt.eval_dir = pjoin(opt.save_root, 'animation')
    opt.log_dir = pjoin(opt.save_root, 'log')
    for d in (opt.model_dir, opt.meta_dir, opt.eval_dir, opt.log_dir):
        os.makedirs(d, exist_ok=True)

    # ── cached VAE latents (fullseq) ──────────────────────────────────────────
    # Produced by precompute_vae_latents.py: z = mu + std*eps, no re-encoding.
    cache_dir = pjoin(opt.checkpoints_dir, opt.dataset_name, opt.cache_name)
    with open(pjoin(cache_dir, 'train_meta.json')) as f:
        meta = json.load(f)
    vae_embed_dim = int(meta['latent_dim'])     # 32
    ds_rate = int(meta['ds_rate'])              # 2
    token_size = int(meta['token_size'])        # 150
    opt.unit_length = ds_rate
    opt.max_motion_length = int(meta['max_len'])
    print(f'[latent] dim={vae_embed_dim} ds={ds_rate} token_size={token_size} from {cache_dir}')

    train_dataset = Custom138LatentDataset(opt, split='train', cache_dir=cache_dir)
    eval_val_dataset = Custom138LatentDataset(opt, split='val', cache_dir=cache_dir)

    train_sampler = DistributedSampler(train_dataset, num_replicas=num_tasks, rank=global_rank)
    train_loader = DataLoader(train_dataset, batch_size=opt.batch_size, sampler=train_sampler, drop_last=True,
                              num_workers=4, pin_memory=True)
    eval_val_loader = DataLoader(eval_val_dataset, batch_size=opt.batch_size, shuffle=True, drop_last=True,
                                 num_workers=4, pin_memory=True)

    # ── MoLingo generation model (operates on cached latents) ────────────────
    partial_molingo = getattr(molingo_models, f'molingo_{opt.model_size}')()
    molingo_model = partial_molingo(
        vae_embed_dim=vae_embed_dim,
        token_size=token_size,
        unit_length=ds_rate,
        t5_max_len=opt.t5_max_len,
        adapter_layers=opt.adapter_layers,
        label_drop_prob=opt.label_drop_prob,
        proj_dropout=opt.proj_dropout,
        flow_batch_mul=opt.flow_batch_mul,
        sample_steps=opt.sample_steps,
        grad_checkpointing=opt.grad_checkpointing,
        ae=False,
    )
    molingo_model.to(opt.device)
    model_without_ddp = molingo_model

    if opt.distributed:
        molingo_model = DDP(molingo_model, device_ids=[opt.gpu])
        model_without_ddp = molingo_model.module

    eff_batch_size = opt.batch_size * misc.get_world_size()
    opt.base_lr = opt.base_lr * eff_batch_size / 256

    # vae_model=None: training reads cached latents; decode/eval is post-hoc.
    trainer = MoLingoTrainer(opt, molingo_model, model_without_ddp, vae_model=None,
                             datamodule=eval_val_dataset, rank=global_rank, ae=False)
    trainer.train(train_loader, eval_val_loader, motionencoder=None, textencoder=None, plot_eval=None)
    if opt.distributed:
        dist.destroy_process_group()
