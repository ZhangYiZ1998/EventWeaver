import sys
sys.path.append('.')
import os
from os.path import join as pjoin
import math
import numpy as np
from torch.utils.data import DataLoader

from mogen.utils import paramUtil
from mogen.options.sae_option import arg_parse
from mogen.utils.fixseed import fixseed
from mogen.data.custom138_dataset import Custom138VAEDataset
from mogen.models.vae.vae import VAE
from mogen.core.sae_trainer import SAETrainer

if __name__ == '__main__':
    opt = arg_parse(True)
    print(f"Using Device: {opt.device}")

    fixseed(opt.seed)

    opt.save_dir = pjoin(opt.checkpoints_dir, opt.dataset_name, opt.name)
    opt.model_dir = pjoin(opt.save_dir, 'model')
    opt.ani_dir = pjoin(opt.save_dir, 'animation')

    os.makedirs(opt.model_dir, exist_ok=True)
    os.makedirs(opt.ani_dir, exist_ok=True)

    # custom138 (our data): universal VAE encodes 136D = 132 rot6d + root_y + root_vel.
    dim_pose = 136
    fps = 30
    kinematic_chain = paramUtil.t2m_kinematic_chain
    radius = 4

    ds_rate = math.pow(2, opt.down_t)
    ds_rate = int(ds_rate)
    opt.unit_length = ds_rate
    opt.max_motion_length = 300

    # Universal VAE over our custom138 full motions.
    # feat-only: no ms-272 TMR evaluator (its ckpt is absent and dims differ).
    motionencoder = None

    train_dataset = Custom138VAEDataset(opt, split='train')
    val_dataset = Custom138VAEDataset(opt, split='val')

    train_loader = DataLoader(train_dataset, batch_size=opt.batch_size, drop_last=True, num_workers=8,
                              shuffle=True, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=opt.batch_size, drop_last=True, num_workers=8,
                             shuffle=True, pin_memory=False)

    # build network
    sae = VAE(
        input_width=dim_pose,
        output_emb_width=opt.output_emb_width,
        down_t=opt.down_t,
        stride_t=opt.stride_t,
        width=opt.width,
        depth=opt.depth,
        dilation_growth_rate=opt.dilation_growth_rate,
        activation=opt.activation,
        norm=opt.norm,
        pad_mode=opt.pad_mode,
        ae=opt.ae,
    )

    # build trainer
    trainer = SAETrainer(args=opt,
                        vae_model=sae,
                        datamodule=train_dataset,
                        ms_wrapper=motionencoder)

    trainer.train(train_loader, val_loader)