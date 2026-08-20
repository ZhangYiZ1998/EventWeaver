"""Train a configured MotionLab-derived motion model with Lightning.

The entry loads the layered OmegaConf configuration, constructs registered
DataModules and the selected model, optionally restores weights or a full
Lightning checkpoint, and trains with best-plus-last checkpoint retention.
For CUSTOM138, batches contain normalized float32 ``motion[B,T,138]`` with
``22*6`` rot6d, root position, and root velocity features.

Inputs: Base/experiment/module/asset YAML files selected by ``rfmotion.config``;
    dataset caches, motion arrays, statistics, and optional checkpoints named
    by the resulting config.
Outputs: TensorBoard logs and Lightning ``.ckpt`` files under
    ``cfg.FOLDER_EXP``; checkpoints contain Lightning state including model and
    optimizer state when resumed through ``Trainer.fit``.

Example:
    python train.py --cfg configs/config_rfmotion_custom138_template.yaml \
        --cfg_assets configs/assets.yaml --device 0 --nodebug
"""

import os
import sys
from pathlib import Path
from pprint import pformat
from omegaconf import OmegaConf

import torch
import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import ModelCheckpoint


REPO_ROOT = Path(__file__).resolve().parent
PYOVERLAY_DIR = REPO_ROOT / ".pyoverlay_min"
if PYOVERLAY_DIR.exists() and str(PYOVERLAY_DIR) not in sys.path:
    sys.path.insert(0, str(PYOVERLAY_DIR))

from rfmotion.callback import ProgressLogger
from rfmotion.config import parse_args
from rfmotion.data.get_data import get_datasets
from rfmotion.models.get_model import get_model
from rfmotion.utils.logger import create_logger


def resolve_resume_checkpoint(resume_dir):
    """Choose the checkpoint used for a full Lightning resume.

    ``checkpoints/last.ckpt`` has priority. Otherwise filenames matching
    ``epoch=<integer>.ckpt`` are parsed numerically and the largest epoch is
    selected; unrelated or malformed files are ignored.

    Args:
        resume_dir: Experiment directory containing a ``checkpoints`` folder.

    Returns:
        String path to ``last.ckpt`` or the numerically latest epoch checkpoint.

    Raises:
        FileNotFoundError: If the checkpoint directory does not exist.
        ValueError: If the directory contains no accepted checkpoint.
    """
    checkpoint_dir = os.path.join(resume_dir, "checkpoints")
    last_ckpt = os.path.join(checkpoint_dir, "last.ckpt")
    if os.path.isfile(last_ckpt):
        return last_ckpt

    epoch_checkpoints = []
    for name in os.listdir(checkpoint_dir):
        if not (name.startswith("epoch=") and name.endswith(".ckpt")):
            continue
        try:
            epoch_idx = int(name[len("epoch="):-len(".ckpt")])
        except ValueError:
            continue
        epoch_checkpoints.append((epoch_idx, name))

    if not epoch_checkpoints:
        raise ValueError(f"No resume checkpoint found under {checkpoint_dir}")

    epoch_checkpoints.sort(reverse=True)
    return os.path.join(checkpoint_dir, epoch_checkpoints[0][1])


def load_pretrained_weights(model, pretrained_path, strict, logger):
    """Load model weights without restoring optimizer or trainer state.

    Args:
        model: Torch module receiving the state dictionary.
        pretrained_path: Checkpoint containing either a top-level state mapping
            or a Lightning-style ``state_dict`` key.
        strict: Passed to ``model.load_state_dict``.
        logger: Logger used to report missing and unexpected keys.

    Returns:
        None. Mutates ``model`` in place.

    Raises:
        FileNotFoundError: If ``pretrained_path`` is absent.
    """
    if not os.path.exists(pretrained_path):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {pretrained_path}")

    logger.info("Loading pretrained model weights from %s (strict=%s)", pretrained_path, strict)
    checkpoint = torch.load(pretrained_path, map_location="cpu")
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    incompatible = model.load_state_dict(state_dict, strict=strict)

    missing_keys = list(getattr(incompatible, "missing_keys", []))
    unexpected_keys = list(getattr(incompatible, "unexpected_keys", []))
    if missing_keys:
        logger.info("Pretrained load missing %d keys; sample: %s", len(missing_keys), missing_keys[:10])
    if unexpected_keys:
        logger.info("Pretrained load found %d unexpected keys; sample: %s", len(unexpected_keys), unexpected_keys[:10])


def validate_visible_gpus(cfg):
    """Reject GPU allocations larger than the explicitly requested device set.

    Args:
        cfg: OmegaConf with ``ACCELERATOR`` and scalar/count or list ``DEVICE``.

    Returns:
        None.

    Raises:
        RuntimeError: If CUDA exposes more GPUs than the configuration requests,
            which commonly indicates an unintended partial distributed run.
    """
    is_device_list = OmegaConf.is_list(cfg.DEVICE) or isinstance(cfg.DEVICE, (list, tuple))
    configured_gpu_count = len(cfg.DEVICE) if is_device_list else int(cfg.DEVICE)

    if cfg.ACCELERATOR == "gpu":
        visible_gpu_count = torch.cuda.device_count()
        if visible_gpu_count > configured_gpu_count:
            raise RuntimeError(
                f"SLURM/CUDA exposes {visible_gpu_count} GPUs but cfg.DEVICE requests only {configured_gpu_count}. "
                "Pass all intended devices explicitly, for example `--device 0 1`, to avoid silently wasting allocated GPUs."
            )


def main(cfg,logger):
    """Construct DataModule, model, callbacks, and execute training.

    Args:
        cfg: Fully merged OmegaConf. The CUSTOM138 factories update
            ``DATASET.NFEATS``/``NJOINTS`` before model construction. Resume
            mode expects ``TRAIN.PRETRAINED`` to hold the resolved Lightning
            checkpoint path.
        logger: Project logger for lifecycle and checkpoint messages.

    Returns:
        None. Runs ``Trainer.fit`` and writes logs/checkpoints under
        ``cfg.FOLDER_EXP``.

    Notes:
        Stage-2 LoRA setup occurs only after optional pretrained backbone loading
        so the newly initialized LoRA bank remains separate from Stage-1 weights.
    """
    is_device_list = OmegaConf.is_list(cfg.DEVICE) or isinstance(cfg.DEVICE, (list, tuple))
    use_rich_progress = not (cfg.ACCELERATOR == "gpu" and is_device_list and len(cfg.DEVICE) > 1)

    # tensorboard logger and wandb logger
    loggers = []
    tb_logger = pl_loggers.TensorBoardLogger(save_dir=cfg.FOLDER_EXP,sub_dir="tensorboard",version="",name="")
    loggers.append(tb_logger)

    # create dataset
    datasets = get_datasets(cfg, logger=logger)
    logger.info("datasets module {} initialized".format("".join(cfg.TRAIN.DATASETS)))

    # create model
    model = get_model(cfg, datasets[0])
    logger.info("model {} loaded".format(cfg.model.model_type))

    # optimizer
    metric_monitor = {
        ## For VAE
        "MPJPE": "VAE/MPJPE",
        "PAMPJPE": "VAE/PAMPJPE",
        "ACCL": "VAE/ACCL",
        "FID": "VAE/FID",
        "Diversity": "VAE/Diversity",
        # "FID_GT": "VAE/FID_GT",
        # "Diversity_GT": "VAE/Diversity_GT",

        ## For Rectified Flow
        "Source_Text_R1_G2T": "Source_Text/R1_G2T",
        "Source_Text_R2_G2T": "Source_Text/R2_G2T",
        "Source_Text_R3_G2T": "Source_Text/R3_G2T",
        "Source_Text_AvgR_G2T": "Source_Text/AvgR_G2T",
        "Source_Text_R1_G2S": "Source_Text/R1_G2S",
        "Source_Text_R2_G2S": "Source_Text/R2_G2S",
        "Source_Text_R3_G2S": "Source_Text/R3_G2S",
        "Source_Text_AvgR_G2S": "Source_Text/AvgR_G2S",
        "Source_Text_FID": "Source_Text/FID",
        "Source_Text_Diversity": "Source_Text/Diversity",
        "Source_Text_Inference_Time":"Source_Text/Inference_Time",

        "Source_Hint_R1_G2T": "Source_Hint/R1_G2T",
        "Source_Hint_R2_G2T": "Source_Hint/R2_G2T",
        "Source_Hint_R3_G2T": "Source_Hint/R3_G2T",
        "Source_Hint_AvgR_G2T": "Source_Hint/AvgR_G2T",
        "Source_Hiny_R1_G2S": "Source_Hint/R1_G2S",
        "Source_Hiny_R2_G2S": "Source_Hint/R2_G2S",
        "Source_Hiny_R3_G2S": "Source_Hint/R3_G2S",
        "Source_Hint_AvgR_G2S": "Source_Hint/AvgR_G2S",
        "Source_Hint_FID": "Source_Hint/FID",
        "Source_Hint_Diversity": "Source_Hint/Diversity",
        "Source_Hint_Distance": "Source_Hint/Distance",
        "Source_Hint_Inference_Time":"Source_Hint/Inference_Time",

        "Inbetween_R3": "Inbetween/R3",
        "Inbetween_FID": "Inbetween/FID",
        "Inbetween_Diversity": "Inbetween/Diversity",
        "Inbetween_Distance": "Inbetween/Distance",
        "Inbetween_Skating_Ratio": "Inbetween/Skating_Ratio",
        "Inbetween_Inference_Time":"Inbetween/Inference_Time",

        "Text_R3": "Text/R3",
        "Text_FID": "Text/FID",
        "Text_Matching_Score": "Text/Matching_Score",
        "Text_MultiModality": "Text/MultiModality",
        "Text_Diversity": "Text/Diversity",
        "Text_Inference_Time":"Text/Inference_Time",

        "Hint_R3": "Hint/R3",
        "Hint_FID": "Hint/FID",
        "Hint_Skating_Ratio": "Hint/Skating_Ratio",
        "Hint_Distance": "Hint/Distance",
        "Hint_Diversity": "Hint/Diversity",
        "Hint_Inference_Time":"Hint/Inference_Time",
    }

    # callbacks
    callbacks = [
        ProgressLogger(metric_monitor=metric_monitor),
        ModelCheckpoint(
            dirpath=os.path.join(cfg.FOLDER_EXP, "checkpoints"),
            filename="{epoch}",
            monitor="total/val",
            mode="min",
            save_top_k=1,
            save_last=True,
            save_on_train_epoch_end=False,
        ),
    ]
    if use_rich_progress:
        callbacks.insert(0, pl.callbacks.RichProgressBar())

    logger.info("Callbacks initialized")

    # trainer
    validate_visible_gpus(cfg)

    if cfg.ACCELERATOR == "cpu":
        if is_device_list:
            normalized_devices = len(cfg.DEVICE)
        else:
            normalized_devices = int(cfg.DEVICE)
        normalized_devices = max(1, normalized_devices)
    else:
        normalized_devices = cfg.DEVICE

    trainer_kwargs = dict(
        benchmark=False,
        max_epochs=cfg.TRAIN.END_EPOCH,
        accelerator=cfg.ACCELERATOR,
        devices=normalized_devices,
        default_root_dir=cfg.FOLDER_EXP,
        deterministic=False,
        detect_anomaly=False,
        enable_progress_bar=use_rich_progress,
        logger=loggers,
        callbacks=callbacks,
        check_val_every_n_epoch=cfg.LOGGER.CHECK_VAL_EVERY_N_EPOCH,
    )
    if cfg.ACCELERATOR == "gpu" and is_device_list and len(cfg.DEVICE) > 1:
        trainer_kwargs["strategy"] = "ddp_find_unused_parameters_true"
    trainer = pl.Trainer(**trainer_kwargs)
    logger.info("Trainer initialized")

    # strict load vae model
    if cfg.TRAIN.PRETRAINED_VAE:
        logger.info("Loading pretrain vae from {}".format(cfg.TRAIN.PRETRAINED_VAE))
        state_dict = torch.load(cfg.TRAIN.PRETRAINED_VAE,map_location="cpu")["state_dict"]
        # extract encoder/decoder
        from collections import OrderedDict
        vae_dict = OrderedDict()
        for k, v in state_dict.items():
            if k.split(".")[0] == "vae":
                name = k.replace("vae.", "")
                vae_dict[name] = v
        model.vae.load_state_dict(vae_dict, strict=True)

    pretrained_ckpt = OmegaConf.select(cfg, "TRAIN.PRETRAINED", default="")
    pretrained_strict = OmegaConf.select(cfg, "TRAIN.PRETRAINED_STRICT", default=False)
    if pretrained_ckpt and not cfg.TRAIN.RESUME:
        load_pretrained_weights(model, pretrained_ckpt, pretrained_strict, logger)

    # ── Stage2 per-verb LoRA (MultiEvent) ────────────────────────────────────
    # Config-gated: only fires when model.stage2_lora.enabled is True.  Must run
    # AFTER the Stage1 backbone is loaded so the backbone weights are intact and
    # the LoRA bank is freshly initialized on top.  Builds the bank, freezes the
    # backbone, and swaps in a LoRA-only optimizer (picked up by configure_optimizers).
    stage2_lora = OmegaConf.select(cfg, "model.stage2_lora", default=None)
    if stage2_lora and bool(OmegaConf.select(cfg, "model.stage2_lora.enabled", default=False)):
        verbs = list(stage2_lora["verbs"])
        rank = int(OmegaConf.select(cfg, "model.stage2_lora.rank", default=16))
        init_scale = float(OmegaConf.select(cfg, "model.stage2_lora.init_scale", default=0.02))
        lora_scale = float(OmegaConf.select(cfg, "model.stage2_lora.lora_scale", default=1.0))
        n_trainable = model.setup_stage2_lora_training(
            verbs=verbs, rank=rank, init_scale=init_scale, lora_scale=lora_scale,
        )
        logger.info(
            f"[Stage2 LoRA] enabled | verbs={verbs} | rank={rank} | "
            f"trainable LoRA params={n_trainable:,}"
        )

    # fitting
    if cfg.TRAIN.RESUME:
        trainer.fit(model,datamodule=datasets[0],ckpt_path=cfg.TRAIN.PRETRAINED)
    else:
        trainer.fit(model, datamodule=datasets[0])

    # checkpoint
    checkpoint_folder = trainer.checkpoint_callback.dirpath
    logger.info(f"The checkpoints are stored in {checkpoint_folder}")
    logger.info(f"The outputs of this experiment are stored in {cfg.FOLDER_EXP}")


if __name__ == "__main__":
    # parse options
    cfg = parse_args()  # parse config file

    # create logger
    logger = create_logger(cfg, phase="train")

    # set seed
    pl.seed_everything(cfg.SEED_VALUE)

    # gpu setting
    if cfg.ACCELERATOR == "gpu":
        os.environ["PYTHONWARNINGS"] = "ignore"
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True

    # resume
    if cfg.TRAIN.RESUME:
        resume = cfg.TRAIN.RESUME
        current_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        current_train = OmegaConf.create(OmegaConf.to_container(cfg.TRAIN, resolve=False))
        if os.path.exists(resume):
            file_list = sorted(os.listdir(resume), reverse=True)
            for item in file_list:
                if item.endswith(".yaml"):
                    resume_cfg = OmegaConf.load(os.path.join(resume, item))
                    cfg = OmegaConf.merge(resume_cfg, current_cfg)
                    cfg.TRAIN = current_train
                    break
            cfg.TRAIN.PRETRAINED = resolve_resume_checkpoint(resume)
        else:
            raise ValueError("Resume path is not right.")

    main(cfg,logger)
