"""Smoke-test the MARDM CUSTOM138 port against MotionLab training interfaces.

This test directly exercises the ``vae`` and ``diffusion`` stages normally
driven by ``motionlab/train.py``, then exercises the generation, checkpoint,
and optimizer interfaces used by MotionLab inference and training. It runs on
CPU with synthetic batches; no real data module or event cache is required.

Checks:

1. AE stage: forward-pass shape, finite scalar reconstruction loss, explicit
   padding of a 99-frame batch maximum to 100 frames, and AE reconstruction
   shape matching the padded input. Per-sample cropping is checked through
   ``generate_motion`` below rather than through the raw AE call.
2. Diffusion stage: forward_loss shape/finiteness with the same ragged
   lengths, frozen AE (grad check).
3. generate_motion(): output shape == (B, max(target_lengths), 138) and,
   critically, each per-sample slice matches its *own* requested length
   exactly (this is the interface point flagged as a real risk during
   review: naive latent-token rounding can silently return the wrong number
   of frames for samples whose length isn't a multiple of the AE's
   downsample rate).
4. 136D AE feature space (drop_root_xz=True, mirroring the MoLingo VAE
   migration decision): the AE only ever sees/reconstructs 136 dims
   (rot6d + root_pos Y + root_vel), and generate_motion's reassembly back to
   138D must reinsert root_pos X/Z (indices 132, 134) as *exact* zeros, not
   learned/near-zero values -- the AE architecture never has a channel for
   them.

The test does not validate learned motion quality, dataset normalization,
real-checkpoint compatibility, GPU execution, or end-to-end evaluator output.
It writes no files; results are assertions and standard-output diagnostics.

The MARDM-specific deviations from the full MotionLab stages are the tiny
in-memory config, synthetic ragged inputs, two generation timesteps, and direct
method calls without a Trainer or DataLoader. These choices isolate interface
and padding invariants while keeping the smoke test inexpensive.

Example:
    python smoke_test_mardm.py
"""

import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

_MOTIONLAB_ROOT = Path(__file__).resolve().parent.parent.parent / "motionlab"  # First-party code root.
sys.path.insert(0, str(_MOTIONLAB_ROOT))
from rfmotion.models.modeltype.mardm import MARDM


def build_tiny_cfg(stage: str) -> OmegaConf:
    """Build a minimal MARDM config for one MotionLab training stage.

    Args:
        stage: String training-stage name, expected to be ``"vae"`` or
            ``"diffusion"``.

    Returns:
        OmegaConf: In-memory config for 138-channel CUSTOM138 motion, a
        32-channel AE, and a one-layer 64-channel generator. ``down_t=2`` and
        ``stride_t=2`` give the four-frame downsampling rate targeted by the
        ragged-length checks; two generation timesteps keep the test short.

    Notes:
        The function does not validate ``stage`` because model construction is
        responsible for rejecting unsupported stage names.
    """
    cfg = OmegaConf.create({
        "TRAIN": {
            "STAGE": stage,
            "OPTIM": {"LR": 1e-4},
        },
        "DATASET": {"NFEATS": 138, "NJOINTS": 22},
        "model": {
            "model_type": "mardm",
            "condition_type": "text",
            "clip_path": "openai/clip-vit-large-patch14",
            "mardm_ae": {
                "output_emb_width": 32, "down_t": 2, "stride_t": 2,
                "width": 32, "depth": 2, "dilation_growth_rate": 3,
                "activation": "relu", "norm": None,
            },
            "mardm_generator": {
                "latent_dim": 64, "ff_size": 128, "num_layers": 1, "num_heads": 4,
                "dropout": 0.0, "diffmlps_model": "SiT-S", "diffmlps_batch_mul": 1,
                "cond_drop_prob": 0.1, "num_gen_timesteps": 2, "cfg_scale": 2.0,
            },
        },
    })
    return cfg


def make_fake_batch(nfeats=138, lengths=(37, 61, 4, 100)):
    """Create a padded synthetic batch matching the MotionLab batch contract.

    Args:
        nfeats: Integer number of feature channels; 138 selects CUSTOM138.
        lengths: Sequence of integer per-sample lengths in frames. Values
            determine the CPU tensor shape ``[B, max(lengths), nfeats]``.

    Returns:
        dict: ``motion`` is a CPU tensor in PyTorch's default floating dtype
        with exact-zero right padding; ``length`` is a list of frame counts;
        ``text``, ``key``, and ``verb`` are lists of ``B`` strings.
    """
    b = len(lengths)
    t_max = max(lengths)
    motion = torch.randn(b, t_max, nfeats)
    for i, l in enumerate(lengths):
        motion[i, l:] = 0.0
    texts = [f"a person does thing number {i}" for i in range(b)]
    return {"motion": motion, "length": list(lengths), "text": texts,
            "key": [f"fake_{i}" for i in range(b)], "verb": ["walk"] * b}


def main():
    """Run deterministic structural checks without writing files.

    Returns:
        None. Passing checks and diagnostics are printed to standard output.

    Raises:
        AssertionError: If an AE, diffusion, generation, padding, checkpoint,
            gradient, feature-layout, or optimizer invariant fails.

    Notes:
        Seed 0 makes synthetic tensors reproducible. Lengths 37, 61, 4, and
        100 cover ragged and very short clips, while the additional maximum
        length 99 forces padding to the AE's four-frame rate. Exact zeros at
        channels 132 and 134 verify reassembly from the 136-channel AE space;
        they are interface invariants, not motion-quality criteria.
    """
    torch.manual_seed(0)
    lengths = (37, 61, 4, 100)  # deliberately includes non-multiples of 4, and a very short clip

    print("=== Stage 'vae' (AE) ===")
    cfg_ae = build_tiny_cfg("vae")
    model_ae = MARDM(cfg=cfg_ae, datamodule=None)
    model_ae.eval()
    batch = make_fake_batch(lengths=lengths)
    rs = model_ae._step(batch)
    loss = rs["total"]
    print("AE recon loss:", loss.item())
    assert torch.isfinite(loss), "AE loss is not finite"

    with torch.no_grad():
        motion_ae_space = model_ae._to_ae_space(batch["motion"])
        assert motion_ae_space.shape[-1] == 136, f"expected 136D AE space, got {motion_ae_space.shape[-1]}"
        motion_padded = model_ae._pad_motion_to_multiple(motion_ae_space)
        recon_full = model_ae.vae(motion_padded)
        print("motion(138):", batch["motion"].shape, "ae_space(136):", motion_ae_space.shape,
              "padded:", motion_padded.shape, "recon:", recon_full.shape)
        assert recon_full.shape == motion_padded.shape, "AE round-trip shape mismatch"
    print("OK: AE stage forward pass + round-trip shape check passed (136D AE feature space).\n")

    print("=== Stage 'diffusion' (MAR + SiT diffusion heads) ===")
    cfg_diff = build_tiny_cfg("diffusion")
    model = MARDM(cfg=cfg_diff, datamodule=None)
    model.eval()

    # frozen-AE check
    vae_params_require_grad = [p.requires_grad for p in model.vae.parameters()]
    assert not any(vae_params_require_grad), "vae should be frozen in stage='diffusion'"
    print("OK: vae parameters frozen in diffusion stage.")

    batch = make_fake_batch(lengths=lengths)
    rs = model._step(batch)
    loss = rs["total"]
    print("MAR+diffusion loss:", loss.item())
    assert torch.isfinite(loss), "diffusion loss is not finite"
    loss.backward()
    generator_grad_norms = [p.grad.norm().item() for p in model.generator.parameters() if p.grad is not None]
    assert len(generator_grad_norms) > 0, "no gradients reached the generator"
    assert all(g == g for g in generator_grad_norms), "NaN gradient found"
    print(f"OK: backward pass produced {len(generator_grad_norms)} generator grad tensors, "
          f"max grad norm = {max(generator_grad_norms):.4f}\n")

    print("=== generate_motion() end-to-end shape/length check ===")
    target_lengths = [37, 61, 4, 100]  # same ragged, non-multiple-of-4 lengths as training
    texts = [f"a person does thing number {i}" for i in range(len(target_lengths))]
    out = model.generate_motion(texts=texts, target_lengths=target_lengths, timesteps=2, cfg_scale=2.0)
    print("generate_motion output shape:", out.shape)
    assert out.shape == (len(target_lengths), max(target_lengths), 138), \
        f"unexpected output shape {out.shape}"
    for i, l in enumerate(target_lengths):
        assert torch.isfinite(out[i, :l]).all(), f"non-finite values in sample {i} within its requested length"
        if l < max(target_lengths):
            # padded region beyond this sample's own length should be exactly
            # zero (matches the shared batch dict's own padding convention).
            assert torch.all(out[i, l:] == 0), f"sample {i} has non-zero values beyond its own length"
    print("OK: generate_motion returns (B, max_len, 138) with each sample's own "
          "length honored exactly and non-owned padding left at zero.\n")

    print("=== 136D AE feature space: root_pos X/Z must be exact zeros in output ===")
    for i, l in enumerate(target_lengths):
        root_x = out[i, :l, 132]
        root_z = out[i, :l, 134]
        assert torch.all(root_x == 0), f"sample {i}: root_pos X not exactly zero after reassembly"
        assert torch.all(root_z == 0), f"sample {i}: root_pos Z not exactly zero after reassembly"
        # sanity: rot6d/root_pos-Y/root_vel channels are NOT all zero (i.e. we
        # actually populated them, this isn't accidentally zeroing everything)
        assert out[i, :l, :132].abs().sum() > 0, f"sample {i}: rot6d channels are all zero"
        assert out[i, :l, 135:138].abs().sum() > 0, f"sample {i}: root_vel channels are all zero"
    print("OK: root_pos X/Z (indices 132, 134) are exact zeros in generate_motion output; "
          "rot6d/root_pos-Y/root_vel channels are populated.\n")

    print("=== Extra check: batch-max length itself NOT a multiple of 4 ===")
    # The previous batches all had max(lengths)=100, itself a multiple of 4,
    # so `_pad_motion_to_multiple` never actually had to pad anything.
    # Exercise the real padding branch explicitly.
    odd_lengths = (37, 61, 4, 99)
    batch_odd = make_fake_batch(lengths=odd_lengths)
    assert batch_odd["motion"].shape[1] == 99
    with torch.no_grad():
        odd_ae_space = model_ae._to_ae_space(batch_odd["motion"])
        padded = model_ae._pad_motion_to_multiple(odd_ae_space)
        assert padded.shape[1] == 100, f"expected padding 99->100, got {padded.shape[1]}"
        recon_odd = model_ae.vae(padded)
        assert recon_odd.shape == padded.shape
    rs_odd = model._step(batch_odd)
    assert torch.isfinite(rs_odd["total"])
    out_odd = model.generate_motion(texts=texts, target_lengths=list(odd_lengths), timesteps=2, cfg_scale=2.0)
    assert out_odd.shape == (len(odd_lengths), max(odd_lengths), 138)
    for i, l in enumerate(odd_lengths):
        assert torch.isfinite(out_odd[i, :l]).all()
    print("OK: batch-max-not-multiple-of-4 case (99 -> padded to 100) handled correctly "
          "in AE, diffusion loss, and generate_motion.\n")

    print("=== Checkpoint stripping: frozen CLIP text_encoder should round-trip ===")
    ckpt = {"state_dict": model.state_dict()}
    n_before = len(ckpt["state_dict"])
    n_text_encoder = sum(1 for k in ckpt["state_dict"] if k.startswith("text_encoder."))
    assert n_text_encoder > 0, "expected text_encoder.* keys in state_dict before stripping"
    model.on_save_checkpoint(ckpt)
    n_after_save = len(ckpt["state_dict"])
    assert n_after_save == n_before - n_text_encoder, \
        f"expected {n_before - n_text_encoder} keys after stripping text_encoder, got {n_after_save}"
    assert not any(k.startswith("text_encoder.") for k in ckpt["state_dict"]), \
        "text_encoder.* keys still present after on_save_checkpoint"
    model.on_load_checkpoint(ckpt)
    assert len(ckpt["state_dict"]) == n_before, "on_load_checkpoint did not fully restore text_encoder keys"
    # A fresh model instance (different object, same clip_path) must be able to
    # strict-load the reinserted checkpoint without missing/unexpected keys.
    fresh_model = MARDM(cfg=cfg_diff, datamodule=None)
    missing, unexpected = fresh_model.load_state_dict(ckpt["state_dict"], strict=True)
    assert len(missing) == 0 and len(unexpected) == 0, f"strict load failed: missing={missing}, unexpected={unexpected}"
    print(f"OK: checkpoint stripped {n_text_encoder} text_encoder.* keys on save, "
          f"transparently reinserted on load, strict load into a fresh model instance succeeds.\n")

    print("=== configure_optimizers(): AdamW betas/weight_decay + MultiStepLR wiring ===")
    opt_cfg = model.configure_optimizers()
    opt = opt_cfg["optimizer"]
    assert tuple(opt.param_groups[0]["betas"]) == (0.9, 0.99), f"expected betas (0.9,0.99), got {opt.param_groups[0]['betas']}"
    assert opt.param_groups[0]["weight_decay"] == 1e-5, f"expected weight_decay 1e-5 for diffusion stage, got {opt.param_groups[0]['weight_decay']}"
    sched = opt_cfg["lr_scheduler"]["scheduler"]
    assert opt_cfg["lr_scheduler"]["interval"] == "step"
    lr_before = opt.param_groups[0]["lr"]
    for _ in range(model.lr_milestones[0]):
        sched.step()
    lr_after = opt.param_groups[0]["lr"]
    assert lr_after < lr_before, f"expected LR to decay after first milestone step, {lr_before} -> {lr_after}"
    print(f"OK: betas=(0.9,0.99), weight_decay=1e-5 (diffusion stage), LR decayed {lr_before:.2e} -> {lr_after:.2e} "
          f"after {model.lr_milestones[0]} scheduler steps.\n")

    # AE-stage optimizer should use weight_decay=0.0 and the AE-specific milestones.
    opt_cfg_ae = model_ae.configure_optimizers()
    opt_ae = opt_cfg_ae["optimizer"]
    assert opt_ae.param_groups[0]["weight_decay"] == 0.0, f"expected weight_decay 0.0 for vae stage, got {opt_ae.param_groups[0]['weight_decay']}"
    assert model_ae.lr_milestones == [3000, 8000], f"unexpected AE-stage default milestones: {model_ae.lr_milestones}"
    print("OK: AE-stage optimizer uses weight_decay=0.0 and milestones=[3000, 8000] (config defaults).\n")

    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
