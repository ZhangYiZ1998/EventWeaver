"""
Thin generation wrapper for the MARDM (arXiv:2411.16575) modeltype, matching
the return-shape contract of `generate_text_features_batch` in
infer_custom138_examples.py: produces
normalized (B, T, 138) features that plug into the existing shared root
predictor v3 -> rotroot135 -> NPZ -> eval pipeline unchanged.

Written as a separate thin wrapper (not inline in infer_custom138_examples.py)
because MARDM's own generation method signature
(`model.generate_motion(texts, target_lengths, ...)`) differs from
rfmotion_seperate's `text_encoder` / `diffusion_reverse` /
`decode_latent_into_motion` interface -- exactly the "write an equivalent
generate_*_features_batch" escape hatch the onboarding guide calls for,
rather than forcing MARDM to fake rfmotion_seperate's method names.

Determinism: MARDM generation is stochastic and no seed is set here, so a single call is not
bit-reproducible. Callers that need reproducibility must seed the global RNGs themselves
before invoking this adapter.
"""

import torch


def generate_mardm_features_batch(model, batch: dict, stage: str = "demo") -> dict[str, torch.Tensor]:
    """
    batch: {"text": List[str], "length": List[int], ...} (only these two
    keys are consumed; "length" here is the *target* generation length in
    frames for each sample, e.g. GT length for reconstruction-style eval, or
    a duration-predictor output for free generation).
    Returns {"inpaint_features": Tensor(B, T, 138)} normalized features,
    T = max(batch["length"]), matching generate_text_features_batch's
    output-dict key so it's a drop-in replacement in export scripts.
    """
    if getattr(model, "condition_type", None) != "text":
        raise ValueError(
            f"generate_mardm_features_batch expects a pure-text model, got condition_type={getattr(model, 'condition_type', None)!r}"
        )

    prompts = list(batch["text"])
    target_lengths = [int(l) for l in batch["length"]]

    was_training = model.training
    model.eval()
    with torch.no_grad():
        gen_motion = model.generate_motion(texts=prompts, target_lengths=target_lengths)
    if was_training:
        model.train()

    return {"inpaint_features": gen_motion}
