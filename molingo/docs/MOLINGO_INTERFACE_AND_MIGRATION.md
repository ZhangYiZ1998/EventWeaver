# MoLingo Interface and Migration Notes (authoritative reference)

*[中文版 / Chinese version: MOLINGO_INTERFACE_AND_MIGRATION_zh.md](MOLINGO_INTERFACE_AND_MIGRATION_zh.md)*

> Purpose: hook the CVPR2026 paper **MoLingo** onto our custom138 data for baseline training +
> the five experiments.
> This document records ① MoLingo's architecture and interface (to prevent forgetting), ② key
> points for integrating with our project, ③ the settled migration decisions and change list.
> Written 2026-06-27.
> ⚠️ The file:line references in this document were correct as of the read-through at writing
> time; check the current code before making changes.

---

## 0. Import location & nature

- Repository: `~/MoLingo_repo` (`git clone https://github.com/hynann/molingo.git`, the official
  implementation, including SAE + generative-model training).
- Core code is in `mogen/`; `mogen/checkpoints/ms/` is a vendored copy of the
  MotionStreamer/MLD/TMR **272 evaluation stack** (not our focus, mostly to be bypassed during
  migration).
- The paper has two representation routes: **263** (the original HumanML3D format, 4×16 latent,
  used only for fair comparison) and **272** (the MotionStreamer format, rot comes directly from
  AMASS with no IK, 30fps, 2×, 32-d latent — this is the officially recommended/released route).
  **Our integration uses the 272 route's architectural configuration** (30fps/300 naturally
  aligns with our data), but with `input_width` swapped to 138.

## 1. MoLingo is "two-stage" (fundamentally different from our rfmotion_seperate)

Our `rfmotion_seperate` diffuses directly in the **138D feature space**; MoLingo first compresses
motion into an **SAE/VAE latent**, then does masked AR rectified-flow on the latent. So
integrating it requires managing both stages.

### 1.1 Stage one: SAE / VAE (the motion autoencoder)
Files: `mogen/models/vae/vae.py`, `mogen/models/vae/encdec.py` (causal 1D convolutions
`causal_cnn.py`/`causal_resnet.py`).

- Constructor: `VAE(input_width, output_emb_width(=latent dim), down_t, stride_t=2, width, depth=3, dilation_growth_rate=3, activation, norm, pad_mode, ae)`.
- Temporal downsampling ratio `ds = 2**down_t`; `encode`: `(B,T,input_width)` → Encoder →
  `(B,width,T/ds)` → `post_proj` → `(B,T/ds,2*latent)` → split into mu/logvar → `rsample` gives
  latent `(B,T/ds,latent)`. `ae_encode` goes `post_proj→latent` without sampling.
- `decode(z)`: `(B,T/ds,latent)` → Decoder (one `Upsample×2` per down_t) → `(B,T,input_width)`.
- 272-route config: `input_width=272, down_t=1(ds=2), output_emb_width=32, width=1024, depth=3`.
- `on_save_checkpoint` strips `text_encoder.*` (this VAE has no such submodule, so no side
  effects).

### 1.2 Stage-one training: `train_sae.py` + `core/sae_trainer.py` + `data/ms_dataset.py:Text2MotionDatasetMSBabel`
- **Hardcoded** `train_sae.py:34 dim_pose=272`; data at
  `HumanML3D_272/{motion_data,texts,babel_272_annotation_t5,mean_std,split}`.
- Loss (`sae_trainer.train_vae_forward`): `rec_feats` (loss_type defaults to l2) + `rec_joints`
  (ratio 1, **requires `datamodule.feats2joints`**) + `rec_velocity` (ratio 10, depends on
  joints) + `rec_root` (ratio 0) + `KL` (1e-5, disabled in ae mode) + `cosine` (0.001, **requires
  BABEL frame-level T5 features**).
- Batch tuple: `(caption, motion(B,300,input_width) normalized, t5_vec(B,300,1024), has_babel(bool), m_length)`.
- Validation `core/eval.py:eval_vae_ms`: uses the ms TMR motion encoder (**nfeats=272**) +
  `datamodule.feats2joints` to compute FID/mpjpe, and saves the best as `model/net_best_fid.ckpt`
  (state_dict key).
- Checkpoint folder naming: `sae_{exp}_{loss}_{ds}_{embw}_{width}_d{depth}_kl_{kl}_zero_cos_{cos}`,
  containing `opt.txt` (used by the generative model's `get_opt` to recover the VAE
  hyperparameters).
- `min_motion_len=60`, `max_thred=301`, `fps=30`.
- The cosine branch (`compute_cosine_loss`): mean-pools the frame-level T5(1024) into the latent
  token rate via a `stride=2**down_t`, `history=4*stride` causal window, then
  `t5_proj:1024→latent` followed by `1-cos(z,t5)`; `--filter` deduplicates adjacent near-duplicate
  tokens. Samples with `has_babel=False` do not participate.

### 1.3 Stage two: the MoLingo generative model `mogen/models/molingo/molingo.py`
- Does masked AR rectified-flow **entirely within the SAE latent space**.
- Constructor: `MoLingo(decoder_embed_dim, decoder_depth, decoder_num_heads, mlp_ratio, vae_embed_dim(=latent dim), label_drop_prob, proj_dropout, flowloss_d, flowloss_w, flow_batch_mul, unit_length, token_size, sample_steps, t5_max_len, adapter_layers, ae)`.
- Size factory: `molingo_{tiny,base,large,huge}`; large=embed1024/depth16/heads16/flow(d8,w1280).
- Components: **frozen T5-large** `t5_encode_text`→`cond_proj(1024→embed)`→`TextAdapter`
  (`adapter_layers`-layer TransformerEncoder) yields the text token; `z_proj(latent→embed)` + pos
  enc; `TransformerDecoder` (self-attn acts on latent only, cross-attn uses text as K/V);
  `flow_loss` (`flowloss.py`, a per-token RF MLP, target_channels=latent, z_channels=embed).
- `forward(x(B,token_size,latent), y(text list), m_lens(frame count))`: applies cos-scheduled
  random masking, folds `m_lens//unit_length` into the latent length, randomly zeros text for CFG,
  returns `(loss, loss_dict)`.
- Inference `sample_tokens(bsz, m_lens, cfg, cfg_schedule, acc_ratio, ...)` → latent;
  `forward_with_cfg` does CFG sampling.
- `token_size = max_motion_length // ds` (272: 300//2=150); `seq_len=token_size`.

### 1.4 Stage-two training: `train_molingo.py` + `core/molingo_trainer.py` + `data/ms_dataset.py:Text2MotionDatasetMS`
- **Hardcoded** `train_molingo.py:30 input_width=272` (inside `load_vae_model`), `:60 dim_pose=272`;
  data uses the same 272 layout (no babel).
- The VAE is frozen, loaded from `checkpoints/ms/{vae}/model/net_best_fid.ckpt`+`opt.txt` via
  `get_opt`; `vae_embed_dim=vae_opt.output_emb_width`, `ds=2**vae_opt.down_t`,
  `token_size=300//ds`.
- Batch triple: `(caption, motion(B,300,input_width), m_length)`; `trainer.forward`:
  `vae.encode(motion)→latent×std_factor→model(x,conds,m_lens)`, with amp autocast.
- AdamW, `base_lr*eff_batch/256`, EMA 0.9999, eval/checkpointing only starts at `epoch>=350`.
- In-training `eval_molingo_during_training` (`core/eval.py:293`) uses ms TMR(272) evaluators +
  `datamodule.feats2joints`.
- Entry point: `torchrun --nproc_per_node=4 mogen/train_molingo.py --data_root … --vae {sae name} --batch_size 32/64`;
  `--model_size large` is the default.
- Generation demo (`mogen/demo.py`, 272 only): `sample_tokens→vae.decode(latent/std_factor)→272
  features→recover_from_local_rotation→SMPL`. Length can use MoMask's `LengthEstimator` (`#NA`).

### 1.5 Where the key hyperparameters live
- SAE: `mogen/options/sae_option.py` (down_t/output_emb_width/width/ratios/kl/cosine/ae/filter…).
- MoLingo: `mogen/options/molingo_option.py` (model_size/cfg/acc_ratio/std_factor/adapter_layers/
  t5_max_len/flow_batch_mul/sample_steps…).

---

## 2. Key points for integrating with our project (data contract comparison)

| Dimension | MoLingo(272) | Our custom138 | Handling |
|---|---|---|---|
| Feature dimension | 272 (local-position frame) | **138** = 132 rot6d (22×6, from motion16[:, :,6:12]) + 3 root_pos (motion16[:,0,0:3]) + 3 root_vel (motion16[:,0,3:6]) | Change input_width=138 |
| Frame rate/max length | 30fps/300 | 30fps/300 | ✓ Fully aligned, token_size=150 |
| Mean/Std | (272,) HumanML3D_272/mean_std | `motionlab/datasets/custom138/{Mean,Std}.npy` (138,) | Swap the path |
| Normalized space = training I/O | Yes | Yes (contract: model output is normalized 138D) | ✓ SAE.decode's output is exactly normalized 138D, exactly meeting the downstream contract |
| feats→joints FK | `recover_from_local_position_batched` (272-specific) | `Custom138DataModule.feats2joints` = **NotImplementedError** (we currently have no ready-made differentiable rot6d→joints FK; the pieces exist in `motionlab/rfmotion/utils/rotation_conversions.py`+`skeleton.py`) | Not required for feat-only training |
| Semantic-alignment source | BABEL frame-level T5 | The event cache has verb/local_text frame intervals, but no ready-made frame-level T5 | Bypassed by the VAE variant; synthesize later if we build an SAE |
| Data source | HumanML3D_272 text layout | Event cache JSON (`datasets/animation/newproj/motion_event_cache_raw30_v3/*.json`) + `datasets/HumanML3D/single_motionnew/{name}.npy`(T,22,16) + `datasets/HumanML3D/texts/{name}.txt` (whole caption, zero span) | Write a new dataset |
| Training framework | Custom-written torchrun DDP | Lightning (motionlab/train.py) | Route B: keep the MoLingo framework |
| Generation output root | Model's own integration | Independent **root predictor v3** → rotroot135 | The generation wrapper follows our path |
| t5-large | Requires downloading vanilla `t5-large` | The cluster only caches flan-t5-large; **vanilla t5-large is not cached**, and nodes may be offline | Needs to be pre-downloaded into the hf cache |
| The two baselines | Native whole-sequence | ①event (short clip+local_text) / ③fullseq (whole sequence+HumanML3D caption) = same architecture fed different data | ✓ |

Our five-experiment eval is **never rewritten** — a new model just needs to produce NPZ that
satisfies the contract (EXP1 event key→(T,135) rotroot135; EXP2 `name::txt00`, etc).

---

## 3. Settled migration decisions (confirmed by the user 2026-06-27)

1. **Integration route = B**: keep `~/MoLingo_repo` as an independent project, change the
   dimensions + swap the data source within it, keeping the two-stage SAE+latentflow native
   training dynamics; only write a thin wrapper on the generation side to output normalized 138D,
   hooking back into our root predictor→rotroot135→eval.
2. **Autoencoder = VAE first** (no BABEL/frame-level T5 needed; the paper's VAE variant already
   has SOTA FID of 0.049). Whether to later synthesize frame-level labels from the event cache to
   build an SAE is a later decision.
3. **Reconstruction loss = feat-only**: `rec_joints_ratio=rec_velocity_ratio=rec_root_ratio=0`
   (no 138D→joints FK needed), keeping `kl` (VAE). Loss = feat reconstruction + KL.
4. **Build ③ fullseq (whole sequence) first** (MoLingo's native whole-sequence mode, requiring the
   fewest changes); once it runs, add the ① event-clip data branch.
5. **The VAE is shared by both models, trained only once**: the VAE only encodes motion frame
   sequences, unrelated to the event/fullseq split or text conditioning. **Training on whole
   sequences already covers the full frame distribution** (an event is just a temporal crop of
   it), so ①event/③fullseq share this one frozen VAE, with the difference only appearing at the
   **generation stage**'s fed motion segment + text. No separate VAE is trained per baseline. →
   VAE training data uses whole sequences (the full HumanML3D set / the complete motion for every
   name in the event cache), no need to feed event clips separately.
6. **T5 matches the paper = vanilla `t5-large`** (`molingo.py:48-49`, hidden=1024),
   **flan-t5-large must not be substituted**. The nodes are offline, so it has already been
   pre-downloaded into the hf cache on the login node.
7. **VAE-encoded features = 136D = 132 rot6d + 1 root_pos_Y + 3 root_vel** (final scheme, dropping
   only the 2 absolute global XZ dimensions):
   - The current 138D layout is `[0:132]rot6d, 132=X,133=Y(height),134=Z, 135:138=root_vel`;
     **the 136D scheme keeps indices `[0..131,133,135,136,137]`, dropping `[132,134]`**;
     Mean/Std are sliced the same way (138,)→(136,). `input_width=136`.
   - Rationale: root_vel (including vx/vz) and Y are both translation-invariant and worth
     encoding; the only thing dropped is the absolute XZ position, which injects cumulative drift
     and hurts diffusion-friendliness — this is handed off to the root predictor instead.
   - **Root predictor coupling** (`infer_custom138_examples.py:1109` v3 path): the XZ trajectory
     is **predicted purely from rot6d**; the feature's root_pos is only used for ①
     `preserve_source_y` to take the height Y, ② `init_mode=source_first` to take the first-frame
     anchor; **root_vel is entirely unused in v3**. So the 136D scheme still keeps Y → height is
     fine; on the generation side, each segment's **XZ starting point is fixed at (0,0)**
     (init→zero), and either 138D is reassembled (X=Z=0, Y=the encoded value), or v3's
     `shape==138` assertion is relaxed to directly consume 136D.

## 4. Route B change list (fullseq + VAE + feat-only)

1. Dimension hardcoding: `train_sae.py:34 dim_pose 272→138`; `train_molingo.py:30 input_width
   272→138`, `:60 dim_pose`.
2. A new dataset (reads our data, returns the tuple MoLingo expects):
   - For SAE (5-tuple): `(caption, motion138 normalized, t5_vec=zeros(T,1024), has_babel=False, m_length)`;
     motion16→138D, custom138 Mean/Std; split names taken from the event cache (train/val);
     min_len adapted for whole sequences (≥24-40); max 300.
   - For MoLingo (3-tuple): `(caption, motion138 normalized, m_length)`.
   - Whole-sequence caption taken from the zero-span line of `HumanML3D/texts/{name}.txt`.
3. feat-only: change the joints/vel/root ratios in sae_option to 0; `sae_trainer.__init__`'s
   `self.feats2joints=datamodule.feats2joints` requires the dataset to provide a placeholder
   `feats2joints` (not called under feat-only, but the attribute must exist; `visualize`/anim call
   it — set the anim period extremely large or provide a stub).
4. Stub out the 272-specific evals: `eval_vae_ms` (SAE validation, switch to feat-recon L2 for
   selecting the best, skipping FID/mpjpe-TMR); `eval_molingo_during_training` (generative model,
   disabled, replaced by our offline judge+PM). `load_ms_evaluators` no longer loads, or its
   output is ignored.
5. Generation wrapper (a later step): `sample_tokens→vae.decode(/std_factor)→normalized
   138D→shared root predictor→rotroot135→NPZ`, bridging `export_custom138_*` and the five eval
   suites.
6. Pre-download t5-large into the hf cache (offline nodes).

## 5. Things to verify / common pitfalls (to avoid re-hitting them)

- `min_motion_len=60` is fine for whole sequences, but would wrongly discard ① event clips
  (events can be as short as ~14 frames) → be sure to lower this when working on ①.
- `max_thred=301`, padded to `max_motion_length=300`: consistent with token_size=150;
  `m_lens//unit_length` performs the fold.
- SAE.decode's output is **normalized** 138D (same space as the input) — this is exactly the
  "normalized 138D" our downstream contract requires — but root must still be handed off to the
  root predictor for recomputation; do not integrate root_vel reconstructed by the SAE (it will
  drift, consistent with our existing convention).
- `coin2='double'` random cropping + random start point: this is training-time augmentation —
  note that experiments requiring precise alignment (event/edit, etc.) should not carry this
  random cropping over to the generation side.
- The VAE's KL: chosen ratio 1e-5 (matching the paper), std_factor defaults to 1.0; on the
  generation side, `decode(latent/std_factor)` must pair with the training-time
  `latent×std_factor`.
- All evaluation metrics are always reported as decimals in [0,1]. SLURM `--time ≤ 16h`,
  account=<cluster_account> (see onboarding §0 and the feedback memory note).
