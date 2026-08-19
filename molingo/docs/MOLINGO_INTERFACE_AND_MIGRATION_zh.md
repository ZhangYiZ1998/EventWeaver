# MoLingo 接口与迁移对接（权威参照）

*[English version: MOLINGO_INTERFACE_AND_MIGRATION.md](MOLINGO_INTERFACE_AND_MIGRATION.md)*

> 用途：把 CVPR2026 论文 **MoLingo** 接到我们 custom138 数据上做 baseline 训练 + 五实验。
> 本文记录①MoLingo 的结构与接口（防遗忘），②与我们项目的对接要点，③已定迁移决策与改动清单。
> 撰写日期 2026-06-27。
> ⚠️ 文中 file:line 为撰写时通读所得，改动前以现码为准。

---

## 0. 导入位置 & 性质

- 仓库：`~/MoLingo_repo`（`git clone https://github.com/hynann/molingo.git`，官方实现，含 SAE+生成模型训练）。
- 核心代码 `mogen/`；`mogen/checkpoints/ms/` 是 vendored 的 MotionStreamer/MLD/TMR **272 评测栈**（非重点，迁移时多半要绕过）。
- 论文两条表示路线：**263**（HumanML3D 原版，4×16 latent，仅做公平对比）与 **272**（MotionStreamer 版，rot 直接来自 AMASS 无 IK，30fps，2×、32-d latent，官方推荐/发布的就是这条）。**我们对接走 272 路线的架构配置**（30fps/300 与我们数据天然对齐），但把 `input_width` 换成 138。

## 1. MoLingo 是「两段式」（与我们 rfmotion_seperate 本质不同）

我们的 `rfmotion_seperate` 直接在 **138D 特征空间**扩散；MoLingo 先把动作压进 **SAE/VAE latent**，再在 latent 上做 masked AR rectified-flow。所以接它要同时管两段。

### 1.1 第一段：SAE / VAE（运动自编码器）
文件：`mogen/models/vae/vae.py`、`mogen/models/vae/encdec.py`（因果1D卷积 `causal_cnn.py`/`causal_resnet.py`）。

- 构造：`VAE(input_width, output_emb_width(=latent维), down_t, stride_t=2, width, depth=3, dilation_growth_rate=3, activation, norm, pad_mode, ae)`。
- 时序下采样率 `ds = 2**down_t`；`encode`：`(B,T,input_width)` → Encoder → `(B,width,T/ds)` → `post_proj` → `(B,T/ds,2*latent)` → 切 mu/logvar → `rsample` 得 latent `(B,T/ds,latent)`。`ae_encode` 走 `post_proj→latent` 不采样。
- `decode(z)`：`(B,T/ds,latent)` → Decoder（每个 down_t 一次 `Upsample×2`）→ `(B,T,input_width)`。
- 272 路线配置：`input_width=272, down_t=1(ds=2), output_emb_width=32, width=1024, depth=3`。
- `on_save_checkpoint` 会剔除 `text_encoder.*`（此 VAE 无该子模块，无副作用）。

### 1.2 第一段训练：`train_sae.py` + `core/sae_trainer.py` + `data/ms_dataset.py:Text2MotionDatasetMSBabel`
- **硬编码** `train_sae.py:34 dim_pose=272`；数据 `HumanML3D_272/{motion_data,texts,babel_272_annotation_t5,mean_std,split}`。
- 损失（`sae_trainer.train_vae_forward`）：`rec_feats`(loss_type 默认 l2) + `rec_joints`(ratio1，**需 `datamodule.feats2joints`**) + `rec_velocity`(ratio10，依赖 joints) + `rec_root`(ratio0) + `KL`(1e-5，ae 时关) + `cosine`(0.001，**需 BABEL 帧级 T5 特征**)。
- batch 五元组：`(caption, motion(B,300,input_width)归一化, t5_vec(B,300,1024), has_babel(bool), m_length)`。
- 验证 `core/eval.py:eval_vae_ms`：用 ms TMR motionencoder(**nfeats=272**) + `datamodule.feats2joints` 算 FID/mpjpe，选最优存 `model/net_best_fid.ckpt`（state_dict key）。
- ckpt 文件夹名：`sae_{exp}_{loss}_{ds}_{embw}_{width}_d{depth}_kl_{kl}_zero_cos_{cos}`，含 `opt.txt`（生成模型靠它 `get_opt` 复原 VAE 超参）。
- `min_motion_len=60`、`max_thred=301`、`fps=30`。
- cosine 支路（`compute_cosine_loss`）：把帧级 T5(1024) 按 `stride=2**down_t`、`history=4*stride` 因果窗口 mean-pool 到 latent token 率，`t5_proj:1024→latent` 后 `1-cos(z,t5)`；`--filter` 去重相邻近重复 token。`has_babel=False` 的样本不参与。

### 1.3 第二段：MoLingo 生成模型 `mogen/models/molingo/molingo.py`
- **完全在 SAE latent 空间**做 masked AR rectified-flow。
- 构造：`MoLingo(decoder_embed_dim, decoder_depth, decoder_num_heads, mlp_ratio, vae_embed_dim(=latent维), label_drop_prob, proj_dropout, flowloss_d, flowloss_w, flow_batch_mul, unit_length, token_size, sample_steps, t5_max_len, adapter_layers, ae)`。
- 规模工厂：`molingo_{tiny,base,large,huge}`；large=embed1024/depth16/heads16/flow(d8,w1280)。
- 组件：**T5-large 冻结** `t5_encode_text`→`cond_proj(1024→embed)`→`TextAdapter(adapter_layers 层 TransformerEncoder)` 得 text token；`z_proj(latent→embed)`+pos enc；`TransformerDecoder(self-attn 仅作用 latent，cross-attn 以 text 为 K/V)`；`flow_loss`(`flowloss.py` 逐 token RF MLP，target_channels=latent, z_channels=embed)。
- `forward(x(B,token_size,latent), y(文本list), m_lens(帧数))`：cos 调度随机 mask、`m_lens//unit_length` 折成 latent 长度、CFG 文本随机置空、返回 `(loss, loss_dict)`。
- 推理 `sample_tokens(bsz, m_lens, cfg, cfg_schedule, acc_ratio, ...)` → latent；`forward_with_cfg` 做 CFG 采样。
- `token_size = max_motion_length // ds`（272: 300//2=150）；`seq_len=token_size`。

### 1.4 第二段训练：`train_molingo.py` + `core/molingo_trainer.py` + `data/ms_dataset.py:Text2MotionDatasetMS`
- **硬编码** `train_molingo.py:30 input_width=272`（`load_vae_model` 内）、`:60 dim_pose=272`；数据同 272 布局（无 babel）。
- VAE 冻结，从 `checkpoints/ms/{vae}/model/net_best_fid.ckpt`+`opt.txt` 经 `get_opt` 加载；`vae_embed_dim=vae_opt.output_emb_width`，`ds=2**vae_opt.down_t`，`token_size=300//ds`。
- batch 三元组：`(caption, motion(B,300,input_width), m_length)`；`trainer.forward`：`vae.encode(motion)→latent×std_factor→model(x,conds,m_lens)`，amp autocast。
- AdamW，`base_lr*eff_batch/256`，EMA 0.9999，`epoch>=350` 才 eval/存盘。
- in-training `eval_molingo_during_training`（`core/eval.py:293`）用 ms TMR(272) evaluators + `datamodule.feats2joints`。
- 入口：`torchrun --nproc_per_node=4 mogen/train_molingo.py --data_root … --vae {sae名} --batch_size 32/64`；`--model_size large` 默认。
- 生成 demo（`mogen/demo.py`，仅 272）：`sample_tokens→vae.decode(latent/std_factor)→272特征→recover_from_local_rotation→SMPL`。长度可用 MoMask `LengthEstimator`（`#NA`）。

### 1.5 关键超参出处
- SAE：`mogen/options/sae_option.py`（down_t/output_emb_width/width/ratios/kl/cosine/ae/filter…）。
- MoLingo：`mogen/options/molingo_option.py`（model_size/cfg/acc_ratio/std_factor/adapter_layers/t5_max_len/flow_batch_mul/sample_steps…）。

---

## 2. 与我们项目的对接要点（数据契约对照）

| 维度 | MoLingo(272) | 我们 custom138 | 处理 |
|---|---|---|---|
| 特征维度 | 272(local-position 系) | **138** = 132 rot6d(22×6,来自 motion16[:, :,6:12]) +3 root_pos(motion16[:,0,0:3]) +3 root_vel(motion16[:,0,3:6]) | 改 input_width=138 |
| 帧率/最长 | 30fps/300 | 30fps/300 | ✓ 完全对齐，token_size=150 |
| Mean/Std | (272,) HumanML3D_272/mean_std | `motionlab/datasets/custom138/{Mean,Std}.npy` (138,) | 换路径 |
| 归一化空间=训练 IO | 是 | 是（契约：模型输出归一化138D） | ✓ SAE.decode 输出即归一化138D，正好满足下游契约 |
| feats→joints FK | `recover_from_local_position_batched`(272专用) | `Custom138DataModule.feats2joints` = **NotImplementedError**（rot6d→joints FK 我们暂无现成可微版；零件在 `motionlab/rfmotion/utils/rotation_conversions.py`+`skeleton.py`） | feat-only 训练可不需要它 |
| 语义对齐源 | BABEL 帧级 T5 | event cache 有 verb/local_text 帧区间，但无现成帧级 T5 | VAE 变体绕过；将来做 SAE 再合成 |
| 数据源 | HumanML3D_272 文本布局 | event cache JSON(`datasets/animation/newproj/motion_event_cache_raw30_v3/*.json`) + `datasets/HumanML3D/single_motionnew/{name}.npy`(T,22,16) + `datasets/HumanML3D/texts/{name}.txt`(整段 caption,零 span) | 新写数据集 |
| 训练框架 | torchrun DDP 自写 | Lightning(motionlab/train.py) | 路线B：保留 MoLingo 框架 |
| 生成落库 root | 模型自带积分 | 独立 **root predictor v3**→rotroot135 | 生成 wrapper 走我们这条 |
| t5-large | 需下载 vanilla `t5-large` | 集群仅缓存 flan-t5-large，**vanilla t5-large 未缓存**，节点可能离线 | 需预下载到 hf cache |
| 两 baseline | 天生整序列 | ①event(短clip+local_text)/③fullseq(整段+HumanML3D caption)=同架构喂不同数据 | ✓ |

我们五实验 eval **一律不重写**，新模型只要产出符合契约的 NPZ（EXP1 event key→(T,135) rotroot135；EXP2 `name::txt00` 等）。

---

## 3. 已定迁移决策（2026-06-27 用户确认）

1. **集成路线 = B**：保留 `~/MoLingo_repo` 独立项目，在其内改维度+换数据源，保留 SAE+latentflow 两段原生训练动力学；仅在生成端写薄 wrapper 输出归一化138D，接回我们 root predictor→rotroot135→eval。
2. **自编码器 = 先 VAE**（无需 BABEL/帧级T5；论文 VAE 变体 FID 0.049 已 SOTA）。后续再决定是否从 event cache 合成帧级标签做 SAE。
3. **重建损失 = feat-only**：`rec_joints_ratio=rec_velocity_ratio=rec_root_ratio=0`（不需 138D→joints FK），保留 `kl`(VAE)。损失=feat 重建+KL。
4. **先搭 ③ fullseq 整段**（MoLingo 原生整序列模式，改动最少）；跑通后再加 ① event clip 数据分支。
5. **VAE 两模型通用、只训一个**：VAE 只编码动作帧序列，与 event/fullseq 切分及文本驱动无关。**用整段动作训练即覆盖全部帧分布**（event 只是其时序裁剪），①event/③fullseq 共享这一个冻结 VAE，差异只落在**生成阶段**喂的动作片段+文本。不为各 baseline 单独训 VAE。→ VAE 训练数据用整段（HumanML3D 全集 / event cache 全部 motion 名的整条），不必单独喂 event clip。
6. **T5 与论文一致 = vanilla `t5-large`**（`molingo.py:48-49`，hidden=1024），**禁止用 flan-t5-large 替代**。节点离线，已在登录节点预下载到 hf cache。
7. **VAE 编码特征 = 136D = 132 rot6d + 1 root_pos_Y + 3 root_vel**（最终方案，只去绝对全局 XZ 这 2 维）：
   - 现 138D 布局 `[0:132]rot6d, 132=X,133=Y(高度),134=Z, 135:138=root_vel`；**136D 保留索引 `[0..131,133,135,136,137]`，丢弃 `[132,134]`**；Mean/Std 同切片 (138,)→(136,)。`input_width=136`。
   - 取舍理由：root_vel(含vx/vz)与 Y 都是平移不变量、值得编码；唯一去掉的 XZ 绝对位置是会注入累积漂移、伤 diffusion-friendliness 的项，交给 root predictor。
   - **root predictor 耦合**（`infer_custom138_examples.py:1109` v3 路径）：XZ 轨迹**只由 rot6d 预测**；feature 的 root_pos 仅被用于 ①`preserve_source_y` 取高度 Y、②`init_mode=source_first` 取首帧锚点；**root_vel 在 v3 完全未用**。故 136D 仍保有 Y → 高度 OK；生成端把每段 **XZ 起点固定 (0,0)**(init→zero)，并重组 138D(X=Z=0,Y=编码值) 或改 v3 放宽 `shape==138` 断言以直接吃 136D。

## 4. 路线B 改动清单（fullseq + VAE + feat-only）

1. 维度硬编码：`train_sae.py:34 dim_pose 272→138`；`train_molingo.py:30 input_width 272→138`、`:60 dim_pose`。
2. 新数据集（读我们数据，返回 MoLingo 期望的元组）：
   - SAE 用（5元组）：`(caption, motion138归一化, t5_vec=zeros(T,1024), has_babel=False, m_length)`；motion16→138D，custom138 Mean/Std；split 名取自 event cache(train/val)；min_len 适配整段(≥24~40)；max 300。
   - MoLingo 用（3元组）：`(caption, motion138归一化, m_length)`。
   - 整段 caption 取 `HumanML3D/texts/{name}.txt` 零-span 行。
3. feat-only：sae_option ratios 改 joints/vel/root=0；`sae_trainer.__init__` 的 `self.feats2joints=datamodule.feats2joints` 需数据集提供占位 `feats2joints`（feat-only 下不被调用，但属性要在；`visualize`/anim 调它，把 anim 周期设极大或提供 stub）。
4. 桩掉 272 专用 eval：`eval_vae_ms`（SAE 验证，改用 feat-recon L2 选最优，跳过 FID/mpjpe-TMR）；`eval_molingo_during_training`（生成模型，禁用，改用我们离线 judge+PM）。`load_ms_evaluators` 不再加载或忽略其产物。
5. 生成 wrapper（后续步骤）：`sample_tokens→vae.decode(/std_factor)→归一化138D→共享 root predictor→rotroot135→NPZ`，桥接 `export_custom138_*` 与五套 eval。
6. t5-large 预下载到 hf cache（离线节点）。

## 5. 待核实/易错点（防踩坑）

- `min_motion_len=60` 对整段尚可，但 ① event clip 会被误删（event 可短至 ~14 帧）→ 做 ① 时务必下调。
- `max_thred=301`、padding 到 `max_motion_length=300`：与 token_size=150 一致；`m_lens//unit_length` 折算。
- SAE.decode 输出是**归一化** 138D（与输入同空间），正好等于我们下游契约要的「归一化138D」——但 root 仍须丢给 root predictor 重算，勿用 SAE 重建出来的 root_vel 积分（会漂移，与我们既有约定一致）。
- `coin2='double'` 随机裁剪 + 随机起点：训练增广，注意 event/edit 等需要精确对齐的实验在生成端不要沿用随机裁剪。
- VAE 的 KL：选 ratio 1e-5（与论文一致），std_factor 默认 1.0；生成端 `decode(latent/std_factor)` 要和训练 `latent×std_factor` 配对。
- 评测指标一律 0~1 小数。SLURM `--time ≤ 16h`，account=<cluster_account>（见 onboarding §0 与 feedback 记忆）。
