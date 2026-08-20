# 正式 Checkpoint 清单与哈希校验

*[English version: CHECKPOINTS.md](CHECKPOINTS.md)*

本文件对应论文 Appendix B.3 的要求："所有正式 checkpoint 的哈希或唯一版本标识"。
每个 checkpoint 用途、对应实验、以及 **SHA256** 哈希如下，供下载/复制后核对完整性
（`sha256sum -c` 或手动对比均可）。

**用途说明**：checkpoint 文件本身体积过大，不随本仓库的 git 历史发布；正式发布时
统一发布在：

  https://drive.google.com/drive/folders/1aVhZebkrBSvnBjtNAsA0XRSBziC2CMJx

该目录按用途分组存放，各文件对应的放置位置见下表。
使用者下载后应先用本文件核对哈希，确认拿到的是与本文实验完全一致的版本，
再放入下方"仓库内相对路径"对应位置。

## 校验方法

```bash
sha256sum -c CHECKPOINTS.sha256   # 见文末机器可读版本
# 或单个核对：
sha256sum <下载的文件> | cut -d' ' -f1
# 与下表比对
```

## Checkpoint 清单

| 用途 | 对应实验/模块 | 仓库内相对路径 | SHA256 |
|---|---|---|---|
| Event Baseline①生成器 (epoch=194) | §3.5 base generator / EXP1-4 | `motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/checkpoints/event_epoch=194.ckpt` | `57235a144815b69f1b970cacaeb919167b44ab54108c19c6433855cd337fb241` |
| FullSeq Baseline③生成器 (epoch=844) | §3.5 base generator / EXP1-4 | `motionlab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/checkpoints/fullseq_epoch=844.ckpt` | `03de9ea033f3569f28e3b3d44a6ce5a2fe92fda5242b862776fb299e7fed9030` |
| RootMotionPredictorV3 | §3.2.4 root trajectory recovery，全部生成/导出脚本共用 | `datasets/checkpoints/newproj/root_predictor_v3_jointspace_legacy16_bs256_20260528/best.ckpt` | `32a7a6bbd8be19928a51cac7ebf9fa1990c1fe08428ebba41446140bb6ba68a7` |
| 总时长预测器（文本 → 总时长） | EXP2 自由文本 chain 生成；由 `infer_custom138_freetext_chain.py` 与 MoLingo 的 EXP2 chain 入口消费 | `datasets/checkpoints/newproj/text_total_dura_predictor_raw30/total_best.ckpt` | `c1150ad5d251113e6d2c98efa5a6830418351f1ac2c601dae27d2c5082327518` |
| 单 event 时长预测器 v2 | EXP2 自由文本 chain 生成；消费方同上 | `datasets/checkpoints/newproj/event_dura_v2_predictor_raw30/event_best.ckpt` | `5659ab5e88276c4402e18e406776a1a95ceb22fa3fdcb0926532835228b038d4` |
| Part-aware Judge (stage2 consolidated) | §3.4 judge，全部A/P/J指标计算共用 | `common/judge_model/checkpoints/judge_stage2_consolidated.ckpt`（=`datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt`，同一份文件） | `c1b0c968779c60c59ead6e2f3e95de3d9861088cc85511d41b807282f73c1d0f` |
| 单侧腿二值侧别head | §4.1.5.3 单侧腿部匹配 (kick/hop/jump) | `datasets/checkpoints/actdis/leg_laterality_head_v1/leg_laterality_heads.pt` | `e44a74e956e500a3b9071028bb4bc744334a803a02bc8a9db5b8eaafe8707eba` |
| 单侧腿连续回归head | §4.1.5.3 单侧腿部匹配 (kick/hop/jump)，正式使用的版本 | `datasets/checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey/single_leg_head.pt` | `17b19de35d2bb0d5ae4ce21efbcdb812631ba922d3248816f4a45cdb6f35afbc` |
| 传统全局指标Evaluator (长文本/longpair) | §4.1.1 FID/MMDist/R-precision，EXP2/EXP3使用 | `datasets/eval138_bundle/checkpoints/longpair138_norm/longpair_eval.ckpt` | `34434b1034883ced7282f3c9dd943856b32ac01b482a5984590f36746814ccb9` |
| 传统全局指标Evaluator (固定event) | §4.1.1 FID/MMDist/R-precision，EXP1使用 | `datasets/eval138_bundle/checkpoints/event138_singleevent/eventpair_eval.ckpt` | `6879046a28d42a93d2dd6218deb5b59c1e0ed7e693dc022d1c282853ab5a8b18` |

## 下载文件的放置位置

| 下载目录中的文件 | 放到（仓库相对路径） |
|---|---|
| `motionlab/event_epoch=194.ckpt` | `motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/checkpoints/event_epoch=194.ckpt` |
| `motionlab/fullseq_epoch=844.ckpt` | `motionlab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/checkpoints/fullseq_epoch=844.ckpt` |
| `judge/judge_stage2_consolidated.ckpt` | `common/judge_model/checkpoints/judge_stage2_consolidated.ckpt` |
| `root_predictor/best.ckpt` | `datasets/checkpoints/newproj/root_predictor_v3_jointspace_legacy16_bs256_20260528/best.ckpt` |
| `duration_predictor/total_best.ckpt` | `datasets/checkpoints/newproj/text_total_dura_predictor_raw30/total_best.ckpt` |
| `duration_predictor/event_best.ckpt` | `datasets/checkpoints/newproj/event_dura_v2_predictor_raw30/event_best.ckpt` |
| `Single-leg_regression/single_leg_head.pt` | `datasets/checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey/single_leg_head.pt` |
| `Single-leg_binary/leg_laterality_heads.pt` | `datasets/checkpoints/actdis/leg_laterality_head_v1/leg_laterality_heads.pt` |
| `Legacy_metric_evaluator/longpair_eval.ckpt` | `datasets/eval138_bundle/checkpoints/longpair138_norm/longpair_eval.ckpt` **以及** `datasets/event138_eval_pkg/checkpoints/longpair138_norm/longpair_eval.ckpt` |
| `Legacy_metric_evaluator/eventpair_eval.ckpt` | `datasets/eval138_bundle/checkpoints/event138_singleevent/eventpair_eval.ckpt` **以及** `datasets/event138_eval_pkg/checkpoints/event138_singleevent/eventpair_eval.ckpt` |

两个 evaluator 文件各需放置到两处：两个评测包设计为可独立运行，各自持有字节相同的副本。
把同一个文件放到两处，或让其中一处软链接到另一处即可。

## 覆盖范围说明

上表覆盖论文当前正文(EXP1-4)实际依赖的全部正式checkpoint（MotionLab①③两个生成器 +
judge + root predictor + 两个传统evaluator + 单腿侧别head）。**不包含**：

- MARDM / MoLingo 的checkpoint——论文正文当前未将其列为实测对照baseline（见
  范围说明），如后续正式纳入论文，应在此表补充。
- Judge 两阶段训练本身的中间/历史checkpoint——这部分训练流程当前
  不在本地，将由用户后续单独提供，届时一并补充哈希。
- EXP5(新动词LoRA)——论文正文本身尚未冻结此实验，暂无正式checkpoint可记录。

## 发布前处理：清除训练期路径

PyTorch Lightning 保存的 checkpoint 会内嵌训练时的绝对目录（`ModelCheckpoint.dirpath`、
`best_model_path`、`last_model_path`、`kth_best_model_path`，以及 `best_k_models` 的键）；上表中
另有两个 checkpoint 携带顶层 `judge_cfg` / `judge_ckpt` 路径。这些字段在推理时**不会被读取**，
只用于恢复训练，因此发布版 checkpoint 已将它们清空为空字符串。从发布文件加载得到的
`state_dict` 与原始逐位一致，看到空的簿记字段属于预期而非文件损坏。

**顺序有要求**：清空这些字段会改变文件本身，因而也会改变其 SHA256。本文件中的哈希必须在清空
之后重新生成，才能对应真正发布出去的文件。

## 生成方式（供后续更新此表参考）

```bash
sha256sum -b <checkpoint文件路径>
```

哈希于 2026-08-06 计算，对应本仓库当前版本的checkpoint内容。**若任何一个checkpoint
文件被后续训练/实验意外覆盖——本仓库整理过程中曾真实发生过一次——下次核对哈希时会立即
发现不匹配。**

---

## 机器可读版本（`sha256sum -c` 格式）

```
57235a144815b69f1b970cacaeb919167b44ab54108c19c6433855cd337fb241  motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/checkpoints/event_epoch=194.ckpt
03de9ea033f3569f28e3b3d44a6ce5a2fe92fda5242b862776fb299e7fed9030  motionlab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/checkpoints/fullseq_epoch=844.ckpt
32a7a6bbd8be19928a51cac7ebf9fa1990c1fe08428ebba41446140bb6ba68a7  datasets/checkpoints/newproj/root_predictor_v3_jointspace_legacy16_bs256_20260528/best.ckpt
c1150ad5d251113e6d2c98efa5a6830418351f1ac2c601dae27d2c5082327518  datasets/checkpoints/newproj/text_total_dura_predictor_raw30/total_best.ckpt
5659ab5e88276c4402e18e406776a1a95ceb22fa3fdcb0926532835228b038d4  datasets/checkpoints/newproj/event_dura_v2_predictor_raw30/event_best.ckpt
c1b0c968779c60c59ead6e2f3e95de3d9861088cc85511d41b807282f73c1d0f  common/judge_model/checkpoints/judge_stage2_consolidated.ckpt
e44a74e956e500a3b9071028bb4bc744334a803a02bc8a9db5b8eaafe8707eba  datasets/checkpoints/actdis/leg_laterality_head_v1/leg_laterality_heads.pt
17b19de35d2bb0d5ae4ce21efbcdb812631ba922d3248816f4a45cdb6f35afbc  datasets/checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey/single_leg_head.pt
34434b1034883ced7282f3c9dd943856b32ac01b482a5984590f36746814ccb9  datasets/eval138_bundle/checkpoints/longpair138_norm/longpair_eval.ckpt
6879046a28d42a93d2dd6218deb5b59c1e0ed7e693dc022d1c282853ab5a8b18  datasets/eval138_bundle/checkpoints/event138_singleevent/eventpair_eval.ckpt
```
