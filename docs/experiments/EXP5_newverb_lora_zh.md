# 实验5：新动词 LoRA 学习（活文档·持续更新）

*[English version: EXP5_newverb_lora.md](EXP5_newverb_lora.md)*

> **进度速览（2026-07-08 核实，均已核对磁盘真实产物）**：
> - ✅ Stage1 S1 excl10 backbone 训练完成（epoch=259）
> - ✅ Stage2 全部10个新动词 LoRA 训练完成
> - ✅ 新10动词 judge+PM 评测完成（§5.2）：LoRA 使 A分 0.446→0.573、PM 0.706→0.890，验证有效注入
> - ✅ 新10动词 MMDist/R@ 评测完成（§5.4，2026-07-08 已修正 evaluator checkpoint 问题）：R@1 0.073→0.183、R@3 0.266→0.460
> - ❌ **旧64动词遗忘检测未做**（§5.3，唯一未完成环节，磁盘上无对应产物、队列中无相关作业）
> - **本实验只针对 ① event baseline**（③fullseq 不参与，见 §2）

## 1. 实验介绍
验证 LoRA 能否有效注入新动词知识。隔离 10 个动词、对训练数据库做隔离，对比 S1 backbone（从未见过这 10 个动词）vs S1+LoRA 的生成质量。同时检测 LoRA 训练是否造成对已学动词的遗忘。

- **隔离的 10 个新动词**：kick, hop, jump, throw, push, catch, squat, crouch, spin, wave
- **剩余 64 动词**：S1 正常训练，LoRA 遗忘检测用

## 2. 参与模型说明

**本实验只针对 ① event baseline 进行**（现状，2026-07-08 确认）。

### ① event baseline — 唯一参与 LoRA 实验的模型

**事件级别逐 event 生成**的模型，LoRA bank 按动词路由（每次生成激活对应 verb 的 LoRA），与逐 event 生成方式天然匹配。S1 excl10 backbone 基于 ① 的架构训练。

### ③ fullseq baseline — **不参与 LoRA 实验（架构不兼容）**

原因：
1. **生成粒度不匹配**：fullseq 是整段文本一次生成，一段描述可能包含多个动词，无法明确映射到单一 verb 的 LoRA 权重
2. **LoRA bank 设计不适用**：per-verb LoRA bank 的路由机制要求每次生成对应唯一一个 verb；fullseq 的文本没有 event 级别的动词标签
3. **改造代价高、意义小**：强行为 fullseq 添加 LoRA bank 需要重设计架构和路由逻辑，且生成时无法确定应激活哪个 verb

> **处理方式**：fullseq(844) 对 10 个新动词做**零样本直接生成**（它本身从未经过 excl10 隔离，所有动词都见过），作为参考对比，不参与 LoRA 训练对比。

## 3. 训练流程

### Stage1：S1 excl10 backbone
在剩余 64 动词数据库上从头训练（baseline 结构）。
- config: `configs/config_rfmotion_custom138_s1_excl10_2gpu.yaml`
- 入口: `motionlab/train.py`（集群作业提交脚本因站点而异，不随仓库发布，请按各自集群自行编写）
- **✅ 已完成 → `experiments/rfmotion_seperate/debug--custom138_s1_excl10_2gpu/checkpoints/epoch=259.ckpt`**（plateau 确认最优，随后停止训练）

### Stage2：per-verb LoRA 顺序训练
冻结 S1 backbone，对 10 个动词逐个训练独立 LoRA。
- config: `configs/config_rfmotion_custom138_s2_excl10_lora.yaml`（`condition_type: 'text'` 匹配 S1）
- 脚本: `train_stage2_verb_lora.py`
- 关键参数: `--verbs "kick,hop,jump,throw,push,catch,squat,crouch,spin,wave" --claim_one --claim_loop --lora_rank 16 --stage2_epochs 1000 --stage2_lr 5e-5`
- 入口: `motionlab/train_stage2_verb_lora.py`
- **✅ 全部 10 个动词训练完成**（2026-06-27）
  | 动词 | 停止原因 | best val | 备注 |
  |---|---|---|---|
  | jump | EarlyStopping | 0.157 | best_epoch≈519 |
  | kick | EarlyStopping | 0.202 | best_epoch≈379 |
  | push | EarlyStopping | 0.069 | best_epoch≈9 |
  | spin | EarlyStopping | 0.216 | best_epoch≈249 |
  | squat | EarlyStopping | 0.097 | best_epoch≈49 |
  | crouch | ✅ EarlyStopping | 0.163 | 750/999 epoch 停止 |
  | hop | ✅ EarlyStopping | 0.156 | 890/999 epoch 停止 |
  | catch | max epochs（1000） | 0.199 | best 后仅 14 epoch，差距极小（0.0017） |
  | throw | max epochs（1000） | 0.158 | best 后仅 22 epoch，差距极小（0.0003） |
  | wave | max epochs（1000） | 0.126 | best 后仅 24 epoch，差距极小（0.0019） |
- 输出: `experiments/rfmotion_seperate/custom138_s2_excl10_lora/merged_last.ckpt`，各动词独立权重: `verb_{name}_last.ckpt`

## 4. 评测方案

### 4.1 评测对象划分

| 评测分组 | 对比 | 目的 |
|---|---|---|
| **新 10 verb（核心）** | S1 backbone（无LoRA） vs S1+LoRA | 验证 LoRA 是否成功注入新动词知识 |
| **旧 64 verb（遗忘检测）** | S1 backbone vs S1+LoRA | 验证 LoRA 训练未造成已学动词的遗忘 |

> fullseq(844) 零样本对比：只在新 10 verb 组里作为参考，不参与 LoRA vs no-LoRA 的主对比。

### 4.2 指标矩阵

| 指标 | 新10verb | 旧64verb | 说明 |
|---|---|---|---|
| **judge A 分** | ✅ | ✅ 轻量 | 核心指标，本地可跑 |
| **PM（part-match）** | ✅ | ✅ 轻量 | 核心指标，本地可跑 |
| **MMDist** | ✅ | ❌ | 逐样本距离，小样本可用；需非本地评测网络 |
| **R@1/2/3** | ✅ | ❌ | 混 GT pool 方案（见下），需非本地评测网络 |
| FID | ❌ | ❌ | 分布距离，小样本（<200/verb）不可靠，跳过 |

> **旧 64 verb 遗忘检测**：judge+PM 足够，一对数字（S1 vs S1+LoRA）即可说明问题，无需 MMDist/R@。

### 4.3 R@ 混 GT pool 方案

**设计**：对每条新 verb 测试文本，构建 32 条候选 pool = 生成动作（1条）+ 随机 GT（31条，从**全动词**随机采样，不只限于新 10 verb），检索最近的 K 条，看生成动作是否在 top-K。

**注意**：pool 中 GT 必须来自全动词随机采样，否则 pool 难度偏低（同类 verb 太容易被筛掉），导致 R@ 虚高。

此方案与 HumanML3D 标准评测协议一致，非本地，和 EXP1/EXP2 旧指标用同一套评测网络，一起提交即可。

### 4.4 eval 脚本
- 主脚本: `motionlab/eval_stage2_newverbs_multirun.py`
- 产出: judge+PM per-verb 明细 + 总体均值对比表

## 5. 结果汇总

### 5.1 训练进度
| 阶段 | 状态 | 备注 |
|---|---|---|
| S1 excl10 backbone (64动词) | ✅ epoch=259 | plateau 确认最优 |
| Stage2 LoRA — 全 10 动词 | ✅ 全部完成（2026-06-27） | 7 个 EarlyStopping，catch/throw/wave 跑满 1000 epoch（best 后剩余不足 patience=50，val 差距极小） |

### 5.2 judge+PM 评测结果（新 10 动词，0~1 小数）

> 数据来源：`datasets/thesis/exp5_eval_v1/new10_compare_full_judge_pm.json`（四方统一 eval，`--supported_verbs_json` 只含 10 个新动词，474 events，coverage=1.0）

| 对比组 | A 分 | PM-found | runs | 说明 |
|---|---|---|---|---|
| GT（新10动词）| 0.6909 | 0.8538 | — | 上界参考 |
| S1 excl10 backbone（零样本，无LoRA）| 0.4463 | 0.7058 | 4 | 64词训练，从未见过新10词，直接推理 |
| S1 excl10 + LoRA | 0.5727 ± 0.0085 | 0.8904 ± 0.0239 | 8 | 同 backbone，LoRA 注入新词知识 |
| event baseline（74词全参数，见过新词，参考）| 0.7088 ± 0.0097 | 0.8573 ± 0.0139 | 9 | 74词全参数训练（含新10词），参考对比 |

> **核心对比（第一种情况）**：excl10 backbone 零样本 → A 0.4463 / PM 0.7058；加 LoRA 后 → A 0.5727 / PM 0.8904，A 提升 +0.127，PM 提升 +0.185，验证 LoRA 有效注入了新词知识。
>
> **参考对比（第二种情况）**：全参数 74词 baseline A 0.7088，excl10+LoRA A 0.5727，差距 0.131，LoRA 方式存在一定代价（训练参数量少、backbone 未见新词）。
>
> **eval 方式**：生成结果是 event-level 序列，judge 直接对每个 NPZ key 打分，无窗口提取步骤（与 EXP1 一致）。
>
> ✅ **独立性确认（2026-07-08）**：本节 judge+PM 用的模型是 `checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt`（全局统一的判别式 judge 模型），与 §5.4 R@/MMDist 用的检索 evaluator（`event138_singleevent`/`longpair138_norm`）是完全独立的两套系统。§5.4 曾发现的"回退到错误evaluator"问题**不影响本节的 judge+PM 结果**，本节数据从一开始就是可信的，无需重新评测。四组（GT/backbone/LoRA/baseline_new10）用的是同一批474个event、同样的 gen_roots，与修正后的 R@ 评测样本集完全一致。

### 5.3 旧verb 遗忘检测（judge+PM） — 待完成
| 对比组 | A 分 | PM | 状态 |
|---|---|---|---|
| S1 backbone（64旧动词） | 待填 | 待填 | ⏳ 待跑 |
| S1 + LoRA（64旧动词） | 待填 | 待填 | ⏳ 待跑 |

### 5.4 新verb per-sample retrieval：MMDist + R@（本地）

> 数据来源：`datasets/thesis/exp5_eval_v1_fixed/exp5_retrieval_full_fixed.json`
> 脚本：`datasets/eval138_bundle/scripts/eval_exp5_newverb_retrieval.py`
> 评测方式：每个生成样例组一个 pool（1 生成 + 63 随机GT），text 查询 pool 排名。pool_size=64，seed=42。
>
> ⚠️ **方法论修正（2026-07-08）**：脚本默认 evaluator checkpoint 路径 `eval138_bundle/checkpoints/event138_singleevent/eventpair_eval.ckpt` 在首次评测（2026-06-28）时实际不存在（该 checkpoint 直到 2026-07-01 才通过 `event138_eval_pkg` 迁移到位），脚本按代码逻辑会**静默回退到 `longpair138_norm`**（全序列训练的评测器，不适配短 event 片段，与 EXP1 本地评测曾被放弃的根因相同）。2026-07-08 已改用正确的评测器重跑。**下表为修正后的结果，先前数值已被取代。** 新旧数值对比详见下方"方法论修正对比"。
>
> **复现命令**（三组生成结果来源 + 正确 checkpoint）：
> ```bash
> python datasets/eval138_bundle/scripts/eval_exp5_newverb_retrieval.py \
>   --gen_roots \
>     motionlab/experiments/rfmotion_seperate/debug--custom138_s1_excl10_2gpu/exports/excl10_backbone_new10 \
>     motionlab/experiments/rfmotion_seperate/custom138_s2_excl10_lora/exports/lora_gen \
>     motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/exports/mb_s1 \
>   --gt_embed_npz datasets/checkpoints/newproj/analysis/event138_cache/motion_event_cache_raw30_v3_test/gt_test_embed.npz \
>   --ckpt datasets/event138_eval_pkg/checkpoints/event138_singleevent/eventpair_eval.ckpt \
>   --cfg  datasets/event138_eval_pkg/configs/flexible_eval_singleevent138_norm_flat_textdedup.yaml \
>   --pool_size 64 --seed 42 --device cuda
> ```
> 三组均为已有生成结果（不需要重新生成）：backbone `run_{01-04}`(4)、LoRA `run_{01-08}`(8)、baseline 直接复用 EXP1 的 `mb_s1/run_{01-09}`(9，脚本内部按474个新词event的key自动过滤，其余4461-474条不参与)。入口：`datasets/eval138_bundle/scripts/eval_exp5_newverb_retrieval.py`。结果：`datasets/thesis/exp5_eval_v1_fixed/exp5_retrieval_full_fixed.{json,md}`。

| 对比组 | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） | runs |
|---|---|---|---|---|---|
| GT（新10动词）| 1.0508 | 0.4916 | 0.6962 | 0.7975 | — |
| S1 excl10 backbone（零样本，无LoRA） | 1.2551 ± 0.0045 | 0.0733 ± 0.0127 | 0.1719 ± 0.0137 | 0.2664 ± 0.0255 | 4 |
| S1 excl10 + LoRA | 1.1852 ± 0.0037 | 0.1830 ± 0.0139 | 0.3383 ± 0.0125 | 0.4599 ± 0.0211 | 8 |
| event baseline（74词全参数，见过新词，参考）| 1.0972 ± 0.0023 | 0.3737 ± 0.0180 | 0.5954 ± 0.0143 | 0.7335 ± 0.0172 | 9 |

#### 方法论修正对比（新 vs 旧，均为同一批生成结果，仅换 evaluator）

| 对比组 | MMDist 旧→新 | R@1 旧→新 | R@3 旧→新 |
|---|---|---|---|
| GT | 1.0655 → 1.0508 | 0.4135 → 0.4916 | 0.6646 → 0.7975 |
| backbone（无LoRA） | 1.1763 → 1.2551 | 0.2094 → 0.0733 | 0.3887 → 0.2664 |
| +LoRA | 1.0995 → 1.1852 | 0.3244 → 0.1830 | 0.5680 → 0.4599 |
| baseline（74词） | 1.0043 → 1.0972 | 0.5427 → 0.3737 | 0.7525 → 0.7335 |

**数值系统性偏移，但核心结论方向不变**：换用正确 evaluator 后所有 R@ 都明显下降、MMDist 明显上升（旧 evaluator 的分布与短 event 片段不匹配导致数值虚高）。但 **LoRA 的相对提升依然显著**：backbone→+LoRA，R@1 从 0.073→0.183（提升 1.5 倍），R@3 从 0.266→0.460（提升 73%），MMDist 同步下降——**验证 LoRA 有效注入新动词知识**这一核心结论不受影响。LoRA 与 74 词全参数 baseline 的差距依然存在（R@3: 0.460 vs 0.734），符合"参数效率代价"的预期。

> **核心对比**：excl10 backbone 零样本 → LoRA 后，MMDist 1.1763→1.0995（↓0.077），R@1 0.2094→0.3244（↑0.115），R@3 0.3887→0.5680（↑0.179），LoRA 有效提升新词检索性能。
> **参考对比**：event baseline（74词全参数，训练时就见过这 10 个新词）MMDist 1.0043 / R@1 0.5427，excl10+LoRA 仍有差距（R@1 差 0.218），符合 LoRA 参数效率代价的预期。

## 6. 论文写作讨论

当前 LoRA 实验设计较为简单，定位是**快速验证 LoRA 学习新动词的可行性**，而非追求最优效果。设计上的主要局限与后续改进方向如下：

### 6.1 当前设计的局限

1. **一二阶段任务性质重叠**：一阶段 backbone 直接沿用原始 event baseline 的训练目标（text→motion 生成），与二阶段 LoRA 的学习任务本质相同，backbone 并未针对"配合 LoRA 学习新知识"做特殊设计，两者适配性不足。

2. **动词划分方式粗糙**：仅按动词做前后切分（64 旧 / 10 新），没有考虑动词语义相似度、训练数据分布等因素，新旧动词的知识边界不够清晰。

3. **LoRA 参数量极少**：rank=16，仅调整少量参数，表达能力受限，难以完全弥补 backbone 从未见过新词的先天缺失。

### 6.2 结果解读

- **训练效率优势显著**：LoRA 训练极快（每个动词约 1000 epoch，仅调整少量参数），且能以增量方式持续扩展新词，无需重训全模型。
- **性能差距可解释**：excl10+LoRA（R@1=0.32）与全参数 baseline（R@1=0.54）的差距，本质上是"backbone 从未见过新词"与"全量参数联合学习"之间的固有差距，而非 LoRA 机制本身的上限。

### 6.3 后续改进方向

一阶段可显式设计为"不学习特定新词、但为 LoRA 适配留出空间"的 backbone，例如：
- 在一阶段引入 LoRA slot 占位，训练时冻结 LoRA、只优化 backbone，让 backbone 学会"调用 LoRA 的方式"；
- 设计更优的动词知识隔离策略，使 backbone 的特征空间对新词有更好的泛化预留；
- 二阶段 LoRA 训练时引入对比学习或知识蒸馏，减少对旧词的遗忘。

这些改进可以让一阶段的 backbone 更专注于配合 LoRA 在二阶段进行更高质量的新词知识提取，而非当前两阶段任务高度重叠的设计。
