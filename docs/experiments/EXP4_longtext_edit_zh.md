# 实验4：长文本 edit（活文档·结果持续汇总）

*[English version: EXP4_longtext_edit.md](EXP4_longtext_edit.md)*

## 1. 实验介绍
在含多个 event 的长文本中，**改变其中一个 event、保持其余部分不变**的编辑能力。被 edit 原样本取自 GT，筛选规则+被替换区域+替换内容已建好。
- 编辑对：`datasets/thesis/edit_workspace/edit_pairs_v5.json`（97对，43对带PM资格）

## 2. 两模型生成方法
- **① event baseline**：**双边 boundary inpainting**——取替换区前段GT尾帧+后段GT首帧约束，生成 eventB 区。脚本 `motionlab/infer_edit_eventchain.py`。job：`edit_infer_eventchain.sh`。
- **③ fullseq baseline (纯净版 epoch=844)**：**inpainting(clamping/RePaint)**——每步把给定区(prefix+suffix)钳回"GT加噪",编辑区B自由生成。脚本 `motionlab/infer_edit_fullseq.py`(clamping版)。job：`edit_infer_fullseq.sh`。
  > MotionLab 无任务适配本 edit(其 source_text 是"原动作基底上微调"≠整体替换),inpainting 是唯一合规法。详见 EDIT_EXPERIMENT_writeup 第9节。曾尝试的 194-ft source-cond 微调版已废弃删除。

## 3. 测评方法
- **仅 judge + part-match**：`common/exp_eval/eval_edit_results.py`（**两模型同一流程**，提取被edit区→打分）。`--pairs-json --fs-dir --ec-dir`。job：`eval_edit_results_1gpu.sh`。
- 指标：A 分(edit consistency, judge topk_010_prob on verb_b)、PM。

## 4. 结果汇总（0~1 小数）

> 数据来源：`datasets/thesis/edit_workspace/eval_edit_results_v5.json` → `aggregate`
> 97 对 × 20 runs；PM 仅统计有部件资格的 43 对（`n_pm_pairs=43`）。

| 模型 | A 分¹ | PM² | runs | 状态 |
|---|---|---|---|---|
| GT B 上界 | 0.7979 | 0.8372 | — | — |
| ① event baseline (EC) | 0.6911 | 0.6372 | 20 | ✅ |
| ③ fullseq (844, clamping inpaint) | 0.4499 | 0.5198 | 20 | ✅ |

¹ A 分 = judge topk_010_prob on verb_b（编辑目标动词），在 GT context 边界约束下的一致性评分。
² PM = 部件预测成功率，仅含有 body-part 标注的 43 对。
> EXP4 无 cross-run std（每个 pair 跨 20 runs 取均值，再对 97 对取总均值，不是 "per-run mean 的 std"）。

## 5. 旧指标 R@/MMDist（2026-07-04，per-sample retrieval，97对×20runs，pool=64）

> 方法：event138_singleevent 评测模型对生成的编辑区 motion 与 local_text_b 编码，pool=1条生成+63条随机GT，排序取R@k；GT固定用同pool单值。脚本 `event138_eval_pkg/scripts/eval_per_sample_retrieval.py`（gen）+ `eval_gt_retrieval.py`（GT）。

| 模型 | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） |
|---|---|---|---|---|
| **GT edit（上界）** | **1.0434** | **0.5361** | 0.7113 | 0.7835 |
| ① event baseline (EC) | 1.1734 ± 0.0082 | 0.1526 ± 0.0272 | 0.3356 ± 0.0335 | 0.4351 ± 0.0330 |
| ③ fullseq (844) | 1.2885 ± 0.0079 | 0.0557 ± 0.0188 | 0.1485 ± 0.0255 | 0.2407 ± 0.0277 |

**结论**：R@/MMDist 与 judge+PM 结论完全一致——① EC 全面优于 ③ FS（R@1 差距 0.097，R@3 差距 0.194，MMDist 差距 0.115），两套独立指标相互印证。FS 的 clamping inpainting 编辑区仍受全段文本引导而非目标动词局部文本，导致检索空间距离目标动词更远。

完整方法学详见 `datasets/thesis/EDIT_EXPERIMENT_writeup_20260624.md`。

## 5.1 R@/MMDist——closed-set拆分批次（新变体，2026-07-30，97对按key排序拆成两个48条闭集）

> 方法同MARDM第6.3节：97对按key字典序排序后拆成两个48条batch（第97条`014610|0|walk|run`丢弃），各自闭集内部互相检索（pool=候选集自身，无外部随机采样），下表为两个batch的均值。脚本 `event138_eval_pkg/scripts/eval_closedset_batch_retrieval.py --mode exp4_split48`，喂MotionLab自己的EC(`edit_workspace/edit_results/eventchain`)/FS(`edit_workspace/edit_results/fullseq`)生成结果，20 runs（沿用第5节已有的20-run生成，非新生成）。

| 模型 | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） | runs |
|---|---|---|---|---|---|
| GT | 1.0444 | 0.3542 | 0.5521 | 0.6771 | — |
| ① EC | 1.1751 ± 0.0083 | 0.2495 ± 0.0349 | 0.4146 ± 0.0372 | 0.5495 ± 0.0474 | 20 |
| ③ FS | 1.2899 ± 0.0081 | 0.1484 ± 0.0216 | 0.2370 ± 0.0355 | 0.3021 ± 0.0276 | 20 |

**结论**：与第5节的随机63-pool口径相比，闭集口径下R@绝对值明显更高（R@1从0.153/0.056升到0.250/0.148），但①EC领先③FS的排序完全不变，领先幅度也基本保持（R@1差距0.097→0.101，R@3差距0.194→0.247）——这个实验的①③排序对pool构成不敏感，跟EXP3里R@排序会被pool构成影响甚至反转的情况形成对比，说明EXP4的编辑一致性优势是稳健的、不依赖检索口径细节。GT本身（1.0444/0.354/0.552/0.677）与MARDM 6.3节的GT数值逐位一致——同一批GT motion，同一个评测器，同一个97→48+48拆分逻辑，两个模型共用，是确定性交叉验证。

## 6. MARDM模型结果（独立模型迁移，架构与①③rfmotion_seperate完全不同）

MARDM同样跑①ec（短边界token clamp，MAR掩码clamping）/③fs（整窗口clamp）对比，97对全量，10-run。

### 6.1 Judge+PM

| 模型 | A 分 | PM（n=43） | runs | 状态 |
|---|---|---|---|---|
| GT B 上界 | 0.7979 | 0.8372 | — | — |
| ① event baseline (ec，短边界token clamp) | **0.6490** | **0.5465** | 10 | ✅ |
| ③ fullseq (fs，整窗口clamp) | 0.3675 | 0.4209 | 10 | ✅ |

**GT交叉验证**：`ec_gt_mean=0.7979067582445046`、`pm_gt_rate=0.8372093023255814`，与上方rfmotion表（第4节）GT数值逐位小数精确相同——两套独立模型评测共用同一批真实GT motion+同一个judge，是完全确定性的交叉验证，非巧合。

**结论**：①ec全面大幅领先③fs（A分领先近28个百分点，PM领先约13个百分点），差距远超MARDM EXP1/2/3看到的①③差距，也远超rfmotion同一实验的①③差距（第4节：0.6911 vs 0.4499）。两个完全不同架构（真实扩散clamping的rfmotion + MAR掩码clamping的MARDM）在"短边界token clamp策略 > 整窗口clamp策略"这一点上方向完全一致，跨模型交叉验证了这不是MARDM特有的异常。

### 6.2 R@/MMDist——per-sample retrieval（随机63-pool，2026-07-28补做）

> 方法同第5节：pool=1条生成+63条随机GT(seed=42)。此前提交后未及时查看结果，本次审计发现job已完成并读取。

| 模型 | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） |
|---|---|---|---|---|
| GT edit（上界） | 1.043 | 0.536 | 0.711 | 0.784 |
| ① ec | 1.241 | 0.073 | 0.180 | 0.287 |
| ③ fs | 1.348 | 0.022 | 0.059 | 0.100 |

### 6.3 R@/MMDist——closed-set拆分批次（新变体，2026-07-28，97对按key排序拆成两个48条闭集）

> 方法：97对按key字典序排序后拆成两个48条batch（第97条`014610|0|walk|run`丢弃），各自闭集内部互相检索（pool=候选集自身），下表为两个batch的均值。脚本 `event138_eval_pkg/scripts/eval_closedset_batch_retrieval.py --mode exp4_split48`。

| 模型 | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） | runs |
|---|---|---|---|---|---|
| GT | 1.0444 | 0.3542 | 0.5521 | 0.6771 | — |
| ① ec | 1.2415 ± 0.0091 | 0.1760 ± 0.0391 | 0.2917 ± 0.0367 | 0.3958 ± 0.0268 | 10 |
| ③ fs | 1.3491 ± 0.0057 | 0.0760 ± 0.0181 | 0.1313 ± 0.0284 | 0.1958 ± 0.0259 | 10 |

**结论**：三种口径（6.1 judge、6.2随机63-pool、6.3拆分2×48闭集）全部一致指向①ec全面领先③fs，无一例外。闭集口径下R@绝对值明显高于随机63-pool口径（同EXP3观察到的pool构成敏感性规律），但排序结论稳定不变。
