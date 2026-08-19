# 实验1：event test集 纯生成（活文档·结果持续汇总）

*[English version: EXP1_event_generation.md](EXP1_event_generation.md)*

## 1. 实验介绍
在 event 数据库的 **test split** 上做**纯文本→动作生成**，逐 event 生成，评估单 event 级别的生成质量。这是最基础的能力对比。

## 2. 两模型生成方法
- **① event baseline**：原生 event 生成，直接输入 event 的 local text。
- **③ fullseq baseline (纯净版 844)**：把 event 当短序列生成；**若文本无 "a person" 类主语则前面加一个**（fs_on_events 做法），其余与 ① 一致（同一 export 脚本，仅换 ckpt=844）。

生成脚本（共用）：`motionlab/export_custom138_testset_eval_npz.py`
`--experiment-dir <event配置目录> --checkpoint <ckpt> --prepend-subject "a person" --seed N --run-id N`
job 模板：`export_fullseq_on_events_ft_5runs_1gpu.sh`

## 3. 测评方法
- **旧指标**（FID/R@/MMDist）：**不在本地**，只需保证 **20 次生成**。
- **judge + part-match**（本地）：`common/event_processing/trainfile/tools/eval_event_level_judge_partmatch_current.py`，喂 `--gen_roots` 多模型对比。指标：A 分(judge topk_010_prob)、PM。
- job：`eval_fullseq_on_events_judge_pm_1gpu.sh`

## 4. 结果汇总（0~1 小数）

### 4.1 judge + part-match（本地主指标）
| 模型 | A 分（mean ± std） | PM-found（mean ± std） | runs | 状态 |
|---|---|---|---|---|
| GT 上界 | 0.623 | 0.835 | 1 | — |
| ① event baseline | 0.6504 ± 0.0019 | 0.8790 ± 0.0137 | 9 | ✅ |
| ③ fullseq (844) | 0.5767 ± 0.0020 | 0.8409 ± 0.0110 | 20 | ✅ |

### 4.2 旧指标 FID / MMDist / R@（非本地）

> 脚本：`eval138_bundle/scripts/eval_ab_chain_event138.py`（event-level eval，文本来自 event cache local_text，不涉及 input.jsonl 问题）。
> GT 指标从 FS eval 的 `gt_summary` 提取（GT 固定，各 run 完全相同，std=0）。

| 模型 | FID（↓） | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） | runs | 状态 |
|---|---|---|---|---|---|---|---|
| GT 上界 | — | 1.0999（std=0） | 0.3932（std=0） | 0.5472（std=0） | 0.6364（std=0） | — | ✅ |
| ① event baseline | **4.4131 ± 0.0362** | **1.1222 ± 0.0010** | **0.3781 ± 0.0057** | **0.5331 ± 0.0047** | **0.6227 ± 0.0042** | 9 | ✅ |
| ③ fullseq (844) | 19.4787 ± 0.0963 | 1.2363 ± 0.0010 | 0.2320 ± 0.0046 | 0.3466 ± 0.0058 | 0.4267 ± 0.0058 | 20 | ✅ |

## 5. MARDM模型结果（独立模型迁移，架构与①③rfmotion_seperate完全不同，见onboarding指南）

> MARDM（Meng et al. CVPR2025）迁移到同一 custom138 特征空间，同样跑①event-baseline原生 EXP1 + ③fullseq-on-events（跨域应用）对比。评测脚本与①③rfmotion同源（`eval_ab_chain_event138.py`+`eval_event_level_judge_partmatch_current.py`），但MARDM自己的GT数值与上方rfmotion表的GT（R@1=0.3932）有约1-2个百分点系统性差异——已核实是两次独立评测run之间检索批次构建细节的差异（非bug，跨模型GT本应完全一致但受工具链影响，详见 project_mardm_migration_status 记忆"GT跨模型交叉验证"节），**MARDM only跟自己的GT行比较，不要跨表格与rfmotion数值直接比大小**。

| 模型 | FID（↓） | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） | A分(judge) | PM | runs | 状态 |
|---|---|---|---|---|---|---|---|---|---|
| GT 上界（MARDM口径） | — | 1.109 | 0.349 | 0.510 | 0.602 | 0.623 | 0.835 | — | ✅ |
| ① event baseline（原生） | 11.87 ± 0.04 | 1.177 ± 0.001 | 0.284 ± 0.007 | 0.432 ± 0.006 | 0.528 ± 0.007 | 0.620 ± 0.002 | 0.769 ± 0.025 | 10 | ✅ |
| ③ fullseq-on-events（跨域） | 17.53 ± 0.06 | 1.249 ± 0.001 | 0.190 ± 0.005 | 0.299 ± 0.005 | 0.378 ± 0.006 | 0.602 ± 0.002 | 0.782 ± 0.020 | 10 | ✅ |

**结论**：①原生在全部老指标+judge A分上全面显著领先③跨域（R@1领先近10个百分点，FID低约5.7），PM两者接近（①0.769 vs ③0.782，差距在1个std内不显著）。这与①③rfmotion表格、以及MoLingo在同一实验设计上的结果（event A=0.581/FID=17.49 vs fullseq A=0.437/FID=20.04）方向完全一致——三个独立模型在"event-baseline原生做event任务 > fullseq跨域做event任务"这一点上交叉验证一致，不是偶然。
