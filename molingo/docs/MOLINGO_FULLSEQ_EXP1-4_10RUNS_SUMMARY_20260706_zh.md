# MoLingo Fullseq 实验1-4 10-run 统一结果汇总（2026-07-06）

*[English version: MOLINGO_FULLSEQ_EXP1-4_10RUNS_SUMMARY_20260706.md](MOLINGO_FULLSEQ_EXP1-4_10RUNS_SUMMARY_20260706.md)*

模型：MoLingo Fullseq（`~/MoLingo_repo`，两段式SAE+latentflow，见 `MOLINGO_INTERFACE_AND_MIGRATION.md`）。
**不要与 MotionLab 两模型（event baseline①/fullseq844③，`rfmotion_seperate`架构）混淆**——两边代码库、模型结构完全不同，只是恰好都有"fullseq"称呼。

本文件只汇总 **MoLingo Fullseq** 一个模型在四个实验上的最终 10-run 结果，作为单一查阅入口。完整过程记录、口径说明、踩过的坑见 `EXPERIMENT_STATUS_20260624.md` 对应行和记忆 `project_molingo_exp3_exp4_old_metrics.md`。

---

## 状态总览

| 实验 | 生成 | judge+PM | 旧指标(FID/R@/MMDist) |
|---|---|---|---|
| Exp1 event测试集纯生成 | ✅ 10/10 runs | ✅ 完成 | ✅ 完成 |
| Exp2 长文本整段生成 | ✅ 10/10 runs | ✅ 完成 | ✅ 完成 |
| Exp3 并行事件（18对+demo20） | ✅ 10/10 runs | ✅ 完成 | ✅ 完成 |
| Exp4 长文本编辑 | ✅ 10/10 runs | ✅ 完成 | ✅ 完成 |

---

## Exp1：event测试集纯生成（加"a person"主语当event生成）

**10/10 runs 完成（2026-07-07）**

judge+PM：A(topk_010_prob)=**0.4365±0.0018** / PM(part_match_rate_found)=**0.7863±0.0085**

旧指标：
| MMDist↓ | R@1 | R@2 | R@3 | FID↓ |
|---|---|---|---|---|
| 1.2232±0.0010 | 0.2489±0.0039 | 0.3760±0.0051 | 0.4634±0.0050 | 20.04±0.07 |
| GT (无方差) | 1.1085 | 0.3681 | — | — |

与3run版本（A=0.4370/PM=0.7794/FID=19.99）高度一致，无异常。

评测脚本：judge+PM用`eval_event_level_judge_partmatch_current.py`（`--gen_roots`自动glob run_*）；旧指标用`event138_eval_pkg/scripts/eval_runs.py`（本地FID评测器，`run_root`下每个`run_XX/`需要`results_rotroot135.npz`+`summary.json`；`infer_molingo_exp1_batch.py`已改为自动写summary.json）。

⚠️ GT数值（MM=1.1085/R@1=0.3681）与MotionLab那边记录的GT（MM=1.0999/R@1=0.3932）不完全一致，两套评测实现细节有差异，不可跨脚本直接比较。

**NPZ**: `motionlab/vis/molingo_exp1/fullseq_exp1_seed42/run_{00-09}/results_rotroot135.npz`
**JSON**: `event_level_eval_molingo_fullseq_exp1_10runs.json`（judge+PM）；`motionlab/vis/molingo_exp1/fullseq_exp1_seed42/event138_eval/run_metric_stats_20runs.json`（旧指标，文件名含"20runs"是脚本固定命名，实际是10runs）

---

## Exp2：长文本整段生成（直接整段生成，2053样本/run）

**10/10 runs 完成（2026-07-06）**

judge+PM：
| action_mean (A) | part_mean_found_windows (PM) | joint_part_mean |
|---|---|---|
| 0.3241±0.0060 | 0.8112±0.0335 | 0.2784±0.0104 |

旧指标：
| MMDist↓ | R@1 | R@2 | R@3 | FID↓ |
|---|---|---|---|---|
| 1.1623±0.0008 | 0.3055±0.0024 | 0.4461±0.0041 | 0.5314±0.0032 | 13.9661±0.0526 |

与3run版本（A=0.3206/PM=0.7911/FID=13.99）高度一致，无异常。

**NPZ**: `motionlab/vis/molingo_exp2/mol_fullseq_exp2_seed42_run{00-09}.npz`
**JSON**: `eval_molingo_fullseq_exp2_new_metrics.json`（judge+PM）+ `eval_molingo_fullseq_exp2_old_bundle_10runs/aggregate_10runs.json`（旧指标）

⚠️ 旧指标聚合脚本一度有bug（末尾聚合代码假设字段在顶层/`generated`键下，实际嵌套在`gen_summary`里，导致10个run聚合出空字典），已修复脚本并用真实10个run手动重算覆盖了聚合文件，当前数值可信。

---

## Exp3：并行事件（18对 + demo20自定义并行文本）

**10/10 runs 完成（2026-07-06）**

### 18对（val15 + test3）

judge：段检测成功率 **22.2%**（40/180），A_parallel=**0.5811**，overlap=0.9222，P_upper=20.0%(n=5)

旧指标：
| MMDist↓ | R@1 | R@2 | R@3 |
|---|---|---|---|
| 1.2640±0.0107 | 0.0389±0.0500 | 0.1333±0.0793 | 0.2778±0.0703 |

### demo20（自定义20条并行文本，无天然真实并行片段）

judge：段检测成功率 **15.0%**，A_avg=**0.5798**，overlap=0.8936，P_upper=0.8254

旧指标：
| MMDist↓ | R@1 | R@2 | R@3 |
|---|---|---|---|
| 1.3468±0.0092 | 0.0000±0.0000 | 0.0000±0.0000 | 0.0050±0.0150 |

对照 demo20拼接GT（检索真实部件+body-part拼接构造，见`project_custom20_composite_gt_plan`）：MM=1.2668, R@1/2/3=0.20/0.40/0.45

**两组均与5run版本高度一致，无异常。** demo20（文本更典型、侧别更明确）上 R@1=0 全军覆没，反而比18对正式集更差，排除了"文本歧义导致生成差"的可能——是模型本身在这类样本上生成质量更弱。

**NPZ**: `motionlab/vis/molingo_exp3/mol_fs_exp3_18pairs_seed300_run{00-09}.npz` + `_demo20_seed300_run{00-09}.npz`
**JSON**: `eval_molingo_exp3_18pairs_10runs.json` + `eval_molingo_exp3_demo20_10runs.json`（judge）；`exp_retrieval_results/exp3_molingo_fs_retrieval_10runs.json` + `exp3_molingo_fs_demo20_retrieval_10runs.json`（旧指标）

---

## Exp4：长文本编辑（token-space clamping inpainting，97对）

**10/10 runs 完成（2026-07-06）**

judge+PM：A(EC)=**0.402**，PM=**0.558**
（对照：GT A=0.798/PM=0.837；MotionLab EventChain A=0.691/PM=0.637）

旧指标：
| MMDist↓ | R@1 | R@2 | R@3 |
|---|---|---|---|
| 1.2588±0.0063 | 0.0629±0.0126 | 0.1804±0.0227 | 0.2505±0.0288 |

与5run版本（A=0.399/PM=0.549/MM=1.2608）高度一致，无异常。

**NPZ**: `edit_workspace/edit_results/molingo_fullseq/edit_fs_run{00-09}.npz`
**JSON**: `edit_workspace/eval_edit_molingo_fs_exp4_judge_pm_10runs.json`（judge+PM）；`exp_retrieval_results/exp4_molingo_fs_retrieval_10runs.json`（旧指标）

---

## 总体印象（exp1-4全部10run完成）

MoLingo Fullseq 在旧指标 R@1 上普遍偏低（exp1: 0.25；exp3: 0.03-0.04；exp4: 0.06；exp2: 0.31，量级差异较大是因为不同实验样本量/检索池不同，不宜跨实验直接比较R@1绝对值）。judge+PM 与旧指标两套体系在"MoLingo表现较弱"这个方向上是一致的。

**四个实验全部完成，10run统计量齐全，本文件可作为最终版参照。**

## 待办

- [ ] 与MoLingo event baseline模型（训练中，反复遇到训练不稳定问题，详见`project_molingo_event_train_config.md`）对比，形成完整的MoLingo两模型对照
