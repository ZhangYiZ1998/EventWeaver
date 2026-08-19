# Judge / Part-Match 评测体系最终交接说明 - 2026-06-18

*[English version: judge_event_longtext_eval_system_final_20260618.md](judge_event_longtext_eval_system_final_20260618.md)*

本文档是当前项目中 judge 动作判断、event-level part match、long-text event 分解评测的交接级说明。后续如果别的负责人要复现、修改或接入这套指标，优先读本文档。

本文档只记录当前已经定下来的正式口径。历史尝试、旧 checkpoint、旧规则和 dry-run 结果只作为背景，不应直接用于正式汇报。

> 2026-06-21 更新：单腿正式规则已统一为连续 laterality regression head，覆盖 `kick/hop/jump`。此前以 `kick` binary head 和 `hop/jump` regression head 混合规则得到的 event-level 与 long-text part-match 数值必须重跑后才能继续作为正式汇报。

## 1. 当前正式目标

我们当前评测体系分两层：

1. `event-level eval`：输入已经切好的单 event 动作片段，直接评估该 event 的动作是否像目标 verb，以及该 event 的目标身体部位是否 match。
2. `long-text eval`：输入完整长文本和完整长动作序列，先把长文本解析成多个 supported event，再用 judge 从完整动作序列里提取对应 event 动作窗口，随后调用同一套 event-level 指标并做序列级汇总。

两层评测共用同一个 judge checkpoint、同一个 supported verb 列表、同一套 part-match 规则。区别只在于：

- event-level 输入本身已经是 event clip，不需要重新找窗口。
- long-text 输入是完整动作序列，必须先做 event window extraction，因此会额外产生 coverage、missing-as-zero 等指标。

## 2. 固定资源和 checkpoint

| 项目 | 路径 / 值 | 说明 |
|---|---|---|
| 工作目录 | `<repo_root>` | 下文命令默认从这里运行。 |
| Python 环境 | `python` | 当前脚本测试使用环境。 |
| judge config | `datasets/configs/dis.yaml` | judge 网络配置。 |
| judge checkpoint | `datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt` | 当前正式 judge；纯净 event 和 long-text eval 均使用它。 |
| supported verbs | `common/event_processing/configs/longtext_event_normalizer/supported_verbs_v1.json` | 当前正式支持 74 个动词。 |
| clean event cache | `datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json` | event-level test GT 来源。 |
| regression leg head | `datasets/checkpoints/actdis/leg_laterality_regression_head_v1_group_eventkey/single_leg_head.pt` | `kick` / `hop` / `jump` 统一的左右腿/双腿模糊判别。 |
| extraction defaults | `common/event_processing/data/traindis_utils.py::TRAINDIS5_EXTRACTION_DEFAULTS` | long-text 从完整动作里提取 event window 的默认参数。 |

当前 judge checkpoint 主要针对 supported 74 verbs 使用。即使 checkpoint 里可能存在更多 head，正式 eval 仍必须以 `supported_verbs_v1.json` 为准，不能直接用 `judge.heads.keys()` 扩大评测动词集合。

## 3. 基础表示

### 3.1 Motion12

judge 评测统一使用 `Motion12` 表示。很多生成 `.npz` 中保存的是 `rotroot135`，需要先转换成 `Motion12`。

主要转换函数：

- `common/event_processing/trainfile/tools/build_judge_user_study_blockBC_candidate_scores.py::_rotroot135_to_motion12`

注意：生成结果中除 root 外可能没有完整位移/速度，构造 `Motion12` 时前 6 维可以是占位值；当前 judge 内部主要使用角度相关特征，因此这不影响当前 judge 评分口径。

### 3.2 Action score A

对一个 event clip `x_i` 和目标动词 `v_i`，动作存在性评分定义为：

```text
A_i = JudgeTopK010Prob(x_i, v_i)
```

代码中对应字段：

```text
topk_010_prob
```

这是当前正式动作评分。其他字段如 `topk_005_prob`、`focused_mean_prob` 可以保留诊断，但不是正式主指标。

## 4. 文本部位目标提取

part-match 只在 event 的 `local_text` 中能解析出明确目标部位时计算。

### 4.1 入口函数

| 用途 | 函数 / 文件 |
|---|---|
| 从 local text 提取单侧/双侧 target | `common/event_processing/trainfile/tools/export_judge_partmatch_fulltest_events.py::_extended_target_from_local_text` |
| phrase 搜索 | `common/event_processing/trainfile/tools/build_judge_user_study_blockBC_source_events_v2.py::_collect_phrase_matches_from_local_text` |
| phrase2part 来源 | `datasets/common/part_assign.py` |
| target 与 verb family 兼容性 | `common/event_processing/trainfile/tools/export_judge_partmatch_fulltest_events.py::_target_part_compatible_with_verb` |
| hand/leg verb 白名单过滤 | `common/event_processing/trainfile/tools/export_judge_partmatch_fulltest_events.py::_passes_limb_verb_filter` |

### 4.2 目标类型

当前正式支持以下 target：

| target | group | 说明 |
|---|---|---|
| `lhand` | `single_hand` | 左手/左臂单侧目标。 |
| `rhand` | `single_hand` | 右手/右臂单侧目标。 |
| `both_hands` | `both_hands` | 双手/双臂目标，例如 `both hands`、`left and right hand`。 |
| `lleg` | `single_leg` | 左腿/左脚单侧目标。 |
| `rleg` | `single_leg` | 右腿/右脚单侧目标。 |
| `both_legs` | `both_legs` | 双腿/双脚目标，例如 `both legs`、`left and right foot`。 |

### 4.3 白名单和过滤

当前单腿 part-match 正式只保留：

```text
kick, hop, jump
```

代码中历史 `LEG_VERB_WHITELIST` 仍包含 `stretch`、`twist`，但正式 single-leg 判断由 `OfficialLegLateralityStandard` 限定为 `kick/hop/jump`。因此正式汇报时应以 official laterality 支持动词为准。

当前 hand 相关白名单/黑名单位于：

```text
common/event_processing/trainfile/tools/export_judge_partmatch_fulltest_events.py
```

其中 hand blacklist 包括：

```text
lower, cross, balance, use, open, dance, climb
```

## 5. Part-match P 的正式定义

对一个有部位 target 的 event clip，定义二值部位匹配：

```text
P_i ∈ {0, 1}
```

不同部位组使用不同规则。这是当前最终口径。

### 5.1 single_hand

适用 target：`lhand`、`rhand`。

正式规则：`loose_mean`。

代码入口：

- `common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py::_part_match_binary`
- 内部调用 `_part6_checks(...)`，使用 `checks["part6_match_by_mean"]`。

直观含义：用 judge 的 `part6_mean_prob` 判断目标手是否是 mean 概率意义下最匹配的部位。我们选择 `loose_mean` 是因为它在 GT 人工标注和 C block hand-only 标注合并后表现比过严的 peak 规则更稳定。

### 5.2 both_hands

适用 target：`both_hands`。

正式规则：`bilateral_strict_peak`。

公式：

```text
P_i = 1 iff min(peak(lhand), peak(rhand)) >= 0.30
          and min(peak(lhand), peak(rhand)) > max_peak(non_hand_parts)
```

其中 `non_hand_parts = {spine, lleg, rleg, root}`。

代码入口：

- `common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py::_bilateral_part_match`

### 5.3 single_leg

适用 target：`lleg`、`rleg`。

正式规则：`OfficialLegLateralityStandard`，只支持 `kick/hop/jump`。

代码入口：

- `common/event_processing/trainfile/tools/leg_laterality_official_standard.py::OfficialLegLateralityStandard`
- `common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py::_part_match_for_event_clip`
- `common/event_processing/trainfile/tools/eval_event_level_judge_partmatch_current.py::EvalCounter.add_part`

具体规则：

| verb | 模型 | 判定 |
|---|---|---|
| `kick` / `hop` / `jump` | regression laterality head | 输出 `score ∈ [0,1]`；固定决策区间的两端分别对应左腿和右腿，中间为 `both_legs` / ambiguous。 |

对单腿 target，regression head 的中间区间判为 mismatch。这是有意设计：中间表示双腿或不清晰，不应算作明确左腿/右腿 match。

历史规则 `single_leg_hybrid_peak` 仍在脚本中作为诊断输出，但不是正式 single-leg P。

### 5.4 both_legs

适用 target：`both_legs`。

正式规则：`bilateral_strict_peak`。

公式：

```text
P_i = 1 iff min(peak(lleg), peak(rleg)) >= 0.30
          and min(peak(lleg), peak(rleg)) > max_peak(non_leg_parts)
```

其中 `non_leg_parts = {spine, lhand, rhand, root}`。

### 5.5 Joint score

对有 part target 的 event，综合分数定义为：

```text
J_i = A_i * P_i
```

这个分数保留了两个条件：动作本身要像目标 verb，且部位要 match。若 `P_i = 0`，则 `J_i = 0`。

汇总时必须逐 event 计算后再平均：

```text
J = mean_i(A_i * P_i)
```

它不等于 `mean(A) * mean(P)`。尤其当前 `A` 可在全部 event 上汇报、而 `P/J` 只在 part-eligible event 上汇报，三者分母可能不同。J 是严格的动作-部位联合满足证据，应与 A、P、coverage 并列解释，不应单独充当总体生成质量排名。

## 6. Event-level eval

### 6.1 输入和范围

event-level eval 输入是已经切好的 event clip，例如 GT event cache 或模型针对 event 生成的 `.npz`。

正式 event-level test 使用：

```text
datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json
```

并且：

- 只评估 `supported_verbs_v1.json` 中的 74 supported verbs。
- 跳过 mirror item。
- 对 GT event clip 直接加载对应动作片段。
- 对生成结果，从各模型目录下所有 `run_xx` / `.npz` 中寻找同一 event key 的生成结果。
- 同一模型多个 run 先逐 run 评测，再取 mean/std。

### 6.2 Event-level 指标

对所有评测 event：

```text
A = mean_i A_i
```

对所有 part-eligible event：

```text
P = mean_i P_i
J = mean_i A_i * P_i
```

event-level 输入本身已经是 event clip，因此没有 long-text 的 window search，也没有 window coverage 或 missing-window 口径。若生成 `.npz` 缺少某些 event key，脚本会记录 coverage，但当前正式 event-level 表格主结果是 fixed event clips 直接评测口径。

### 6.3 主脚本

```text
common/event_processing/trainfile/tools/eval_event_level_judge_partmatch_current.py
```

关键函数：

| 函数 | 作用 |
|---|---|
| `_load_supported_verbs(...)` | 读取 74 supported verbs。 |
| `_load_cache_events(...)` | 读取 test event cache，跳过 mirror 和 unsupported verb。 |
| `_prepare_events(...)` | 生成 part target 列表和 event 元数据。 |
| `_evaluate_gt(...)` | 对 GT event clip 评测。 |
| `_evaluate_npz_run(...)` | 对一个生成 run 的 `.npz` 评测。 |
| `_flush_chunk(...)` | 批量计算 action score 和 part body score。 |
| `EvalCounter.add_action(...)` | 累计 A。 |
| `EvalCounter.add_part(...)` | 累计 P 和 A*P。 |
| `run_eval(...)` | 总入口。 |

脚本内部复用：

- `eval_judge_longseq_randomtext_test20.py` 中的 part target 和 part-match helper。
- `leg_laterality_official_standard.py::OfficialLegLateralityStandard`。

### 6.4 推荐运行命令

```bash
cd <repo_root>
python \
  common/event_processing/trainfile/tools/eval_event_level_judge_partmatch_current.py \
  --cache_json datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json \
  --supported_verbs_json common/event_processing/configs/longtext_event_normalizer/supported_verbs_v1.json \
  --judge_cfg datasets/configs/dis.yaml \
  --judge_ckpt datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt \
  --gen_roots \
    motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/exports/mb_s1 \
    motionlab/experiments/rfmotion_seperate/custom138_text_stage1_integrated_lora_fromtextbaseline_2gpu/exports/mb_i1 \
    motionlab/experiments/rfmotion_seperate/custom138_text_stage2_separated_froms1integratedbest_epoch24_20260602_233720/exports/mb_i2 \
    motionlab/experiments/rfmotion_seperate/custom138_text_stage2_separated_fromtb2best_epoch194_20260530_134403/exports/mb_s2 \
  --batch_size 96 \
  --output_json datasets/thesis/event_level_eval_20260615/event_level_judge_partmatch_official_leg_20260616.json \
  --output_csv datasets/thesis/event_level_eval_20260615/event_level_judge_partmatch_official_leg_20260616.csv \
  --output_md datasets/thesis/event_level_eval_20260615/event_level_judge_partmatch_official_leg_20260616.md
```

已有快捷脚本：

```text
datasets/thesis/event_level_eval_20260615/run_event_level_current_dev.sh
```

注意：该脚本已同步为输出到 `official_leg_20260616` 结果文件；如果复制旧命令时看到 `current_v1` 文件名，应改成上面的 official 输出路径。

### 6.5 当前正式 event-level 结果

结果文件：

- `datasets/thesis/event_level_eval_20260615/event_level_judge_partmatch_official_leg_20260616.json`
- `datasets/thesis/event_level_eval_20260615/event_level_judge_partmatch_official_leg_20260616.csv`
- `datasets/thesis/event_level_eval_20260615/event_level_judge_partmatch_official_leg_20260616.md`

主指标：

| source | runs | A_mean | P_match | A*P |
|---|---:|---:|---:|---:|
| gt | 1 | 0.6229 | 0.8372 | 0.4802 |
| mb_s1 | 9 | 0.6504 | 0.8494 | 0.5308 |
| mb_i1 | 9 | 0.6518 | 0.8464 | 0.5281 |
| mb_i2 | 20 | 0.6203 | 0.8253 | 0.4727 |
| mb_s2 | 20 | 0.6161 | 0.8366 | 0.4767 |

part group：

| source | single_hand | both_hands | single_leg | both_legs |
|---|---:|---:|---:|---:|
| gt | 0.7922 | 0.9375 | 0.8611 | 1.0000 |
| mb_s1 | 0.8492 | 0.9019 | 0.6605 | 1.0000 |
| mb_i1 | 0.8301 | 0.9227 | 0.7099 | 1.0000 |
| mb_i2 | 0.8119 | 0.8941 | 0.6903 | 1.0000 |
| mb_s2 | 0.8370 | 0.8742 | 0.6958 | 0.9500 |

## 7. Long-text eval

### 7.1 输入和范围

long-text eval 输入是完整长文本和完整长动作序列。

当前正式 long-text eval 采用 `clean supported` 口径：

- 文本端只解析 74 supported verbs。
- 不使用 OOV alias/merge/drop 机制。
- 不把 unsupported verb 合并进 supported event。
- 动作端对每个 supported event 在被评测的完整动作序列上重新用 judge 提取窗口。

这点非常重要：long-text eval 不应直接使用生成时的 event 位置，也不应使用 GT cache 中保存的旧 event segment。被评测对象是完整动作序列，所以必须在该动作序列上重新执行 judge segment extraction。

### 7.2 Long-text event 解析和窗口提取

步骤：

1. 从长文本中解析 supported events。
2. 保持事件顺序，允许同一个 verb 多次出现。
3. 对每个 verb occurrence，在完整动作序列中调用 judge segmenter 提取该 verb 的动作片段。
4. 如果同一 verb 出现多次，按时间顺序使用第 0、1、2... 个提取片段与文本 event occurrence 对齐。
5. 对提取到的核心 segment 前后扩展 20 帧作为 event clip。
6. 若某 event 找不到窗口，则该 event 的 `A_i = 0`；如果它有 part target，则该 event 的 joint 也为 0。

核心函数：

| 函数 | 文件 | 作用 |
|---|---|---|
| `_parse_clean_supported_events(...)` | `eval_judge_longseq_randomtext_test20.py` | 文本端解析 supported event。 |
| `_extract_segments_for_verb(...)` | `eval_judge_longseq_randomtext_test20.py` | 对一个 verb 调用 judge segmenter。 |
| `_attach_dynamic_motion_windows(...)` | `eval_judge_longseq_randomtext_test20.py` | 按 verb occurrence 顺序绑定窗口。 |
| `_clip_from_event_window(...)` | `eval_judge_longseq_randomtext_test20.py` | 按 segment 前后扩展 20 帧裁 clip。 |
| `extract_action_segments_from_motion(...)` | `datasets/common/action_segment_extract.py` | judge 动作片段提取底层函数。 |
| `seg_to_crop_bounds(...)` | `common/event_processing/data/traindis_utils.py` | 计算扩展 20 帧后的裁剪范围。 |

### 7.3 Segment extraction 默认配置

当前默认配置在：

```text
common/event_processing/data/traindis_utils.py::TRAINDIS5_EXTRACTION_DEFAULTS
```

正式关键参数：

```text
judge_ckpt = checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt
thr_part = 0.4
gap_merge = 10
min_len = 10
macro_merge = True
```

脚本会通过 `_segment_decode_kwargs()` 将这些默认值传给：

```text
common.action_segment_extract.extract_action_segments_from_motion(...)
```

### 7.4 Long-text 指标

对一个长序列样本，解析出 `N` 个 supported events。

对第 `i` 个 event：

- 若找到窗口：在裁出的 event clip 上计算 `A_i`。
- 若找不到窗口：`A_i = 0`。

动作主指标：

```text
action_mean = (1 / N) * sum_i A_i
```

诊断动作指标：

```text
action_whole_ref_mean = mean_i JudgeTopK010Prob(full_motion, v_i)
```

`action_whole_ref_mean` 是参考，不是当前主动作指标。它回答的是“整段动作中是否包含该 verb”，而不是“对应 event clip 的质量”。

窗口覆盖率：

```text
event_window_coverage_rate = found_event_windows / N
```

对 part-eligible events，定义：

```text
part_window_coverage_rate = found_part_windows / num_part_eligible
part_mean_found_windows = mean(P_i over found part windows)
part_mean_missing_as_zero = mean(P_i over all part-eligible events, missing=0)
joint_part_mean = mean(A_i * P_i over all part-eligible events, missing=0)
```

其中 `part_mean_found_windows` 更接近“在成功提取出的 event clip 上部位是否正确”，而 `part_mean_missing_as_zero` 会同时惩罚 event window 提取失败。正式汇报时建议同时报告二者，并把 `joint_part_mean` 作为动作质量和部位控制的综合指标。

### 7.5 Long-text 主脚本

生成结果 long-text eval：

```text
common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py
```

GT long-text eval：

```text
common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_gt_test20.py
```

汇总脚本：

```text
common/event_processing/trainfile/tools/summarize_longseq_eval_results.py
```

关键函数：

| 函数 | 说明 |
|---|---|
| `_load_runtime_helpers()` | 懒加载 judge、parser、part helper、leg standard。 |
| `_target_for_event(...)` | 从 event local text 中解析并过滤 target。 |
| `_part_match_for_event_clip(...)` | 当前统一 part-match 正式入口。 |
| `_new_run_counter(...)` | 初始化 long-text 计数器。 |
| `_finalize_run(...)` | 输出单 run 指标。 |
| `_summarize_runs(...)` | 多 run mean/std 汇总。 |
| `evaluate_npz_run(...)` | 评测一个生成 `.npz`。 |
| `evaluate_all(...)` | 评测一组生成 runs。 |
| `evaluate_gt_repeats(...)` | GT 随机文本重复评测入口，位于 GT 脚本。 |

### 7.6 推荐运行命令

当前推荐使用官方脚本：

```bash
cd <repo_root>
bash datasets/thesis/longseq_eval_20260613/run_longseq_official_v1_dev.sh
```

该脚本会依次运行：

1. GT test split，随机文本重复 20 次。
2. chain baseline 10 个 `.npz`。
3. fullseq randsample 10 个 `.npz`。
4. 汇总 compare CSV/Markdown。

### 7.7 当前正式 long-text 结果

结果文件：

- `datasets/thesis/longseq_eval_20260613/gt_test20_official_v1.json`
- `datasets/thesis/longseq_eval_20260613/chain_baseline_10runs_official_v1.json`
- `datasets/thesis/longseq_eval_20260613/fullseq_randsample_10runs_official_v1.json`
- `datasets/thesis/longseq_eval_20260613/longseq_eval_compare_official_v1.md`
- `datasets/thesis/longseq_eval_20260613/longseq_eval_compare_official_v1.csv`

主指标：

| metric | GT | Chain baseline | Fullseq randsample |
|---|---:|---:|---:|
| event_window_coverage_rate | 0.7740 ± 0.0051 | 0.7767 ± 0.0273 | 0.7181 ± 0.0065 |
| action_mean | 0.5577 ± 0.0041 | 0.5418 ± 0.0221 | 0.5105 ± 0.0056 |
| action_whole_ref_mean | 0.6261 ± 0.0029 | 0.6147 ± 0.0174 | 0.5846 ± 0.0036 |
| part_window_coverage_rate | 0.8673 ± 0.0159 | 0.8194 ± 0.0393 | 0.7993 ± 0.0289 |
| part_mean_found_windows | 0.8611 ± 0.0186 | 0.7363 ± 0.0379 | 0.8680 ± 0.0184 |
| part_mean_missing_as_zero | 0.7469 ± 0.0215 | 0.6040 ± 0.0539 | 0.6939 ± 0.0321 |
| joint_part_mean | 0.5063 ± 0.0175 | 0.4020 ± 0.0388 | 0.4689 ± 0.0211 |

part group：

| group | GT | Chain baseline | Fullseq randsample |
|---|---:|---:|---:|
| single_hand.part_match_rate_found_windows | 0.8364 ± 0.0281 | 0.7116 ± 0.0371 | 0.8564 ± 0.0229 |
| both_hands.part_match_rate_found_windows | 0.9403 ± 0.0219 | 0.9501 ± 0.0552 | 0.9454 ± 0.0301 |
| single_leg.part_match_rate_found_windows | 0.8203 ± 0.0516 | 0.5617 ± 0.0785 | 0.7688 ± 0.0687 |
| both_legs.part_match_rate_found_windows | 0.9500 ± 0.2236 | 0.8000 ± 0.4216 | 1.0000 ± 0.0000 |

## 8. Clean event extraction vs enhanced semantic extraction

当前项目里有两套 event extraction 概念，必须明确区分。

### 8.1 Clean supported extraction

用途：当前正式 eval。

特点：

- 只解析 74 supported verbs。
- 忽略 74 外动词。
- 不做 OOV alias 或 merge。
- long-text eval 对完整动作序列重新提取这些 supported event 的动作窗口。

相关函数：

- `common/event_processing/data/motion_event_parser.py::parse_motion_text_events(..., allowed_verbs=...)`
- `common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py::_parse_clean_supported_events`

### 8.2 Enhanced / semantic extraction

用途：未来长文本生成训练或增强 event 数据库，不是当前正式 eval。

特点：

- 文本端检测 full raw events。
- 对 74 外动词执行 alias / merge / drop / unsupported 规则。
- 支持把 OOV event 的文本和动作窗口合并到邻近 supported anchor。

相关文件：

- `common/event_processing/data/longtext_event_normalizer.py`
- `common/event_processing/data/longtext_event_windows.py::build_semantic_event_windows`
- `common/event_processing/trainfile/tools/build_semantic_motion_event_cache.py`
- `common/event_processing/configs/longtext_event_normalizer/oov_rules_v1.json`
- `datasets/animation/newproj/motion_event_cache_semantic_v1`

注意：当前 `motion_event_cache_semantic_v1` 是基于已有 `traindis5_dic.pkl` 的窗口构建的，不是用完整 OOV judge checkpoint 现场提取得到。后续如果训练出支持全动词的 judge，可以重新审查 enhanced 动作窗口合并流程。

## 9. 人工标注对齐和验证结果

这些结果用于说明当前 P 规则与人工判断的一致性。

### 9.1 GT manual part-match alignment

| group | n | acc | precision | recall | specificity | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 305 | 0.8721 | 0.9920 | 0.8702 | 0.9000 | 0.9271 | 248 | 18 | 2 | 37 |
| single_hand | 257 | 0.8755 | 0.9905 | 0.8745 | 0.8889 | 0.9289 | 209 | 16 | 2 | 30 |
| both_hands | 9 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 9 | 0 | 0 | 0 |
| single_leg | 39 | 0.8205 | 1.0000 | 0.8108 | 1.0000 | 0.8955 | 30 | 2 | 0 | 7 |

### 9.2 C block hand-only alignment

C block 中腿部样例被转入 laterality calibration / GT review，不再作为 C block 主统计的一部分。因此 C block 当前只汇报 hand-only。

结果文件：

- `datasets/thesis/user_study/userresult_BC_C_hand_only_corrected_v1.json`
- `datasets/thesis/user_study/userresult_BC_C_hand_only_corrected_v1.md`

| group | n | acc | precision | recall | specificity | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hand-only overall | 167 | 0.6707 | 0.7876 | 0.7417 | 0.4894 | 0.7639 | 89 | 23 | 24 | 31 |

### 9.3 Hand GT + C block combined

结果文件：

- `datasets/thesis/user_study/hand_partmatch_gt_plus_cblock_alignment_v1.json`
- `datasets/thesis/user_study/hand_partmatch_gt_plus_cblock_alignment_v1.md`

| split/group | n | acc | precision | recall | specificity | F1 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| combined | 433 | 0.7991 | 0.9219 | 0.8342 | 0.6000 | 0.8759 | 307 | 39 | 26 | 61 |
| GT hand | 266 | 0.8797 | 0.9909 | 0.8790 | 0.8889 | 0.9316 | 218 | 16 | 2 | 30 |
| C block hand | 167 | 0.6707 | 0.7876 | 0.7417 | 0.4894 | 0.7639 | 89 | 23 | 24 | 31 |

### 9.4 B block user study

B block 是动作候选排序的一致性验证。统计时 `unsure` 不进入 agree/disagree 分母，只单独报告比例。

结果文件：

- `datasets/thesis/user_study/userresult_BC_corrected_by_candidate_id_v1.json`
- `datasets/thesis/user_study/userresult_BC_corrected_by_candidate_id_v1.md`

| item | value |
|---|---:|
| total trials | 287 |
| answered A/B | 209 |
| unsure | 78 |
| unsure rate | 0.2718 |
| agree / answered | 160 / 209 |
| disagree / answered | 49 / 209 |
| agree rate among answered | 0.7656 |

## 10. 常见误用和检查项

### 10.1 不要把 long-text 的 coverage 指标放进 event-level 表格

event-level eval 直接评 event clip，不需要窗口提取。若表格中出现 `P_found`、`P_zero`、`coverage`，那通常是 long-text 口径，不应和 event-level 主指标混用。

### 10.2 不要把 `action_whole_ref_mean` 当主 A

long-text 中 `action_whole_ref_mean` 是整段动作对某 verb 的存在性参考。当前主 A 是先提取 event clip，再在 clip 上计算的 `action_mean`。

### 10.3 不要直接用 `judge.heads.keys()` 作为 eval 动词集合

正式 eval 动词集合来自：

```text
common/event_processing/configs/longtext_event_normalizer/supported_verbs_v1.json
```

这保证 event-level、long-text 和模型支持范围一致。

### 10.4 不要用 old hybrid leg 作为正式 single-leg 指标

`hybrid_peak` 仍可能出现在诊断输出里，但当前正式 single-leg P 是：

```text
OfficialLegLateralityStandard(kick/hop/jump regression, fixed decision interval)
```

### 10.5 long-text eval 必须在被评测动作上重新提取窗口

不能直接使用生成时 event 拼接位置，也不能直接套 GT event cache 的 segment。否则无法公平评测 fullseq 和 chain，也不能反映生成后动作序列中的实际 event 可识别程度。

## 11. 需要交接给后续负责人的最小接口

如果只想复用当前指标，推荐只接这两个入口。

### 11.1 Event-level

脚本：

```text
common/event_processing/trainfile/tools/eval_event_level_judge_partmatch_current.py
```

必要参数：

```text
--cache_json
--supported_verbs_json
--judge_cfg
--judge_ckpt
--gen_roots
--binary_leg_laterality_head_ckpt
--regression_leg_laterality_head_ckpt
--output_json
--output_csv
--output_md
```

输出中最重要字段：

```text
topk_010_prob_mean
part_match_rate_found
joint_part_mean_found
groups.single_hand.match_rate
groups.both_hands.match_rate
groups.single_leg.match_rate
groups.both_legs.match_rate
```

### 11.2 Long-text

生成结果脚本：

```text
common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py
```

GT 脚本：

```text
common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_gt_test20.py
```

汇总脚本：

```text
common/event_processing/trainfile/tools/summarize_longseq_eval_results.py
```

输出中最重要字段：

```text
event_window_coverage_rate
action_mean
action_whole_ref_mean
part_window_coverage_rate
part_mean_found_windows
part_mean_missing_as_zero
joint_part_mean
groups.<group>.part_match_rate_found_windows
groups.<group>.joint_part_mean
```

## 12. 相关文档索引

| 文档 | 用途 |
|---|---|
| [`leg_laterality_regression_head_v1_report_20260616.md`](leg_laterality_regression_head_v1_report_20260616.md) | hop/jump regression head 训练记录。 |

## 13. 当前结论摘要

1. 当前正式 judge checkpoint 是 `stage2_consolidated.ckpt`，正式 eval 范围是 74 supported verbs。
2. event-level eval：直接在 event clip 上计算 `A=topk_010_prob`、`P`、`A*P`。
3. long-text eval：先 clean supported event parse，再在被评测完整动作上重新提取 event window，再调用同一套 event-level 指标。
4. single hand 使用 `loose_mean`；both hands / both legs 使用 bilateral strict peak；single leg 使用统一的 official regression laterality standard，覆盖 `kick/hop/jump`。
5. Enhanced semantic extraction 是未来训练/构库方向，不是当前正式 long-text eval 口径。
