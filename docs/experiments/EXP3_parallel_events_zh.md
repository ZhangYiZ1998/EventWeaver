# 实验3：并行 event 测评（活文档·结果持续汇总）

*[English version: EXP3_parallel_events.md](EXP3_parallel_events.md)*

## 0. 总览

EXP3 测试模型**同时生成两个时间高度重叠动作**的能力（如"边走边挥手"）。采用 **event-level 直接生成**（同时控制 event 区域时长变量——长文本中生成时各模型各次的并行段时长不可控，event-level 直接给定固定时长）。

**两个测试集**（均为正式实验结果，非取代关系）：
- **A. 正式 18 对**：HumanML3D 原始 caption 中天然存在的并行事件对，val15+test3，有天然真实 GT。
- **B. 自定义 demo20**：20 对人工精选、语义更清晰典型的并行文本，无天然真实 GT，GT 用检索-拼接方法构造。

**当前论文主口径（2026-06-29 确定）**：正文 EXP3 采用 **B. demo20** 作为主要展示结果（文本质量更高、结论更显著）；**A. 正式18对**保留作历史/补充审计，说明原始文本质量较弱时的表现。两者结论方向一致，互为印证。

**两模型**：① event baseline (EC, ep=194)、③ fullseq baseline (FS, epoch=844)。

---

# Part A. 正式测试集（18 对 = val15 + test3）

## A.1 测试集

- **来源**：`datasets/thesis/parallel_eval_sublibrary_raw30v3.json`，从 `motion_event_cache_raw30_v3` 中筛选 `relation_to_prev=="parallel"` 的天然并行事件对构建。
- **构成**：val 15（不参与训练，无泄露）+ test（`source_line_idx==0`）3 对，共 **18 对**。
- 18 对中 14 条纯并行文本、4 条含其它 event（000786/003388/003234/006476）。
- **GT baseline**：`datasets/thesis/parallel_gt_baseline_official.json`（全库243条候选中的 GT 参照）。

## A.2 两模型生成方法

- **① event baseline**：两个并行 event **各自纯生成 + body-part blend**（lower 给下半身+root、upper 给双手）+ root predictor v3。脚本 `motionlab/export_parallel_eventchain_npz.py`。
- **③ fullseq baseline (844)**：**合并文本整体一次生成**一整段并行动作。脚本 `motionlab/export_parallel_val_npz.py`。

> 一致性：①③ 均纯生成、无边界，对称公平。链式真实管线里中部并行块会用 tail-prefix inpainting，当前评测只代表"独立/起始并行块"。

## A.3 测评方法

- **judge + part-match**：`common/event_processing/trainfile/tools/eval_parallel_18pairs.py`（喂生成结果即可）。指标：A_lower/A_upper/A_parallel、overlap_ratio、P_upper、段检测成功率。
- **R@/MMDist（旧指标）**：`event138_eval_pkg/scripts/eval_per_sample_retrieval.py`（gen，`--mode exp3_parallel`）+ `eval_gt_retrieval.py`（GT，`--mode exp3_val`）。per-sample pool=1条生成+63条随机GT（seed=42），排序取R@k；GT固定用同pool单值。

## A.4 Judge+PM 结果（20 runs，2026-06-18）

> 数据来源：`datasets/thesis/parallel_eval_summary_20260618.json` → `three_way_comparison`

| 模型 | A_parallel | A_lower | A_upper | P_upper（n=eligible） | 段检测率 | overlap | 状态 |
|---|---|---|---|---|---|---|---|
| GT（18对） | 0.591 | 0.614 | 0.569 | 75.0%（n=4） | — | — | — |
| ① event baseline (EC ep=194) | **0.666** | **0.701** | **0.631** | **85.3%（n=34）** | **65.8%** | **0.952** | ✅ |
| ③ fullseq (844) | 0.611 | 0.666 | 0.556 | 50.0%（n=14） | 35.0% | 0.869 | ✅ |

> EXP3 无 std（各对的 runs 独立计算，未跨 pair 取 std）。P_upper=部件预测成功率，仅含部件资格对（手部分离/侧别可判定的）。

## A.5 R@/MMDist 结果（2026-07-04，per-sample retrieval，pool=64，20runs）

| 模型 | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） | n |
|---|---|---|---|---|---|
| **val15 真GT（上界）** | **1.1252** | **0.4667** | 0.6000 | 0.6667 | 15 |
| ① event baseline (18对) | 1.2236 ± 0.0136 | 0.1111 ± 0.0583 | 0.3083 ± 0.0814 | 0.4056 ± 0.0611 | 18 |
| ③ fullseq (val15) | 1.2427 ± 0.0263 | **0.1867 ± 0.0884** | 0.3200 ± 0.0748 | 0.3467 ± 0.0748 | 15 |

**注意**：R@1 上 ③ FS 反而略高于 ① EC，是全部实验中唯一 EC 不占优的指标——单事件检索模型对"并行复合文本"存在固有偏差（GT pool 中的单事件片段可能只匹配复合文本一半语义、检索距离反而更近）。judge 维度（A.4表）EC 仍全面领先，R@ 非本实验主口径。

---

# Part B. 自定义 demo20 测试集

## B.1 背景与动机

正式 18 对测试集文本来自 HumanML3D 数据集原始 caption，部分文本措辞简短、动词动作指向性不强，对 judge 段检测有一定干扰。本实验**人工精选 20 对语义清晰、动词典型的并行事件组合**（`motionlab/gen_custom_parallel_demo.py` 中 `CUSTOM_PAIRS`，每条为 `(id, lower_verb, lower_text, upper_verb, upper_text, parallel_text, length=150)` 元组），统一使用 150 帧固定时长。

**text 质量改进点**：
- lower text 统一使用典型下肢动词（walk/run/squat/kick/stand/step/crouch/hop/shuffle/jog/crouch 等），限定方向或幅度修饰语
- upper text 统一使用典型上肢动词（wave/raise/throw/punch/reach/point/clap/lift/stretch/grab/swing 等），且多数含明确侧别指示（right/left hand/arm）以保障 P_upper 可计算
- fullseq 文本统一使用 **"lower while upper_ing"** 格式（而非 "lower and upper" 的顺序语义）

20 对动词清单：01_walk_wave / 02_run_raise / 03_jog_swing / 04_walk_throw / 05_squat_raise / 06_kick_raise / 07_walk_clap / 08_walk_punch / 09_stand_wave / 10_walk_lift / 11_hop_wave / 12_walk_reach / 13_stand_point / 14_shuffle_raise / 15_squat_reach / 16_walk_stretch / 17_step_wave / 18_crouch_reach / 19_run_wave / 20_stand_grab。

## B.2 生成方法（与 Part A 相同模型，仅换测试文本库）

同 ①③ 模型、同 A.2 生成逻辑，仅将并行文本换成 demo20 精选文本。脚本：`motionlab/gen_custom_parallel_demo.py`（`--start-run 0 --n-runs 10`）。结果文件：`motionlab/experiments/rfmotion_seperate/custom_parallel_demo/results_multirun.json`；打包后的检索用 NPZ：`datasets/thesis/exp_retrieval_results/demo20_packed/demo20_{eb,fs}_run{00-09}.npz`。

## B.3 测评方法（与 Part A 完全一致）

1. judge traindis5 分别提取 lower verb / upper verb 的动作段
2. 检测两段的时间交集（< 2 帧 → 失败，记为"无并行"）
3. 仅在交集段上计算 A_lower / A_upper / P_upper

R@/MMDist 方法同 A.3（同一套 `eval_per_sample_retrieval.py`）。

## B.4 Judge+PM 逐对结果（10 runs 均值 ± std）

| ID | lower+upper | EB_fail% | EB_A_avg | EB_overlap | EB_P_upper | FS_fail% | FS_A_avg | FS_overlap | FS_P_upper |
|---|---|---|---|---|---|---|---|---|---|
| 01_walk_wave | walk+wave | 10.0% | 0.777±0.110 | 0.950±0.135 | 0.889±0.314 | 0.0% | 0.858±0.039 | 1.000±0.000 | 1.000±0.000 |
| 02_run_raise | run+raise | 10.0% | 0.572±0.062 | 0.924±0.145 | 0.444±0.497 | **100.0%** | N/A | N/A | N/A |
| 03_jog_swing | jog+swing | 30.0% | 0.673±0.062 | 0.966±0.056 | N/A | **100.0%** | N/A | N/A | N/A |
| 04_walk_throw | walk+throw | 10.0% | 0.748±0.092 | 0.870±0.200 | 1.000±0.000 | 10.0% | 0.634±0.109 | 0.597±0.117 | 1.000±0.000 |
| 05_squat_raise | squat+raise | **0.0%** | 0.789±0.030 | 0.981±0.035 | 0.800±0.400 | 20.0% | 0.804±0.096 | 0.995±0.015 | 1.000±0.000 |
| 06_kick_raise | kick+raise | 10.0% | 0.614±0.077 | 0.964±0.069 | 1.000±0.000 | 70.0% | 0.511±0.039 | 0.939±0.086 | 0.000±0.000 |
| 07_walk_clap | walk+clap | **0.0%** | 0.952±0.026 | 0.984±0.025 | N/A | 30.0% | 0.844±0.074 | 0.989±0.027 | N/A |
| 08_walk_punch | walk+punch | 30.0% | 0.730±0.149 | 0.812±0.273 | 0.857±0.350 | 90.0% | 0.739±0.000 | 0.708±0.000 | 1.000±0.000 |
| 09_stand_wave | stand+wave | 20.0% | 0.700±0.097 | 0.951±0.078 | 1.000±0.000 | **0.0%** | 0.661±0.048 | 1.000±0.000 | 1.000±0.000 |
| 10_walk_lift | walk+lift | **0.0%** | 0.746±0.063 | 0.997±0.008 | N/A | **0.0%** | 0.639±0.145 | 0.920±0.171 | N/A |
| 11_hop_wave | hop+wave | 90.0% | 0.714±0.000 | 1.000±0.000 | 1.000±0.000 | **100.0%** | N/A | N/A | N/A |
| 12_walk_reach | walk+reach | **0.0%** | 0.770±0.070 | 0.958±0.071 | 1.000±0.000 | 20.0% | 0.750±0.040 | 0.956±0.116 | 1.000±0.000 |
| 13_stand_point | stand+point | 20.0% | 0.669±0.111 | 1.000±0.000 | 0.875±0.331 | **0.0%** | 0.622±0.030 | 0.998±0.005 | 1.000±0.000 |
| 14_shuffle_raise | shuffle+raise | 50.0% | 0.647±0.045 | 1.000±0.000 | 1.000±0.000 | 90.0% | 0.491±0.000 | 0.965±0.000 | 1.000±0.000 |
| 15_squat_reach | squat+reach | **0.0%** | 0.746±0.075 | 0.976±0.044 | 0.100±0.300 | **0.0%** | 0.821±0.032 | 0.952±0.028 | 0.900±0.300 |
| 16_walk_stretch | walk+stretch | 30.0% | 0.810±0.094 | 0.911±0.214 | 0.857±0.350 | **100.0%** | N/A | N/A | N/A |
| 17_step_wave | step+wave | 50.0% | 0.581±0.047 | 0.615±0.336 | 0.600±0.490 | 80.0% | 0.584±0.049 | 0.887±0.093 | 1.000±0.000 |
| 18_crouch_reach | crouch+reach | **0.0%** | 0.784±0.078 | 1.000±0.000 | 1.000±0.000 | **0.0%** | 0.796±0.055 | 0.981±0.014 | 1.000±0.000 |
| 19_run_wave | run+wave | 40.0% | 0.605±0.128 | 0.828±0.138 | 1.000±0.000 | 90.0% | 0.354±0.000 | 0.076±0.000 | 1.000±0.000 |
| 20_stand_grab | stand+grab | 30.0% | 0.617±0.078 | 0.931±0.125 | 0.714±0.452 | 70.0% | 0.457±0.023 | 0.955±0.064 | 1.000±0.000 |

## B.5 Judge+PM 全局汇总

| 指标 | ① event baseline | ③ fullseq (844) |
|---|---|---|
| **检测失败率（↓）** | **21.5%**（43/200） | **48.5%**（97/200） |
| **A_avg 均值（成功对）（↑）** | **0.712** | 0.660 |
| **overlap 均值（成功对）（↑）** | **0.931** | 0.870 |
| **P_upper 均值（eligible）（↑）** | 0.832 | **0.921**¹ |

¹ FS P_upper 偏高是**选择偏差**：FS 只有 51.5% 样本通过检测，通过检测的是生成质量较好的子集，P_upper 在好样本上自然偏高；EB 因段检测率高（78.5%）包含了更多边缘样本，P_upper 略低。

## B.6 与正式 18 对（Part A）的对比分析

| 指标 | Part A（18对）EB | Part B（demo20）EB | Part A FS | Part B FS |
|---|---|---|---|---|
| 段检测率（=1-失败率） | 65.8% | **78.5%** | 35.0% | 51.5% |
| A_parallel/A_avg | 0.666 | **0.712** | 0.611 | 0.660 |
| overlap | 0.952 | 0.931 | 0.869 | 0.870 |
| P_upper | 0.853 | 0.832 | 0.500 | **0.921**¹ |

**说明**：
- 文本质量更高（动词典型、侧别明确、语义更清晰）的条件下，EB 段检测率从 65.8% 提升至 78.5%，A_avg 从 0.666 提升至 0.712，体现 event baseline 在高质量文本下的进一步优势。
- FS 段检测率从 35.0% 提升至 51.5%，说明高质量文本对 fullseq 同样有正面影响，但两者差距（EB−FS≈27~31%）在两个测试集上高度一致，结论稳健。
- **demo20 是 EXP3 的有力补充**：更严格的文本质量控制下，EB 优于 FS 的结论得到复现，且优势幅度一致。

## B.7 demo20 拼接 GT 构造（2026-07-04，检索-拼接方法）

demo20 是人工精选的新组合文本，数据集中**没有天然共现的真实并行片段**作为 GT，需要构造。方法：从全库真实 event 中**检索**符合条件的上/下半身部件，做 **body-part 拼接**（并非凭空合成——两个部件都是数据集中真实存在的动作片段，只是天然状态下未曾同时发生）。

**四阶段流程**（脚本 `common/exp_eval/build_demo20_gt_stage{1,2,3}_*.py` + `preprocess_event_semantic_parts.py`）：

1. **全库部位预处理**：train+val+test 全库约 8万 event，用 `_extended_target_from_local_text`（语义解析，非 `parts_hint` 字段，因其不可靠）为每个 event 解析涉及部位，新增 `semantic_part` 字段（rhand/lhand/both_hands/rleg/lleg/both_legs/None），存为增强 cache `motion_event_cache_{split}_sempart.json`。全库约1.2万个 event 有明确部位标注。`both_hands`/`both_legs` 为独立类别，不等同于左或右（检索 rhand 时不能用 both_hands 顶替）。demo20 中 swing/clap 两条文本因只说"arms/hands"未明确双侧，解析为 None，强制归为 `both_hands`。
2. **配对（关键设计）**：先按（动词+部位）筛候选池——upper side 用「动词+部位」精确筛选（如 wave+rhand），lower side 只按动词筛选（多数 lower 文本无侧别指示）。**upper 候选定长度锚，lower 候选在 [L_upper±10帧] 范围内匹配**（若先各自独立选A分最高的候选，长度差可达1.5~5倍，根本无法拼接——此为早期方案的实测教训）。多个合格配对时，按 A_upper+A_lower **之和**排序取最佳。20/20 全部配对成功，长度差平均仅5帧（最大9帧）。
3. **拼接**：真实 event → custom138 归一化 feat138（`load_motion_crop`→`_motion16_to_138`）→ 两部件**截断到较短者长度**（min）→ 各自过 root predictor v3 → `_blend_parallel_features`（lower 提供下半身+root+spine 通道，upper 仅覆盖 lhand/rhand 通道；**root 轨迹用 lower 的真实移动**）→ 输出 rotroot135。
4. **二级验证**：拼接结果不是"部件各自验证过就直接采用"——完整拼接后**再次过 judge 重新检测**两个动词段+计算交集，20/20 全部通过（段检测成功、有交集）。

产物：`experiments/demo20_gt_stage2_pairs.json`（配对详情）、`demo20_gt_blended_rotroot135.npz`（拼接GT，20×(T,135)）、`demo20_gt_stage3_verify.json`（二级验证）、`demo20_gt_retrieval.json`（R@/MMDist）。

## B.8 R@/MMDist 结果（2026-07-04/07-06，per-sample retrieval，pool=64）

| 模型 | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） | n | runs |
|---|---|---|---|---|---|---|
| **demo20 拼接GT（上界）** | **1.2668** | **0.20** | 0.40 | 0.45 | 20 | 单值 |
| ① event baseline (EB) | **1.3833 ± 0.0115** | **0.0700 ± 0.0400** | **0.0900 ± 0.0245** | **0.0950 ± 0.0300** | 20 | 10 |
| ③ fullseq (844) | 1.4046 ± 0.0111 | 0.0100 ± 0.0200 | 0.0300 ± 0.0245 | 0.0400 ± 0.0300 | 20 | 10 |

**demo20 GT 双管线反差（重要）**：GT 在 **judge 空间高**（A_parallel=**0.938**，段检测20/20，P_upper 18/20，>>EB 0.712/FS 0.660，因为拼接部件本身是数据集里 judge 高分的真实动作），但在 **R@ 空间中等**（R@1=0.20，低于 Part A 的 val15 真GT 0.4667，因为拼接缝合的整体不如天然共现的真实并行动作自然，event138 检索模型对此更挑剔）。**故 demo20 GT 只作 judge 维度的上界参照，R@ 维度的上界仍以 Part A 的 val15 真GT 为准。**

**EB vs FS（demo20，R@维度）**：EB 全面优于 FS（R@1: 0.07 vs 0.01，MMDist: 1.383 vs 1.405），与 judge 维度"demo20 EB 优于 FS"的结论方向一致，互相印证。

> ⚠️ **重要限制（2026-07-06 两轮诊断）：demo20 上"GT R@3=0.45 vs EB R@3=0.095"的巨大差距经核实为真实现象（非bug），但根因分两层，需要精确解读。**
>
> **第一层（OOD文本，影响 GT 和 gen 双方，不解释二者内部差距）**：demo20 模板化文本（"lower_verb ... while upper_verb-ing ..."）对 event138_singleevent 评测器（训练语料为 HumanML3D 真实 caption）而言是分布外文本，使 self_dist（motion↔自身文本）整体偏高：
> | 组 | self_dist 均值 |
> |---|---|
> | GT pool 自身（4461条单event，标准HumanML3D文本） | 1.109 |
> | Part A 18对 EC（HumanML3D原始caption风格） | 1.215 |
> | demo20 拼接GT | 1.267 |
> | demo20 EB | **1.397** |
>
> **第二层（真实运动 vs 生成运动的表征差距，才是 GT-EB 差距的真正来源）**：demo20 GT 自身 self_dist（1.267）已经比 EB（1.397）低 0.13——GT 是两段**真实（mocap）动作**的拼接，EB 是模型**采样生成**的动作。更关键的证据：直接测量 GT motion embedding 与 EB motion embedding 之间的距离，达到 **0.964**（与它们各自到文本的距离同一量级），说明这个 evaluator 认为"真实拼接动作"和"模型生成动作"在表征空间里是**差异很大的两种东西**——即便 judge 认为 EB 生成质量不错（A_avg=0.712，能正确分割两个动词段），judge 判断的是"局部verb清晰度"，而这个 R@ evaluator 感知的是"整体运动的自然度/典型性"，扩散采样动作在这个维度上天然弱于真实动作（可能的微小抖动、body-part blend缝隙等 judge 分类头抓不到、但这个 encoder 能感知的不自然成分）。GT-EB 这 0.13 的 self_dist 差距，经 64 选 1 的排名机制放大后，表现为 R@3 从 0.45 到 0.095 的悬殊差距（pool 中候选距离密集分布在 1.1~1.5 窄带内，微小差距足以大幅改变排名）。
>
> **可信的结论**：① demo20 内部 EB vs FS 的相对排序（EB 全面优于 FS）依然成立，两者受到同样的 OOD文本 + 生成运动固有劣势影响，方向一致；② "GT 显著优于生成模型"这个大方向本身是真实、合理的（GT 作为上界，理应难以被生成模型逼近），只是 demo20 上这个差距被 OOD文本 + 排名机制放大到了远超 Part A 的表观量级。**不可信的解读**：不应据此推断"demo20 上模型的检索能力比18对差"或直接拿 demo20 R@ 数值与 Part A 比较模型优劣——两个测试集的 R@ 不是同一把尺子。R@ 本身在本实验中也非主口径（judge 才是），此发现进一步降低了跨集 R@ 对比的可用性。

> ✅ **本节补全与诊断过程**：③ FS(844) 在 demo20 上的 R@/MMDist 此前从未评测（生成结果虽已打包为 `demo20_fs_run*.npz`，但检索评测一直缺失），2026-07-06 在 login 节点用 CPU 补跑完成（`event138_eval_pkg/scripts/eval_per_sample_retrieval.py`，10 runs，与 EB/GT 同一 pool/seed=42），结果落盘于 `exp_retrieval_results/exp3_demo20_fs_retrieval.json`。用户两轮追问 R@3<0.1 及 GT-EB 差距是否合理后，逐样本核查排名（非仅看聚合数字）+ 直接测量 GT/EB 各自及相互的 embedding 距离，确认上述两层根因。

## B.9 方法论探讨：R@ 指标对 pool 构成的敏感性（2026-07-06）

demo20 R@（B.8节）用的是"1条生成 + 63条随机真实GT"的 pool，用户提出质疑：这个 pool 里的竞争对手全是真实GT，可能系统性拉低生成模型的排名（"生成 vs 真实"存在固有表征差距，与文本语义匹配度无关）。为验证这个假设，设计并运行了另外两种 pool 构造方案，三者对照如下。

### B.9.1 方案一：GT-pool（原方案，B.8节结果，此处仅列作对照基准）

pool = 1条生成的并行动作 + 63条随机采样自 event138 测试集全部4461条真实GT event。

### B.9.2 方案二：自生成 pool（用模型自己在 EXP1 的生成结果替代真实GT做候选）

**思路**：若"生成 vs 真实"的表征差距是主要混淆项，把 pool 换成模型自己生成的单事件（而非真实GT），应能显著改善排名。

**数据来源**（均为模型在 EXP1 上对全部4461个测试event的独立生成结果，已确认在磁盘）：
- EC 候选池：`custom138_text_baseline_2gpu/exports/mb_s1/run_{01-09}/results_rotroot135.npz`（9个run，各4461条）
- FS 候选池：`debug--custom138_text_fullseq_randsample_2gpu/exports/fs_on_events/run_{01-20}/results_rotroot135.npz`（20个run，各4461条，取前10个）

**关键澄清（重要）**：EXP1 评测当时只缓存了每条event的标量指标（`gen_mm_dist` 等），未保存 motion embedding 向量本身；而 `gen_mm_dist` 是"该event的motion↔它自己配对文本"的距离，与"该event的motion↔demo20查询文本"的距离是完全不同的量，**不能直接复用旧标量做排序**，必须对候选重新做一次 embedding 编码（但只需编码一次、缓存复用，不算重新走完整eval）。

**方法**：demo20 的每个生成run，配对一个不同的候选池run（EC循环使用9个池，FS对应10个池），保持"每次换一组run构成pool"。候选采样不做任何排除，与方案一一致。pool_size=64（1生成+63候选），seed=42。

**脚本**：`common/exp_eval/build_selfpool_r_at_k.py`（一次性构建19个pool embedding缓存于 `exp_retrieval_results/selfpool_cache/`，供后续复用），sbatch 提交 `job_scripts/exp3_demo20_selfpool_1h.sh`（1h，实际耗时 28分43秒，COMPLETED）。

**结果**（MMDist 不受pool影响，故只报R@）：

| 模型 | R@1 | R@2 | R@3 |
|---|---|---|---|
| EB（10 runs） | 0.0750 ± 0.0461 | 0.1400 ± 0.0490 | 0.1800 ± 0.0510 |
| FS（10 runs） | 0.1000 ± 0.0316 | 0.1500 ± 0.0316 | 0.1950 ± 0.0650 |

结果文件：`exp_retrieval_results/exp3_demo20_{eb,fs}_selfpool_retrieval.json`。

### B.9.3 方案三：closed-set（demo20 内部20个样本互为候选，不引入外部pool）

**思路**：进一步移除"pool来自不同分布/不同规模数据集"的影响，让20条demo20并行动作互相当彼此的检索对手（pool_size=20，无随机采样，就是这20个全部）。这样候选和查询同源、同风格、同规模，是最"公平"、最贴近任务本身的检索设定。

**方法**：对 GT（1份）、EB（10 runs）、FS（10 runs）分别：编码20条demo20 motion + 20条demo20 text（各自的），对每条文本，在全部20个候选（含自身）里按距离排序，看自身motion的排名。

**脚本**：直接在 login 节点用 CPU 后台跑（数据量小，20~220条motion，耗时约2分钟），结果存 `exp_retrieval_results/exp3_demo20_closedset_retrieval.json`。

**结果**：

| | R@1 | R@2 | R@3 |
|---|---|---|---|
| GT（1份，无runs） | 0.30 | 0.45 | 0.45 |
| EB（10 runs） | 0.135 ± 0.039 | 0.240 ± 0.044 | 0.340 ± 0.062 |
| FS（10 runs） | 0.140 ± 0.049 | 0.220 ± 0.046 | 0.300 ± 0.071 |

### B.9.4 三方案汇总对比

| | Pool | R@1 | R@2 | R@3 |
|---|---|---|---|---|
| GT | GT-pool(4461,方案一) | 0.20 | 0.40 | 0.45 |
| GT | closed-set(20,方案三) | 0.30 | 0.45 | 0.45 |
| EB | GT-pool(4461,方案一) | 0.070 | 0.090 | 0.095 |
| EB | 自生成pool(4461,方案二) | 0.075 | 0.140 | 0.180 |
| EB | closed-set(20,方案三) | 0.135 | 0.240 | 0.340 |
| FS | GT-pool(4461,方案一) | 0.010 | 0.030 | 0.040 |
| FS | 自生成pool(4461,方案二) | 0.100 | 0.150 | 0.195 |
| FS | closed-set(20,方案三) | 0.140 | 0.220 | 0.300 |

### B.9.5 结论

1. **pool 越小/越同质，R@ 越高**：三方案递进（GT-pool → 自生成pool → closed-set），EB 的 R@3 从 0.095 升到 0.34（3.6倍），FS 从 0.04 升到 0.30（7.5倍）。证实了用户的假设——"生成 vs 真实动作的固有表征差距"确实是拉低方案一数值的重要因素，pool 构成对 R@ 绝对值影响极大。
2. **EB vs FS 的相对排序会随 pool 方案反转**：方案一里 EB 全面碾压 FS（R@1: 0.070 vs 0.010）；方案二/三里这个差距基本消失，FS 在方案二三项指标略微领先，方案三 EB 在 R@3 略微领先，均在 std 范围内、不构成显著差异。**这说明方案一中"EB远优于FS"的表观结论，相当一部分是 pool 构成的伪影，不是并行生成能力的真实差距。**
3. **即使是真实拼接GT，closed-set 下 R@3 也只有0.45**：这是20条demo20文本本身的难度上限（部分文本共享相同的 upper 动词，如 wave 出现在5条里，造成语义相近、彼此难以精细区分），不是评测器或生成模型的问题。
4. **对 judge 指标主口径地位的支撑**：R@ 指标对 pool 构成的极端敏感性，进一步说明它不适合作为本实验判断模型优劣的主要依据；judge 指标（段检测率、A_parallel，B.4/B.5节）不受这种pool设计选择的影响，结论更稳定可靠，应继续作为 EXP3 的主口径。三种 R@ 方案都作为方法论探讨的补充材料呈现。

### B.9.6 方案四：合并18对+demo20为一个闭集（新变体，2026-07-30，同MARDM Part C.3 方法）

**思路**：方案三只让demo20内部20条互检索；这里进一步把Part A的官方18对也并进同一个闭集，检验"闭集范围再扩大一些（20→35/38），①③排序是否依然稳定"。脚本同 `event138_eval_pkg/scripts/eval_closedset_batch_retrieval.py --mode exp3_merged`（与MARDM Part C.3 完全同一份脚本，只是喂MotionLab自己的NPZ）。

**口径不对称的说明**：① EC 的Part A 18对生成齐全（18条），可以直接merge成 18+20=**38** 条闭集；但 ③ FS 的Part A 生成当年只做了 val15（15条，未生成test3），merge成 15+20=**35** 条闭集——这不是本次新引入的缺口，A.5节旧表里"③ fullseq (val15)"一直是n=15，这里延续同一惯例，GT也相应配了两份（GT-38对应EC口径、GT-35对应FS口径，均从同一批天然GT裁剪+demo20拼接GT取子集，只是覆盖范围不同）。

| | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） | n | runs |
|---|---|---|---|---|---|---|
| GT（对应EC，18+20=38） | 1.2078 | 0.2632 | 0.4211 | 0.5526 | 38 | — |
| ① EC | 1.3068 ± 0.0091 | 0.1737 ± 0.0488 | 0.2789 ± 0.0542 | 0.3658 ± 0.0447 | 38 | 10 |
| GT（对应FS，15+20=35） | 1.2062 | 0.3143 | 0.4571 | 0.5714 | 35 | — |
| ③ FS | 1.3362 ± 0.0146 | 0.1400 ± 0.0393 | 0.2400 ± 0.0545 | 0.3029 ± 0.0588 | 35 | 10 |

**结论**：闭集范围从20扩大到35/38后，①EC在R@1/R@2/R@3上重新全面领先③FS（R@1差距0.0337，方案三里这个差距只有约0.005、在std内不显著）——说明方案三"①③排序反转/持平"的现象比较依赖"pool恰好只有20条demo20"这个具体设定，一旦把Part A天然并行事件也纳入同一个闭集，①的优势又变得清晰可辨。三个"闭集类"结果（方案三20条、这里35/38条）连同MARDM Part C.3的38条闭集一起看，指向同一个方法论提示：**闭集R@的绝对排序对"闭集具体由哪些样本构成"仍然敏感，样本量太小（如单纯20条）时噪声/构成偏差会掩盖真实差距**，judge仍应作为本实验主口径。

## B.10 论文讨论口径：与 MTT / multi-event benchmark 的关系

EnergyMoGen 使用 MTT 这类 multi-text / multi-track 资源评估 multi-concept motion generation，说明人为组织的多事件测试集可以暴露普通整段指标不容易看到的组合能力。本文的并行 prompt benchmark 可作为这一思路的 event-centric 扩展来表述，但不要写成"完全取代"或"严格全面超越"。

建议表述重点：
- MTT / multi-text benchmark 证明了组合式测试集的必要性；本文则进一步利用 event extraction、local text parser、part assignment 和局部旋转表示，使 lower/upper 并行测试的构造、路由和评测更自动化。
- 动词-活动部位表支持系统检索可组合的 upper/lower action concepts；身体部位短语词表支持将 hand/arm/leg/foot 及左右/双侧表达规范化，并生成更丰富的部位指定文本。
- 人工检查仍用于过滤语义不自然的组合，但候选发现、并行区域重检测、动作证据和 part-match 指标计算均由统一 pipeline 完成。
- 论文中应把该实验定位为 controlled high-quality parallel prompt benchmark，而不是严格 test-only 大规模 benchmark。

---

# Part C. MARDM模型结果（独立模型迁移，架构与①③rfmotion_seperate完全不同）

MARDM同样跑①EC/③FS两组对比，测试集、生成/blend逻辑与Part A/B完全一致（18对+demo20），judge评测脚本同源；R@/MMDist额外补了两种pool构成的口径。

## C.1 Judge+PM 结果（10 runs）

**18对官方并行事件集**：

| 模型 | A_parallel | A_lower | A_upper | P_upper | 段检测率 |
|---|---|---|---|---|---|
| ① event baseline (EC) | **0.6455** | **0.6891** | 0.6018 | 68.2% | **67.2%** |
| ③ fullseq (FS) | 0.6209 | 0.6409 | 0.6008 | **75.0%** | 56.7% |

**demo20 自定义并行集**：

| 模型 | A_avg | fail_rate | overlap | P_upper |
|---|---|---|---|---|
| ① event baseline (EC) | **0.7006** | **24.5%** | **0.9423** | **83.46%** |
| ③ fullseq (FS) | 0.6697 | 48.0% | 0.8946 | 76.79% |

**结论**：①在两套并行事件集上全面领先③（A分更高、失败率更低、段检测/overlap更好），只有18对集上P_upper③反超（75.0% vs 68.2%，demo20上①反而领先83.46% vs 76.79%）。与①③rfmotion的Part A/B结论方向一致。

## C.2 R@/MMDist——per-sample retrieval（随机63-pool，2026-07-28补做）

> 方法同A.3：pool=1条生成+63条随机GT(seed=42)。此前提交后未及时查看结果，本次审计发现job已完成并读取。

| 测试集 | 模型 | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） | n |
|---|---|---|---|---|---|---|
| 18对 | GT | 1.142 | 0.444 | 0.556 | 0.611 | 18 |
| 18对 | ① EC | 1.280 | 0.044 | 0.117 | 0.233 | 18 |
| 18对 | ③ FS | 1.334 | 0.050 | 0.078 | 0.122 | 18 |
| demo20 | GT（拼接，沿用B.7旧值，未重跑） | 1.2668 | 0.20 | 0.40 | 0.45 | 20 |
| demo20 | ① EC | 1.341 | 0.060 | 0.080 | 0.105 | 20 |
| demo20 | ③ FS | 1.366 | 0.050 | 0.055 | 0.085 | 20 |

## C.3 R@/MMDist——closed-set合并批次（新变体，2026-07-28，18对+demo20直接合并成38条闭集）

> 方法：不同于A.3/B.8的"随机63-pool"和B.9.3的"20条demo20独立闭集"，这次把官方18对与demo20共**38条直接合并成一个batch**，batch内部互相检索（pool=候选集自身，无外部随机采样）。脚本 `event138_eval_pkg/scripts/eval_closedset_batch_retrieval.py --mode exp3_merged`。GT一侧18对用天然GT裁剪、demo20用B.7节的拼接GT合并组成同一个38条闭集。

| 模型 | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） | n | runs |
|---|---|---|---|---|---|---|
| GT | 1.2078 | 0.2632 | 0.4211 | 0.5526 | 38 | — |
| ① EC | 1.3123 ± 0.0128 | 0.1526 ± 0.0349 | 0.2447 ± 0.0373 | 0.3289 ± 0.0395 | 38 | 10 |
| ③ FS | 1.3510 ± 0.0084 | 0.1132 ± 0.0409 | 0.1605 ± 0.0321 | 0.2105 ± 0.0408 | 38 | 10 |

**结论**：与C.2的随机63-pool口径相比，闭集口径下R@绝对值明显更高（符合B.9节"pool越小/越同质，R@越高"的规律），且①③排序在两种口径下都稳定一致——①全面领先③，没有出现Part A表格里rfmotion在val15上R@1反超的例外。三种R@口径（C.2随机63-pool、C.3合并38闭集、及Part B.9.3的demo20独立20闭集）互为交叉验证，指向同一结论。
