# 实验2：真长文本 test20 生成 + eval（活文档·结果持续汇总）

*[English version: EXP2_longtext_generation.md](EXP2_longtext_generation.md)*

## 1. 实验介绍
在真长文本序列的 **test split（test20，20条随机长文本）** 上生成整段长序列，评估**长文本多 event 整体生成**能力。这是主实验（fullseq 整体生成 vs event 分块）的核心战场。
- test集 GT：`datasets/thesis/longseq_eval_20260613/gt_test20_official_v1.json`

## 2. 两模型生成方法
- **① event baseline**：**chain 链式生成**——逐 event 生成，event0 纯生成、之后 tail-prefix inpainting 衔接。脚本 `motionlab/infer_custom138_freetext_chain_batch.py`，**标准 job=`chain_baseline_runs_array.sh`(baseline ep=194)**，产出 `custom138_text_baseline_2gpu/freetext_chain_test/test_chain_run*.npz`(10次)。
  - **测试集过滤(1378 canonical)**:全测试集2053→剔除①`no_events`②`unknown_verb`(动词∉TRAIN_VERBS)→1378,全模型/全run共用→对比公平。
  - ⚠️**parser 漏检**:675剔除中 unknown_verb 529(正确)、no_events 146(其中~72是漏检,如"walks in an arc/walks forward slowly"被误判无事件)。覆盖略减但不影响公平;要扩需改parser+全模型重生成。
- **③ fullseq baseline (纯净版 844)**：**整段原生生成**（纯 text2motion）。已跑 `fullseq/test_epoch=844_rootv3_run*`（844 结果有效）。

### 2.1 最大窗口与文本--动作对应（EXP2 的核心对比点）

EXP2 不应表述为 FullSeq 模型在理论上不能生成长序列。更准确地说，FullSeq 和 event 模型都可以在工程上设置不同的最大生成窗口；本文当前对比暴露的是：当训练/推理协议设置了固定最大窗口时，**整段长文本样本**更容易超过窗口，进而触发随机裁剪或时间压缩。由于文本 caption 不能同步裁剪，裁剪后的动作窗口可能丢失文本中某个动词对应的动作内容，造成文本--动作对应关系被破坏。

Event Baseline Chain 的优势在于先把长 caption 分解为 event，再逐 event 判断和生成窗口长度。长序列超过最大窗口时，分解后的单个 event 片段通常显著更短，因此超窗口概率大幅降低；即使某个 event 仍然超过窗口，窗口内内容也仍围绕同一个动词 local text，文本--动作错配程度小于整段 caption 的随机裁剪。旧导出 `test_chain_run1.npz` 与 `fs_freetext_run00.npz` 的长度统计示例如下（后续使用 GT total length 重新生成后需更新数值）：

| 方法 | n | min | median | mean | max | 备注 |
|---|---:|---:|---:|---:|---:|---|
| Event Baseline Chain | 1934 | 53 | 207 | 217.94 | 905 | 可随 event 数和时长分配扩展 |
| FullSeq Baseline | 1934 | 31 | 187 | 160.93 | 196 | 936 条样本达到 196 帧上限 |

因此，长文本表中的 coverage、`A_fail0`、`PM_zero` 等指标会同时反映两类因素：局部动作质量，以及固定窗口协议下整段长文本更容易发生文本--动作错配的结构性风险。论文中应强调 event 分解降低了单个生成单元超窗口的概率，并使超窗口时的裁剪仍停留在同一动词相关语义范围内。

## 3. 测评方法
- **judge + part-match（本地）**：`common/event_processing/trainfile/tools/eval_judge_longseq_randomtext_test20.py`（共用）。job：`eval_longseq_persample_1gpu.sh`。
- **旧指标**（FID/MMDist/R@，非本地）：`eval_longpair138_from_npz.py`，job：`eval_exp2_bl_array.sh`。

> ⚠️ **canonical 范围差异**：旧官方 eval（`longseq_eval_20260613`，2026-06-16）用 **1378** canonical（剔除 no_events + unknown_verb）；新 eval（`exp2_eval_v1`，2026-06-26）直接对 NPZ 里全部 **1934** samples 评测。两套数值均列出，以供参考。

## 4. 结果汇总（0~1 小数）

### 4.1 judge + part-match（本地主指标）

#### 指标说明
- **coverage**：能从生成长序列中成功提取到 event 动作窗口的比率（found/total）
- **A_fail0**：`sum(成功event分数) / 总event数`，失败 event 隐式计 0（= `action_mean`，脚本原始输出）
- **A_found**：只统计成功提取 event 的均值（= A_fail0 / coverage）
- **A_whole**：整段动作不裁剪直接打分（不受 coverage 影响，参考用）
- **PM_found**：只统计找到 PM 窗口的 part 均值（= `part_mean_found_windows`）
- **PM_zero**：找不到 PM 窗口的 part 显式计 0（= `part_mean_missing_as_zero`）

#### 完整结果表

| 模型 | coverage | A_fail0 | A_found | A_whole | PM_found | PM_zero | runs | canonical | 状态 |
|---|---|---|---|---|---|---|---|---|---|
| GT | 0.7740 ± 0.0050 | 0.5577 ± 0.0041 | 0.7205 ± 0.0020 | 0.6261 ± 0.0028 | 0.8611 ± 0.0181 | 0.7469 ± 0.0209 | 20 | 1378 | — |
| ① event baseline (chain) | 0.8592 ± 0.0057 | 0.6013 ± 0.0046 | 0.6998 ± 0.0019 | 0.6609 ± 0.0022 | 0.8091 ± 0.0169 | 0.7247 ± 0.0195 | 10 | 1934 | ✅ |
| ③ fullseq (844) | 0.7181 ± 0.0061 | 0.5105 ± 0.0053 | 0.7108 ± 0.0025 | 0.5846 ± 0.0034 | 0.8680 ± 0.0175 | 0.6939 ± 0.0305 | 10 | 1934 | ✅ |

> ¹ 每 run 平均 event 数：GT/fullseq ~2945（1378 canonical），chain 旧官方 ~2218（1378），chain 新 eval ~3140（1934）。

### 4.2 旧指标 FID / MMDist / R@（非本地）

> 脚本：`eval138_bundle/scripts/eval_longpair138_from_npz.py`。
> GT 指标因 canonical 集不同而有两套：旧官方 1378（非本地历史数据）和本地新 eval 1934（从本地 eval 的 `gt_summary` 提取，GT 固定 std=0）。

| 模型 | FID（↓） | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） | runs | canonical | 状态 |
|---|---|---|---|---|---|---|---|---|
| GT（新eval） | — | 0.9773 | 0.5011 | 0.6791 | 0.7669 | — | 1934 | ✅（从本地eval gt_summary提取） |
| ① chain（旧批次，文本未修正，R@虚低——之前误标"修正文本"，已更正） | 10.8274 ± 0.1013 | 1.1809 ± 0.0021 | 0.2625 ± — | 0.3887 ± — | 0.4674 ± — | 10 | 1934 | ⚠️ 保留仅作历史对照 |
| **① chain（GT时长版，文本已修正，当前口径）** | **10.5162 ± 0.0708** | **1.1347 ± 0.0028** | **0.3491 ± 0.0094** | **0.4914 ± 0.0050** | **0.5746 ± 0.0053** | 10 | 1934 | ✅ 与③同口径，正式对照组 |
| ③ fullseq (844) | 13.5102 ± 0.0765 | 1.0817 ± 0.0020 | 0.4733 ± 0.0042 | 0.6485 ± 0.0063 | 0.7394 ± 0.0033 | 10 | 1934 | ✅ |

## 5. MARDM模型结果（独立模型迁移，1934-canonical，10run，①③真同口径对比）

> MARDM ①用链式方案A（零模型代码改动，纯几何拼接：每个event独立生成后用root predictor v3+刚体变换拼接，无原生prefix延续能力，详见 project_mardm_migration_status 记忆）；③用整段直接生成。两边都已扩展到官方1934-canonical、10run，GT分别从各自生成pipeline的test集提取（①③GT几乎相同，1934同一批样本）。

| 模型 | FID（↓） | MMDist（↓） | R@1（↑） | R@2（↑） | R@3（↑） | A分(judge) | PM | A×PM | coverage | runs | 状态 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GT（①口径） | — | 0.976 ± 0.001 | 0.508 ± 0.005 | 0.687 ± 0.005 | 0.773 ± 0.004 | — | — | — | — | 10 | ✅ |
| GT（③口径） | — | 0.977 ± 0.002 | 0.510 ± 0.007 | 0.690 ± 0.005 | 0.772 ± 0.004 | — | — | — | — | 10 | ✅ |
| ① event baseline（链式，方案A） | 12.26 ± 0.14 | 1.139 ± 0.004 | 0.332 ± 0.007 | 0.481 ± 0.006 | 0.573 ± 0.006 | 0.584 ± 0.004 | 0.699 ± 0.029 | 0.430 ± 0.022 | 0.842 ± 0.007 | 10 | ✅ |
| ③ fullseq（整段直生） | 11.32 ± 0.07 | 1.090 ± 0.002 | 0.411 ± 0.008 | 0.575 ± 0.008 | 0.666 ± 0.011 | 0.548 ± 0.004 | 0.716 ± 0.035 | 0.431 ± 0.027 | 0.767 ± 0.006 | 10 | ✅ |

**结论（与①③rfmotion的方向一致但发现了新的维度分歧）**：检索类老指标（FID/MMDist/R@）③全面显著领先①（R@1领先约8个百分点、FID/MMDist都更优）——③端到端训练做长文本整体语义-动作对齐，检索模型天然更买账；但judge指标反过来①领先③（A分0.584>0.548，event_window_coverage 0.842>0.767）——①链式生成有清晰的event边界（跟着plan走），judge按事件窗口逐个打分时覆盖率更高，而③连续生成的动态窗口检测更容易受连贯性干扰。**这是MARDM EXP1/3/4都呈现"①全面领先③"、唯独EXP2出现维度分歧的例外，论文中需要单独解释，不能笼统地说"MARDM上①③谁更好"**。



---

## 6. 管线统一（2026-08-27）

本节是 EXP2 **唯一权威的"哪个脚本产出哪份产物"清单**。此前同一条实验散落在多套脚本、
多个输出目录里，且 §2 与 §4.2 对 ① 的指向并不一致（§2 指 `chain_baseline_runs_array.sh`
的非 gtlen 产物，§4.2 标注的"当前口径"是 gtlen 版）。以此表为准。

### 6.1 产物 ↔ 脚本对照

| 产物 | 生成脚本（python 入口） | 用途 | 状态 |
|---|---|---|---|
| `test_chain_gtlen_run{0..9}.npz` | `motionlab/infer_custom138_freetext_chain_batch.py` | **① EventChain，当前口径**（§4.2 正式对照组） | ✅ 权威 |
| ↑ 同上 `.aligned.npz` | 同上，`--stitch aligned\|both` | 接缝修正版，供新旧对照 | ✅ 新增 |
| ↑ 同上 `.seams.json` | 同上 | 每条链的接缝帧号与 event 数 | ✅ 新增 |
| `test_chain_run*.npz`（baseline 目录） | 同上 | ① 旧批次，**文本未修正** | ⚠️ 仅历史对照 |
| `fullseq/test_epoch=844_rootv3_run*.npz` | `motionlab/export_custom138_testset_eval_npz.py` | **③ FullSeq，整段原生生成**（§2 定义） | ✅ 权威（已发表数字来源） |
| `freetext_direct/fs_freetext_run{00..09}.npz` | `motionlab/export_fullseq_freetext_npz.py` | ③ 的**定性/长度统计**产物（§2.1 的长度表、截图工作台） | ✅ 权威（定性用途） |
| `debug--...fullseq.../freetext_chain_test/test_chain_run*.npz` | `infer_custom138_freetext_chain_batch.py` + fullseq 权重 | fullseq 走 chain harness 的变体 | ⚠️ 非当前口径 |

> ⚠️ 上表中 `experiments/rfmotion_seperate/...` 下的目录在本仓库里是**软链接**，
> 指向作者的私有工作区，clone 后无法解析。生成脚本已全部改为显式传入
> config / checkpoint / 输出目录，**不再依赖这些软链接**。

### 6.2 文本口径：一处实现，两条链路共用

长文本的 caption 抽样此前有**三份实现**：`chain_baseline_gtlen_array.sh` 的内嵌 heredoc、
`chain_fullseq_runs1-5.sh` 的内嵌 heredoc、以及 `export_fullseq_freetext_npz.py::_pick_text`，
三者规则并不相同（`_pick_text` 既不跳过 `from ` 行也不做动词有效性过滤）。

现统一为 **`motionlab/make_exp2_freetext_input.py`**：

```bash
python motionlab/make_exp2_freetext_input.py --run-id 0 --out <out>/exp2_input_run0.jsonl
```

- 规则与 `chain_baseline_gtlen_array.sh` 当年的 heredoc **逐字段一致**，
  实测 1934/1934（name / text / total_frames 全部 0 差异），run0 产物逐字节相同；
- 产出的 jsonl **同时喂给 ① 与 ③**，两条链路因此严格配对；
- `export_fullseq_freetext_npz.py` 在输入行带 `text` 字段时直接采用，否则回退旧的
  `_pick_text`（纯 ID 清单场景），**默认行为不变**。

### 6.3 拼接：`--stitch` 三选一

`motionlab/chain_stitch.py` 是接缝对齐与混合的**唯一实现**（纯 NumPy，无模块级状态）。

| 取值 | 行为 | 何时用 |
|---|---|---|
| `legacy` | 只偏移 root 位置，不对齐朝向、不混合接缝 | 复现已发表产物（**默认**） |
| `aligned` | 每个接缝对齐 heading 与地面平面位置，两侧 raised-cosine 混合，6D 重正交化 | 修正版 |
| `both` | 一次生成落两份 npz | 新旧对照（两份的生成部分逐比特相同） |

实测（3 条链共 13 个接缝，判据为"超出该版本自己的非接缝 p99.9"）：

| 判据 | legacy | aligned |
|---|---:|---:|
| heading 跳变 | 10/13 | **0/13** |
| 单帧最大关节位移 | 5/13 | **0/13** |
| 脚部最低点高度 | 4/13 | **0/13** |
| root 水平位移 | 7/13 | 7/13（**未改善**，属逐 event root predictor 的固有不连续，与拼接无关） |

最坏接缝：legacy 127.84° / 101.46 cm → aligned 0.00° / 3.46 cm。

### 6.4 现在怎么跑

> ⚠️ 本仓库保证的是下面这些 **python 入口**。集群作业提交脚本（conda 路径、account、
> 分区名等）因站点而异，**不随仓库发布**，请按各自集群自行编写。

**第 1 步 · 输入清单（两条链路共用，10 个 run 各一份）**

```bash
for r in $(seq 0 9); do
  python motionlab/make_exp2_freetext_input.py --run-id "$r" \
    --out <OUT>/eb/input/exp2_input_run"$r".jsonl
done
```

**第 2 步 · ① EventChain（一次生成同时落 legacy 与 aligned）**

```bash
python motionlab/infer_custom138_freetext_chain_batch.py \
  --experiment-dir <OUT>/eb \
  --config         motionlab/configs/config_rfmotion_custom138_text_baseline_2gpu.yaml \
  --config-assets  motionlab/configs/assets.yaml \
  --checkpoint     <权重>/event_epoch=194.ckpt \
  --input-jsonl    <OUT>/eb/input/exp2_input_run0.jsonl \
  --output-npz     <OUT>/eb/test_chain_gtlen_run0.npz \
  --stitch both --seam-smooth 6 --height-smooth 14 \
  --no-render --min-gap-frames 0 --max-diffusion-batch 32 --plan-batch-size 64 \
  --seed 0
```

CWD 需为仓库根。逐 run 把 `--input-jsonl` / `--output-npz` / `--seed` 换成对应的 run 号。

**第 3 步 · ③ FullSeq（定性/长度统计产物；吃与 ① 同一份 jsonl）**

```bash
cd motionlab            # assets.yaml 用 ./datasets/... 相对路径，CWD 必须是 motionlab
python export_fullseq_freetext_npz.py \
  --run-id 0 --seed 0 --device cuda --batch-size 32 \
  --config          configs/config_rfmotion_custom138_text_fullseq_randsample_2gpu.yaml \
  --config-assets   configs/assets.yaml \
  --checkpoint      <权重>/fullseq_epoch=844.ckpt \
  --experiment-dir  <OUT>/fs \
  --canonical-jsonl <OUT>/eb/input/exp2_input_run0.jsonl \
  --out-dir         <OUT>/fs
```

10 个 run 只需把第 2、3 步的 `--input-jsonl` / `--output-npz` / `--run-id` / `--seed`
换成对应的 run 号；三个 python 入口都是单进程单卡，可按各自集群的方式并行提交。
