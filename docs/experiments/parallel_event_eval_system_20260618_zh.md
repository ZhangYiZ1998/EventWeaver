# 并行事件对评测体系说明 - 2026-06-18

*[English version: parallel_event_eval_system_20260618.md](parallel_event_eval_system_20260618.md)*

本文档记录针对**并行事件对（Parallel Event Pair）**的完整评测体系，包括测试标准、指标定义、数据集构建、推理导出、评测流程、脚本接口，以及当前正式结果。后续如需复现或接入这套指标，优先读本文档。

---

## 1. 背景与目标

### 1.1 什么是并行事件对

在 HumanML3D 数据中，部分动作自然包含"同时发生的两个动词"，例如：

- `walk + hold`：向前走路的同时持握某物（下肢走路 + 上肢握持）
- `squat + lower`：下蹲的同时将手放低（下肢 + 上肢同步）
- `walk + clap`：行走时鼓掌（下肢 + 双手同步）

这类动作的特点是两个动词的动作**在时间上高度重叠**（parallel relation），而不是先后发生的序列事件。

### 1.2 评测目标

并行事件评测回答的核心问题：
> **模型生成的动作序列中，lower verb 和 upper verb 是否同时可识别、质量是否符合预期？**

这不同于 event-level eval（输入已切好的单个 event clip）和 long-text eval（评测多 event 长序列），它是针对"单个动作中的两个并行动作"的专项评测。

### 1.3 生成时的触发、评测集筛选与生成后检测不是同一件事

并行模块涉及三类时间/关系信息，论文和代码说明必须严格分开：

| 环节 | 输入 | 判定 | 用途 | 不可使用的信息 |
|---|---|---|---|---|
| 长文本生成触发 | 输入 caption | parser 在相邻动词间检测 `while` / `simultaneously`，记为 `relation_to_prev=parallel` | 决定是否创建 parallel pair | GT 的动作时间段。 |
| 路由检查 | 该 pair 的 `parts_hint` | 一方为 lower/locomotion owner，另一方为 upper-body owner | 决定是否走双分支生成；冲突 pair 回退为顺序 chain | 生成后 judge 结果。 |
| stress-suite 构造 | event cache 的 GT core segments | lower/upper segments 有实质时间重叠 | 选择确实同步的 held-out benchmark pair | 生成结果。 |
| 生成后评测 | 生成的完整 motion | judge 分别重新定位两个 verb segment，并计算交集 | 评估是否真的生成同步事件 | cache 的 GT segment 作为评分窗口。 |

因此，GT overlap 只用于构造并验证 benchmark；模型推理只依赖文本 relation 和 body-part routing；最终分数只依赖生成 motion 的重新检测结果。

---

## 2. 固定资源

| 项目 | 路径 | 说明 |
|---|---|---|
| 工作目录 | `<repo_root>` | 下文命令默认从这里运行 |
| Python 环境 | 见 `motionlab/requirements.txt` | 所有脚本在此环境下运行 |
| judge config | `datasets/configs/dis.yaml` | 与 event-level / long-text eval 完全一致 |
| judge checkpoint | `datasets/checkpoints/actdis/stage2_joint/stage2_consolidated.ckpt` | 当前正式 judge，不换 |
| 18对 sublibrary | `datasets/thesis/parallel_eval_sublibrary_raw30v3.json` | 当前正式测试集（15 val + 3 test） |
| GT baseline | `datasets/thesis/parallel_gt_baseline_official.json` | GT 动作对应的各项指标 |
| event cache (val) | `datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_val.json` | val 事件缓存，推理 event chain 时使用 |
| event cache (test) | `datasets/animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json` | test 事件缓存 |
| extraction defaults | `common/event_processing/data/traindis_utils.py::TRAINDIS5_EXTRACTION_DEFAULTS` | segment 提取默认参数，与 long-text eval 共用 |

---

## 3. 测试集：18 对并行事件 sublibrary

### 3.1 来源

从 `motion_event_cache_raw30_v3` 中筛选 `relation_to_prev == "parallel"` 的事件对，构建出 sublibrary：

```
datasets/thesis/parallel_eval_sublibrary_raw30v3.json
```

### 3.2 构成

| split | 数量 | 说明 |
|---|---|---|
| val | 15 | 不参与梯度更新，无泄露 |
| test（source_line_idx==0） | 3 | txt_parallel=True，有对应并行文本描述 |
| **合计** | **18** | **当前正式评测集** |

> **重要**：test split 中还有其他并行对，但当前正式 18 对只取 `source_line_idx==0` 的 3 对（即有完整并行文本描述的样本）。不能随意扩大。

### 3.3 每对 pair 的字段结构

```json
{
  "id":          "014059|1|walk+hold",
  "motion_id":   "014059",
  "split":       "val",
  "source_line_idx": 1,
  "lower": {
    "act":        "walk",
    "seg":        [1, 182],
    "local_text": "walk forward quickly",
    "cache_key":  "walk|014059|1|182"
  },
  "upper": {
    "act":        "hold",
    "seg":        [0, 192],
    "local_text": "hold something that they seem to",
    "cache_key":  "hold|014059|0|192"
  },
  "intersection": [1, 182],
  "intersection_len": 181,
  "overlap_ratio": 1.0,
  "parallel_caption": "a person's walking forward quickly while holding ..."
}
```

- `lower.act`：下肢主导的动词（通常是运动类：walk/squat/sit/lean 等）
- `upper.act`：上肢主导的动词（通常是手臂动作：hold/clap/use 等）
- `lower.cache_key` / `upper.cache_key`：对应 event cache 中的 key，可查 parts_hint

---

## 4. 指标定义

### 4.1 前置条件：段检测成功

对一次生成的完整动作序列（rotroot135 格式），需要用 judge segmenter 同时检测到 lower verb 和 upper verb 的动作段，且两段有时间交集（交集 ≥ 2 帧），才算本次 run 成功（`ok`）。

```
段检测成功率 = n_ok_runs / total_runs
```

这是评测前的先决条件，也是反映生成质量的重要一级指标。

完整的生成后评测流程为：

```text
generated full motion
  -> judge lower-verb segmenter -> S_lower = [s_l, e_l]
  -> judge upper-verb segmenter -> S_upper = [s_u, e_u]
  -> I = S_lower intersect S_upper
  -> segment success / overlap / A_lower, A_upper, A_parallel / P_upper
```

所有 segment 均由当前 motion 重新解码，核心段再按统一规则扩展 context；评测不拿构库时的 GT event window 直接给生成结果打分。

### 4.2 A_lower / A_upper

在检测到的两段的**时间交集**上，分别计算 lower verb 和 upper verb 的 judge 动作评分：

```
A_lower = JudgeTopK010Prob(intersection_clip, lower_verb)
A_upper = JudgeTopK010Prob(intersection_clip, upper_verb)
```

> **为什么用交集而非各自的段？** 评测的是"两个动作同时发生时各自的清晰度"，使用交集片段更公平；如果用各自的段，upper 的独立段可能包含 lower 未动的帧，会产生误差。

### 4.3 A_parallel

两个动作质量的综合均值：

```
A_parallel = 0.5 * (A_lower + A_upper)
```

### 4.4 overlap_ratio

```
overlap_ratio = intersection_len / min(lower_seg_len, upper_seg_len)
```

以**较短的那个段**为分母。越接近 1.0 说明两个动词动作在时间上越对齐（并行性越好）。

### 4.5 P_upper（可选，仅 upper-eligible 时计算）

若 upper 事件的 `local_text` 中能解析出明确的 part target（如"left hand"→`lhand`），则计算 part-match：

```
P_upper ∈ {0, 1}
  lhand/rhand   : argmax(part6_mean_prob) == target_key → 1
  both_hands    : min(p_lhand, p_rhand) >= 0.30 and > max(non_hand) → 1
```

与 event-level eval 和 long-text eval 的 part-match 定义完全一致（loose_mean 规则）。

**upper-eligible 过滤条件**：
1. `_extended_target_from_local_text(upper.local_text)` 能解析到 target
2. `_target_part_compatible_with_verb(upper_verb, target_key)` 兼容
3. `_passes_limb_verb_filter(row)` 不在 hand blacklist（lower/cross/balance/use/open/dance/climb）

### 4.6 汇总时的统计口径

对一个模型的所有 N 次 run：

```
A_lower / A_upper / A_parallel / overlap = mean over all ok_runs
P_upper = mean over ok_runs that are also eligible
```

不对失败的 run 做 missing-as-zero（与 long-text 不同）。原因：这里评的是生成质量而非覆盖率，失败 run 已被段检测成功率单独统计。

---

## 5. 推理端：生成 rotroot135 NPZ

### 5.1 NPZ 格式规范

所有生成结果保存为 `.npz` 文件，格式：

```
key   : "{motion_id}::txt00"   （固定后缀 ::txt00）
value : float32 array (T, 135)
  0:132   = rot6d (22 joints × 6)
  132:135 = root_pos（相对首帧的 XYZ 位移）
```

每次推理对应一个 NPZ 文件，多次推理（多 seed）产生多个 NPZ：`run00, run01, ..., run19`。

### 5.2 评测用帧数

统一使用 fullseq 模型对应的 GT 帧数（不超过 MAX_MOTION_LENGTH=196）。这保证两种模型可直接比较。

获取参考帧数：
```python
d = np.load("val_parallel_epoch=844_rootv3_run00.npz")
length = d[f"{motion_id}::txt00"].shape[0]
```

### 5.3 Fullseq 模型推理

模型：`rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu`，checkpoint `epoch=844`

```bash
# 在 GPU dev 节点上（srun --overlap 或直接 interactive）
cd <repo_root>/motionlab

# val set（15 对）
python export_parallel_val_npz.py \
  --config configs/config_rfmotion_custom138_text_fullseq_randsample_2gpu.yaml
# 输出：fullseq/val_parallel_epoch=844_rootv3_run{00..19}.npz

# test set（用已有的 test NPZ，在之前 export_custom138_testset_eval_npz.py 中生成）
# 输出：fullseq/test_epoch=844_rootv3_run{00..19}.npz
```

关键设计点：
- **`EVAL.SPLIT=test` bug**：该实验 config 把 `val_dataset` 也映射到 test split。必须直接用 `Custom138TextDataset(split="val")` 绕过 datamodule，不能用 `datamodule.val_dataset`。
- `FULL_TEXT_RANDOM_SAMPLE=True`：每次 run 对每个 motion 随机选取不同文本描述，再叠加不同 diffusion seed，产生 20 次有效不同的生成。
- 种子范围：seed=200..219（与 test set 的 42+n 区间不重叠）。

```python
# export_parallel_val_npz.py 关键片段
val_dataset = Custom138TextDataset(
    cfg=cfg, dataset_name="custom138",
    split_file="",  # 被 constructor 忽略
    split="val",    # 直接指定 val split
)
target_indices = [i for i, item in enumerate(val_dataset.items)
                  if item.get("name", "") in val_ids]
filtered_dataset = Subset(val_dataset, target_indices)
```

### 5.4 Event Chain 模型推理

模型：`rfmotion_seperate/custom138_text_baseline_2gpu`，checkpoint `epoch=194`

```bash
cd <repo_root>/motionlab
python export_parallel_eventchain_npz.py \
  --config configs/config_rfmotion_custom138_text_baseline_2gpu.yaml
# 输出：custom138_text_baseline_2gpu/fullseq/event_parallel_epoch=194_rootv3_run{00..19}.npz
```

生成策略（parallel chunk blending，对应 freetext_chain 的并行事件处理）：

```
对每对 (lower_event, upper_event)：
  1. 独立生成 lower event（pure text-to-motion，使用 lower.local_text）
  2. 独立生成 upper event（pure text-to-motion，使用 upper.local_text）
  3. body-part blending：
       - lower event 拥有 'lower' 部位 → 提供 lower body + root + spine
       - upper event 拥有 'lhand'/'rhand' → 覆盖对应上肢通道
  4. 对 blend 后的 features 应用 root predictor v3
  5. 输出 rotroot135
```

blending 规则依赖 event cache 中的 `parts_hint`：

| lower verb 示例 | parts_hint | 提供通道 |
|---|---|---|
| walk, step | ['lower'] | lower body + root |
| squat, lean, sit | ['spine', 'lower'] | lower + spine + root |
| move (全身) | ['lhand', 'rhand', 'lower'] | lower + 手臂 + root |

upper verb 通常 `parts_hint=['lhand', 'rhand']`，覆盖上肢通道。

---

## 6. 评测流程（端到端）

### 6.1 总体流程

```
模型推理（export NPZ）
    ↓
eval_parallel_18pairs.py  ←  sublib + GT json + judge
    ↓
1. 加载 judge（once）
2. 对每个 model × 18 pairs × N runs：
   a. 加载 NPZ，获取 (T,135) rotroot135
   b. 转换为 (T,22,12) Motion12
   c. judge segmenter 检测 lower_verb segment
   d. judge segmenter 检测 upper_verb segment
   e. 计算交集 [inter_s, inter_e]
   f. 在交集上计算 A_lower, A_upper
   g. （若 eligible）计算 P_upper
3. 汇总：per-run → per-pair mean → aggregate
    ↓
输出 JSON + 打印对比表
```

### 6.2 统一评测脚本

```bash
cd <repo_root>

python common/event_processing/trainfile/tools/eval_parallel_18pairs.py \
  --models \
    "EventChain:custom138_text_baseline_2gpu/fullseq:event_parallel_epoch=194_rootv3_run*.npz" \
    "Fullseq:debug--custom138_text_fullseq_randsample_2gpu/fullseq:val_parallel_epoch=844_rootv3_run*.npz:test_epoch=844_rootv3_run*.npz" \
  --motionlab-root motionlab/experiments/rfmotion_seperate \
  --out datasets/thesis/parallel_eval_latest.json \
  --device cpu
```

`--models` 参数格式：

| 格式 | 适用场景 | 示例 |
|---|---|---|
| `label:subdir:glob` | val/test 用同一批 NPZ（如 event chain）| `"EC:baseline/fullseq:event_parallel_*_run*.npz"` |
| `label:subdir:val_glob:test_glob` | val/test NPZ 分开（如 fullseq）| `"FS:fullseq_exp/fullseq:val_parallel_*:test_epoch_*"` |

`subdir` 相对于 `--motionlab-root`。

### 6.3 直接调用核心函数（Python API）

```python
from datasets.newproj.trainfile.tools.eval_parallel_core import (
    ModelSpec,
    load_judge, load_official_18pairs, load_gt_map,
    score_model_on_pairs, aggregate_results,
    rotroot135_to_motion12,
)
import torch, os

os.chdir("<repo_root>/datasets")

# 1. 加载资源
judge  = load_judge(device=torch.device("cpu"))
all_18 = load_official_18pairs()
gt_map = load_gt_map()

# 2. 定义模型规格
spec = ModelSpec(
    label="MyModel",
    npz_dir=Path("motionlab/experiments/rfmotion_seperate/my_exp/outputs"),
    npz_glob="parallel_run*.npz",    # 统一布局
)

# 3. 评测
results = score_model_on_pairs(judge, all_18, spec, device=torch.device("cpu"))
agg     = aggregate_results(results)
print(agg)
# {'A_lower': 0.xxxx, 'A_upper': 0.xxxx, 'seg_success_rate': 0.xx, ...}
```

---

## 7. 核心模块接口

### 7.1 文件

| 文件 | 角色 |
|---|---|
| `eval_parallel_core.py` | 共用核心函数库（无 `__main__`） |
| `eval_parallel_18pairs.py` | 统一主脚本（多模型对比） |
| `export_parallel_val_npz.py` | fullseq 模型 val set 推理导出 |
| `export_parallel_eventchain_npz.py` | event chain 模型 18 对推理导出 |

所有文件位于：
- 评测脚本：`common/event_processing/trainfile/tools/`
- 推理脚本：`motionlab/`（在该目录下运行）

### 7.2 `eval_parallel_core.py` 函数表

| 函数/类 | 签名 | 说明 |
|---|---|---|
| `rotroot135_to_motion12` | `(arr: np.ndarray) → np.ndarray` | (T,135) → (T,22,12)，judge 评测用 |
| `segment_decode_kwargs` | `() → dict` | 从 TRAINDIS5_EXTRACTION_DEFAULTS 读取 segment 提取参数 |
| `find_first_segment` | `(judge, motion12, verb) → [s,e] or None` | 在完整动作中检测 verb 的第一个段（含 context_frames=20 扩展） |
| `compute_P_upper` | `(p6_mean, target_key) → int{0,1}` | 计算 upper event 的 part-match 分数 |
| `eval_pair_on_generated` | `(judge, pair, motion12, device) → dict` | 单次生成的全指标评测 |
| `score_model_on_pairs` | `(judge, pairs, model_spec, device) → list` | 对一个模型的所有 NPZ 跑完 N 对 |
| `aggregate_results` | `(results: list) → dict` | 汇总统计（A/P/overlap/成功率等） |
| `load_judge` | `(cfg, ckpt, device) → judge` | judge 加载入口 |
| `load_official_18pairs` | `(sublib_path) → list` | 加载当前正式 18 对 |
| `load_gt_map` | `(gt_json_path) → dict` | 加载 GT baseline，返回 motion_id → record |
| `ModelSpec` | `class` | 描述模型 NPZ 文件来源（见 7.3） |

### 7.3 `ModelSpec` 类

```python
class ModelSpec:
    label:          str      # 模型标签（打印用）
    npz_dir:        Path     # NPZ 文件所在目录
    npz_glob:       str      # 统一布局：val/test 共用此 glob
    val_npz_glob:   str      # 分离布局：val pairs 用此 glob
    test_npz_glob:  str      # 分离布局：test pairs 用此 glob

    def get_npz_files(split: str) -> list[Path]
    # split: "val" | "test"
    # 返回已排序的 Path 列表
```

### 7.4 `eval_pair_on_generated` 返回字段

成功时：

| 字段 | 类型 | 说明 |
|---|---|---|
| `lower_seg` | `[int, int]` | lower verb 在完整动作中的段（含 context 扩展） |
| `upper_seg` | `[int, int]` | upper verb 的段 |
| `intersection` | `[int, int]` | 两段的时间交集 |
| `intersection_len` | `int` | 交集帧数 |
| `overlap_ratio` | `float` | 交集 / min(lower长, upper长) |
| `A_lower` | `float` | topk_010_prob on intersection clip |
| `A_upper` | `float` | topk_010_prob on intersection clip |
| `upper_eligible` | `bool` | upper event 是否有 part target |
| `upper_target_key` | `str\|None` | 目标 part key（lhand/rhand/both_hands） |
| `P_upper` | `int{0,1}\|None` | part-match（仅 eligible 时） |
| `pred_upper` | `str\|None` | argmax part（仅 eligible 时） |

失败时：
```json
{"error": "no segment: lower=walk", "lower_seg": null, "upper_seg": null}
```

### 7.5 `aggregate_results` 返回字段

| 字段 | 说明 |
|---|---|
| `total_runs` | 总 run 次数（含失败） |
| `n_ok_runs` | 成功 run 次数 |
| `seg_success_rate` | n_ok_runs / total_runs |
| `n_ok_pairs` | 至少 1 次成功的 pair 数 |
| `A_lower` | ok runs 的 A_lower 均值 |
| `A_upper` | ok runs 的 A_upper 均值 |
| `A_parallel` | 0.5 * (A_lower + A_upper) |
| `overlap` | ok runs 的 overlap_ratio 均值 |
| `n_eligible` | 有 P_upper 的 ok runs 数 |
| `P_upper_pct` | eligible runs 的 P_upper 百分比（0~100） |

---

## 8. 细节配置

### 8.1 judge 加载时必须 `os.chdir("datasets/")`

judge 的相对路径解析依赖当前工作目录为 `datasets/`。`eval_parallel_core.py::load_judge()` 和主脚本均会自动执行此操作，但如果在 notebook 或其他脚本里直接调用，需手动确保：

```python
import os
os.chdir("<repo_root>/datasets")
judge = load_judge(...)
```

### 8.2 segment 检测参数

所有 segment 检测均使用 `TRAINDIS5_EXTRACTION_DEFAULTS`（同 long-text eval），关键参数：

```
thr_part   = 0.4     # part 激活阈值
gap_merge  = 10      # 合并相邻段的最大 gap（帧）
min_len    = 10      # 最小有效段长度
macro_merge = True   # 宏合并（防止过度切碎）
```

不要擅自修改这些参数，否则与其他评测结果不可比。

### 8.3 context_frames = 20

检测到核心 segment 后，前后各扩展 20 帧作为评测 clip。这与 long-text eval 一致，由 `seg_to_crop_bounds(..., context_frames=20)` 实现。

### 8.4 GPU vs CPU

- **推理**（export NPZ）：必须在 GPU 节点上运行（A100 约 11s/run for 15 samples，CPU 约 16min/run）
- **评测**（eval NPZ）：CPU 即可，但 judge 跑 18对 × 20run × 2次（EC+FS）约需 524s

GPU 节点申请：
```bash
# request an interactive GPU node using your cluster's own command, e.g.
salloc --gres=gpu:1 --time=02:00:00
# 或复用已有 job：
srun --overlap --jobid=<jobid> bash -c "..."
```

### 8.5 NPZ 种子规范

| 模型 | 种子范围 | 说明 |
|---|---|---|
| fullseq val | seed 200..219 | 与 fullseq test（42+n）区间不重叠 |
| fullseq test | seed 42..61 | 原始 test set 推理种子 |
| event chain | seed 200..219 | 与 fullseq val 对齐，方便对比 |

### 8.6 UNIT_LEN 对齐

模型配置 `UNIT_LEN=4`，生成帧数必须是 4 的倍数。实际操作时直接从 fullseq NPZ run00 读取帧数，已自动满足此约束。

---

## 9. 旧指标（R@/MMDist）per-sample retrieval 结果（2026-07-01）

### 9.1 测试流程

EXP3 样本量小（18 对 / 15 对），不满足批量 R@k 所需的"同批次大量 GT key 覆盖"条件（eval_runs.py 要求 NPZ 包含全部 4461 个测试集 key），因此采用 **per-sample 构造 pool** 的方式单独评测 MMDist 和 R@k：

```
对每个生成样本 i（共 18 或 15 个）：
  1. 用 event138_singleevent eval 模型（eventpair_eval.ckpt）
     对 生成的 motion_i 提取 motion_embedding_i
  2. 用对应的 local_text（并行 event 组合文本）提取 text_embedding_i
  3. 构造检索 pool：
       pool = [motion_embedding_i]  ← 生成样本放 index 0
            + random_sample(gt_motion_embeddings, 63)  ← 从 4461 个测试 GT 中随机抽 63 个
       （共 64 个）
  4. 计算 pool 中所有 64 个 embedding 到 text_embedding_i 的 L2 距离
  5. rank_i = 距离比 dist(motion_i, text_i) 更小的样本数
       R@1 hit ← rank_i == 0（生成样本排第一）
       R@2 hit ← rank_i <= 1
       R@3 hit ← rank_i <= 2
  6. MM_i = L2(motion_embedding_i, text_embedding_i)
```

汇总：对一个 NPZ 内所有样本取均值得到该 run 的指标；对 20 个 run 取 mean ± std。

关键设计点：
- **eval 模型用 event138_singleevent**（在 single event clip + event-level text 上训练），与 EXP3 的 event-level 生成语义一致；不用 longpair138_norm（该模型训练分布是全序列）
- **GT pool 固定 seed=42**，每个 run、每个样本的 63 个 GT 抽样相同，保证 run 间可比
- **per-sample pool 方式的局限**：EXP3 的 key 是 `{motion_id}::txt00`，对应的文本是并行复合文本（"a person walks forward while clapping"），而 GT pool 中都是单 event clip（"a person walks forward"）。单 event GT 只对应复合文本的一半语义，检索时可能被单 event GT 以更高相似度打败，导致 R@1 偏低；R@3 则更宽松，代表性更好

```bash
# 运行命令（已在 dev 节点 4239211 上验证）
ROOT=<repo_root>
PY=python
GT_NPZ=${ROOT}/datasets/checkpoints/newproj/analysis/event138_cache/motion_event_cache_raw30_v3_test/gt_test_embed.npz

# EC（event chain ep=194，18 pairs）
${PY} datasets/event138_eval_pkg/scripts/eval_per_sample_retrieval.py \
  --mode exp3_parallel \
  --npz_files motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/fullseq/event_parallel_epoch=194_rootv3_run*.npz \
  --meta_json datasets/thesis/parallel_eval_sublibrary_raw30v3.json \
  --gt_embed_npz ${GT_NPZ} \
  --out_json datasets/thesis/exp_retrieval_results/exp3_ec_retrieval.json

# FS（fullseq ep=844，15 pairs，val split）
${PY} datasets/event138_eval_pkg/scripts/eval_per_sample_retrieval.py \
  --mode exp3_parallel \
  --npz_files motionlab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu/fullseq/val_parallel_epoch=844_rootv3_run*.npz \
  --meta_json datasets/thesis/parallel_eval_sublibrary_raw30v3.json \
  --gt_embed_npz ${GT_NPZ} \
  --out_json datasets/thesis/exp_retrieval_results/exp3_fs_retrieval.json
```

`--mode exp3_parallel` 时，脚本从 `parallel_eval_sublibrary_raw30v3.json` 中读取 `{motion_id}::txt00 → parallel_caption` 映射作为文本侧输入。

### 9.2 旧指标结果（2026-07-01，20 runs）

| 指标 | GT 上界(val15) | EC ep=194（18对） | FS ep=844（15对） |
|---|---:|---:|---:|
| MMDist ↓ | **1.1252** | **1.2236 ± 0.0136** | 1.2427 ± 0.0263 |
| R@1 ↑ | **0.4667** | 0.1111 ± 0.0583 | **0.1867 ± 0.0884** |
| R@2 ↑ | **0.6000** | 0.3083 ± 0.0814 | **0.3200 ± 0.0748** |
| R@3 ↑ | **0.6667** | **0.4056 ± 0.0611** | 0.3467 ± 0.0748 |

结果文件：
- EC: `datasets/thesis/exp_retrieval_results/exp3_ec_retrieval.json`
- FS: `datasets/thesis/exp_retrieval_results/exp3_fs_retrieval.json`

### 9.3 旧指标结果解读

- **MMDist**：EC（1.224）< FS（1.243），EC 生成的并行动作整体在 event 语义空间中与复合文本更近
- **R@1 EC 反而低于 FS**：EC 的 18 对包含 3 个 test split 样本（FS 只用 15 个 val），test 样本整体难度略高；更根本的原因是 per-sample 方案固有偏差——并行文本对单 event eval 模型来说是"两个 event 描述的叠加"，从 4461 个单 event GT 中随机抽 63 个，有较大概率抽到只匹配复合文本"下半部分"的 GT（如只有"walk"的 event），它的 embedding 距离可能反而更小，从而把生成样本挤下第一名
- **R@3 EC > FS（0.406 vs 0.347）**：R@3 的阈值宽松后，EC 的 body-part blending 生成质量优势体现出来；只需排前 3 名、不被 3 个以上的 GT 单 event 同时超越即可
- **方差**：EC(n=18) 和 FS(n=15) 样本量都偏小，每 run 只有十几个样本，方差大是预期内的，需结合 judge 指标（A_parallel）一起看

---

### 9.4 自定义 demo20 拼接 GT（2026-07-04）

demo20（20 条自定义并行文本，比 val15 动作更明确典型）数据集中无天然共现的真实并行片段，
用**检索-拼接**造 GT：从全库真实 event 检索合格的上/下半身部件，body-part 拼接成并行动作。

**构造流程（judge/PM 认证的检索拼接）**：
1. 预处理：全库 8 万 event 语义解析部位，加 `semantic_part` 字段（增强 cache `*_sempart.json`）
2. 配对：按（动词+部位）筛候选池；**upper 定长度锚 → lower 按 ±10 帧匹配**；多配对按 A分之和排序取最佳 → 20/20 配对成功，长度差平均 5 帧
3. 拼接：真实 event → custom138 feat138 → 截断到 min → root predictor v3 → `_blend_parallel_features`（lower 给下半身+root，upper 给 lhand/rhand 通道）→ rotroot135
4. both_hands 独立类别；swing/clap 两条解析为 None 的按 both_hands 处理
5. 脚本：`build_demo20_gt_stage{1,2,3}_*.py`

**两条管线的 GT 评测结果**：

| 管线 | 指标 | demo20 拼接 GT |
|---|---|---|
| judge+PM | 段检测+交叠 | 20/20 |
| judge+PM | A_parallel 均值 | **0.938**（0.86~0.995） |
| judge+PM | P_upper | 18/20 |
| R@/MMDist | MMDist | 1.2668 |
| R@/MMDist | R@1 / R@2 / R@3 | 0.20 / 0.40 / 0.45 |

**关键反差分析**：拼接 GT 在两管线表现不一致——
- **judge 空间高**（A_parallel 0.938，显著高于 EC 0.666 / FS 0.611）：拼接部件本身是数据集里 judge 高分的真实动作，"各自像不像"得分自然高，是合格上界
- **R@ 空间中等**（R@1=0.20，低于 val15 真 GT 0.4667）：event138 检索看"整段动作与并行文本的语义匹配"，拼接缝合的整体不如天然共现的真实并行动作自然
- 反差反映拼接 GT 性质：**部件真实（judge 认可），整体并行自然度不如天然真 GT（检索更挑剔）**。故 demo20 GT 宜作 judge 管线上界参照，R@ 上界仍以 val15 真 GT 为准。

产物：`experiments/demo20_gt_stage2_pairs.json`、`demo20_gt_blended_rotroot135.npz`、`demo20_gt_stage3_verify.json`、`demo20_gt_retrieval.json`。

## 10. 当前 judge 指标正式结果（2026-06-18）

### 9.1 三方对比汇总

测试集：18 对（val 15 + test_parallel 3），每个模型 20 runs，共 360 次生成。

| 指标 | GT 同18对 | EventChain (epoch=194) | Fullseq (epoch=844) |
|---|---:|---:|---:|
| A_lower | 0.6135 | **0.7005** | 0.6658 |
| A_upper | 0.5685 | **0.6313** | 0.5560 |
| A_parallel | 0.5910 | **0.6659** | 0.6109 |
| P_upper | 75.0% (n=4) | **85.3% (n=34)** | 50.0% (n=14) |
| 段检测成功率 | — | **65.8%** | 35.0% |
| overlap | — | **0.9523** | 0.8687 |

### 9.2 逐对结果（GT vs EventChain vs Fullseq，A_lower）

```
  motion   pair                    sp   GT A_l  EC A_l  FS A_l
  ---------------------------------------------------------------
  014059   walk+hold               val   0.999   0.911   0.737
  000786   cross+punch             val   0.171   0.490   0.325
  008456   crouch+raise            val   0.929   0.595    FAIL
  013855   move+extend             val   0.604   0.547   0.574
  009745   walk+flap               val   0.038   0.815   0.252
  000337   walk+hold               val   0.995   0.739   0.913
  001998   squat+lower             val   0.764   0.772   0.891
  008795   step+hold               val   0.504   0.468   0.523
  011029   move+hold               val   0.643   0.581   0.570
  011614   look+hold               val   0.456   0.493   0.531
  003388   lean+touch              val   0.527   0.526   0.709
  000926   move+lift               val   0.561   0.555   0.565
  003234   move+lift               val   0.785   0.558   0.563
  009698   sit+spread              val   0.498   0.756   0.580
  000242   walk+use                val   0.975   0.946   0.730
  006476   stand+bring             tes   0.223   0.639   0.560
  007433   walk+clap               tes   0.785   0.960   0.961
  006666   move+raise              tes   0.586   0.611   0.603
```

### 9.3 段检测成功率逐对

```
  014059 walk+hold  : EC 14/20  FS 11/20
  000786 cross+punch: EC  1/20  FS  1/20  ← 两者都难
  008456 crouch+raise: EC 4/20  FS  0/20  ← FS 完全失败，EC 修复
  009745 walk+flap  : EC 17/20  FS  1/20  ← EC 大幅领先
  000337 walk+hold  : EC 18/20  FS  6/20
  001998 squat+lower: EC 20/20  FS  5/20
  000242 walk+use   : EC 20/20  FS 19/20  ← 两者最稳定
  007433 walk+clap  : EC 20/20  FS  8/20
```

### 9.4 结果文件

| 文件 | 内容 |
|---|---|
| `datasets/thesis/parallel_eval_sublibrary_raw30v3.json` | 18对 sublibrary（含对 metadata） |
| `datasets/thesis/parallel_gt_baseline_official.json` | GT 对每对的各项指标 |
| `datasets/thesis/parallel_eval_summary_20260618.json` | 完整汇总（GT 全库 243 对 + fullseq 18 对 + 三方对比） |
| `datasets/thesis/parallel_fullseq_combined_18pairs.json` | fullseq 模型 18 对评测详情 |
| `datasets/thesis/parallel_three_way_comparison.json` | EventChain vs Fullseq 三方对比详情 |

---

## 11. 常见误用与注意事项

### 10.1 段检测成功率 ≠ 模型生成覆盖率

段检测失败（0/20）不代表模型没有生成对应动作。原因可能是：
- 该 verb 本身在 judge 里很难检测（如 `crouch` 在 fullseq 生成中 0/20）
- 生成的动作时长或形状不匹配 judge 的 segment 参数

`008456 crouch+raise` 的 FS 全失败就是典型例子——GT A_lower=0.929（GT 动作里有很清晰的 crouch），但 fullseq 生成的动作中 judge 找不到 crouch 段。

### 10.2 P_upper 样本量差异很大

不同模型的 P_upper eligible runs 数量可能相差数倍（EC n=34 vs FS n=14）。这是因为：
- eligible 过滤本身依赖 upper_text 中的 part target 解析
- 两种模型每次 run 使用的文本不同（fullseq 随机选全文，EC 用 local_text）
- P_upper 的 n 差异反映了模型在有明确手部目标的 runs 上的可用样本量差异

**不要直接比较 P_upper 而不说明样本量。**

### 10.3 val / test NPZ 来源不同要分开管理

fullseq 模型有两套 NPZ：
- val: `val_parallel_epoch=844_rootv3_run*.npz`（export_parallel_val_npz.py 生成）
- test: `test_epoch=844_rootv3_run*.npz`（export_custom138_testset_eval_npz.py 生成）

在 `ModelSpec` 中必须分别设置 `val_npz_glob` 和 `test_npz_glob`，不能混用。

### 10.4 只用 3 对 test 样本不够

之前仅用 3 对 test 样本评测时，结果不具代表性（样本量太少，偶发性大）。当前正式评测必须用 18 对（val 15 + test 3）。

### 10.5 GT A_lower 很低不代表 FS/EC 的结果差

例如 `009745 walk+flap`：GT A_lower=0.038（flap 在真实动作中 judge 识别率极低），EC 生成的 A_lower=0.815（judge 能在生成动作中识别 flap），这说明 EC 的生成质量超过了 GT 本身的可识别性。

解读时应关注**模型间横向对比**，不能用"GT 作为绝对上限"来约束理解。

---

## 12. 扩展：添加新模型

如果有新的模型要接入评测：

### 步骤 1：导出 NPZ

参照 `export_parallel_val_npz.py` 或 `export_parallel_eventchain_npz.py`，生成：
- 格式：`{motion_id}::txt00 → (T, 135) float32`
- 数量：推荐 20 个 run（seeds 300+）
- 位置：`<experiment_dir>/fullseq/new_model_run*.npz`

### 步骤 2：添加 ModelSpec 并运行

```bash
python common/event_processing/trainfile/tools/eval_parallel_18pairs.py \
  --models \
    "NewModel:<experiment_dir>/fullseq:new_model_run*.npz" \
    "EventChain:custom138_text_baseline_2gpu/fullseq:event_parallel_epoch=194_rootv3_run*.npz" \
    "Fullseq:debug--custom138_text_fullseq_randsample_2gpu/fullseq:val_parallel_epoch=844_rootv3_run*.npz:test_epoch=844_rootv3_run*.npz" \
  --motionlab-root motionlab/experiments/rfmotion_seperate \
  --out datasets/thesis/parallel_eval_new_model.json \
  --device cpu
```

### 步骤 3：解读结果

重点关注：
1. **段检测成功率**（n_ok_runs / 360）：反映模型生成的动作是否有清晰的分段结构
2. **A_lower 和 A_upper**：分别反映两个动词的动作质量
3. **逐对对比**：找出特别好/坏的 pair，分析原因

---

## 13. 相关文档索引

| 文档 | 用途 |
|---|---|
| `datasets/thesis/judge_event_longtext_eval_system_final_20260618.md` | event-level eval + long-text eval 完整说明（并行 eval 共用同一个 judge） |
| `datasets/thesis/parallel_eval_summary_20260618.json` | 并行评测完整数字汇总（GT 全库 + 18 对 fullseq + 三方对比） |
| `datasets/thesis/parallel_three_way_comparison.json` | 三方对比逐 run 原始数据 |

---

## 14. 结论摘要

1. 当前正式测试集：**18 对并行事件**（val 15 + test_parallel 3），每模型 20 runs，共 360 次评测。
2. 评测需**同时检测 lower 和 upper 两个 verb 的段且有时间交集**，在交集片段上计算 A_lower / A_upper；`P_upper` 只在 upper 有明确 part target 时计算。
3. 段检测成功率是一级指标：EventChain **65.8%** vs Fullseq **35.0%**，EC 的 body-part blending 使两个 verb 各自的动作信号更清晰。
4. A_upper：EC **0.631** >> FS **0.556**（分离生成+blend 使上肢动作更突出）；A_lower：EC **0.700** > FS **0.666**。
5. EventChain 模型整体优于 Fullseq 模型，在并行事件这个评测维度上具有明显优势。
6. 核心脚本接口：`eval_parallel_core.py`（共用函数）+ `eval_parallel_18pairs.py`（主脚本）。
