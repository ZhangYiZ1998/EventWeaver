# 长文本链式动作生成：完整流程说明

*[English version: freetext_chain_generation.md](freetext_chain_generation.md)*

脚本入口：`motionlab/infer_custom138_freetext_chain_batch.py`  
单样本入口：`motionlab/infer_custom138_freetext_chain.py`

---

## 概览

给定一段包含多个动作动词的自由文本（如 `"A person waves their right hand, then walks forward, then sits down."`），系统自动将其分解为若干**动作事件（event）**，为每个事件预测时长，然后用扩散模型**逐 chunk 链式生成**，最终拼接成一段连续的全身动作序列。

```
输入文本
   │
   ├─ [Step 1] 事件规划 (Event Planning)
   │        解析动词 → 分配时长 → 组合成 chunk
   │
   ├─ [Step 2] Round 循环生成
   │       ┌── Round 0: 纯生成（无条件，第一段动作）
   │       └── Round 1,2,… : inpainting（以前一段尾帧为前缀）
   │
   ├─ [Step 3] 后处理（每 round 完成后立即执行）
   │        边界平滑 → 时序平滑 → 根部轨迹重建
   │
   ├─ [Step 4] 并行 chunk 融合（若有 while 句式）
   │        不同身体部位的生成结果混合为一段
   │
   └─ [Step 5] 全局链式拼接
            刚体对齐 → 去重前缀帧 → 输出 chain_sequence.npz
```

---

## Step 1：事件规划（Event Planning）

**脚本：** `common/event_processing/event_sequence_plan.py`  
**函数：** `build_event_sequence_plan(text, ...)`

### 1.1 文本解析

用规则解析器（`parse_motion_text_events`）从文本中提取事件列表，每个事件包含：
- `verb`：动作动词（如 `wave`、`walk`、`sit`）
- `local_text`：该事件的描述子句（如 `"wave their right hand"`）
- `modifier_text`：动词之外的修饰词（如 `"their right hand"`）
- `relation_to_prev`：与前一事件的时间关系（`"then"`、`"while"` 等）

`"while"` 关系的多个事件会被分入同一个 **chunk**（并行 chunk），其余每个事件独占一个 chunk（串行 chunk）。

### 1.2 时长分配

分两层预测：

| 层次 | 模型 | 输入 | 输出 |
|------|------|------|------|
| 全局 | `TextTotalDuraPredictor` | 完整文本 | 总帧数 `total_frames`（30fps） |
| 每 event | `EventDuraV2Predictor` | `local_text`+全局比例 | 每 event 的帧数 `num_frames` |

各 event 帧数之和通过比例缩放对齐到 `total_frames`，并保证每 event 至少 20 帧（0.67 秒）。

chunk 之间默认**不插入过渡帧**（`--min-gap-frames 0`），如有 gap 也会并入前一个 chunk。

### 1.3 输出结构（event_plan）

每个 chunk 形如：
```json
{
  "chunk_id": 0,
  "mode": "serial",           // "serial" 或 "parallel"
  "chunk_dura": 68,           // 该 chunk 总帧数（30fps）
  "events": [
    {
      "plan_index": 0,
      "verb": "wave",
      "local_text": "wave their right hand",
      "num_frames": 68
    }
  ]
}
```

并行 chunk（`"while"` 语句）的 `mode` 为 `"parallel"`，`events` 列表包含 2 个或以上事件，但 `chunk_dura` 只有一份（各事件共享时长）。

---

## Step 2：Round 循环生成

**脚本：** `infer_custom138_freetext_chain_batch.py`  
**核心函数：** `_run_diffusion_round`

整个生成过程以 **round** 为单位推进。每个 round 对应一个 chunk，处理所有样本中该 chunk 位置的 sub-event。

### Round 0：纯扩散生成

第一个 chunk 没有历史上下文，直接进行**无条件文本引导生成**：

```python
batch = {
    "text":   ["wave their right hand"],  # 文本条件
    "motion": zeros(1, N, 138),           # 仅提供形状，内容忽略
    "length": [N],                        # 目标帧数
    "verb":   ["wave"]                    # 用于 Stage2 LoRA 路由（如有）
}
output = generate_text_features_batch(model, batch)
# → output["inpaint_features"]: (1, N, 138) 归一化特征
```

### Round 1, 2, …：Inpainting 接续生成

从 Round 1 起，每次生成都以**上一 chunk 的尾部 8 帧**作为"边界前缀"，通过 inpainting 机制保证动作连续性：

```python
batch = {
    "text":          ["walk forward slowly"],
    "source_motion": tail_features,    # (1, 8, 138) 前缀帧，已归零根位置
    "length_source": [8],
    "motion":        zeros(1, N, 138),
    "length":        [N],
    "verb":          ["walk"]
}
output = generate_text_inpaint_features_batch(model, batch)
# → output["inpaint_features"]: (1, 8+N, 138)，前 8 帧为前缀
```

**Inpainting 机制（扩散模型内部）：**  
在每一步去噪过程中，将前缀帧（已知）的 velocity 直接替换到噪声张量对应位置（`_build_prefix_inpaint_velocity`），强制生成结果的前 8 帧与前缀保持一致。这与训练时是否开启 `USE_BOUNDARY_CONDITION` 无关，纯由推理侧实现。

### 尾帧前缀的提取与对齐

上一 chunk 生成完成后，立即提取其最后 8 帧作为下一 chunk 的前缀（`_extract_aligned_generated_tail_source`）：

1. 截取最后 8 帧：`tail = edited_features[-8:]`（归一化特征空间）
2. **根位置归零**：把 tail 的第 0 帧设为根位置原点，后续帧用相对位移表示

这一步保证不同 chunk 在各自局部坐标系中独立生成，全局位置由 Step 5 统一处理。

### 批量并行处理（多样本）

批量推理时，同一 round 中所有样本的 sub-event 合并为一个大 batch 送入扩散模型（最多 `--max-diffusion-batch 32`），只调用一次模型，大幅提高效率。chunk 数少于最大值的样本，用 dummy event（verb=`"walk"`，结果丢弃）填充到相同 batch 大小。

---

## Step 3：后处理（每 round 后执行）

函数：`_post_process_round`

每个 chunk 生成完成后，对其特征做三步处理：

### 3.1 边界平滑（`_smooth_inpaint_boundary`）

inpainting 生成结果在前缀帧与新生成帧的交界处（第 8 帧处）有时存在跳变。对该帧附近的 rot6d 通道做**线性衰减平滑**（窗口 12 帧），消除接缝伪影。

### 3.2 时序平滑（`smooth_temporal_features`）

对整段特征做**均值滑动窗口平滑**（窗口 9 帧，1 pass），消除高频抖动，使动作更流畅。

### 3.3 根部轨迹重建（Root Predictor V3）

扩散模型直接预测的根位置（`features[132:135]`）有时不够物理合理（如漂移、抖动）。`root_predictor_v3` 是一个独立的轻量网络，输入 rot6d 序列，重新预测更准确的根部轨迹，替换掉原特征中的根位置通道。

替换后，前缀帧（第 0~7 帧）的根位置**强制恢复**为原始前缀值，保证边界精确匹配。

---

## Step 4：并行 chunk 融合（`_blend_parallel_features`）

仅在 `chunk_mode == "parallel"`（含 `"while"` 的 chunk）时执行。

对同一 chunk 内独立生成的多个事件（如"wave right hand while walking forward"），按身体部位将特征拼合：

| 身体部位 | 关节编号（SMPL） | 特征通道（138D rot6d） |
|----------|-----------------|----------------------|
| `spine`  | 0,3,6,9,12,15   | 0-5, 18-23, 36-41, 54-59, 72-77, 90-95 |
| `lhand`  | 14,17,19,21     | 84-89, 102-107, 114-119, 126-131       |
| `rhand`  | 13,16,18,20     | 78-83, 96-101, 108-113, 120-125        |
| `lower`  | 1,2,4,5,7,8,10,11 | 6-17, 24-35, 42-53, 60-71            |
| 根部     | —               | 132-137（root_pos + root_vel）         |

> **注意命名约定：** `lhand`/`rhand` 是从观察者视角（viewer-left/right），不是解剖学左右。  
> `lhand` 对应 SMPL 的 r_collar/r_shoulder/r_elbow/r_wrist（关节 14,17,19,21）。  
> `rhand` 对应 SMPL 的 l_collar/l_shoulder/l_elbow/l_wrist（关节 13,16,18,20）。

**融合规则：**
1. 以包含 `lower` 事件的生成结果为 base（提供脊柱、下肢、根部）。
2. 其他事件只贡献其 `active_parts` 对应的通道（如 wave right hand 只贡献 `rhand` 的 6 个通道）。
3. 若无 lower 事件，第一个事件作为 base。
4. 融合后的结果作为这个 chunk 的输出，其尾帧继续作为下一 chunk 的前缀。

---

## Step 5：全局链式拼接（`_update_chain_state`）

每个 chunk 生成并后处理完成后，需要把它附加到全局坐标系的动作链上。

### 5.1 局部坐标 → 全局坐标（刚体变换）

chunk 生成结果处于**局部坐标系**（根位置以自身第 0 帧为原点）。要接续上一 chunk，需要计算一个刚体变换（旋转 + 平移）把当前 chunk 放到全局位置：

- **平移 `attach_trans`：** 上一 chunk 全局帧中，与前缀重叠处的根位置（即上一 chunk 末尾第 `−source_length` 帧的全局根位置）。
- **旋转 `attach_rot`：** 上一 chunk 末尾的全局根朝向，乘以当前 chunk 第 0 帧根朝向的逆，得到对齐矩阵。

```
attach_rot   = prev_root_rot[anchor_frame] × current_root_rot[0]ᵀ
attach_trans = prev_global_joints[anchor_frame, joint_0, :]
```

对当前 chunk 的所有关节坐标施加此变换，得到全局关节坐标。

### 5.2 链式拼接（去重前缀帧）

全局关节序列按如下方式追加到总链上：

```
chain_combined_joints = [
    chunk_0 的全部 N₀ 帧,
    chunk_1 的 inpaint_features[8:]（去掉 8 帧前缀，保留新生成的 N₁ 帧）,
    chunk_2 的 inpaint_features[8:]（保留新生成的 N₂ 帧）,
    …
]
```

**总帧数 = Σ(chunk_dura) = N₀ + N₁ + N₂ + …**

chunk k（k>0）的 inpaint_features 形状为 **(8 + Nₖ, 138)**：前 8 帧是复制的前缀（assembly 时跳过），后 Nₖ 帧是新生成的内容（计入总长）。前缀帧不会使总帧数变少。

特征序列（138D）经 `_assemble_chain_features_138d` 做同样的去重操作。

---

## 输出：chain_sequence.npz

| 字段 | 形状 | 说明 |
|------|------|------|
| `chain_features_138d` | (T, 138) float32 | 去归一化特征：[0:132]=rot6d，[132:135]=root_pos（相对 frame 0），[135:138]=root_vel |
| `chain_joints` | (T, 22, 3) float32 | 全局坐标关节位置（22 个 SMPL 关节，XYZ） |
| `event_source_lengths` | int32 array | 每 chunk 的前缀帧数（第 0 chunk 为 0，其余为 8） |

用于批量评测的 eval npz（`test_chain_run{N}.npz`）key 格式为 `{name}::txt00`，value 为 (T, 135) float32（去掉了 root_vel，root_pos 已相对 frame 0）。

---

## 数值示例

输入文本：`"A person first waves their right hand then walks forward slowly."`

| chunk | mode | verb | 帧数 | 生成方式 |
|-------|------|------|------|----------|
| 0 | serial | wave | 68 帧（2.3s） | 纯生成 |
| 1 | serial | walk | 71 帧（2.4s） | inpaint（前缀 8 帧来自 chunk 0 尾部） |

输出：
- `chain_features_138d`: (139, 138)　← 68 + 71 = 139
- `chain_joints`: (139, 22, 3)
- `event_source_lengths`: [0, 8]

> chunk 1 的 inpaint_features 形状为 (79, 138)（= 8 帧前缀 + 71 帧新生成）。Assembly 时跳过前缀的 8 帧，保留新生成的 71 帧，因此 **总帧数 = Σ chunk_dura = 68 + 71 = 139**，前缀不会减少总帧数。

---

## 相关文件索引

```
motionlab/
  infer_custom138_freetext_chain_batch.py   ← 批量链式生成主脚本
  infer_custom138_freetext_chain.py         ← 单样本版本
  infer_custom138_examples.py               ← 扩散生成函数、tail 提取、root 重建
  infer_custom138_event_chain.py            ← chain 组装、boundary 平滑、parallel 融合

datasets/
  common/event_processing/event_sequence_plan.py            ← 事件规划（解析 + 时长预测）
  common/event_processing/data/motion_event_parser.py       ← 文本解析为 event 列表
  common/event_processing/models/text_total_dura_predictor.py
  common/event_processing/models/event_dura_v2_predictor.py
  common/datautil.py                        ← animation_multi（MP4 渲染）
```
