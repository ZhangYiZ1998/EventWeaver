# 为什么使用 CUSTOM138：特征布局与模型范围

*[English version: CUSTOM138_RATIONALE.md](CUSTOM138_RATIONALE.md)*

本文说明本仓库中这个基于 MotionLab 改造的模型所训练的动作表示，以及本文为什么不使用 MotionLab
原始的数据管线与原始的 text-motion 评测栈。

## 一句话概括

`event 文本 -> CLIP 文本编码器 -> denoiser -> 归一化 138D 动作上的 flow-matching 损失`

当前没有启用 VAE 瓶颈，模型直接在归一化后的 138D 特征空间中学习。

## CUSTOM138 是什么

每一帧是一个 138 维向量，布局如下：

| 切片 | 大小 | 含义 |
| --- | --- | --- |
| `0:132` | `22 * 6` | 前 22 个关节（含 root）的逐关节 `rot6d` |
| `132:135` | `3` | root 位置 |
| `135:138` | `3` | root 速度 |

关键在于：**这个向量并不是磁盘上存储的东西**。磁盘上的缓存是原始 30fps 时间轴上形如
`[T, >=22, >=16]` 的逐关节数组（即 motion16），每段动作一个 `.npy` 文件，路径为
`{MOTION_ROOT}/{name}.npy`。138D 向量是在读取时由
[`rfmotion/data/Custom138.py`](rfmotion/data/Custom138.py) 中的 `_motion16_to_138` 现场推导出来的，
它按如下方式切片：

- 取前 22 个关节各自的 `6:12` 列并展平，作为 `rot6d` 块
- 取 joint 0 的 `0:3` 列作为 root 位置
- 取 joint 0 的 `3:6` 列作为 root 速度

三者拼接成 `float32 [T, 138]`，随后用配置中的 `Mean.npy` / `Std.npy`
（`DATASET.CUSTOM138.MEAN_PATH` / `STD_PATH`；138D 统计量的一份副本随仓库放在
[`norm_stats/custom138/`](norm_stats/custom138)）归一化，再送入模型。整个过程不会写出任何 138D
文件，该表示只存在于 dataloader 与模型内部。

## 为什么不用 MotionLab 原始管线

MotionLab 在这里**仅被当作一个文本条件的 rectified-flow 模型骨架**。具体来说：

- 训练数据是本文的 event bank（event cache 以及它引用的源动作文件），不是 MotionLab 的 HumanML3D
  数据管线。每个训练样本是从一段源动作中裁出的一个 event 片段，以该 event 的文本为条件。
- 论文中报告的任何数值都没有使用 MotionLab 原始的 text-motion 评测栈。训练配置中
  `METRIC.TYPE: []`，评测由本仓库自带的评测器在导出结果上完成。
- MotionLab 的其他任务分支（style、hint、in-between、成对 source-edit 数据集）以及 HumanML 专用的
  batch 接口都不在这条路径上。

由此带来的实际结果是数据与模型之间的接口非常小：dataloader 只吐出一个四键 batch（见下），
MotionLab 中一切 HumanML 专用的部分都被绕开。

## 实际训练的是什么

text-to-motion 训练配置（例如
[`configs/config_rfmotion_custom138_text_baseline_2gpu.yaml`](configs/config_rfmotion_custom138_text_baseline_2gpu.yaml)）
设置为：

- `TRAIN.DATASETS: ['custom138']`
- `TRAIN.STAGE: diffusion`
- `TRAIN.ABLATION.VAE: False`
- `model.model_type: 'rfmotion_seperate'`
- `model.condition_type: 'text'`
- `DATASET.NFEATS: 138`
- `METRIC.TYPE: []`

因此每个训练 step 的有效路径是：

1. 从 event bank 中读入一个 event
2. 取该 event 的文本作为条件
3. 从源动作中裁出该 event 片段
4. 把裁出的 motion16 转换成 138D 布局
5. 用 `Mean.npy` 与 `Std.npy` 归一化
6. 用文本编码器编码文本
7. 向 138D 动作加入 flow 噪声
8. 用 denoiser 预测 `v_pred`
9. 回归到 `v_gt = noise - target_motion`

这条路径之外的部分均未激活。

### 1. 文本编码器

由 [`configs/modules/text_encoder.yaml`](configs/modules/text_encoder.yaml) 定义，实现见
[`rfmotion/models/architectures/rfmotion_clip.py`](rfmotion/models/architectures/rfmotion_clip.py)。

- 类 `RFMotionTextEncoder`，基于 CLIP，参数冻结（`finetune: false`）
- 输出 token 级 hidden states（`last_hidden_state: true`，`max_length: 77`）
- 训练时采用 classifier-free 风格的文本 dropout：以 `model.none_guidance_prob` 的概率把 caption
  替换为空字符串后再编码

### 2. 动作表示

即上文的 138D 布局，由 [`rfmotion/data/Custom138.py`](rfmotion/data/Custom138.py) 产出。模型直接在
归一化的 138D 序列上训练，中间没有任何隐空间。

### 3. Denoiser / flow 主干

由 [`configs/modules/denoiser.yaml`](configs/modules/denoiser.yaml) 定义，实现见
[`rfmotion/models/architectures/rfmotion_denoiser_4path.py`](rfmotion/models/architectures/rfmotion_denoiser_4path.py)。

- 类 `RFMotionDenoiser`，transformer 主干（`arch: trans_enc`）
- 9 层、8 头、feedforward 大小 1024、文本嵌入维度 768
- 特征维度跟随 `cfg.DATASET.NFEATS`，此处即 138

denoiser 本身是多路（multi-path）架构，但 text-to-motion 任务只使用其中的文本条件路径。

### 4. Flow 调度器与损失

由 [`configs/modules/scheduler.yaml`](configs/modules/scheduler.yaml) 与
[`rfmotion/models/losses/rfmotion.py`](rfmotion/models/losses/rfmotion.py) 定义。

- 训练与推理调度器：`FlowMatchEulerDiscreteScheduler`
- 预测目标：`v_prediction`
- 在 [`rfmotion/models/modeltype/rfmotion_seperate.py`](rfmotion/models/modeltype/rfmotion_seperate.py)
  内部构造的监督目标是 `v_gt = noise - target_motion`，损失为 `v_pred` 与 `v_gt` 在有效帧上的 MSE

所以这是 rectified-flow / flow-matching 式的训练，而不是经典的 epsilon 预测 DDPM 循环。

## 为什么这里与 VAE 无关

在 `TRAIN.ABLATION.VAE: False` 下，`rfmotion_seperate.py` 会选择 `vae_type = 'no'`，于是 encode
退化为 `motion_z = motion`，decode 同样是直通。模型看到的扩散状态**就是**归一化后的 138D 帧，
生成输出本身也已经是 138D 序列。这条训练与推理路径上不存在需要额外推理的第二个隐空间。

## 数据契约

[`rfmotion/data/utils.py`](rfmotion/data/utils.py) 中的 `custom138` collate 函数产出的 batch 刻意
保持很小。样本按长度降序排序，`motion` 零填充到该 batch 内的最长序列：

```python
{
    "text":   List[str],                  # 长度为 B
    "motion": FloatTensor[B, Tmax, 138],  # 归一化后的 CUSTOM138，float32
    "length": List[int],                  # 每个样本的真实帧数
    "key":    List[str],                  # event key，便于溯源
}
```

数据集的其他变体会在这四个键之上追加可选键：verb 条件训练会加 `verb`；启用 boundary 条件时会加
`source_motion` / `length_source` / `target_motion` / `length_target` / `target_core_mask`。
纯 text-to-motion 路径只依赖上面这四个键。

## 30 秒版本

MotionLab 只被保留为一个文本条件的 rectified-flow 主干。自定义 dataloader 从本文的 event bank 中
读取 event 片段，把每个片段从 16 通道逐关节缓存转换为归一化的 138D 动作，并直接在该特征空间中训练
文本条件 denoiser。MotionLab 原始的 HumanML3D 数据栈与评测栈均未被使用。
