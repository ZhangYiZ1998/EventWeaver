# eval138_bundle — 138D 运动评测模型包

*[English version: README.md](README.md)*

本 bundle 包含两个 138D 评测模型及对应的评测脚本，用于对生成运动序列进行定量评测。
两个模型使用**相同特征空间**（138D = 22×6 rot6d + 3 root_pos + 3 root_vel），指标可直接横向比较。

---

## 目录结构

```
eval138_bundle/
├── checkpoints/
│   ├── longpair138_norm/
│   │   └── longpair_eval.ckpt   ← 长文本/全序列评测模型
│   └── event138_singleevent/
│       └── best.ckpt                              ← Event 级别评测模型（训练完成后放此处）
├── configs/
│   ├── flexible_eval_longpair138_norm.yaml        ← longpair138 模型配置
│   └── flexible_eval_singleevent138_norm_flat_textdedup.yaml  ← event138 模型配置
├── lib/
│   ├── flexible_clip_evaluator.py                 ← 模型结构（FlexibleTextMotionEvaluator）
│   ├── extract_chain_embeddings.py                ← build_model() 工具函数
│   └── metrics.py                                 ← FID / R@k / mm_dist 计算
├── scripts/
│   ├── build_event138_gt_cache.py                 ← 构建 event 级别 GT 嵌入缓存（一次性）
│   ├── eval_ab_chain_event138.py                  ← Event 级别 ab-chain 批量评测
│   └── eval_longpair138_from_npz.py               ← 全序列（fullseq）评测
└── README.md                                      ← 本文件
```

---

## 放置要求

**本 bundle 必须放在 `datasets/` 目录内部**（或使用 `--datasets_root` 参数指定 datasets 根路径）。

脚本会自动将 `eval138_bundle/` 的父目录作为 `DATASETS_ROOT`，加入 Python path。

```
/path/to/datasets/          ← DATASETS_ROOT（自动识别）
    eval138_bundle/         ← 本 bundle 放这里
    HumanML3D/
    animation/
    checkpoints/
    evalutil/
    ...
```

---

## 运行时必需的外部文件

以下文件必须存在于目标环境的 `datasets/` 目录中（**不在 bundle 内**）：

| 用途 | 路径（相对于 datasets_root） |
|---|---|
| 运动数据 | `HumanML3D/single_motion/*.npy` |
| 文本标注（fullseq 评测用） | `HumanML3D/texts/*.txt` |
| 归一化统计（mean/std） | `HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_mean.npy` |
| 归一化统计（mean/std） | `HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_std.npy` |
| Event 缓存（test） | `animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json` |
| Python 依赖模块 | `evalutil/`, `common/`, `data/`, `models/`, `newproj/` 目录完整 |

---

## 两个模型说明

### 模型 1：longpair138_norm（全序列评测）

- **检查点**：`checkpoints/longpair138_norm/longpair_eval.ckpt`
- **配置**：`configs/flexible_eval_longpair138_norm.yaml`
- **训练方式**：在完整运动序列 + 对应完整 caption 上训练（longpair 模式）
- **适用场景**：评测**完整运动序列**的文本-运动对齐质量
- **输入**：NPZ 文件，key = motion 名称（如 `"000001"`），value = `(T, 135)` 或 `(T, 22, 16/18)`
- **GT 参照**：HumanML3D test split 全序列（来自 event cache 中的 motion 名集合）

### 模型 2：event138_singleevent（Event 级别评测）

- **检查点**：`checkpoints/event138_singleevent/eventpair_eval.ckpt`（训练完成后添加）
- **配置**：`configs/flexible_eval_singleevent138_norm_flat_textdedup.yaml`
- **训练方式**：在单个 event 片段 + event 级别文本上训练（event 模式，DEDUP_TEXT_IN_BATCH）
- **适用场景**：评测生成序列中**每个独立 event 片段**的质量
- **输入**：NPZ 文件，key = event key（如 `"walk|000001|10|60"`），value = `(T, 135)` 或 `(T, 22, 16/18)`
- **GT 参照**：`motion_event_cache_raw30_v3` test split，4461 个事件片段

> **注意**：训练尚未完成时，`build_event138_gt_cache.py` 和 `eval_ab_chain_event138.py`
> 会自动回退使用 longpair138 模型。训练完成后将 checkpoint 命名为 `best.ckpt`
> 放入 `checkpoints/event138_singleevent/`，脚本将自动切换。

---

## 环境

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

本 bundle 只需要 clip、numpy、scipy、torch、transformers 五个依赖，确切版本见本目录下的
`requirements.txt`。满足 `motionlab/requirements.txt` 的环境同样可用（它是本清单的超集）。

---

## 使用方法

所有脚本从 `datasets_root` 运行，或显式指定 `--datasets_root`。

### 1. 构建 Event GT 嵌入缓存（首次使用必须，只需一次）

```bash
cd <datasets_root>
CUDA_VISIBLE_DEVICES=0 python eval138_bundle/scripts/build_event138_gt_cache.py \
    --out_embed_npz checkpoints/newproj/analysis/standard138_cache/motion_event_cache_raw30_v3_test/gt_test_embed.npz

# 不在 datasets 目录下运行时：
python eval138_bundle/scripts/build_event138_gt_cache.py \
    --datasets_root /absolute/path/to/datasets \
    --out_embed_npz /absolute/path/to/datasets/checkpoints/newproj/analysis/standard138_cache/.../gt_test_embed.npz
```

缓存只需构建一次，后续 `eval_ab_chain_event138.py` 会自动查找并复用。

---

### 2. Event 级别批量评测（多个模型 × 多次生成）

```bash
cd <datasets_root>
CUDA_VISIBLE_DEVICES=0 python eval138_bundle/scripts/eval_ab_chain_event138.py \
    animation/ab_chain/model_A animation/ab_chain/model_B \
    --npz_name results_b_rollout_rotroot135.npz \
    [--skip_existing]
```

每个 `run_root` 下需要有 `run_01/`...`run_N/` 子目录，每个里面有：
- `results_b_rollout_rotroot135.npz`（或 `--npz_name` 指定的文件名）
- `summary.json`（含 `event_cache`、`event_split` 字段）

输出到各 `run_root/longpair138_eval/` 下。

---

### 3. 全序列（fullseq）评测

```bash
cd <datasets_root>
CUDA_VISIBLE_DEVICES=0 python eval138_bundle/scripts/eval_longpair138_from_npz.py \
    --npz /path/to/generated_motions.npz \
    --out_dir checkpoints/newproj/analysis/my_model_fullseq_eval \
    [--datasets_root /absolute/path/to/datasets]
```

生成 NPZ 格式：
- key = motion 名称（如 `"000001"`）
- value = `(T, 135)` rotroot135 格式，或 `(T, 22, 16/18)` motion16/18 格式

---

## 特征转换流程（两个脚本共用）

```
生成运动 (T, 135) rotroot135
    ↓ SMPL FK (motion135_to_motion16)
运动 (T, 22, 16) motion16
    ↓ align_start（根节点对齐到原点）
对齐后的 motion16
    ↓ MotionNormalizer（使用 event_alignstart_train_mean/std.npy）
归一化后的 motion16
    ↓ 提取 22×6 rot6d + root_pos[0:3] + root_vel[3:6]
特征向量 (T, 138)
    ↓ FlexibleTextMotionEvaluator.encode_motion()
嵌入向量 (512,)
```

---

## 重要注意事项

1. **GT 缓存与模型绑定**：GT 嵌入缓存是用特定 checkpoint 编码的，换 checkpoint 必须重新构建缓存（删除旧 NPZ 文件后重新运行 `build_event138_gt_cache.py`）。

2. **两个模型不可混用缓存**：longpair138 和 event138 使用相同的特征空间，但编码权重不同，两者的 GT 缓存不能交换使用。

3. **DATASETS_ROOT 自动推导**：脚本以 `eval138_bundle/` 父目录作为 datasets_root。若 bundle 被移动到其他位置，务必用 `--datasets_root` 显式指定。

4. **运行时 sys.path**：脚本会自动将 `datasets_root` 和 `datasets_root/evalutil` 加入 Python 路径，确保 `evalutil/`, `common/`, `data/`, `models/`, `newproj/` 模块可被 import。

5. **event138 检查点待添加**：`checkpoints/event138_singleevent/eventpair_eval.ckpt` 为训练完成后需手动放置的文件。训练日志在原始机器的 `checkpoints/flexible_singleclip_event138_norm_flat_textdedup/`。训练完成后，将最优 checkpoint 复制到此处并重命名为 `best.ckpt`。

6. **归一化统计文件**：两个模型均使用同一套统计文件（`event_alignstart_train_mean/std.npy`），该文件来自 event cache 的 train split，形状 `(J, 16)`，只取前 22 行。

---

## 模型架构简介

`FlexibleTextMotionEvaluator`（见 `lib/flexible_clip_evaluator.py`）

- **文本编码器**：CLIP ViT-L/14@336px，frozen，8 层 transformer text encoder
- **运动编码器**：8 层 transformer（`flat` 模式），输入 138D，输出 512D 嵌入
- **损失**：对比学习（CLIP-style），温度参数可学习
- **INPUT_DIM**：138（两个模型相同）
- **EMBED_DIM**：512

---

## 快速检查 bundle 完整性

```bash
python - <<'EOF'
from pathlib import Path
bundle = Path("eval138_bundle")
files = [
    "checkpoints/longpair138_norm/longpair_eval.ckpt",
    "configs/flexible_eval_longpair138_norm.yaml",
    "configs/flexible_eval_singleevent138_norm_flat_textdedup.yaml",
    "scripts/build_event138_gt_cache.py",
    "scripts/eval_ab_chain_event138.py",
    "scripts/eval_longpair138_from_npz.py",
    "lib/flexible_clip_evaluator.py",
]
for f in files:
    p = bundle / f
    print("OK " if p.exists() else "!! MISSING ", p)
event138 = bundle / "checkpoints/event138_singleevent/eventpair_eval.ckpt"
print(("OK " if event138.exists() else "-- 待添加"), event138, "(训练完成后放置)")
EOF
```
