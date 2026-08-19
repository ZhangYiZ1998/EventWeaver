# event138_eval_pkg — Event-Level Motion Evaluation Package

*[English version: README.md](README.md)*

评测包用于 **event 级别**的人体动作生成质量评估。  
特征空间：**138D**（22 关节 rot6d + root_pos + root_vel，归一化，ALIGN_START）。

---

## 目录结构

```
event138_eval_pkg/
├── checkpoints/
│   ├── event138_singleevent/       ← 首选 eval 模型（单 event 段 + event 文本训练）
│   │   └── eventpair_eval.ckpt
│   └── longpair138_norm/           ← 备用 eval 模型（完整动作对 + 完整字幕训练）
│       └── longpair_eval.ckpt
├── configs/
│   ├── flexible_eval_singleevent138_norm_flat_textdedup.yaml  ← event138_singleevent 配置
│   └── flexible_eval_longpair138_norm.yaml                    ← longpair 配置
├── lib/                            ← 纯 Python 工具库（自包含）
│   ├── event_data_utils.py         ← 数据加载 + 特征转换接口
│   ├── eval_event_metrics.py       ← R@k / mm_dist / FID 计算
│   ├── extract_chain_embeddings.py ← eval 模型加载（build_model）
│   ├── flexible_clip_evaluator.py  ← CLIP-based eval 模型架构
│   └── metrics.py                  ← 底层检索/FID 指标实现
└── scripts/
    ├── build_gt_cache.py           ← Step 1: 构建 GT 嵌入缓存（一次性）
    └── eval_runs.py                ← Step 2: 批量评测生成结果
```

---

## 快速开始

**前提：** 在 `datasets/` 根目录下运行（包含 `HumanML3D/`、`animation/`、`models/`）。  
**环境：** 在本目录执行 `pip install -r requirements.txt` 即可，本包只需要 clip、numpy、scipy、
torch、transformers 五个依赖。满足 `motionlab/requirements.txt` 的环境同样可用（它是本清单的超集）。

```bash
conda activate <你的环境名>
cd /path/to/datasets
```

### Step 1 — 构建 GT 嵌入缓存（每个 split 只需运行一次）

```bash
CUDA_VISIBLE_DEVICES=0 python event138_eval_pkg/scripts/build_gt_cache.py \
    --out_embed_npz checkpoints/newproj/analysis/event138_cache/gt_test_embed.npz
```

如果数据不在 `datasets/` 下，指定 `--datasets_root`：

```bash
python event138_eval_pkg/scripts/build_gt_cache.py \
    --datasets_root /abs/path/to/datasets \
    --out_embed_npz /abs/path/to/datasets/checkpoints/newproj/analysis/event138_cache/gt_test_embed.npz
```

输出：约 45 MB 的 NPZ，包含 4461 个 test event 的 text/motion embeddings。  
**更换 checkpoint 后必须重建 GT cache。**

### Step 2 — 评测生成结果

```bash
CUDA_VISIBLE_DEVICES=0 python event138_eval_pkg/scripts/eval_runs.py \
    animation/model_A animation/model_B \
    --npz_name results_rotroot135.npz \
    --skip_existing
```

输出（在每个 `run_root/event138_eval/` 下）：
- `run_01/event_eval_event138_norm.json` — 全量指标 + per-verb 分解
- `run_01/event_eval_event138_norm.csv`  — 逐 event 明细
- `run_metrics_20runs.csv`              — 各 run 汇总行
- `per_verb_summary_20runs.csv`         — 各动词跨 run 统计
- `run_metric_stats_20runs.json`        — 完整 mean/std/min/max 统计

---

## 外部依赖（运行时 sys.path 引入）

运行前须确保以下代码库在 `sys.path` 可达（脚本自动加入 `datasets_root` 和 `datasets_root/evalutil`）：

| 模块 | 来源 | 用途 |
|------|------|------|
| `common.datautil` | 主代码库 | `align_start`, `split_motion` |
| `common.rotation_conversions` | 主代码库 | `rotation_6d_to_matrix` |
| `data.datasetutil` | 主代码库 | `MotionNormalizer` |
| `models.smpl_joint` | 主代码库 | `SMPLJoint`（SMPL FK） |
| `newproj.data.motion_event_cache` | 主代码库 | `load_motion_event_cache`（仅 build_gt_cache 用） |

外部数据文件（相对于 `datasets_root`）：

| 文件 | 用途 |
|------|------|
| `HumanML3D/single_motion/<name>.npy` | GT motion16 文件 |
| `HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_mean.npy` | 归一化 mean |
| `HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_std.npy` | 归一化 std |
| `animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json` | event cache（默认） |
| `models/SMPLX_NEUTRAL.npz` | SMPL 模型参数（motion135 输入时用） |

---

## 评测协议

### 特征空间（138D）

```
138D = cat([
    rot6d_normalized    : (T, 22, 6)  reshape→ (T, 132)   # 22 关节 rot6d，归一化
    root_pos_normalized : (T, 3)                           # 根节点 XYZ 位置
    root_vel_normalized : (T, 3)                           # 根节点 XYZ 速度
])
```

转换流程（生成结果为 rotroot135 格式时）：

```
(T, 135) rotroot135
    → motion135_to_motion16()    # SMPL FK: (T, 22, 16)
    → apply_align_start()        # 第一帧根节点对齐到原点
    → motion16_to_feat138()      # 归一化 + 拼接 → (T, 138)
```

其中 `motion16` 布局（每关节 16D）：  
`[3 pos | 3 vel | 6 rot6d | 2 aligned_rel_xz | 2 aligned_rel_xz_vel]`

### Batch 内去重约束（重要）

为确保 retrieval 评测的公平性，每个 batch 内执行两项去重：
1. **verb+name 唯一**：同 batch 内不允许出现同动词+同动作名称的两条 event
2. **local_text 唯一**：同 batch 内不允许出现相同事件文本描述

去重通过 `build_randomized_identity_batches(rows, batch_size=60, seed=3407)` 实现，  
随机打乱但 seed 固定，保证结果可复现。

### 指标

| 指标 | 说明 |
|------|------|
| `gen_weighted_mm_dist` | 生成 motion emb 到最近 GT text emb 的平均距离 |
| `gen_weighted_R1/R2/R3` | Retrieval: 正确 motion 在 top-1/2/3 的比例 |
| `gen_weighted_fid` | FID：生成分布 vs GT 分布（全集 4461 events） |
| `gt_weighted_*` | 相同指标下 GT motion 的参考值 |

**batch_size=60，retrieval_scope=batch（默认）。**

---

## 模型说明

### event138_singleevent（首选）

- 配置：`flexible_eval_singleevent138_norm_flat_textdedup.yaml`
- 训练数据：单 event 片段 + event 级别文本（`local_text`）
- 特点：专门为 event-level retrieval 优化，text encoder 对 event 文本更敏感
- Checkpoint：`checkpoints/event138_singleevent/eventpair_eval.ckpt`

### longpair138_norm（备用）

- 配置：`flexible_eval_longpair138_norm.yaml`
- 训练数据：完整动作对 + 完整字幕（longer, full-body context）
- 特点：泛化能力更强，适合 long-form motion；event-level 精度略低
- Checkpoint：`checkpoints/longpair138_norm/longpair_eval.ckpt`

脚本自动检测：若 `event138_singleevent` checkpoint 存在则使用，否则 fallback 到 `longpair138_norm`。

**注意：GT cache 与 checkpoint 绑定。换模型必须重建 GT cache。**

---

## `build_gt_cache.py` 接口

```
usage: build_gt_cache.py [-h]
                         [--datasets_root DATASETS_ROOT]
                         [--event_cache EVENT_CACHE]
                         [--event_split EVENT_SPLIT]
                         [--motion_root MOTION_ROOT]
                         [--stats_mean STATS_MEAN]
                         [--stats_std STATS_STD]
                         [--ckpt CKPT]
                         [--config CONFIG]
                         [--device {auto,cpu,cuda}]
                         [--batch_size BATCH_SIZE]
                         --out_embed_npz OUT_EMBED_NPZ
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--datasets_root` | PKG_DIR 的父目录 | datasets 根目录 |
| `--event_cache` | `animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json` | event cache JSON |
| `--event_split` | `test` | split 名称 |
| `--motion_root` | `HumanML3D/single_motion` | motion .npy 目录 |
| `--stats_mean` | `HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_mean.npy` | 归一化 mean |
| `--stats_std` | `HumanML3D/split_eventcache_raw30_v3/event_alignstart_train_std.npy` | 归一化 std |
| `--ckpt` | 自动选择 | eval 模型 checkpoint |
| `--config` | 自动选择 | eval 模型 YAML 配置 |
| `--device` | `auto` | 运行设备 |
| `--batch_size` | `60` | 编码 batch size |
| `--out_embed_npz` | **必须** | 输出 NPZ 路径 |

输出 NPZ 包含：`text_emb (N,512)`, `motion_emb (N,512)`, `metadata_json`, `rows_json`

---

## `eval_runs.py` 接口

```
usage: eval_runs.py [-h]
                    [--datasets_root DATASETS_ROOT]
                    [--npz_name NPZ_NAME]
                    [--out_subdir OUT_SUBDIR]
                    [--gt_embed_npz GT_EMBED_NPZ]
                    [--gt_cache_root GT_CACHE_ROOT]
                    [--event_cache_override EVENT_CACHE_OVERRIDE]
                    [--evaluator_ckpt EVALUATOR_CKPT]
                    [--evaluator_cfg EVALUATOR_CFG]
                    [--stats_mean STATS_MEAN]
                    [--stats_std STATS_STD]
                    [--device {auto,cpu,cuda}]
                    [--eval_batch_size EVAL_BATCH_SIZE]
                    [--eval_seed EVAL_SEED]
                    [--retrieval_scope {batch,global}]
                    [--skip_existing]
                    run_roots [run_roots ...]
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `run_roots` | (positional) | 一或多个 run_root 目录（每个下面有 run_01..run_N） |
| `--datasets_root` | PKG_DIR 的父目录 | datasets 根目录 |
| `--npz_name` | `results_rotroot135.npz` | 每个 run_* 内生成结果 NPZ 的文件名 |
| `--out_subdir` | `event138_eval` | 输出子目录名（在 run_root 下） |
| `--gt_embed_npz` | (自动构建) | 预构建 GT embedding NPZ；若指定则跳过自动构建 |
| `--gt_cache_root` | `checkpoints/newproj/analysis/event138_cache/` | GT cache 根目录（自动构建时使用） |
| `--event_cache_override` | (从 summary.json 读取) | 强制指定 event cache JSON 路径 |
| `--evaluator_ckpt` | 自动选择 | eval 模型 checkpoint |
| `--evaluator_cfg` | 自动选择 | eval 模型 YAML 配置 |
| `--eval_batch_size` | `60` | 评测 batch size（同时用于编码和 R@k） |
| `--eval_seed` | `3407` | batch 随机打乱种子（需与 GT cache 一致） |
| `--retrieval_scope` | `batch` | `batch`：batch-local R@k（带 dedup）；`global`：全集排序 |
| `--skip_existing` | False | 跳过已有 JSON+CSV 的 run 目录 |

### 输入格式（每个 run_dir 下）

**`results_rotroot135.npz`** — key 为 event_key（字符串），value 为 float32 数组，支持：
- `(T, 135)`：rotroot135 格式，经 SMPL FK 转换
- `(T, J>=22, D>=18)`：motion18 格式，直接转换
- `(T, J>=22, D>=12)`：motion16 格式，直接使用

**`summary.json`** — 至少包含：
```json
{
    "split": "test",
    "event_cache": "animation/newproj/motion_event_cache_raw30_v3/motion_event_cache_test.json"
}
```
`event_cache` 字段可选（缺失时自动探测 `motion_event_cache_raw30_v3/motion_event_cache_{split}.json`）。

### 输出格式

**`event_eval_event138_norm.json`** 结构：
```json
{
    "eval_mode": "online_encode_138d",
    "evaluator_kind": "event138_singleevent",
    "feature_dim": 138,
    "align_start": true,
    "retrieval_scope": "batch",
    "eval_seed": 3407,
    "eval_batch_size": 60,
    "dedup_constraints": ["verb+name", "local_text"],
    "num_events_total": 4461,
    "gt_summary": {
        "num_events": 4461,
        "weighted_mm_dist": 1.0999,
        "weighted_R1": 0.3932,
        "weighted_R2": 0.5472,
        "weighted_R3": 0.6364
    },
    "gen_summary": {
        "num_events": 4461,
        "weighted_mm_dist": 1.1222,
        "weighted_R1": 0.3781,
        "weighted_R2": 0.5331,
        "weighted_R3": 0.6227,
        "weighted_fid": 4.4131
    },
    "per_verb": {
        "walk": { "gt_summary": {...}, "gen_summary": {...} },
        ...
    },
    "event_rows": [
        {
            "uid": "...", "verb": "walk", "key": "...",
            "gen_mm_dist": 1.12, "gen_r1_hit": 1.0, ...
        },
        ...
    ]
}
```

---

## 已有评测结果（138D evaluator，event138_singleevent，epoch=03）

来自 `animation/ab_chain_eval_metrics_mean_compare_138d.csv`：

| 指标 | mb_s1 (9 runs) | fs_on_events (20 runs) | GT 参考 |
|------|:-:|:-:|:-:|
| mm_dist | 1.1222 ± 0.0010 | 1.2363 ± 0.0010 | 1.0999 |
| R@1 | 0.3781 ± 0.0057 | 0.2320 ± 0.0046 | 0.3932 |
| R@2 | 0.5331 ± 0.0047 | 0.3466 ± 0.0058 | 0.5472 |
| R@3 | 0.6227 ± 0.0042 | 0.4267 ± 0.0058 | 0.6364 |
| FID | 4.4131 ± 0.0362 | 19.4787 ± 0.0963 | — |

**注意：** 138D 评测结果与 75D 评测（`ab_chain_eval_metrics_mean_compare.csv`）不可直接比较。

---

## lib/ 接口参考

### `event_data_utils.py`

```python
event_seg_to_frame_bounds(seg, seg_scale=1) -> (start, end)
    # seg=[start_frame, end_frame], 转换为帧索引（clip 到合法范围）

load_motion_crop(name, seg, motion_root, *, apply_align=False) -> np.ndarray (T,22,16)
    # 从 motion_root/<name>.npy 加载并按 seg 裁剪 motion16

apply_align_start(motion16: np.ndarray) -> np.ndarray (T,22,16)
    # 第一帧根节点对齐到原点（ALIGN_START）

motion135_to_motion16(motion135, *, smpl_model=None, smpl_path=None) -> np.ndarray (T,22,16)
    # rotroot135 (T,135) → motion16 (T,22,16) via SMPL FK

motion18_to_motion16(motion18: torch.Tensor) -> torch.Tensor (T,J,16)
    # (T,J,18) → (T,J,16): 丢弃绝对 xz-pos，保留 aligned rel xz

motion16_to_feat138(motion16, normalizer) -> np.ndarray (T,138)
    # motion16 → 138D 评测特征（归一化，rot6d+root_pos+root_vel）

build_normalizer(mean_path, std_path) -> MotionNormalizer
    # 从 .npy 构建归一化器

save_embedding_dataset(out_path, *, metadata, rows, text_emb, motion_emb) -> Path
    # 写入 GT/生成嵌入 NPZ

load_embedding_dataset(npz_path) -> (metadata, rows, text_emb, motion_emb)
    # 读取 save_embedding_dataset 写入的 NPZ
```

### `eval_event_metrics.py`

```python
build_randomized_identity_batches(rows, batch_size=60, seed=3407) -> List[List[int]]
    # 构建 batch 索引，满足 verb+name 唯一 + local_text 唯一约束

evaluate_split(rows, text_emb, motion_emb, *, batch_size=60, retrieval_scope="batch", batch_seed=3407)
    # 计算 mm_dist + R@1/2/3，返回 {"mm_dist": (N,), "top_k_mat": (N,3)}

compute_fid(gen_motion_emb, gt_motion_emb) -> float
    # 计算 FID（生成分布 vs GT 分布）

make_json_serializable(obj) -> obj
    # 递归将 numpy 类型转为 Python 原生类型（用于 JSON 序列化）
```

### `extract_chain_embeddings.py`

```python
build_model(cfg_path, ckpt_path, device) -> (model, load_report)
    # 从 YAML 配置 + checkpoint 加载 eval 模型（FlexibleCLIPEvaluator）
    # model 方法：
    #   model.encode_motion(padded, lengths) -> (N, 512) tensor
    #   model.encode_text(texts: List[str])  -> (N, 512) tensor
```
